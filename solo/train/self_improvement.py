"""Stage 2: self-improvement on measured candidates (paper, §4.5).

Fine-tunes the stage-1 model with one loss of three terms, all acting on the model's selection score
s(y|x) = log p(y|x) / |y|^alpha, the quantity decoding follows (the beam search in solo.infer normalizes length
with the closely related ((5 + |y|) / 6)^alpha; see docs/PITFALLS.md):

  anchor    l_anc  = w(x) * cross-entropy of the anchor target y+(x); w = eta for programs whose y+ is empty, else 1
  ranking   l_rank = opportunity-weighted H(q, p) over the legal set L(x), with
                     p = softmax(s / tau) over L(x),  q proportional to r(x, y)^beta,
                     omega(x) = min(log(t0 / best time in L(x)), c), computed as log(max r / min r) over L(x)
  legality  l_leg  = opportunity-weighted -log P[legal | x], P = sum_{L(x)} e^s / sum_{L(x) u R(x)} e^s
  loss      = lambda_anc * l_anc + lambda_rank * l_rank + lambda_leg * l_leg,
              lambda_rank and lambda_leg ramped linearly from 0 over the first rank_ramp_epochs

The rejected set R(x) enters only the legality term, so the speed objective is unchanged; lambda_leg (legality_weight)
is the dial between legality and speed (0 = no legality term).

Config keys (configs/stage2_self_improvement.yaml) -> paper symbols: anchor_weight = lambda_anc,
anchor_empty_weight = eta, rank_weight = lambda_rank, legality_weight = lambda_leg, length_exponent = alpha,
target_exponent = beta, opportunity_cap = c, score_temperature = tau (1 in the paper), max_legal / max_rejected =
caps on |L(x)| and |R(x)|. Data: data.anchor_targets_file (solo.train.build_anchor_targets) and
data.legal_and_rejected_sets_file (solo.train.build_rejected_set).

    python -m solo.train.self_improvement --exp_dir RUN    # normally run by solo.pipeline (step stage2)
This is the script of the paper's runs, unchanged apart from imports and config key names (docs/PROVENANCE.md).
"""
import argparse
import json
import os
import shutil
import time
from functools import partial

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from solo.io import load_json, load_pickle
from solo.data import Vocab
from solo.model import Vector2TextTransformer
from solo.schedules import lm_schedule_string_to_semantic_split
from solo.train.behavioral_cloning import cosine_warmup_lambda, setup_logger, set_seed, _amp_ctx

MAXC = 12   # cap legal candidates per program (overridable via training.max_legal)
MAXI = 8    # cap illegal negatives per program (overridable via training.max_rejected)


def _ids(vocab, toks):
    return torch.tensor([vocab.bos_id] + vocab.encode(toks) + [vocab.eos_id], dtype=torch.long)


class LegalityDataset(Dataset):
    def __init__(self, examples, vocab):
        self.examples = examples  # (vecs, anchor, [(cand_tokens, reward)...], [ill_tokens...], is_empty)
        self.vocab = vocab

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        vecs, anchor, cands, ills, is_empty = self.examples[i]
        src = torch.as_tensor(vecs, dtype=torch.float32)
        return (src, _ids(self.vocab, anchor),
                [_ids(self.vocab, t) for t, _ in cands], [r for _, r in cands],
                [_ids(self.vocab, t) for t in ills], is_empty)


def collate(batch, pad_id):
    B = len(batch)
    C = max(min(MAXC, max((len(c) for _, _, c, _, _, _ in batch), default=1)), 1)
    I = max(min(MAXI, max((len(il) for _, _, _, _, il, _ in batch), default=0)), 1)
    Din = batch[0][0].shape[-1]
    Smax = max(s.shape[0] for s, _, _, _, _, _ in batch)
    Ta = max(a.shape[0] for _, a, _, _, _, _ in batch)
    Tc = max((t.shape[0] for _, _, ids, _, _, _ in batch for t in ids), default=2)
    Ti = max((t.shape[0] for _, _, _, _, ids, _ in batch for t in ids), default=2)
    Tc = max(Tc, Ti, 2)  # share one padded width for legal+illegal decoder targets

    src = torch.zeros((B, Smax, Din), dtype=torch.float32)
    src_pad = torch.ones((B, Smax), dtype=torch.bool)
    a_inp = torch.full((B, Ta - 1), pad_id, dtype=torch.long)
    a_out = torch.full((B, Ta - 1), pad_id, dtype=torch.long)
    cinp = torch.full((B, C, Tc - 1), pad_id, dtype=torch.long)
    cout = torch.full((B, C, Tc - 1), pad_id, dtype=torch.long)
    valid = torch.zeros((B, C), dtype=torch.bool)
    reward = torch.ones((B, C), dtype=torch.float32)
    iinp = torch.full((B, I, Tc - 1), pad_id, dtype=torch.long)
    iout = torch.full((B, I, Tc - 1), pad_id, dtype=torch.long)
    ivalid = torch.zeros((B, I), dtype=torch.bool)
    empty_mask = torch.zeros((B,), dtype=torch.bool)

    for b, (s, a, ids, rewards, ills, is_empty) in enumerate(batch):
        src[b, : s.shape[0]] = s
        src_pad[b, : s.shape[0]] = False
        La = a.shape[0] - 1
        a_inp[b, :La], a_out[b, :La] = a[:-1], a[1:]
        empty_mask[b] = is_empty
        for c in range(min(C, len(ids))):
            t = ids[c]; L = t.shape[0] - 1
            cinp[b, c, :L], cout[b, c, :L] = t[:-1], t[1:]
            valid[b, c] = True
            reward[b, c] = rewards[c]
        for c in range(min(I, len(ills))):
            t = ills[c]; L = t.shape[0] - 1
            iinp[b, c, :L], iout[b, c, :L] = t[:-1], t[1:]
            ivalid[b, c] = True
    return src, src_pad, a_inp, a_out, cinp, cout, valid, reward, iinp, iout, ivalid, empty_mask


def per_ex_ce(logits, out, pad_id):
    lp = F.log_softmax(logits.float(), dim=-1)
    tok = lp.gather(-1, out.unsqueeze(-1)).squeeze(-1)
    m = (out != pad_id).float()
    length = m.sum(-1).clamp_min(1)
    seqlp = (tok * m).sum(-1)
    return -seqlp / length, seqlp, length


def score_cands(model, src, src_pad, cinp, cout, pad_id, lenp):
    """selection score s = seqlp/length**lenp for a [B,C,T] candidate tensor -> [B,C]."""
    B, C, Tm = cinp.shape
    src_bc = src.unsqueeze(1).expand(B, C, src.size(1), src.size(2)).reshape(B * C, src.size(1), src.size(2))
    srcpad_bc = src_pad.unsqueeze(1).expand(B, C, src.size(1)).reshape(B * C, src.size(1))
    cinp_f = cinp.reshape(B * C, Tm)
    _, seqlp, length = per_ex_ce(model(src_bc, srcpad_bc, cinp_f, (cinp_f == pad_id)),
                                 cout.reshape(B * C, Tm), pad_id)
    return (seqlp / (length ** lenp)).reshape(B, C)


def build_examples(program_dict, progs, anchors, calib, tok):
    ex = []
    for n in progs:
        a = anchors.get(n)
        if a is None:
            continue
        rec = calib.get(n)
        cands = [(tok(s), float(r)) for s, r in rec["cands"]] if rec else []
        ills = [tok(s) for s in rec.get("illegal_cands", [])] if rec else []
        ex.append((program_dict[n], tok(a), cands, ills, a == ""))
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", default=".")
    args = ap.parse_args()
    exp_dir = args.exp_dir
    config = yaml.safe_load(open(os.path.join(exp_dir, "config.yaml")))
    logger = setup_logger(os.path.join(exp_dir, "train.log"))
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    tcfg, mcfg, dcfg = config["training"], config["model"], config["data"]
    set_seed(tcfg.get("seed", 0))
    device = tcfg.get("device", "cuda:0")
    global MAXC, MAXI
    MAXC = int(tcfg.get("max_legal", MAXC))
    MAXI = int(tcfg.get("max_rejected", MAXI))

    program_dict = {}
    for p in dcfg["program_representation_pkls"]:
        program_dict.update(load_pickle(p))
    train_set = set(load_json(dcfg["splits_json"])["training_program_names"])
    train_names = [n for n in program_dict if n in train_set]
    anchors = {k: v[0][0] for k, v in load_json(dcfg["anchor_targets_file"])["top_schedules_per_program"].items()}
    calib = load_json(dcfg["legal_and_rejected_sets_file"])["programs"]
    tok = lm_schedule_string_to_semantic_split
    train_ex = build_examples(program_dict, train_names, anchors, calib, tok)
    input_dim = len(train_ex[0][0][0])
    n_rank = sum(1 for e in train_ex if len(e[2]) >= 2)
    n_ill = sum(1 for e in train_ex if len(e[3]) >= 1)
    logger.info(f"[legality] {exp_dir} programs={len(train_ex)} (ranking={n_rank} with_illegal={n_ill}) dim={input_dim}")

    vocab = Vocab(json.load(open(tcfg["fixed_vocab_json"])))
    json.dump(vocab.word2id, open(os.path.join(exp_dir, "vocab.json"), "w"))
    pad_id = vocab.pad_id

    loader = DataLoader(
        LegalityDataset(train_ex, vocab), batch_size=tcfg.get("batch_size", 128), shuffle=True,
        num_workers=tcfg.get("num_workers", 4), collate_fn=partial(collate, pad_id=pad_id),
        pin_memory=True, persistent_workers=tcfg.get("num_workers", 4) > 0, prefetch_factor=4)

    model = Vector2TextTransformer(
        input_dim=input_dim, vocab_size=len(vocab), d_model=mcfg["d_model"], nhead=mcfg["nhead"],
        num_encoder_layers=mcfg["num_encoder_layers"], num_decoder_layers=mcfg["num_decoder_layers"],
        dim_feedforward=mcfg["dim_feedforward"], dropout=mcfg["dropout"],
        emb_dropout=mcfg.get("emb_dropout", 0.0), src_mlp_hidden=mcfg["src_mlp_hidden"],
        aux_tgt_type_classes=0, tgt_token_types=None, max_pos_len=mcfg.get("max_pos_len", 512),
    ).to(device)
    ck = torch.load(tcfg["warm_start_ckpt"], map_location=device, weights_only=True)
    model.load_state_dict(ck["model_state"] if "model_state" in ck else ck, strict=False)
    logger.info(f"warm-started from {tcfg['warm_start_ckpt']}")

    lr = tcfg.get("lr", 3e-5)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tcfg.get("weight_decay", 0.1))
    epochs = tcfg.get("epochs", 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: cosine_warmup_lambda(e, tcfg.get("warmup_epochs", 0), epochs))
    use_amp = tcfg.get("use_amp", True)
    grad_clip = tcfg.get("grad_clip", 1.0)
    rankw = tcfg.get("rank_weight", 2.0)
    anchorw = tcfg.get("anchor_weight", 0.5)
    empty_w = tcfg.get("anchor_empty_weight", 0.15)
    r_sharp = tcfg.get("target_exponent", 4.0)
    s_temp = tcfg.get("score_temperature", 1.0)
    lenp = tcfg.get("length_exponent", 0.6)
    opportunity_cap = tcfg.get("opportunity_cap", 3.0)
    legality_weight = tcfg.get("legality_weight", 1.0)   # lambda; 0 recovers legal-only recipe
    rank_warmup = tcfg.get("rank_ramp_epochs", 0)  # ramp rankw & legality_weight 0->target; 0 = constant
    save_every = tcfg.get("save_every_epochs", 999)
    logger.info(f"legality_weight={legality_weight} rankw={rankw} rank_warmup={rank_warmup} anchorw={anchorw} "
                f"empty_w={empty_w} r_sharp={r_sharp} s_temp={s_temp} lenp={lenp} lr={lr} epochs={epochs} "
                f"MAXC={MAXC} MAXI={MAXI}")

    for epoch in range(1, epochs + 1):
        model.train()
        # warm up BOTH selection-shaping terms together (the "stage boundary" replacement), so the
        # anchor forms generation before ranking/legality sharpen selection. 0 => constant weights.
        ramp = min(1.0, epoch / rank_warmup) if rank_warmup else 1.0
        rankw_eff, legality_eff = rankw * ramp, legality_weight * ramp
        t0, agg_r, agg_a, agg_l, nb = time.time(), 0.0, 0.0, 0.0, 0
        for src, src_pad, a_inp, a_out, cinp, cout, valid, reward, iinp, iout, ivalid, empty_mask in loader:
            src, src_pad = src.to(device), src_pad.to(device)
            a_inp, a_out = a_inp.to(device), a_out.to(device)
            cinp, cout, valid, reward = cinp.to(device), cout.to(device), valid.to(device), reward.to(device)
            iinp, iout, ivalid = iinp.to(device), iout.to(device), ivalid.to(device)
            empty_mask = empty_mask.to(device)
            B = src.size(0)
            opt.zero_grad(set_to_none=True)
            with _amp_ctx(use_amp):
                # anchor CE over ALL programs; empty-target down-weighted
                a_ce, _, _ = per_ex_ce(model(src, src_pad, a_inp, (a_inp == pad_id)), a_out, pad_id)
                w_anchor = torch.where(empty_mask, torch.full_like(a_ce, empty_w), torch.ones_like(a_ce))
                anchor_ce = (a_ce * w_anchor).sum() / w_anchor.sum().clamp_min(1e-6)

                # selection scores for legal and illegal candidates
                score = score_cands(model, src, src_pad, cinp, cout, pad_id, lenp)      # [B,C]
                iscore = score_cands(model, src, src_pad, iinp, iout, pad_id, lenp)     # [B,I]
                neg = torch.finfo(score.dtype).min

                # opportunity weight (from legal rewards; identical to single-pass "spread")
                lmax = torch.log(reward.masked_fill(~valid, 0.0).amax(1).clamp_min(1e-6))
                lmin = torch.log(torch.where(valid, reward, torch.full_like(reward, 1e9)).amin(1).clamp_min(1e-6))
                opp = (lmax - lmin).clamp(0, opportunity_cap)

                # (a) runtime ranking — LEGAL ONLY (unchanged speed objective)
                logp = F.log_softmax(score.masked_fill(~valid, neg) / s_temp, dim=1)
                q = F.softmax((r_sharp * torch.log(reward.clamp_min(1e-6))).masked_fill(~valid, neg), dim=1)
                rank_loss = -(q * logp.masked_fill(~valid, 0.0)).sum(1)                 # [B]
                has_rank = (valid.sum(1) >= 2).float()
                w_rank = opp * has_rank
                L_rank = (w_rank * rank_loss).sum() / w_rank.sum().clamp_min(1e-6)

                # (b) decoupled legality mass: -log Pr[legal] = logsumexp_all - logsumexp_legal
                lse_legal = torch.logsumexp(score.masked_fill(~valid, neg) / s_temp, dim=1)
                all_s = torch.cat([score, iscore], dim=1)
                all_v = torch.cat([valid, ivalid], dim=1)
                lse_all = torch.logsumexp(all_s.masked_fill(~all_v, neg) / s_temp, dim=1)
                legal_loss = (lse_all - lse_legal).clamp_min(0.0)                       # [B], = -log Pr[legal]
                has_ill = ((ivalid.sum(1) >= 1) & (valid.sum(1) >= 1)).float()
                w_leg = opp * has_ill
                L_legal = (w_leg * legal_loss).sum() / w_leg.sum().clamp_min(1e-6)

                loss = anchorw * anchor_ce + rankw_eff * L_rank + legality_eff * L_legal
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            agg_r += L_rank.item(); agg_a += anchor_ce.item(); agg_l += L_legal.item(); nb += 1
        sched.step()
        logger.info(f"E{epoch:03d} rank={agg_r/nb:.4f} anchor={agg_a/nb:.4f} legal={agg_l/nb:.4f} "
                    f"rankw={rankw_eff:.3f} legw={legality_eff:.3f} lr={opt.param_groups[0]['lr']:.2e} "
                    f"t={time.time()-t0:.1f}s")
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "config": config},
                   os.path.join(exp_dir, "last_model.pt"))
        if save_every and epoch % save_every == 0:
            shutil.copy(os.path.join(exp_dir, "last_model.pt"), os.path.join(exp_dir, f"model_epoch{epoch}.pt"))
    logger.info("DONE")


if __name__ == "__main__":
    main()
