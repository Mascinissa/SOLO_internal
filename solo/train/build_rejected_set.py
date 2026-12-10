"""Stage-2 data: the rejected set R(x) of every training program (paper, §4.5).

R(x) = the program's own rejected candidates: those of its top-15 decodes that failed the legality check, and those
of its top-5 that did not run. Only in-vocabulary schedules not already in L(x) are kept; they are ranked by the
stage-1 model's selection score s(y|x) = log p(y|x) / |y|^alpha and the max_rejected highest-scoring are kept (the
ones the model is most at risk of emitting). The legality term of stage 2 lifts L(x) above R(x); R(x) never enters
the ranking term, so the speed objective is unchanged.

Output: the legal set, with R(x) added as a separate list:
  {"programs": {prog: {"cands": [[schedule, reward], ...],   # L(x), unchanged from the legal_set step
                       "fallback_reward": r0,
                       "illegal_cands": [schedule, ...]}}}   # R(x), no reward
Run by solo.pipeline (step rejected_set).
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
import yaml

# (package import; no sys.path hack)
from solo.io import load_pickle  # noqa: E402
from solo.data import Vocab  # noqa: E402
from solo.model import Vector2TextTransformer  # noqa: E402
from solo.schedules import lm_schedule_string_to_semantic_split as _tok  # noqa: E402


def load(p):
    with open(p) as f:
        return json.load(f)


@torch.no_grad()
def score_batch(model, vocab, pad_id, srcs, tok_lists, lenp, device):
    """selection score = seqlp / length**lenp for each (src_seq, token_list)."""
    B = len(srcs)
    srcs = [torch.as_tensor(s, dtype=torch.float32) for s in srcs]
    Smax = max(s.shape[0] for s in srcs)
    Din = srcs[0].shape[1]
    ids = [torch.tensor([vocab.bos_id] + vocab.encode(t) + [vocab.eos_id], dtype=torch.long) for t in tok_lists]
    Tmax = max(x.shape[0] for x in ids)
    src = torch.zeros((B, Smax, Din), dtype=torch.float32)
    src_pad = torch.ones((B, Smax), dtype=torch.bool)
    inp = torch.full((B, Tmax - 1), pad_id, dtype=torch.long)
    out = torch.full((B, Tmax - 1), pad_id, dtype=torch.long)
    for i, (s, x) in enumerate(zip(srcs, ids)):
        src[i, : s.shape[0]] = torch.as_tensor(s, dtype=torch.float32)
        src_pad[i, : s.shape[0]] = False
        L = x.shape[0] - 1
        inp[i, :L] = x[:-1]
        out[i, :L] = x[1:]
    src, src_pad, inp, out = src.to(device), src_pad.to(device), inp.to(device), out.to(device)
    logits = model(src, src_pad, inp, (inp == pad_id))
    lp = F.log_softmax(logits.float(), dim=-1).gather(-1, out.unsqueeze(-1)).squeeze(-1)
    m = (out != pad_id).float()
    length = m.sum(-1).clamp_min(1)
    seqlp = (lp * m).sum(-1)
    return (seqlp / (length ** lenp)).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legal_set", default="../data/calib_v1.json", help="LEGAL calibration file (calib_v1)")
    ap.add_argument("--top15_legality", default="../data/onPolicy_training_feasibility_BS15.json")
    ap.add_argument("--top5_runtimes", default="../data/onPolicy_training_perf_measurments_BS5.json")
    ap.add_argument("--vocab", default="sft_baseline/vocab.json")
    ap.add_argument("--model_config", required=True, help="config.yaml with model dims + data.program_representation_pkls")
    ap.add_argument("--stage1_ckpt", required=True, help="SFT warm-start ckpt whose selection score ranks the illegals")
    ap.add_argument("--length_exponent", type=float, default=0.6)
    ap.add_argument("--max_rejected", type=int, default=8, help="keep top-n most-at-risk illegals per program")
    ap.add_argument("--pool_mult", type=int, default=6, help="score up to n_illegal*pool_mult candidates per prog")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.model_config))
    Vset = set(load(args.vocab))
    def in_vocab(s):
        return all(t in Vset for t in _tok(s))

    print("loading program reps ...", flush=True)
    program_dict = {}
    for p in cfg["data"]["program_representation_pkls"]:
        program_dict.update(load_pickle(p))

    print("loading calib/feas/onpolicy ...", flush=True)
    calib = load(args.legal_set)
    progs = calib["programs"]
    feas = load(args.top15_legality)
    onp = load(args.top5_runtimes)

    vocab = Vocab(json.load(open(args.vocab)))
    pad_id = vocab.pad_id
    input_dim = len(next(iter(program_dict.values()))[0])
    model = Vector2TextTransformer(
        input_dim=input_dim, vocab_size=len(vocab), d_model=cfg["model"]["d_model"], nhead=cfg["model"]["nhead"],
        num_encoder_layers=cfg["model"]["num_encoder_layers"], num_decoder_layers=cfg["model"]["num_decoder_layers"],
        dim_feedforward=cfg["model"]["dim_feedforward"], dropout=cfg["model"]["dropout"],
        emb_dropout=cfg["model"].get("emb_dropout", 0.0), src_mlp_hidden=cfg["model"]["src_mlp_hidden"],
        aux_tgt_type_classes=0, tgt_token_types=None, max_pos_len=cfg["model"].get("max_pos_len", 512),
    ).to(args.device)
    ck = torch.load(args.stage1_ckpt, map_location=args.device, weights_only=True)
    model.load_state_dict(ck["model_state"] if "model_state" in ck else ck, strict=False)
    model.eval()
    print(f"scoring model: {args.stage1_ckpt}  input_dim={input_dim}  vocab={len(vocab)}", flush=True)

    # 1) gather candidate illegals per program (same sources as the hard-neg miner)
    cap = args.max_rejected * args.pool_mult
    pending = {}
    for p, rec in progs.items():
        if p not in program_dict:
            continue
        seen = set(s for s, _ in rec["cands"])  # legal set — never treat these as illegal
        ill = []
        for s, lab in feas.get(p, {}).items():
            if s and s not in seen and isinstance(lab, str) and "illegal" in lab.lower() and in_vocab(s):
                ill.append(s); seen.add(s)
                if len(ill) >= cap:
                    break
        if len(ill) < cap:
            for s, t in onp.get(p, {}).get("BS5_predictions", {}).items():
                if t is None and s and s not in seen and in_vocab(s):
                    ill.append(s); seen.add(s)
                    if len(ill) >= cap:
                        break
        if ill:
            pending[p] = ill

    # 2) score all (prog, illegal) pairs, keep top-n per program by SFT selection score
    pairs = [(p, s) for p, lst in pending.items() for s in lst]
    print(f"scoring {len(pairs)} illegal candidates over {len(pending)} programs ...", flush=True)
    scores = {}
    buf_p, buf_src, buf_tok = [], [], []
    def flush():
        if not buf_src:
            return
        for (pp, ss), v in zip(buf_p, score_batch(model, vocab, pad_id, buf_src, buf_tok, args.length_exponent, args.device)):
            scores[(pp, ss)] = v
        buf_p.clear(); buf_src.clear(); buf_tok.clear()
    for p, s in pairs:
        buf_p.append((p, s)); buf_src.append(program_dict[p]); buf_tok.append(_tok(s))
        if len(buf_src) >= args.batch:
            flush()
    flush()

    # 3) store the top-n hardest illegals per program in a SEPARATE field; legal side untouched
    n_with = 0
    added = []
    for p, lst in pending.items():
        ranked = sorted(lst, key=lambda s: scores.get((p, s), -1e9), reverse=True)[: args.max_rejected]
        progs[p]["illegal_cands"] = ranked
        n_with += 1
        added.append(len(ranked))

    calib.setdefault("meta", {}).update({
        "legality_format": True, "hard_negative": True,
        "n_progs_with_illegal": n_with,
        "avg_illegal": round(sum(added) / max(len(added), 1), 2),
        "n_illegal_cap": args.max_rejected, "score_ckpt": args.stage1_ckpt,
    })
    with open(args.out, "w") as f:
        json.dump(calib, f)
    print(json.dumps({
        "n_progs": len(progs), "n_with_illegal": n_with,
        "avg_illegal": round(sum(added) / max(len(added), 1), 2),
        "max_illegal": max(added) if added else 0,
    }, indent=2))


if __name__ == "__main__":
    main()
