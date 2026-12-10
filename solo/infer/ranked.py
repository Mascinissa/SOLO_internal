"""Ranked candidates for SOLO@M (paper, §4.6 and §5.4): the model's top-K decodes with rank and selection score.

For the scaling / deployment-policy experiment. Decodes a trained model at one beam size on an
eval set and writes TWO files into --exp_dir:

  eval_predictions_<set>_BS<N>.json   {prog: {top_predictions:[unique sched strs in
                                      rank order], top_targets:[...], mapping_dict:{...}}}: what
                                      solo.measure.performance compiles and times.
  beam_meta_<set>_BS<N>.json          the extra record solo.measure ignores: per program the FULL ranked beam
                                      list {prog: {beams:[{rank, schedule, score}], initial_time,
                                      expert_schedule, expert_time}}. rank is explicit and survives dedup;
                                      score is the beam-search length-normalized sequence score the model
                                      actually ranks by (so sorting by score reproduces the beam order).

Join the two by schedule string offline to get, per (program, beam_size, rank): schedule, rank, score,
legality (success), execution time. Decode each beam size independently (beams do not nest).
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
import yaml
from tqdm.auto import tqdm

from solo.io import load_json, load_pickle
from solo.data import Vocab
from solo.infer.predict import _build_model_from_config, _pad_src_batch, setup_logger
from solo.schedules import sematic_split_to_lm_schedule_string


@torch.inference_mode()
def beam_search_with_scores(model, vocab, src, src_pad, *, beam_size, num_return, max_len, len_penalty):
    """Same architecture-agnostic beam search as evaluate.py, but ALSO returns, per returned beam, the
    final length-normalized score (what the model ranks by). Returns list over batch of
    [(token_ids, score), ...] sorted by score descending (= beam rank order)."""
    device = src.device
    B, K, V = src.size(0), beam_size, len(vocab)
    bos, eos, pad = vocab.bos_id, vocab.eos_id, vocab.pad_id
    src_bk = src.repeat_interleave(K, dim=0)
    src_pad_bk = src_pad.repeat_interleave(K, dim=0)

    seqs = torch.full((B, K, max_len), pad, dtype=torch.long, device=device)
    seqs[:, :, 0] = bos
    beam_logprob = torch.full((B, K), float("-inf"), device=device)
    beam_logprob[:, 0] = 0.0
    beam_ended = torch.zeros((B, K), dtype=torch.bool, device=device)
    beam_len = torch.ones((B, K), dtype=torch.long, device=device)

    def length_norm(lp, gl):
        return lp if len_penalty <= 0 else lp / (((5.0 + gl) / 6.0) ** len_penalty)

    for t in range(1, max_len):
        if beam_ended.all():
            break
        ys = seqs[:, :, :t].reshape(B * K, t)
        logits = model(src_bk, src_pad_bk, ys, (ys == pad))
        log_probs = F.log_softmax(logits[:, -1, :].float(), dim=-1)
        ended_flat = beam_ended.reshape(B * K)
        if ended_flat.any():
            log_probs[ended_flat] = float("-inf")
            log_probs[ended_flat, eos] = 0.0
        log_probs = log_probs.view(B, K, V)
        cand_lp = beam_logprob.unsqueeze(-1) + log_probs
        inc = (~beam_ended).long()
        cand_len = (beam_len + inc).unsqueeze(-1)
        cand_scores = length_norm(cand_lp, cand_len - 1)
        _, topk_idx = torch.topk(cand_scores.view(B, K * V), k=K, dim=-1)
        prev_beam_idx = topk_idx // V
        next_token = topk_idx % V
        gather_idx = prev_beam_idx.unsqueeze(-1).expand(B, K, max_len)
        seqs = seqs.gather(dim=1, index=gather_idx)
        prev_ended = beam_ended.gather(dim=1, index=prev_beam_idx)
        prev_len = beam_len.gather(dim=1, index=prev_beam_idx)
        seqs[:, :, t] = next_token
        beam_logprob = cand_lp.view(B, K * V).gather(dim=1, index=topk_idx)
        beam_ended = prev_ended | (next_token == eos)
        beam_len = prev_len + (~prev_ended).long()

    final_scores = length_norm(beam_logprob, beam_len - 1)
    top_scores, top_idx = torch.topk(final_scores, k=min(num_return, K), dim=-1)
    out = []
    for b in range(B):
        beams_b = []
        for r, j in enumerate(top_idx[b].tolist()):
            L = int(beam_len[b, j].item())
            ids = seqs[b, j, :L].tolist()
            beams_b.append((vocab.decode(ids, stop_at_eos=True), float(top_scores[b, r].item())))
        out.append(beams_b)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", default=".")
    ap.add_argument("--config", default=None,
                    help="config.yaml to read data paths from (default: exp_dir/config.yaml). Use a "
                         "/workspace config when the relay has rewritten exp_dir/config.yaml to cluster paths.")
    ap.add_argument("--ckpt_name", default="last_model.pt")
    ap.add_argument("--eval_set", default="polybench")
    ap.add_argument("--beam_size", type=int, required=True)
    ap.add_argument("--max_len", type=int, default=75)
    ap.add_argument("--len_penalty", type=float, default=0.6)
    ap.add_argument("--batch_size", type=int, default=0, help="0 = auto (keep B*K ~ 900)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit_programs", type=int, default=0, help=">0: only first N programs (sanity check)")
    ap.add_argument("--out_suffix", default="", help="suffix appended to output filenames (e.g. _recheck)")
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config or os.path.join(args.exp_dir, "config.yaml")))
    logger = setup_logger(os.path.join(args.exp_dir, "scaling_decode.log"))
    K = args.beam_size

    custom = config["data"]["custom_eval_sets"][args.eval_set]
    bench = load_pickle(custom["program_representation_pkl"])
    names = list(bench.keys())
    if args.limit_programs:
        names = names[: args.limit_programs]
    content = load_json(custom["schedules_json"])
    experts = content["top_schedules_per_program"]
    initials = content.get("initial_execution_times", {})
    mappings = content["mapping_dict"]

    vocab = Vocab(json.load(open(os.path.join(args.exp_dir, "vocab.json"))))
    input_dim = len(next(iter(bench.values()))[0])
    model = _build_model_from_config(config, vocab, input_dim, args.device)
    ck = torch.load(os.path.join(args.exp_dir, args.ckpt_name), map_location=args.device, weights_only=True)
    model.load_state_dict(ck["model_state"], strict=False)
    model.eval()
    logger.info(f"[scaling_decode] {args.eval_set} BS{K} over {len(names)} programs, ckpt={args.ckpt_name}")

    bs = args.batch_size or max(2, min(64, 900 // max(K, 1)))
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if str(args.device).startswith("cuda") \
        else torch.autocast(device_type="cpu", enabled=False)

    preds, meta = {}, {}
    for start in tqdm(range(0, len(names), bs), desc=f"BS{K}"):
        batch = names[start:start + bs]
        src, src_pad = _pad_src_batch([bench[n] for n in batch], device=args.device)
        with amp:
            beams = beam_search_with_scores(model, vocab, src, src_pad, beam_size=K, num_return=K,
                                            max_len=args.max_len, len_penalty=args.len_penalty)
        for prog, beams_tokens in zip(batch, beams):
            ranked = [(sematic_split_to_lm_schedule_string(toks), sc) for toks, sc in beams_tokens]
            # relay input: unique schedule strings preserving first-occurrence rank order
            uniq, seen = [], set()
            for s, _ in ranked:
                if s not in seen:
                    seen.add(s); uniq.append(s)
            preds[prog] = {"top_predictions": uniq,
                           "top_targets": [sd for sd, _ in experts[prog]],
                           "mapping_dict": mappings[prog]}
            exp0 = experts[prog][0]
            meta[prog] = {
                "beams": [{"rank": r, "schedule": s, "score": sc} for r, (s, sc) in enumerate(ranked)],
                "initial_time": initials.get(prog),
                "expert_schedule": exp0[0], "expert_time": exp0[1],
            }

    sfx = args.out_suffix
    pf = os.path.join(args.exp_dir, f"eval_predictions_{args.eval_set}_BS{K}{sfx}.json")
    mf = os.path.join(args.exp_dir, f"beam_meta_{args.eval_set}_BS{K}{sfx}.json")
    json.dump(preds, open(pf, "w"), indent=2)
    json.dump(meta, open(mf, "w"), indent=2)
    n_beams = sum(len(m["beams"]) for m in meta.values())
    n_uniq = sum(len(p["top_predictions"]) for p in preds.values())
    logger.info(f"wrote {pf} ({n_uniq} unique cands) and {mf} ({n_beams} ranked beams over {len(meta)} progs)")


if __name__ == "__main__":
    main()
