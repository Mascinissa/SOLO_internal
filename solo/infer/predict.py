"""Beam-search prediction generation for a trained schedule model.

Loads the experiment's config + checkpoint and writes
    eval_predictions_<eval_set>_BS<beam>.json   (consumed by the executed perf/feasibility evals)
    eval_report_<eval_set>_BS<beam>.txt          (offline similarity diagnostics)

`eval_set` is `validation` (the training split's validation set) or a key of
config['data']['custom_eval_sets'] (e.g. perfSet2k, benchmarks).
"""
import argparse
import json
import logging
import os

import torch
import torch.nn.functional as F
import yaml
from tqdm.auto import tqdm

from solo.io import load_json, load_pickle
from solo.data import Vocab, build_examples, build_schedule_tokens_by_program
from solo.infer.eval_utils import (
    evaluate_action_level_accuracy, evaluate_sequence_similarity,
    print_action_level_report, print_aggregate_report,
)
from solo.model import Vector2TextTransformer
from solo.schedules import (
    lm_schedule_string_to_semantic_split, sematic_split_to_lm_schedule_string,
)


def setup_logger(log_file=None):
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", handlers=handlers)
    return logging.getLogger(__name__)


@torch.inference_mode()
def beam_search_decode_batch(model, vocab, src, src_key_padding_mask, *,
                             beam_size=5, num_return=5, max_len=50, len_penalty=0.6):
    device = src.device
    B, K, V = src.size(0), beam_size, len(vocab)
    bos, eos, pad = vocab.bos_id, vocab.eos_id, vocab.pad_id
    src_bk = src.repeat_interleave(K, dim=0)
    src_pad_bk = src_key_padding_mask.repeat_interleave(K, dim=0)

    seqs = torch.full((B, K, max_len), pad, dtype=torch.long, device=device)
    seqs[:, :, 0] = bos
    beam_logprob = torch.full((B, K), float("-inf"), device=device)
    beam_logprob[:, 0] = 0.0
    beam_ended = torch.zeros((B, K), dtype=torch.bool, device=device)
    beam_len = torch.ones((B, K), dtype=torch.long, device=device)

    def length_norm(lp, gl):
        if len_penalty <= 0:
            return lp
        return lp / (((5.0 + gl) / 6.0) ** len_penalty)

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
        cand_len = (beam_len + (~beam_ended).long()).unsqueeze(-1)
        cand_scores = length_norm(cand_lp, cand_len - 1)
        _, topk_idx = torch.topk(cand_scores.view(B, K * V), k=K, dim=-1)
        prev_beam_idx, next_token = topk_idx // V, topk_idx % V
        seqs = seqs.gather(dim=1, index=prev_beam_idx.unsqueeze(-1).expand(B, K, max_len))
        prev_ended = beam_ended.gather(dim=1, index=prev_beam_idx)
        prev_len = beam_len.gather(dim=1, index=prev_beam_idx)
        seqs[:, :, t] = next_token
        beam_logprob = cand_lp.view(B, K * V).gather(dim=1, index=topk_idx)
        beam_ended = prev_ended | (next_token == eos)
        beam_len = prev_len + (~prev_ended).long()

    final_scores = length_norm(beam_logprob, beam_len - 1)
    _, top_idx = torch.topk(final_scores, k=min(num_return, K), dim=-1)
    out = []
    for b in range(B):
        beams_b = []
        for j in top_idx[b].tolist():
            L = int(beam_len[b, j].item())
            beams_b.append(vocab.decode(seqs[b, j, :L].tolist(), stop_at_eos=True))
        out.append(beams_b)
    return out


def _pad_src_batch(vectors_batch, device):
    src_list = [torch.as_tensor(v, dtype=torch.float32) for v in vectors_batch]
    B, Din = len(src_list), src_list[0].shape[-1]
    Smax = max(x.shape[0] for x in src_list)
    src = torch.zeros((B, Smax, Din), dtype=torch.float32, device=device)
    src_pad = torch.ones((B, Smax), dtype=torch.bool, device=device)
    for i, x in enumerate(src_list):
        src[i, : x.shape[0]] = x.to(device)
        src_pad[i, : x.shape[0]] = False
    return src, src_pad


@torch.inference_mode()
def build_eval_input_dict_batched(model, vocab, val_examples, tokens_to_string,
                                  top_schedules_by_program, *, batch_size=64, beam_size=5,
                                  num_return=5, max_len=50, len_penalty=0.6, device=None, use_amp=True):
    if device is None:
        device = next(model.parameters()).device
    prog_to_vecs = {}
    for vecs, _tgt, prog in val_examples:
        prog_to_vecs.setdefault(prog, vecs)
    program_names = list(prog_to_vecs.keys())
    model.eval()
    amp_ctx = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
               if use_amp and str(device).startswith("cuda")
               else torch.autocast(device_type="cpu", enabled=False))
    out = {}
    for start in tqdm(range(0, len(program_names), batch_size), desc="Eval batches"):
        batch_names = program_names[start:start + batch_size]
        src, src_pad = _pad_src_batch([prog_to_vecs[n] for n in batch_names], device=device)
        with amp_ctx:
            beams = beam_search_decode_batch(model, vocab, src, src_pad, beam_size=beam_size,
                                             num_return=num_return, max_len=max_len, len_penalty=len_penalty)
        for prog, beams_tokens in zip(batch_names, beams):
            preds, seen = [], set()
            for toks in beams_tokens:
                s = tokens_to_string(toks)
                if s not in seen:
                    seen.add(s)
                    preds.append(s)
            out[prog] = {"top_predictions": preds,
                         "top_targets": [sched for (sched, *_r) in top_schedules_by_program[prog]]}
    return out


def _build_model(config, vocab, input_dim, device):
    m = config["model"]
    aux = m.get("aux_tgt_type_classes", 0)
    return Vector2TextTransformer(
        input_dim=input_dim, vocab_size=len(vocab), d_model=m["d_model"], nhead=m["nhead"],
        num_encoder_layers=m["num_encoder_layers"], num_decoder_layers=m["num_decoder_layers"],
        dim_feedforward=m["dim_feedforward"], dropout=m["dropout"], emb_dropout=m.get("emb_dropout", 0.0),
        src_mlp_hidden=m["src_mlp_hidden"], aux_tgt_type_classes=aux,
        tgt_token_types=vocab.token_types() if aux > 0 else None, max_pos_len=m.get("max_pos_len", 512),
    ).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", default=".")
    ap.add_argument("--ckpt_name", default="last_model.pt")
    ap.add_argument("--eval_set", default="perfSet2k")
    ap.add_argument("--beam_size", type=int, default=1)
    ap.add_argument("--num_return", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--max_len", type=int, default=75)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    config = yaml.safe_load(open(os.path.join(args.exp_dir, "config.yaml")))
    logger = setup_logger(os.path.join(args.exp_dir, "eval.log"))

    if args.eval_set in ("validation", "training"):          # "training": used by solo.train.collect_candidates
        program_dict = {}
        for p in config["data"]["program_representation_pkls"]:
            program_dict.update(load_pickle(p))
        keep = set(load_json(config["data"]["splits_json"])[f"{args.eval_set}_program_names"])
        eval_vecs = [v for n, v in program_dict.items() if n in keep]
        eval_names = [n for n in program_dict if n in keep]
        sched_json = config["data"]["schedules_json"]
    else:
        cs = config["data"]["custom_eval_sets"][args.eval_set]
        bench = load_pickle(cs["program_representation_pkl"])
        eval_vecs, eval_names = list(bench.values()), list(bench.keys())
        sched_json = cs["schedules_json"]

    content = load_json(sched_json)
    top_schedules_by_program = content["top_schedules_per_program"]
    mapping = content["mapping_dict"]
    sched_tok = build_schedule_tokens_by_program(
        top_schedules_by_program, lm_schedule_string_to_semantic_split, max_schedules_per_program=1)
    eval_examples = build_examples(eval_vecs, eval_names, sched_tok)

    vocab = Vocab(json.load(open(os.path.join(args.exp_dir, "vocab.json"))))
    input_dim = len(eval_examples[0][0][0])
    model = _build_model(config, vocab, input_dim, args.device)
    ck = torch.load(os.path.join(args.exp_dir, args.ckpt_name), map_location=args.device, weights_only=True)
    # strict=False: checkpoints may omit the (inference-unused) aux head
    model.load_state_dict(ck["model_state"], strict=False)

    num_return = args.num_return if args.num_return is not None else args.beam_size
    logger.info(f"Beam search (beam={args.beam_size}) on {args.eval_set} ({len(eval_names)} programs)...")
    eval_input_dict = build_eval_input_dict_batched(
        model, vocab, eval_examples, sematic_split_to_lm_schedule_string,
        top_schedules_by_program=top_schedules_by_program, beam_size=args.beam_size,
        num_return=num_return, max_len=args.max_len, device=args.device, batch_size=args.batch_size)
    for prog in eval_input_dict:
        eval_input_dict[prog]["mapping_dict"] = mapping[prog]

    preds_out = os.path.join(args.exp_dir, f"eval_predictions_{args.eval_set}_BS{args.beam_size}.json")
    with open(preds_out, "w") as f:
        json.dump(eval_input_dict, f, indent=2)
    logger.info(f"Saved predictions to {preds_out}")

    # offline similarity diagnostics (not used for model selection)
    report = evaluate_sequence_similarity(eval_input_dict, pred_k=num_return, token_level="action")
    print_aggregate_report(report, title=f"Action Level - Beam Size = {args.beam_size}")
    with open(os.path.join(args.exp_dir, f"eval_report_{args.eval_set}_BS{args.beam_size}.txt"), "w") as f:
        print_aggregate_report(report, title=f"Action Level - Beam Size = {args.beam_size}", file=f)


if __name__ == "__main__":
    main()
