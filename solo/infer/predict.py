"""Single-shot predictions, SOLO@0 (paper, §4.4 "decoding"): beam search, beam 1 in the paper's results.

Loads the experiment's config + best_model.pt and writes:
    eval_predictions_<eval_set>_BS<beam>.json   — raw predictions per program
    eval_report_<eval_set>_BS<beam>.txt          — aggregate similarity reports

The beam search is architecture-agnostic: it only calls model.forward, so it
works with any encoder-decoder that follows the (src, src_pad, tgt, tgt_pad)
signature, including the RoPE+summary-token model used in this experiment.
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
    evaluate_action_level_accuracy,
    evaluate_sequence_similarity,
    print_action_level_report,
    print_aggregate_report,
)
from solo.model import Vector2TextTransformer
from solo.schedules import (
    lm_schedule_string_to_semantic_split,
    sematic_split_to_lm_schedule_string,
)


def setup_logger(log_file=None):
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
    )
    return logging.getLogger(__name__)


# -------------------- architecture-agnostic batched beam search --------------------
@torch.inference_mode()
def beam_search_decode_batch(
    model, vocab,
    src, src_key_padding_mask,
    *,
    beam_size: int = 5, num_return: int = 5, max_len: int = 50,
    len_penalty: float = 0.6,
):
    device = src.device
    B = src.size(0)
    K = beam_size
    V = len(vocab)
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
        tgt_pad = (ys == pad)
        logits = model(src_bk, src_pad_bk, ys, tgt_pad)            # (B*K, t, V)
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
    _, top_idx = torch.topk(final_scores, k=min(num_return, K), dim=-1)

    out = []
    for b in range(B):
        beams_b = []
        for j in top_idx[b].tolist():
            L = int(beam_len[b, j].item())
            ids = seqs[b, j, :L].tolist()
            beams_b.append(vocab.decode(ids, stop_at_eos=True))
        out.append(beams_b)
    return out


def _pad_src_batch(vectors_batch, device):
    src_list = [torch.as_tensor(v, dtype=torch.float32) for v in vectors_batch]
    B = len(src_list)
    Din = src_list[0].shape[-1]
    Smax = max(x.shape[0] for x in src_list)
    src = torch.zeros((B, Smax, Din), dtype=torch.float32, device=device)
    src_pad = torch.ones((B, Smax), dtype=torch.bool, device=device)
    for i, x in enumerate(src_list):
        L = x.shape[0]
        src[i, :L] = x.to(device)
        src_pad[i, :L] = False
    return src, src_pad


@torch.inference_mode()
def build_eval_input_dict_batched(
    model, vocab, val_examples, tokens_to_string, top_schedules_by_program,
    *, batch_size=64, beam_size=5, num_return=5, max_len=50,
    len_penalty=0.6, device=None, use_amp=True,
):
    if device is None:
        device = next(model.parameters()).device

    prog_to_vecs = {}
    for vecs, _tgt, prog, *_ in val_examples:
        if prog not in prog_to_vecs:
            prog_to_vecs[prog] = vecs
    program_names = list(prog_to_vecs.keys())

    model.eval()
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_amp and str(device).startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )

    out = {}
    for start in tqdm(range(0, len(program_names), batch_size), desc="Eval batches"):
        batch_names = program_names[start:start + batch_size]
        batch_vecs = [prog_to_vecs[n] for n in batch_names]
        src, src_pad = _pad_src_batch(batch_vecs, device=device)

        with amp_ctx:
            beams = beam_search_decode_batch(
                model, vocab, src, src_pad,
                beam_size=beam_size, num_return=num_return,
                max_len=max_len, len_penalty=len_penalty,
            )

        for prog, beams_tokens in zip(batch_names, beams):
            preds, seen = [], set()
            for toks in beams_tokens:
                s = tokens_to_string(toks)
                if s not in seen:
                    seen.add(s)
                    preds.append(s)
            out[prog] = {
                "top_predictions": preds,
                "top_targets": [sched for (sched, _t) in top_schedules_by_program[prog]],
            }
    return out


def _build_model_from_config(config, vocab, input_dim, device):
    mcfg = config["model"]
    aux = mcfg.get("aux_tgt_type_classes", 0)
    return Vector2TextTransformer(
        input_dim=input_dim,
        vocab_size=len(vocab),
        d_model=mcfg.get("d_model", 128),
        nhead=mcfg.get("nhead", 4),
        num_encoder_layers=mcfg.get("num_encoder_layers", 4),
        num_decoder_layers=mcfg.get("num_decoder_layers", 4),
        dim_feedforward=mcfg.get("dim_feedforward", 512),
        dropout=mcfg.get("dropout", 0.25),
        emb_dropout=mcfg.get("emb_dropout", 0.0),
        src_mlp_hidden=mcfg.get("src_mlp_hidden", 256),
        aux_tgt_type_classes=aux,
        tgt_token_types=vocab.token_types() if aux > 0 else None,
        max_pos_len=mcfg.get("max_pos_len", 512),
    ).to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", type=str, default=".")
    parser.add_argument("--ckpt_name", type=str, default="best_model.pt")
    parser.add_argument("--beam_size", type=int, default=5)
    parser.add_argument("--num_return", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--max_len", type=int, default=75)
    parser.add_argument("--device", type=str,
                        default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval_set", type=str, default="validation")
    args = parser.parse_args()

    with open(os.path.join(args.exp_dir, "config.yaml")) as f:
        config = yaml.safe_load(f)

    logger = setup_logger(os.path.join(args.exp_dir, "eval.log"))

    if args.eval_set in ("validation", "training"):
        program_dict = {}
        for p in config["data"]["program_representation_pkls"]:
            program_dict.update(load_pickle(p))
        with open(config["data"]["splits_json"]) as f:
            splits = json.load(f)
        split_key = "validation_program_names" if args.eval_set == "validation" else "training_program_names"
        keep_names = set(splits[split_key])
        eval_vecs = [v for n, v in program_dict.items() if n in keep_names]
        eval_names = [n for n in program_dict.keys() if n in keep_names]
        sched_json = config["data"]["schedules_json"]
    else:
        custom_sets = config["data"].get("custom_eval_sets", {})
        if args.eval_set not in custom_sets:
            raise ValueError(f"Unknown eval_set: {args.eval_set}. Must be 'validation' or one of {list(custom_sets.keys())}")
        
        bench = load_pickle(custom_sets[args.eval_set]["program_representation_pkl"])
        eval_vecs = list(bench.values())
        eval_names = list(bench.keys())
        sched_json = custom_sets[args.eval_set]["schedules_json"]

    logger.info(f"Loading schedules from {sched_json}")
    content = load_json(sched_json)
    top_schedules_by_program = content["top_schedules_per_program"]
    per_program_mapping_dicts = content["mapping_dict"]

    schedule_tokens_by_program = build_schedule_tokens_by_program(
        top_schedules_by_program,
        lm_schedule_string_to_semantic_split,
        max_schedules_per_program=1,
    )
    eval_examples = build_examples(eval_vecs, eval_names, schedule_tokens_by_program)

    with open(os.path.join(args.exp_dir, "vocab.json")) as f:
        vocab = Vocab(json.load(f))

    input_dim = len(eval_examples[0][0][0])
    model = _build_model_from_config(config, vocab, input_dim, args.device)

    ckpt_path = os.path.join(args.exp_dir, args.ckpt_name)
    logger.info(f"Loading weights from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=True)
    # strict=False: checkpoints may omit the (inference-unused) aux next-token-type head
    model.load_state_dict(ckpt["model_state"], strict=False)

    num_return = args.num_return if args.num_return is not None else args.beam_size

    logger.info("Running beam search...")
    eval_input_dict = build_eval_input_dict_batched(
        model, vocab, eval_examples, sematic_split_to_lm_schedule_string,
        top_schedules_by_program=top_schedules_by_program,
        beam_size=args.beam_size, num_return=num_return,
        max_len=args.max_len, device=args.device, batch_size=args.batch_size,
    )
    for prog in eval_input_dict.keys():
        eval_input_dict[prog]["mapping_dict"] = per_program_mapping_dicts[prog]

    preds_out = os.path.join(
        args.exp_dir, f"eval_predictions_{args.eval_set}_BS{args.beam_size}.json"
    )
    with open(preds_out, "w") as f:
        json.dump(eval_input_dict, f, indent=2)
    logger.info(f"Saved predictions to {preds_out}")

    logger.info("Action-level similarity...")
    report_action = evaluate_sequence_similarity(
        eval_input_dict, pred_k=num_return, token_level="action"
    )
    print_aggregate_report(report_action, title=f"Action Level - Beam Size = {args.beam_size}")

    logger.info("Lex-level similarity...")
    report_lex = evaluate_sequence_similarity(
        eval_input_dict, pred_k=num_return, token_level="lex"
    )
    print_aggregate_report(report_lex, title=f"Lex Level - Beam Size = {args.beam_size}")

    logger.info("Action-level accuracy...")
    report_action_acc = evaluate_action_level_accuracy(
        eval_input_dict, pred_k=num_return, selection_score="op_acc"
    )
    print_action_level_report(
        report_action_acc, title=f"Action Level Accuracy - Beam Size = {args.beam_size}"
    )

    report_path = os.path.join(
        args.exp_dir, f"eval_report_{args.eval_set}_BS{args.beam_size}.txt"
    )
    with open(report_path, "w") as f:
        print_aggregate_report(report_action, title=f"Action Level - Beam Size = {args.beam_size}", file=f)
        print_aggregate_report(report_lex, title=f"Lex Level - Beam Size = {args.beam_size}", file=f)
        print_action_level_report(
            report_action_acc, title=f"Action Level Accuracy - Beam Size = {args.beam_size}", file=f
        )
    logger.info(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
