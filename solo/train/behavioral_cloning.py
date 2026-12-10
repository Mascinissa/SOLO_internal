"""Stage 1: behavioral cloning of the expert (paper, §4.4).

Trains the encoder-decoder model from scratch to reproduce, for each training program, the expert's schedule y*(x)
(LOOPer's execution-guided search, `data.schedules_json`): teacher-forced cross-entropy on the schedule tokens, plus
an R-Drop consistency term (`rdrop_alpha`) and a small auxiliary head that predicts the type of the next token
(`aux_tgt_type_weight`). Keeps the checkpoint with the best validation loss (best_model.pt) and stops early.

    python -m solo.train.behavioral_cloning --exp_dir RUN    # RUN/config.yaml: model + training + data
Normally run by `python -m solo.pipeline --stage1 train`. Settings: configs/stage1_behavioral_cloning.yaml.
This is the script of the paper's stage-1 run, unchanged apart from imports (docs/PROVENANCE.md).
"""
import argparse
import json
import logging
import math
import os
import random
import shutil
import time
from functools import partial
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from solo.io import load_json, load_pickle
from solo.data import (
    Vocab, VectorTextDataset, build_examples, build_schedule_tokens_by_program,
    collate_fn,
)
from solo.model import Vector2TextTransformer
from solo.schedules import lm_schedule_string_to_semantic_split


# ----------------------------- logging / utils -----------------------------
def setup_logger(log_file):
    # Replace handlers so re-runs don't double-log into the previous file.
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    return logging.getLogger(__name__)


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _amp_ctx(use_amp: bool):
    if use_amp:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cuda", enabled=False)


def cosine_warmup_lambda(epoch, warmup_epochs, total_epochs):
    if epoch < warmup_epochs:
        return (epoch + 1) / max(1, warmup_epochs)
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


# ----------------------------- train / eval -----------------------------
def train_epoch(
    model, optimizer, criterion, loader, vocab, device, grad_clip, use_amp,
    *, rdrop_alpha: float = 0.0,
    aux_tgt_type_weight: float = 0.0, aux_tgt_type_classes: int = 0,
):
    model.train()
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    total_tokens = torch.zeros((), device=device, dtype=torch.float64)
    aux_crit = (
        nn.CrossEntropyLoss(ignore_index=-100)
        if aux_tgt_type_weight > 0 and aux_tgt_type_classes > 0
        else None
    )

    for src, src_pad, tgt_inp, tgt_out, tgt_pad, _ in tqdm(
        loader, desc="Training", leave=True
    ):
        src = src.to(device, non_blocking=True)
        src_pad = src_pad.to(device, non_blocking=True)
        tgt_inp = tgt_inp.to(device, non_blocking=True)
        tgt_out = tgt_out.to(device, non_blocking=True)
        tgt_pad = tgt_pad.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with _amp_ctx(use_amp):
            if aux_crit is not None:
                logits, aux_logits = model(
                    src, src_pad, tgt_inp, tgt_pad, return_aux=True
                )
            else:
                logits = model(src, src_pad, tgt_inp, tgt_pad)
            V = logits.size(-1)
            loss = criterion(logits.reshape(-1, V), tgt_out.reshape(-1))

            if rdrop_alpha > 0.0:
                # Second forward pass with independent dropout masks; add
                # symmetric KL on non-pad positions and average CE over both passes.
                logits2 = model(src, src_pad, tgt_inp, tgt_pad)
                loss2 = criterion(logits2.reshape(-1, V), tgt_out.reshape(-1))
                lp1 = F.log_softmax(logits.float(), dim=-1)
                lp2 = F.log_softmax(logits2.float(), dim=-1)
                p1, p2 = lp1.exp(), lp2.exp()
                kl_per_tok = 0.5 * (
                    (p1 * (lp1 - lp2)).sum(dim=-1)
                    + (p2 * (lp2 - lp1)).sum(dim=-1)
                )
                mask = (tgt_out != vocab.pad_id).float()
                kl_loss = (kl_per_tok * mask).sum() / mask.sum().clamp_min(1)
                loss = 0.5 * (loss + loss2) + rdrop_alpha * kl_loss

            if aux_crit is not None:
                with torch.no_grad():
                    tgt_types = model.tok_type_ids[tgt_out]
                    tgt_types = tgt_types.masked_fill(tgt_out == vocab.pad_id, -100)
                loss = loss + aux_tgt_type_weight * aux_crit(
                    aux_logits.reshape(-1, aux_tgt_type_classes).float(),
                    tgt_types.reshape(-1),
                )

        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        with torch.no_grad():
            nonpad = (tgt_out != vocab.pad_id).sum()
            total_loss += loss.detach().double() * nonpad.double()
            total_tokens += nonpad.double()

    return (total_loss / total_tokens.clamp_min(1)).item()


@torch.no_grad()
def eval_epoch(model, criterion, loader, vocab, device, use_amp):
    model.eval()
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    total_tokens = torch.zeros((), device=device, dtype=torch.float64)
    for src, src_pad, tgt_inp, tgt_out, tgt_pad, _ in tqdm(
        loader, desc="Validating", leave=True
    ):
        src = src.to(device, non_blocking=True)
        src_pad = src_pad.to(device, non_blocking=True)
        tgt_inp = tgt_inp.to(device, non_blocking=True)
        tgt_out = tgt_out.to(device, non_blocking=True)
        tgt_pad = tgt_pad.to(device, non_blocking=True)
        with _amp_ctx(use_amp):
            logits = model(src, src_pad, tgt_inp, tgt_pad)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        nonpad = (tgt_out != vocab.pad_id).sum()
        total_loss += loss.detach().double() * nonpad.double()
        total_tokens += nonpad.double()
    return (total_loss / total_tokens.clamp_min(1)).item()


# ----------------------------- main -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", type=str, default=".")
    args = parser.parse_args()
    exp_dir = args.exp_dir

    config_path = os.path.join(exp_dir, "config.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    logger = setup_logger(os.path.join(exp_dir, "train.log"))
    logger.info(f"Starting experiment from {exp_dir}")
    logger.info(f"Config: {config}")

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    tcfg = config["training"]
    mcfg = config["model"]
    dcfg = config["data"]

    set_seed(tcfg.get("seed", 0))

    # ---------- data ----------
    logger.info("Loading data...")
    program_dict = {}
    for p in dcfg["program_representation_pkls"]:
        d = load_pickle(p)
        logger.info(f"  Loaded {len(d)} programs from {p}")
        program_dict.update(d)
    splits = load_json(dcfg["splits_json"])
    train_names = set(splits["training_program_names"])
    val_names = set(splits["validation_program_names"])
    tr_vecs, tr_nms, va_vecs, va_nms = [], [], [], []
    for n, v in program_dict.items():
        if n in train_names:
            tr_vecs.append(v); tr_nms.append(n)
        elif n in val_names:
            va_vecs.append(v); va_nms.append(n)

    top_scheds = load_json(dcfg["schedules_json"])["top_schedules_per_program"]
    max_per_prog = tcfg.get("max_schedules_per_program", 1)
    sched_tok = build_schedule_tokens_by_program(
        top_scheds, lm_schedule_string_to_semantic_split,
        max_schedules_per_program=max_per_prog,
    )
    train_list = build_examples(tr_vecs, tr_nms, sched_tok)
    val_list = build_examples(va_vecs, va_nms, sched_tok)
    input_dim = len(train_list[0][0][0])
    logger.info(
        f"Examples: train={len(train_list)}  val={len(val_list)}  input_dim={input_dim}"
    )

    vocab = Vocab.build(train_list, min_freq=1)
    with open(os.path.join(exp_dir, "vocab.json"), "w") as f:
        json.dump(vocab.word2id, f)

    train_ds = VectorTextDataset(train_list, vocab)
    val_ds = VectorTextDataset(val_list, vocab)
    coll = partial(collate_fn, pad_id=vocab.pad_id)
    nw = tcfg.get("num_workers", 4)
    lk = dict(
        batch_size=tcfg.get("batch_size", 1024),
        num_workers=nw,
        collate_fn=coll,
        pin_memory=True,
    )
    if nw > 0:
        lk.update(persistent_workers=True, prefetch_factor=4)
    train_loader = DataLoader(train_ds, shuffle=True, **lk)
    val_loader = DataLoader(val_ds, shuffle=False, **lk)

    # ---------- model ----------
    device = tcfg.get("device", "cuda:0")
    aux_tgt_type_classes = mcfg.get("aux_tgt_type_classes", 0)
    model_kwargs = dict(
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
        aux_tgt_type_classes=aux_tgt_type_classes,
        tgt_token_types=vocab.token_types() if aux_tgt_type_classes > 0 else None,
        max_pos_len=mcfg.get("max_pos_len", 512),
    )
    model = Vector2TextTransformer(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model params: {n_params/1e6:.2f}M  vocab={len(vocab)}")

    # ---------- optim ----------
    lr = tcfg.get("lr", 5e-4)
    wd = tcfg.get("weight_decay", 0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    epochs = tcfg.get("epochs", 150)
    warmup = tcfg.get("warmup_epochs", 5)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: cosine_warmup_lambda(e, warmup, epochs)
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=vocab.pad_id,
        label_smoothing=tcfg.get("label_smoothing", 0.0),
    )
    eval_crit = nn.CrossEntropyLoss(ignore_index=vocab.pad_id)

    grad_clip = tcfg.get("grad_clip", 1.0)
    use_amp = tcfg.get("use_amp", True)
    rdrop_alpha = tcfg.get("rdrop_alpha", 0.0)
    aux_tgt_type_weight = tcfg.get("aux_tgt_type_weight", 0.0)
    patience = tcfg.get("early_stop_patience", 0)  # 0 disables
    min_delta = tcfg.get("early_stop_min_delta", 0.0)

    best_val: Optional[float] = None
    best_epoch = -1
    epochs_since_improve = 0
    best_ckpt = os.path.join(exp_dir, "best_model.pt")
    last_ckpt = os.path.join(exp_dir, "last_model.pt")
    epoch_times = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_nll = train_epoch(
            model, optimizer, criterion, train_loader, vocab, device,
            grad_clip, use_amp,
            rdrop_alpha=rdrop_alpha,
            aux_tgt_type_weight=aux_tgt_type_weight,
            aux_tgt_type_classes=aux_tgt_type_classes,
        )
        val_nll = eval_epoch(model, eval_crit, val_loader, vocab, device, use_amp)
        dt = time.time() - t0
        epoch_times.append(dt)
        cur_lr = optimizer.param_groups[0]["lr"]
        is_best = best_val is None or val_nll < best_val - min_delta
        mark = "*" if is_best else " "
        logger.info(
            f"E{epoch:03d}{mark} train={train_nll:.4f}  val={val_nll:.4f}  "
            f"lr={cur_lr:.2e}  t={dt:.1f}s"
        )
        scheduler.step()

        # Save last + best
        torch.save(
            {"epoch": epoch, "model_state": model.state_dict(),
             "val_nll": val_nll, "config": config},
            last_ckpt,
        )
        if is_best:
            best_val = val_nll
            best_epoch = epoch
            epochs_since_improve = 0
            shutil.copy(last_ckpt, best_ckpt)
        else:
            epochs_since_improve += 1
            if patience > 0 and epochs_since_improve >= patience:
                logger.info(
                    f"Early stop at E{epoch}: no improvement for {patience} epochs"
                )
                break

    total_s = time.time() - t_start
    avg_s = sum(epoch_times) / max(len(epoch_times), 1)
    peak = (
        torch.cuda.max_memory_allocated(device) / 1024 ** 2
        if str(device).startswith("cuda") else 0.0
    )
    logger.info(
        f"DONE  best_val={best_val:.4f} @ E{best_epoch}  "
        f"total={total_s:.1f}s  avg_epoch={avg_s:.1f}s  peak_mem={peak:.0f}MB"
    )
    with open(os.path.join(exp_dir, "results.json"), "w") as f:
        json.dump(
            {
                "best_val_loss": best_val,
                "best_epoch": best_epoch,
                "num_params": n_params,
                "epochs_run": len(epoch_times),
                "total_time_s": total_s,
                "avg_epoch_time_s": avg_s,
                "peak_mem_mb": peak,
            },
            f, indent=2,
        )


if __name__ == "__main__":
    main()
