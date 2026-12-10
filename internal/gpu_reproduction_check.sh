#!/usr/bin/env bash
# GPU reproduction check of the public pipeline (needs 1 GPU, ~1.5 h; run from the repo root).
#  A. inference: the paper's seed-0 checkpoint, beam-1 on PolyBench (paper inputs) must give the paper's predictions.
#  B. training: stage 2 for seed 0 from the stage-1 checkpoint with the reconstructed config; its first-epoch losses
#     must match the paper run's log, and its predictions are then scored on the cluster (within seed noise).
set -euo pipefail
DEV=${DEV:-cuda:0}; OUT=${OUT:-runs/repro_seed0}; mkdir -p $OUT/A
PAPER=${PAPER:-/workspace/verbose-enigma/Arch1-SemTokens/experiments/foldin_l1_s0_20260815_160826}   # the paper run (research workspace)

# ---- A: inference determinism vs the paper (same checkpoint, original PolyBench inputs) ----
python - <<PY
import yaml, shutil
c = yaml.safe_load(open("$PAPER/config.yaml")); c["training"]["device"] = "$DEV"
es = c["data"]["custom_eval_sets"]; es["polybench"] = es.pop("benchmarks")   # the paper run's name for PolyBench
yaml.safe_dump(c, open("$OUT/A/config.yaml", "w")); shutil.copy("checkpoints/stage2/seed0/last_model.pt", "$OUT/A/")
shutil.copy("checkpoints/stage2/seed0/vocab.json", "$OUT/A/")
PY
python -m solo.infer.predict --exp_dir $OUT/A --ckpt_name last_model.pt --eval_set polybench --beam_size 1 --device $DEV
python - <<PY
import json
a = json.load(open("$OUT/A/eval_predictions_polybench_BS1.json")); b = json.load(open("$PAPER/eval_predictions_benchmarks_BS1.json"))
same = sum(a[p]["top_predictions"][0] == b[p]["top_predictions"][0] for p in b)
print(f"[A] inference: {same}/{len(b)} beam-1 predictions identical to the paper's")
PY

# ---- B: stage-2 training from the stage-1 checkpoint (seed 0) ----
python -m solo.pipeline --out $OUT/B --seed 0 --device $DEV
echo "[B] first epochs (this run):"; grep -m2 "E00[12]" $OUT/B/train.log || true
echo "[B] first epochs (paper run):"; grep -m2 "E00[12]" $PAPER/train.log
echo "[B] next: score $OUT/B/eval_predictions_{synthetic_heldout,polybench}_BS1.json on the cluster (solo.measure.performance)"
