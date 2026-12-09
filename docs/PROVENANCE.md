# Provenance: where each part of this repo comes from, and how it was verified

The repo was assembled in Dec 2026 from the research workspace (`verbose-enigma/`). Rule followed: **port the code
that produced the paper verbatim, then prove equivalence with a test**, and only then clean up. This file records,
for each component, its origin and the evidence that it reproduces the paper.

| Component | Origin (research workspace) | Evidence |
|---|---|---|
| `solo/model.py`, `solo/data.py`, `solo/io.py`, `solo/schedules.py` | identical to the `src/` snapshot of the paper runs `experiments/foldin_l1_s0..s6` | byte-identical apart from package imports |
| `solo/train/self_improve.py` (stage 2) | top-level `Arch1-SemTokens/train_legality.py`, the script the paper runs were launched with | byte-identical; the runs' `train.log` records its hyperparameters |
| `configs/stage2_self_improve.yaml` | **reconstructed**: the paper runs' `config.yaml` files were overwritten on 2026-09-04 (after training). Values come from the runs' `train.log` and the complete config of the 2026-09-05 ablation runs (`ablation_experiments/ablat_*`), which reused the reference recipe | every value in `train.log` matches; GPU retraining check (below) |
| `configs/stage1_cloning.yaml`, `checkpoints/stage1/` | `Arch1-SemTokens/sft_baseline/` | checkpoint byte-identical to the paper runs' warm start |
| `checkpoints/stage2/seed0..6/` | `experiments/foldin_l1_s0..s6/last_model.pt` (see `checkpoints/stage2/SOURCES.txt`) | byte-identical; GPU beam-1 inference reproduces the paper's 145/145 PolyBench predictions (seed 0) |
| `solo/train/build_targets.py`, `build_candidates.py`, `build_illegal.py` | `legality_decoupled_single_pass/src/` and top-level `build_calib.py` | `tests/test_stage2_data.py`: regenerate `relabel_runtime_v1.json`, `calib_v1.json` exactly and `calib_v1_legality_hardSFT.json` on 86,543/86,544 programs (the last differs only in the order of tied candidates) |
| `solo/infer/predict.py` | top-level `evaluate.py` (= the paper runs' snapshot). The cleaned package shipped an unverified refactor, which was **not** used | GPU inference parity above |
| `solo/infer/ranked.py` | `scaling_frontier_experiment/scaling_decode.py` (the SOLO@M / Fig 2-4 decodes) | same module; imports repointed |
| `solo/measure/performance.py`, `feasibility.py` | `dist_performance_eval.py`, `dist_feasibility_eval.py` (identical in every run folder) | official evaluators; added `--local` (no Slurm) and a pid suffix on the temp dir (fixes a same-second collision bug) |
| `solo/representation/` | `autoEncoders/computation_autoencoder` (+ `checkpoints/autoencoder/computation_ae.pt` = `baseline_pretrain_1.5m_20260417_190351/best_model_postTrain.pt`) and `autoEncoders/program_autoencoder/programAE_utils.py` | `tests/test_representation.py`: rebuilds the paper's PolyBench inputs from LOOPer's annotations to < 1e-4 |
| `solo/train/collect_candidates.py` | new: the original producer of the stage-2 measurement files was not in the workspace | `tests/test_collect_candidates.py` (format); not yet run at scale |
| `solo/evaluation/metrics.py`, `policies.py`, `paper/` | the wrap-up audit's `wrapup/final_pass/` | `tests/test_paper_numbers.py`: every camera-ready number; the figure CSVs are byte-identical to the audited ones |
| `results/` | exported by `internal/export_results.py` from the research workspace | the paper scripts regenerate the camera-ready paper from it |

## Camera-ready corrections (vs the submitted paper)
See `wrapup/CAMERA_READY_CHANGES.md` in the research workspace for the full list and reasons. The ones that shape the
data in this repo:
- PolyBench inputs for **gemver** and **gramschmidt** rebuilt from the executed sources (their implementation changed
  after the original inputs were built). Files: `data/progRepr_benchmarks_cameraready.pkl`,
  `data/topScheds_..._cameraready.json` (gramschmidt's computations were renamed, so its name mapping changed).
  Their 10 programs' predictions are CPU picks (author decision).
- **deriche** (SOLO cannot represent it) counts as the untransformed program everywhere: all numbers are over 150 programs.
- **Execution-guided curve** (Fig 2) measured from the expert's own search log, not interpolated.

## GPU reproduction (2026-12-09, one A100, `scripts/gpu_reproduction_check.sh`)
- **Inference**: the paper's seed-0 checkpoint reproduces the paper's 145/145 PolyBench beam-1 predictions.
- **Training**: stage 2 for seed 0 from `checkpoints/stage1` with `configs/stage2_self_improve.yaml` and the
  regenerated stage-2 data reproduces the paper run **exactly**: all 18 epochs' logged losses match to 4 decimals, and
  the final weights are identical to `checkpoints/stage2/seed0` (max |difference| 0.0; the files differ only in stored
  config paths). Its synthetic-set predictions match the paper's on 2,133/2,133 programs; on PolyBench it matches on
  the 140 unchanged programs, and differs only on gemver/gramschmidt, whose inputs were rebuilt for the camera-ready.
- **GPU vs CPU picks** on the 10 rebuilt programs (seed 0): 9/10 identical to the CPU picks used for the camera-ready
  numbers; gemver_MEDIUM differs (GPU adds a Tile2D on x_temp). The camera-ready numbers use the CPU picks.
