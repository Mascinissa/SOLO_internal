# Provenance: where each part of this repo comes from, and how it was verified

The repo was assembled in Dec 2026 from the authors' research workspace (paths below such as `experiments/...` and
`data/...` are inside it, and use the research names; docs/GLOSSARY.md maps them to the
paper's). Rule followed: **port the code
that produced the paper verbatim, then prove equivalence with a test**, and only then clean up. This file records,
for each component, its origin and the evidence that it reproduces the paper.

| Component | Origin (research workspace) | Evidence |
|---|---|---|
| `solo/model.py`, `solo/data.py`, `solo/io.py`, `solo/schedules.py` | identical to the `src/` snapshot of the paper runs `experiments/foldin_l1_s0..s6` | byte-identical apart from package imports |
| `solo/train/self_improvement.py` (stage 2) | the top-level `train_legality.py`, the script the paper runs were launched with | byte-identical; the runs' `train.log` records its hyperparameters |
| `configs/stage2_self_improvement.yaml` | **reconstructed**: the paper runs' `config.yaml` files were overwritten on 2026-09-04 (after training). Values come from the runs' `train.log` and the complete config of the 2026-09-05 ablation runs (`ablation_experiments/ablat_*`), which reused the reference recipe | every value in `train.log` matches; GPU retraining check (below) |
| `solo/train/behavioral_cloning.py` (stage 1) | `src/train.py` of the original stage-1 run, `old_experiments_copied/baseline_repro_claudeExp71v33_20260620_154841` (2026-06-20) | byte-identical apart from package imports. That run's `src/dataset.py` differs from `solo/data.py` only where the trainer does not reach (accepts 2-tuple examples; a default argument the config overrides) |
| `configs/stage1_behavioral_cloning.yaml`, `checkpoints/stage1/` | the same run: its `train.log` records the full config; its `best_model.pt` is the paper's stage-1 model (same md5 as `sft_baseline/` and `experiments/sft_baseline_repro_20260803_224608`, the Table 1 stage-1 row) | every config value matches the log; GPU retraining check (below) |
| `checkpoints/stage2/seed0..6/` | `experiments/foldin_l1_s0..s6/last_model.pt` (see `checkpoints/stage2/SOURCES.txt`) | byte-identical; GPU beam-1 inference reproduces the paper's 145/145 PolyBench predictions (seed 0) |
| `solo/train/build_anchor_targets.py`, `build_legal_set.py`, `build_rejected_set.py` | `legality_decoupled_single_pass/src/` and top-level `build_calib.py` | `tests/test_stage2_data.py`: regenerate `relabel_runtime_v1.json`, `calib_v1.json` exactly and `calib_v1_legality_hardSFT.json` on 86,543/86,544 programs (the last differs only in the order of tied candidates) |
| `solo/infer/predict.py` | top-level `evaluate.py` (= the paper runs' snapshot). The cleaned package shipped an unverified refactor, which was **not** used | GPU inference parity above |
| `solo/infer/ranked.py` | `scaling_frontier_experiment/scaling_decode.py` (the SOLO@M / Fig 2-4 decodes) | same module; imports repointed |
| `solo/measure/performance.py`, `feasibility.py` | `dist_performance_eval.py`, `dist_feasibility_eval.py` (identical in every run folder) | official evaluators; added `--local` (no Slurm) and a pid suffix on the temp dir (fixes a same-second collision bug) |
| `solo/representation/` | `autoEncoders/computation_autoencoder` (+ `checkpoints/autoencoder/computation_ae.pt` = `baseline_pretrain_1.5m_20260417_190351/best_model_postTrain.pt`) and `autoEncoders/program_autoencoder/programAE_utils.py` | `tests/test_representation.py`: rebuilds the paper's PolyBench inputs from LOOPer's annotations to < 1e-4 |
| `solo/train/measure_candidates.py` | the original producer is the stage-1 run's notebooks (`old_experiments_copied/baseline_repro_claudeExp71v33_20260620_154841/OnPol_json_gen1.ipynb`, `onPol_feas_json_gen.ipynb`); that folder's three measurement files are byte-identical to the ones in `data/`. `convert` re-implements the notebooks' logic as a script | the notebook read a temporary re-timed expert list (not kept). It is the top 5 of `schedules_json` (true for all 125,549 programs), re-timed through the same TiraStore cache (99.6% of expert schedules that are also model candidates carry identical times). End-to-end check on 500 random training programs (`measure_candidates expert` -> relay timing, `experiments/wrapup_expert_retime_check_20261210` -> `convert`): BS5 entries identical on 500/500, expert entries on 487/500; the 13 others differ only by schedules that had no cached measurement and were executed fresh (31 schedules). `tests/test_measure_candidates.py` |
| `solo/evaluation/metrics.py`, `policies.py`, `paper/` | the wrap-up audit's `wrapup/final_pass/` | `tests/test_paper_numbers.py`: every camera-ready number; the figure CSVs are byte-identical to the audited ones |
| `results/` | exported from the research workspace by a lab-internal script | the paper scripts regenerate the camera-ready paper from it |

## Camera-ready corrections (vs the submitted paper)
See `wrapup/CAMERA_READY_CHANGES.md` in the research workspace for the full list and reasons. The ones that shape the
data in this repo:
- PolyBench inputs for **gemver** and **gramschmidt** rebuilt from the executed sources (their implementation changed
  after the original inputs were built). Files: `data/progRepr_benchmarks_cameraready.pkl`,
  `data/topScheds_..._cameraready.json` (gramschmidt's computations were renamed, so its name mapping changed).
  Their 10 programs' predictions are CPU picks (author decision).
- **deriche** (SOLO cannot represent it) counts as the untransformed program everywhere: all numbers are over 150 programs.
- **Execution-guided curve** (Fig 2) measured from the expert's own search log, not interpolated.

## GPU reproduction (2026-12-09, one A100)
- **Inference**: the paper's seed-0 checkpoint reproduces the paper's 145/145 PolyBench beam-1 predictions.
- **Training**: stage 2 for seed 0 from `checkpoints/stage1` with `configs/stage2_self_improvement.yaml` and the
  regenerated stage-2 data reproduces the paper run **exactly**: all 18 epochs' logged losses match to 4 decimals, and
  the final weights are identical to `checkpoints/stage2/seed0` (max |difference| 0.0; the files differ only in stored
  config paths). Its synthetic-set predictions match the paper's on 2,133/2,133 programs; on PolyBench it matches on
  the 140 unchanged programs, and differs only on gemver/gramschmidt, whose inputs were rebuilt for the camera-ready.
- **Stage 1 from scratch** (`solo.pipeline --stage1 train`, 2026-12-10, A100, torch 2.6.0+cu124): epochs 1-2 match the
  original log exactly; from epoch 3 the losses drift by about 1e-4, from a different software/GPU stack (the
  original used less memory and ran faster per epoch; a rerun on this stack is deterministic). Same course: best
  validation loss 0.3550 vs 0.3549, both at epoch 167, early stop at 217. Weights differ (max |difference| 0.19).
  Beam-1 picks equal the paper model's on 123/135 PolyBench programs (excluding gemver/gramschmidt) and 1,966/2,133 on
  perfSet2k. Timed under the official harness (`experiments/wrapup_stage1_retrain_20261210`): **0.842x the expert,
  median 0.995, 6/150 rejected**, vs the paper's 0.853 / 0.996 / 6. One program explains the gap (3mm_XLARGE:
  7.50x -> 0.67x, a factor 0.984 on the 150-program geomean).
- **End to end** (stage 1 from scratch above, then stage 2 seed 0 on the shipped stage-2 data, `solo.pipeline --stage1
  train`): it behaves like another seed. Beam-1 picks equal the paper's seed 0 on 81/135 PolyBench and 1,709/2,133
  perfSet2k programs (paper seed pairs: 74-91 and 1,643-1,707).
  - perfSet2k (`experiments/wrapup_e2e_retrain_s0_perfSet_20261210`, current TiraLib, same cache): **0.9435, 75
    rejected**. The paper's seeds: 0.9276-0.9361, 99-104 rejected, under the older TiraLib, which rejected some picks
    the current one runs. Re-scoring each paper seed with the current timing of the picks it shares with this model
    gives 0.934-0.942 and 85-91 rejected; that correction is partial, as only shared picks were re-timed.
  - PolyBench (`experiments/wrapup_e2e_retrain_s0_20261210`): **0.959, median 1.000, 19 rejected**, vs the paper's
    1.001-1.040 and 18-22. Three programs explain most of the gap: jacobi2d_LARGE (all 7 paper seeds 15.7x, this
    model 0.75x; a factor 0.98 on the geomean), gesummv_XLARGE (0.25x vs 1.25x) and gesummv_LARGE (0.21x vs 1.00x).
  One retrained run cannot separate a weaker model from a heavy-tailed PolyBench draw; perfSet2k, the low-variance
  set, shows no loss.
- **GPU vs CPU picks** on the 10 rebuilt programs (seed 0): 9/10 identical to the CPU picks used for the camera-ready
  numbers; gemver_MEDIUM differs (GPU adds a Tile2D on x_temp). The camera-ready numbers use the CPU picks.

## Table 2, §5.7 and the second machine (folded into results/, Dec 2026)
Every Table 2 row and every number of §5.7 is recomputed by `paper/ablations.py` from the single-shot picks and
measurements of the runs behind them (`results/synthetic_heldout/`, `results/polybench_old_harness/`; run names in
each file). All Table 2 rows reproduce the paper (no anchor: +566% against the unrounded reference, +565% in the
paper, which used 101.6). Three §5.7 statements of the submitted paper rested on a different metric or harness than
the rest of the paper; the camera-ready fixes the first two:
- **Reranker, synthetic set, "+3%"**: +3.0% at lambda 0.3 under the older invalid-or-slower metric; under the paper's
  invalid-only metric the reranker is below the full recipe (-2.3% / -5.5% / -5.6% at lambda 0 / 0.3 / 0.5).
  Camera-ready: the claim is dropped.
- **Reranker on PolyBench** and **offline variant on PolyBench**: submitted 0.83 and 0.90 (14 rejected) were timed with
  the old harness and scored with the expert's listed time (no untransformed fallback). Their picks were re-timed
  under the official harness (Dec 2026, `results/polybench_retimed/`) and scored like SOLO@0. Offline variant: its
  gemver/gramschmidt picks re-predicted on the camera-ready inputs (CPU, as for SOLO@0): **0.90** (12 rejected).
  Reranker: the same for its 10 picks (the stage-1 model's beam-25 decoded on the new inputs, reranked by the B2
  reranker, `rerank_stageB2_s0`, whose scorer was rebuilt from its report and checkpoint and reproduces the original
  picks on 300/300 synthetic programs): **0.87** (26 rejected).
- **Rounds**: round 2's "+5%" is measured against the full recipe (+5.6%), but round 2 started from an earlier
  calibrated model; rounds 3 and 4 (+4.6%, +3.3%) are exact. PolyBench values for the rounds are old-harness.
Small rounding differences: signal controls -1.6 / +2.4 / +11.6 (paper -1.5 / +2.5 / +11.6), DPO -5.2% (paper -5.1%).
**Second machine (§5.2)**: summary values from the research write-up (`results/second_machine.json`); the per-program
EPYC measurements were not available to fold in.

## Public copy
The public repository is exported from the internal one by `internal/make_public.sh`, which removes machine-specific
paths: in `results/`, the absolute paths inside evaluator error messages (`comment` fields) become `<path>/<file>`;
in `checkpoints/`, the stored training config keeps only its model and training settings. Weights and measurements
are unchanged, and the export re-checks every paper number. "Byte-identical" above refers to the internal copy.
