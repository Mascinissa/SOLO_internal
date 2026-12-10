# SOLO: single-shot generative autoscheduling

Code, models and results for *Skip the Search: Single-Shot Generative Autoscheduling via Imitation and
Self-Improvement*. SOLO is a small generative model that maps a Tiramisu program to a loop schedule in one decode
(61 ms on one CPU thread), with no search, compilation or timing at compile time. It is trained in two stages: behavioral
cloning of LOOPer's execution-guided search (the *expert*), then self-improvement on its own measured candidates. On
PolyBench it matches the expert single-shot (1.01x the expert's geometric-mean speedup) and surpasses it with five
timed executions per program (SOLO@5, 1.13x).

## Repository map

| Path | What |
|---|---|
| `solo/representation/` | program -> model input (annotations -> computation autoencoder -> program representation) |
| `solo/model.py` | the encoder-decoder transformer (~1.95M parameters) |
| `solo/train/` | stage 1 (`behavioral_cloning.py`), stage-2 data (`measure_candidates`, `build_anchor_targets`, `build_legal_set`, `build_rejected_set`), stage 2 (`self_improvement.py`) |
| `solo/infer/` | single-shot prediction (`predict.py`), ranked beams for SOLO@M (`ranked.py`) |
| `solo/measure/` | compile, check and time schedules with TiraLib (locally or on a Slurm cluster) |
| `solo/evaluation/` | the scoring rules (`metrics.py`) and deployment policies (`policies.py`) |
| `solo/pipeline.py` | training end to end: stage 1 (`--stage1 train`), stage-2 data, stage 2, predictions |
| `configs/` | data paths, model, stage-1 and stage-2 settings (the paper's) |
| `checkpoints/` | stage 1, the 7 paper seeds of the final model, the computation autoencoder |
| `results/` | frozen measurements behind every PolyBench number in the paper |
| `paper/` | regenerates the paper's tables, numbers and figures from `results/` |
| `tests/` | reproduction tests (see below) |
| `docs/` | `GLOSSARY.md` (paper term -> code), `REPRODUCE.md`, `EXTENDING.md`, `PROVENANCE.md`, `PITFALLS.md` |

## Quick start

```bash
pip install -r requirements.txt

# 1. The paper's PolyBench numbers and figures, from the frozen results (CPU, ~1 min)
python paper/make_all.py            # -> paper/out/numbers.json + figure CSVs
bash paper/plots/plot_all.sh        # -> paper/out/*.pdf

# 2. Schedule PolyBench with a paper checkpoint (single shot; GPU or CPU)
python -m solo.pipeline --out runs/paper_seed0 --from_checkpoint checkpoints/stage2/seed0 --eval_sets polybench --device cuda:0
#    -> runs/paper_seed0/eval_predictions_polybench_BS1.json

# 3. Retrain stage 2 for one seed from the paper's stage-1 checkpoint (1 GPU, ~1 h)
python -m solo.pipeline --out runs/seed0 --seed 0
#    or both stages from scratch: stage 1 (~70 min) into runs/full/stage1, then stage 2 from it
python -m solo.pipeline --out runs/full --stage1 train --seed 0

# 4. Time schedules (needs TiraLib + Tiramisu at the pinned versions, DEPENDENCIES.md)
python -m solo.measure.performance --exp_dir runs/seed0 --eval_set polybench --beam_size 1 --local
```

## Tests

```bash
pytest            # fast: paper numbers, stage-2 data builders, representation, converter (~1 min, needs the data)
pytest -m slow    # + rejected-set builder (minutes on GPU)
```

## Data

Everything beyond the frozen `results/` (training, inference on new sets, timing) reads the data release: two
archives attached to this repository's GitHub release. Unpack them in the repo root; `configs/data.yaml` expects
`solo-data/`:

```bash
tar xzf solo-data-core.tar.gz       # ~1 GB unpacked: representations, splits, expert schedules, stage-2 measurements
tar xzf solo-data-sources.tar.gz    # program sources to compile and time (generator .cpp files; PolyBench as executed)
```
`solo-data/README.md` describes the layout; `MANIFEST.tsv` has md5 sums. The synthetic programs come from LOOPerSet
(LOOPer's execution-guided search traces); the release keeps only what SOLO reads. Timing schedules also needs the
Tiramisu toolchain: set `tools.tiralib_path` in `configs/data.yaml` (DEPENDENCIES.md).

## Citation and license

Apache-2.0 (`LICENSE`, `NOTICE`). Copyright 2026 Massinissa Merouani and Riyadh Baghdadi, NYUAD.
Please cite the paper if you use this code (BibTeX to be added on publication).
