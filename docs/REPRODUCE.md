# Reproducing the paper

Three levels, from cheapest to most complete. Levels 1–2 need no compiler; level 3 needs TiraLib + Tiramisu at the
pinned versions (DEPENDENCIES.md) and, for the full suite, a cluster.

## Level 1: every PolyBench number and figure, from the frozen measurements (CPU, ~1 min)

```bash
python paper/make_all.py && bash paper/plots/plot_all.sh
pytest tests/test_paper_numbers.py        # asserts the camera-ready values
```
`paper/out/numbers.json` holds Table 1, Table 2 and the §5.2–§5.7 numbers (counts, medians, Pluto/Pearl comparisons, Fig 2 curves,
search cost); the CSVs and PDFs are Figures 1–5. All read `results/` only.

| Paper item | Source in `results/` | Script |
|---|---|---|
| Table 1, §5.2 | `solo0/seed*.json.gz` (7 seeds), `stage1.json.gz`, `looper_costmodel_top30.json.gz`, `polybench_baselines.json.gz` | `paper/make_all.py` |
| Fig 1 (per kernel / size) | same | `paper/plots/fig1.py` |
| Fig 2 (speedup vs executions) | `frontier/seed*.json.gz` (SOLO@M), `looper_costmodel_top30` (top-M), `execguided_expert_search.json.gz` | `paper/execguided.py`, `paper/plots/fig2.py` |
| Fig 3 (cost vs quality) | the above + `search_cost.json.gz` | `paper/plots/fig3.py` |
| Fig 4, §5.6 (rejected schedules) | `frontier/seed*.json.gz` (decode widths 1–30) | `paper/feasibility.py`, `paper/plots/fig4.py` |
| Fig 5, §5.3 (Pluto, Pearl) | `polybench_baselines.json.gz` (gcc -O3, Pluto times) + `solo0` | `paper/plots/fig5.py` |
| Table 2, §5.7 (ablations and alternatives), §5.2 second machine | `synthetic_heldout/`, `polybench_old_harness/`, `second_machine.json` | `paper/ablations.py` (run by `make_all.py`) |

Not recomputable from the bundle: the second-machine result (§5.2; summary values only) and Pearl's own numbers
(from Pearl's authors). Everything else, including Table 2 and §5.7, regenerates from `results/`.

## Level 2: the models (GPU)

```bash
# inference with a paper checkpoint (exactly reproduces the paper's predictions on an A100; on CPU, floating-point
# differences flip near-tied beams: 137/145 PolyBench picks equal the GPU ones for seed 0)
python -m solo.pipeline --out runs/paper_seed0 --from_checkpoint checkpoints/stage2/seed0 --device cuda:0
# stage 2 from the shipped stage-1 checkpoint (~1 h on one A100); seeds 0..6 in the paper
python -m solo.pipeline --out runs/seed0 --seed 0 --device cuda:0
# stage 1 (behavioral cloning) from scratch (~80 min), then stage 2 from it (~1 h)
python -m solo.pipeline --out runs/full --stage1 train --seed 0 --device cuda:0
```
Training is deterministic for a given GPU and software stack. On an A100 with the stack in `requirements.txt`, stage 2
reproduces the paper's seed-0 model bit-for-bit. Stage 1 was trained on an earlier stack: retraining it follows the
original losses to about 1e-4 and gives a model with the same best epoch and validation loss but not the same weights
(PolyBench: 0.842x vs the paper's 0.853x, 6/150 rejected in both; see docs/PROVENANCE.md).
Note: the stage-2 measurements in the data release are the paper's stage-1 model's candidates. A retrained stage-1
model can use them as is (that is what the command above does). To train a different stage-1 model, collect its
candidates again (below).

## Level 3: timing schedules

```bash
python -m solo.measure.performance --exp_dir runs/seed0 --eval_set polybench --beam_size 1 --local   # PolyBench, sequential
python -m solo.measure.performance --exp_dir runs/seed0 --eval_set polybench --beam_size 1 --num_jobs 30   # Slurm
```
Absolute times depend on the machine (paper: dual-socket Intel Xeon E5-2680 v4, 28 threads). Speedups are relative to
the expert's times in `configs/data.yaml`'s schedule files, which were measured on that machine; on another machine,
re-time the expert's schedules and the untransformed programs first (`solo.measure.performance` on the expert list).

## Stage-2 data from scratch
The stage-2 measurements of the stage-1 model's candidates ship with the data. To re-collect them (new compiler,
expert or machine): `python -m solo.train.measure_candidates --help` (decode beam-5 and beam-15 on the 125k training
programs, time / legality-check them, convert). This is a cluster-scale job.
