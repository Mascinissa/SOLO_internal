# Scaling / Deployment-Policy Frontier — Experiment Code

This folder contains everything to **run and analyze the "compiler-budget frontier" experiment**: how much
executed speedup the final schedule-prediction model delivers as a function of how many candidate schedules
you compile / execute per program, and which deployment policy spends that budget best. The scientific
write-up (method, all numbers, figures, caveats) is in **`RESULTS.md`** — read that for the *what*; this
README is the *how*.

The experiment is **offline-simulation from one measurement campaign**: decode the model at several beam
widths, compile+execute every candidate once, record everything, then simulate every deployment policy
(FilterM, SafeGreedy, best-of-K, …) from the recorded data.

> **Main reason you're probably here:** a new Tiramisu is coming and the measurements may need to be redone.
> The model decodes are unaffected by Tiramisu; only the *executed* step (legality + runtime) changes. See
> **§7 "Re-measuring after a Tiramisu update"** — it's the short path.

---

## 1. What's in this folder

| file | role |
|---|---|
| `scaling_decode.py` | Decode the model at one beam width; write the candidate list **plus** a `beam_meta` file recording each candidate's rank + model selection score (the two things the standard evaluator drops). |
| `scaling_analyze_official.py` | **Use this one.** Pure-offline policy simulator aligned with the official PolyBench-OMP harness (trimmed-mean representative time) and the official fallback-on-invalid-only convention (`--fallback` flag). Importable + CLI; `plot_scaling.py` imports it. (`scaling_analyze.py` is the legacy min-time version, kept for provenance.) |
| `plot_scaling.py` | Generate the four figures from a set of evaluated seed dirs. |
| `check_integrity.py` | **Safety check** — detect the concurrency-corruption failure mode (see §6). Run it after every eval batch. |
| `run_campaign.py` | Reference orchestrator: setup → decode → executed-eval (serial) → verify, for a list of model seeds. Read it top-to-bottom; it's simple and path-driven. |
| `RESULTS.md` | The full results/interpretation document (paper-facing). |
| `example_outputs/` | A 5-seed `scaling_frontier_5seed.json` + `scaling_plots/*.png` for eyeballing output *shape*. **Numbers are stale** (pre-PolyBench-OMP harness, legacy fallback); the current official numbers/figures are `RESULTS.md` + `scaling_plots/`. |

---

## 2. Concepts in 60 seconds (names used everywhere)

- **Two cost currencies.** A **legality check** = one *compile* (cheap; an illegal schedule is caught here
  and never runs). An **execution** = one *timed run* (expensive; only legal schedules). The budget axis is
  executions.
- **Deployment policies** (full defs in `RESULTS.md` §4): **Greedy** (beam-1 top-1, the deployed model),
  **SafeGreedy** (greedy if legal else first legal — the 1-execution recommendation), **FirstLegal**,
  **FilterM** *(legality-filter then execute top-M legal — the headline method)*, **BlindBestK**,
  **WideTop1**, **BeamRunAll**, **Oracle-30** (ceiling = best of the top-30 beams).
- **Metric.** Executed geomean speedup vs. the LOOPer expert with **fallback on invalid only** (illegal →
  initial time; a legal-but-slower pick counts at its measured time — see `RESULTS.md` §2; the legacy
  clipped variant is available via `scaling_analyze_official.py --fallback invalid-or-slower`),
  co-reported with the **illegal count**. Identical to the rest of the project.

---

## 3. Prerequisites (all present in this workspace)

1. **Python env** with PyTorch (+CUDA for decode), PyYAML, tqdm, matplotlib. A GPU is used for decoding.
2. **The parent repo** one directory up (`../`, i.e. `Arch1-SemTokens/`), which provides the model/eval
   modules the decoder imports: `model.py`, `dataset.py`, `evaluate.py`, `data_utils.py`,
   `schedule_string_utils.py`, and the relay's `dist_performance_eval.py`. `scaling_decode.py` adds `../`
   to `sys.path` automatically (override with `$SCALING_REPO_ROOT`).
3. **Trained model checkpoints** — the 5 final decoupled-recipe seeds used in the paper:
   `../experiments/foldin_l1_s0_*`, `_s1_*`, `_s2_*`, `_s3_*`, `_s4_*` (each has `last_model.pt`,
   `vocab.json`, `config.yaml`, `src/`).
4. **Eval data** — Polybench program representations + schedules JSON, referenced from the model configs
   (`custom_eval_sets.benchmarks`). These live under `/workspace/verbose-enigma/...`.
5. **The executed-eval relay + Tiramisu stack** — the campaign's compile/run step is done by
   `dist_performance_eval.py` on the Slurm cluster, driven through the relay client at
   `/workspace/verbose-enigma/general_utils/slurm_eval_relay/relay_client.py`. That needs **TiraLib /
   Tiramisu** (`tiralib_path`) and a **TiraStore** measurement cache (`tirastore_db_path`,
   `tirastore_source_project`) — see the model `config.yaml` and §7.

---

## 4. Quick start — reproduce the paper's 5-seed campaign

### 4a. If the executed measurements already exist (just re-analyze / re-plot)
The evaluated seed dirs from the paper are `../experiments/scaling_frontier_l1_s0_* … _s4_*`. No cluster
needed:

```bash
DIRS=$(for s in 0 1 2 3 4; do ls -d ../experiments/scaling_frontier_l1_s${s}_*; done)

python check_integrity.py --dirs $DIRS                 # expect "ALL CLEAN"
python scaling_analyze_official.py --dirs $DIRS --eval_set benchmarks --out scaling_frontier_official.json
python plot_scaling.py    --dirs $DIRS --eval-set benchmarks --out scaling_plots
```

### 4b. Full campaign from the trained models (decode + measure from scratch)
```bash
python run_campaign.py \
  --model-dirs ../experiments/foldin_l1_s0_* ../experiments/foldin_l1_s1_* \
               ../experiments/foldin_l1_s2_* ../experiments/foldin_l1_s3_* ../experiments/foldin_l1_s4_* \
  --out-root runs --beams 1 2 3 4 5 6 7 8 10 15 20 25 30 --eval-set benchmarks
# then, using the printed dir list:
python scaling_analyze_official.py --dirs runs/scaling_foldin_l1_s0_* ... --eval_set benchmarks --out scaling_frontier_official.json
python plot_scaling.py    --dirs runs/scaling_foldin_l1_s0_* ... --eval-set benchmarks --out scaling_plots
```
`run_campaign.py` runs the executed evals **fully serially** on purpose (see §6). To go faster, run one
`run_campaign.py` **per seed in parallel** (different seeds are safe; different beam sizes of the *same*
seed are not).

---

## 5. The pipeline, stage by stage (what each command does)

**Stage 1 — decode (GPU, local, cheap).** For each `(seed, beam width B)`:
```bash
python scaling_decode.py --exp_dir <scaling_dir> --config <scaling_dir>/_decode_config.yaml \
                         --eval_set benchmarks --beam_size B
```
Writes into `<scaling_dir>`:
- `eval_predictions_benchmarks_BS<B>.json` — the candidate list the evaluator compiles (relay-compatible).
- `beam_meta_benchmarks_BS<B>.json` — per program, the full ranked beam list with **rank** and **model
  score**, plus the program's initial time and expert schedule/time. *This is the file the standard
  evaluator doesn't produce and the whole analysis depends on.*

Decode each beam width independently (they don't nest). Decoding is deterministic per seed.

**Stage 2 — executed eval (Slurm cluster, via the relay).** For each `(seed, beam)`:
```bash
python /workspace/verbose-enigma/general_utils/slurm_eval_relay/relay_client.py submit \
    --eval-type performance --experiment-path <ABS scaling_dir> --eval-set benchmarks \
    --beam-size B --num-jobs 64
python .../relay_client.py wait <req_id> --poll-interval 30
```
This compiles + runs every candidate and writes `performance_results_benchmarks_BS<B>.json` (keyed by
schedule string → `{execution_times, success}` where `success` is legality). **Evaluate the beam sizes of a
single seed one at a time** (§6).

**Stage 3 — verify integrity.** `python check_integrity.py --dirs <all scaling dirs>`. Must print
`ALL CLEAN`. Any nonzero cell = re-run that `(seed, beam)` eval serially, then re-check.

**Stage 4 — analyze + plot.** `scaling_analyze_official.py` joins `beam_meta` (rank/score) with
`performance_results` (legality/time) and prints/saves every policy curve; `plot_scaling.py` renders the
four figures. Both take `--dirs <one scaling dir per seed>` and aggregate as mean ± population std.

---

## 6. ⚠️ Gotchas (read before re-running)

**(a) Evaluate beam sizes of one seed SERIALLY — this is a real correctness bug, not a nicety.**
`dist_performance_eval.py` shards work into a temp dir named `performance_dist_tmp_<timestamp>` at **second
resolution**. If two evals of the **same experiment directory** start in the same second (e.g. you submit
many beam sizes of one seed at once), they share that temp dir and **cross-contaminate chunks** — some
programs' results get computed from the wrong beam size's schedules, silently corrupting that cell. The
symptom is a spuriously low geomean / high illegal count for one beam size. **Always** run
`check_integrity.py` after an eval batch. Safe patterns: serial per directory (what `run_campaign.py`
does), or one `run_campaign.py` per seed in parallel (different dirs → different temp dirs). *Different
seeds concurrent = fine; different beams of one seed concurrent = not.* (A permanent fix would be to make
the temp-dir name unique, e.g. append a PID/UUID, in `dist_performance_eval.py`.)

**(b) Config paths: `/workspace` vs. cluster.** The relay rewrites `/workspace/...` paths in a dir's
`config.yaml` to its own cluster mount at eval time (leaving a `config.yaml.relay_bak`), so after an eval
the `config.yaml` holds cluster paths that don't resolve locally. That's why `run_campaign.py` writes a
**separate `_decode_config.yaml`** (always `/workspace` paths) for the decoder to use — decoding never
depends on the relay-mutated `config.yaml`. If you set dirs up by hand, keep a `/workspace` config for
decoding and let the relay manage `config.yaml`.

**(c) TiraStore cache.** The executed eval reuses cached measurements keyed by `(program, schedule)` in
`tirastore_db_path` under `tirastore_source_project`. Re-running an already-measured campaign is therefore
cheap (mostly cache hits) — **but** if the compiler changed, those cached numbers are stale (see §7).

---

## 7. Re-measuring after a Tiramisu update (the likely reason you're here)

Only the **executed** step depends on Tiramisu. The **decodes are model-only and stay valid** — you do
*not* need to re-decode (unless you also retrain the model). To redo the measurements with a new Tiramisu:

1. **Point at the new stack and a fresh cache** so stale measurements aren't reused. In each scaling dir's
   `config.yaml` (and `_decode_config.yaml` is irrelevant here — it's only for decoding), set:
   - `tiralib_path` → the new TiraLib/Tiramisu install;
   - **either** `tirastore_db_path` → a new/empty cache DB, **or** `tirastore_source_project` → a new tag
     (e.g. `GenOpt-perfEval-tiramisuNEW`). Using a new tag/DB guarantees fresh compiles+runs.
   (These knobs are read by `dist_performance_eval.py`; the relay passes them through.)
2. **Re-run only Stage 2 + Stage 3** (executed eval + integrity) — reuse the existing `beam_meta` /
   `eval_predictions` files. With `run_campaign.py`: `--stages eval,verify`. Or submit the relay evals
   directly (serially per dir).
3. **Re-run Stage 4** (`scaling_analyze_official.py` + `plot_scaling.py`) — the analysis and plots auto-recompute
   from the new results, including the Oracle-30 ceiling. Nothing is hard-coded.

If the new Tiramisu also changes program *sources* or the expert/initial baselines, update
`data.raw_data_zip_files` and the `custom_eval_sets.benchmarks.schedules_json` accordingly (those provide
the program C++ and the expert/initial times) — then you would re-decode too.

---

## 8. Data formats (for writing your own analysis)

`beam_meta_<set>_BS<B>.json`:
```jsonc
{ "function_xxx_SIZE": {
    "beams": [ {"rank": 0, "schedule": "<lm sched str>", "score": -1.53}, ... ],  // rank order == score order
    "initial_time": 2144.77, "expert_schedule": "<lm sched str>", "expert_time": 75.5 } }
```
`performance_results_<set>_BS<B>.json` (written by the relay eval):
```jsonc
{ "function_xxx_SIZE": {
    "<lm sched str>": { "success": true, "execution_times": [7.9, 7.5, ...] },  // success=false => illegal
    ... } }
```
The **join key is the schedule string**: for each `(program, rank)` in `beam_meta`, look up its schedule in
`performance_results` to get legality (`success`) and time (`min(execution_times)`, with a glitch guard
dropping speedups >500× or 0). `scaling_analyze_official.py` (`cand_time`, `ranked_records`, `seed_curves`) does
exactly this — import and reuse it.

---

## 9. Parameters you might change

- **Beam widths**: `--beams` (default `1 2 3 4 5 6 7 8 10 15 20 25 30`). More small-B points sharpen the
  low-budget elbow; add `>30` to push the Oracle ceiling higher (currently a *lower bound*, "Oracle-30").
- **Seeds**: pass more/fewer `--model-dirs`. The paper uses 5 (`foldin_l1_s0..s4`); `_s5_*`, `_s6_*` also
  exist if you want 7. Evaluate each new seed's beams serially (§6).
- **Eval set**: `--eval-set benchmarks` = Polybench (145 progs). `perfSet2k` (the larger dev set) is also a
  `custom_eval_set` in the configs and would give tighter statistics at more compile cost.
- **Master beam for Flavor-1 curves**: `scaling_analyze_official.py --master_beam 30`.

---

## 10. Sanity checklist when re-running

1. `check_integrity.py` prints **ALL CLEAN** (§6).
2. Greedy single-shot (B=1, best-of-width) reproduces the model's known single-shot Polybench number.
3. Consistency: BlindBestK@K=maxB == BeamRunAll@B=maxB == Oracle (the analyzer's appendix notes these).
4. Compare against `example_outputs/` — same shape, and numbers within seed noise if the compiler is
   unchanged (exact if the TiraStore cache is reused).
