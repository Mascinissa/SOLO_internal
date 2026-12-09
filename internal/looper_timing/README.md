# LOOPer time-and-budget instrumentation

This directory instruments **LOOPer** (both the execution-guided and the cost-model-guided
search) so we can produce the same "best speedup so far vs. cost" progression curves we have
for our single-shot model — against (a) elapsed search time and (b) evaluation budget — and
so that the two are directly comparable.

LOOPer normally records only the *total* search time. We added per-step logging inside the
C++ beam search, plus a post-search **top-k execution phase** for the cost-model-guided
variant, and a batch runner that emits raw JSONL for offline aggregation.

Everything here was validated on this machine (Intel Xeon E5-2680 v4, CPU-only,
`tiramisu_env3`); the final clean measurements are meant to be run on the isolated machine.

---

## 1. What was changed (and where)

### 1.1 C++ instrumentation — `tiramisu_master/src/auto_scheduler/`

All search, timing, scoring and execution happen in the C++ autoscheduler library
(`libtiramisu_auto_scheduler.so`), driven per-benchmark by the compiled `*_autoscheduler`
binary. The model interface is only a scoring subprocess. So the instrumentation lives in
the C++ search, not in Python.

**`include/tiramisu/auto_scheduler/search_method.h`** — added to the `search_method` base:
- a `steady_clock` search timer (`start_search_timer()`, `elapsed_ms()`),
- budget counters `nb_legality_checks`, `nb_executions`, `nb_model_evals`,
- `progression_rows` (in-memory JSON rows, one per explored legal schedule),
- `topk_size` + `topk_candidates` (AST copies kept for the post-search exec phase),
- getters + two helpers `record_progression_step(...)`, `consider_topk(...)`.

**`tiramisu_search_method.cpp`** — in `beam_search::search_save` and `search_save_matrix`
(the two places every candidate is evaluated):
- `start_search_timer()` at the top of `explore_schedules` (so elapsed lines up with the
  reported `search_time`);
- increment `nb_legality_checks` at each `ast_is_legal()` call, `nb_executions` at each real
  execution (execution-guided), `nb_model_evals` at each cost-model call (model-guided);
- after each legal schedule is evaluated and the best-so-far updated, append one progression
  row via `record_progression_step(...)`; in model mode also feed it to `consider_topk(...)`.

**`tiramisu_auto_scheduler.cpp`** — in `sample_search_space`:
- read `TOPK` (default 30) and call `set_topk_size` before the search (0 for
  execution-guided);
- after the search, serialize `"progression_log"` and `"budget_totals"` into the output JSON;
- **top-k execution phase** (model-guided only): sort the kept top-k by predicted speedup,
  execute each with the existing execution evaluator (same wrapper + `NB_EXEC` policy),
  and write `"topk_execution"` — per k: predicted speedup, executed speedup, raw per-run
  times, and the executed best-so-far with its budget (k executions) and elapsed time; then
  free the AST copies.

The instrumentation is cheap: everything is appended to in-memory vectors and serialized
once at the end, so it does not distort the timing.

### 1.2 Rebuilding the library — `rebuild_autoscheduler.sh`

The `build/` tree was archived in `tiramisu_master/build.zip`; we extracted it. Plain
`make` fails because the CMake cache hard-codes a compiler path from a **different conda
home** that doesn't exist here, and it would try to rebuild the whole Tiramisu core.
`rebuild_autoscheduler.sh` instead recompiles only the instrumented auto_scheduler sources
with the *current* toolchain (using CMake's own flags) and relinks the `.so` against the
already-built core + Halide + isl. Run it after any C++ edit:

```bash
source /opt/conda/bin/activate && conda activate tiramisu_env3
/workspace/looper_timing/rebuild_autoscheduler.sh          # recompile instrumented sources
/workspace/looper_timing/rebuild_autoscheduler.sh all      # recompile all 7 sources
```

**Header-sync gotcha (important):** the benchmark generators compile with
`-I install/include` *before* `-I include`, so a stale `install/include/.../search_method.h`
would give the benchmark a different object layout than the `.so` → heap corruption. The
rebuild script now syncs the edited headers into `install/include` automatically; if you
edit headers and build by hand, copy them over too.

---

## 2. Setup

Prerequisites already in place here:
- Tiramisu master with the LOOPer autoscheduler, built under `/workspace/tiramisu_master`
  (libs in `build/`, restored from `build.zip`).
- The cost-model interface at `/workspace/LOOPerCostModel/looper_search_interface`
  (cloned from `github.com/Mascinissa/LOOPerCostModel`).
- Weights: `/workspace/LOOPerTutorial/model/best_model_dalma_newSynth150k.pt` (as requested,
  **not** the tutorial's `PACT25_repro_weights.pt`).
- Benchmarks: 150 Polybench kernels (30 kernels × 5 sizes) in `/workspace/generated_benchmarks`.

`/workspace/LOOPerTutorial/config.env` points the scripts at all of the above. **`LOOPER_PYTHON`
is machine-specific** (an absolute path to a Python with torch/numpy/sympy — here the
`tiramisu_env3` interpreter); regenerate/adjust it on the isolated machine.

**Disk gotcha:** `/tmp` and the overlay `/` are tiny (~16 MB). The compiler temp and all run
artifacts must go on `/workspace`. The runner sets `TMPDIR=/workspace/tmp` for you; if you
invoke `scripts/autoschedule.sh` by hand, `export TMPDIR=/workspace/tmp` first and put
`--out` under `/workspace`.

Always `source /opt/conda/bin/activate && conda activate tiramisu_env3` before building/running.

---

## 3. Running the experiment — `run_looper_timing.py`

```bash
source /opt/conda/bin/activate && conda activate tiramisu_env3
cd /workspace/looper_timing

python3 run_looper_timing.py --dry-run                       # list the 300 planned runs
python3 run_looper_timing.py                                 # all 150 kernels, both variants
python3 run_looper_timing.py --variant model --k 30          # model-guided only
python3 run_looper_timing.py --sizes MINI,SMALL              # only small sizes
python3 run_looper_timing.py --kernels function_gemm_MEDIUM  # one kernel
```

Key knobs (all optional): `--variant {model,execution,both}`, `--k` (top-k, default 30),
`--beam` (default 3), `--nb-exec-map` (per-size repeats), `--sizes`, `--kernels`,
`--torch-threads` (cost-model interface threads, default 1), `--timeout` (per-run seconds),
`--benchmarks-dir`, `--out-dir`, `--runs-dir`, `--tmpdir`.

Each `(kernel, variant)` run is isolated: compile errors, crashes and timeouts are caught,
logged to `failures.jsonl` and a `status="failed"` metadata row, and the batch continues
unattended. The full per-run `*_explored_schedules.json` (raw source of truth, incl. the
exploration trace and every schedule's per-run times) is kept under `--runs-dir`.

Defaults are the agreed full-run config: both variants, `k=30`, `nb_exec` = **30 for all sizes**
(= the model experiment's `max_runs`; the per-schedule `max(10s, 1.2×initial)` budget adaptively
caps reps for slow kernels), and a **6 h** (`21600 s`) per-run timeout.

### 3.1 Parallel run across machines (sharding)

The full 300 runs are split across up to 5 machines that share this Lustre workspace. The
kernel set is partitioned deterministically (heaviest-first, round-robin), so each shard gets
an even share of the expensive XLARGE/LARGE kernels and the shards are disjoint + complete.
Each shard writes to its **own** output files (`_sIIofNN` suffix) and its **own** build dir
(`runs_full/shard_<id>`) and TMPDIR (`/workspace/tmp/shard_<id>`), so machines never overwrite
each other.

Run one shard per machine, inside `screen`/`tmux` (the current machine is already running
shard 0/5):

```bash
# machine 1:   /workspace/looper_timing/run_shard.sh 1 5
# machine 2:   /workspace/looper_timing/run_shard.sh 2 5
# machine 3:   /workspace/looper_timing/run_shard.sh 3 5
# machine 4:   /workspace/looper_timing/run_shard.sh 4 5
```

`run_shard.sh <shard_id> <num_shards>` activates the env, sets the per-shard dirs, and streams
its console to `results_full/logs/shard_<id>of<N>.log`. Use `num_shards` = number of machines
(run shard ids `0 .. num_shards-1`, exactly one per machine). Fewer machines → smaller
`num_shards`; the partition recomputes accordingly. Re-running a shard that died is safe (it
`rmtree`s and rebuilds only its own kernel dirs; the analyzer de-dups by `run_id`).

### 3.2 Monitor + aggregate across shards

```bash
python3 monitor_progress.py                       # per-shard done/ok/fail/timeout + ETA + slowest
python3 analyze_looper_timing.py --results-dir /workspace/looper_timing/results_full
```

`monitor_progress.py` reads every `runs_meta*.jsonl` and reports each shard's progress against
its target count (from the same deterministic partition). `analyze_looper_timing.py` globs all
shard files, de-dups by `run_id`, and produces the combined summary/frontier/plots.

---

## 4. Output schema (raw JSONL, not pre-aggregated)

Written to `--out-dir` (default `results/`). Every row carries `run_id`, `kernel`, `size`,
`variant`, `beam`, `nb_exec`, `k`, `initial_execution_time` for easy joins/filtering.

### `progression_steps.jsonl` — one row per explored (legal) schedule
| field | meaning |
|---|---|
| `phase` | `"search"` |
| `step`, `nb_schedules` | schedule index / count so far |
| `elapsed_ms` | cumulative wall-clock since search start |
| `nb_legality_checks`, `nb_executions`, `nb_model_evals` | budget so far |
| `is_execution` | true = execution-guided step, false = model-guided |
| `eval` | the raw metric the search minimises (exec: min runtime ms; model: `-predicted_speedup`) |
| `min_runtime_ms`, `exec_times` | **execution-guided:** this schedule's reduced (min) runtime and its **raw per-run times** (for as-if-single-run); `null` in model mode |
| `best_runtime_ms_so_far` | **execution-guided:** best measured runtime so far (`null` in model mode) |
| `predicted_speedup`, `best_predicted_speedup_so_far` | **model-guided:** this schedule's and the best-so-far **predicted** speedup (`null` in execution mode) |
| `tiralib_sched_str` | the schedule |

### `topk_execution.jsonl` — model-guided only, one row per executed top-k schedule
| field | meaning |
|---|---|
| `phase` | `"topk"` |
| `rank`, `nb_executions` | 1..k, in predicted-speedup order (also the execution budget so far) |
| `elapsed_ms` | cumulative wall-clock of the top-k execution phase |
| `predicted_speedup` | the model's predicted speedup for this schedule |
| `executed_runtime_ms`, `executed_speedup` | measured (min) runtime and `initial/measured` speedup |
| `exec_times` | **raw per-run times** (for as-if-single-run) |
| `best_executed_runtime_ms_so_far`, `best_executed_speedup_so_far` | executed frontier after top-1..top-k |
| `tiralib_sched_str` | the schedule |

### `runs_meta.jsonl` — one row per (kernel, variant)
`status`, `error`, `wall_seconds`, `timestamp_utc`, `beam`, `nb_exec`, `k`, `reduce`,
`cache_stance`, `torch_threads`, `initial_execution_time`, `search_time_ms`,
`best_evaluation`, `best_schedule_str`, `budget_totals`, `n_progression_rows`,
`n_topk_rows`, `rundir`, and `machine` (hostname / CPU model / nproc / platform).

### `failures.jsonl` — the metadata rows of any failed/timed-out/unparseable runs.

---

## 5. Design decisions

**Measurement / repeat policy.** This matches the schedule-generation model experiment's
repeat-and-reduce policy **exactly**: `min_runs=0`, `max_runs=30`, per-schedule time budget
`max(10s, 1.2×initial)`, **reduce = min**, and timeout → fallback-to-initial. Implemented as:
`NB_EXEC = 30` for all sizes (override with `--nb-exec-map`) with the `max(10s, 1.2×initial)`
budget from the timeout section — so fast kernels get the full 30 reps (accurate min) while
slow kernels get as many reps as fit the budget (the benchmark wrapper flushes each rep, and
`get_measurements` keeps whatever completed before the budget kill). Every raw per-run time is
logged, so the full-policy wall and the **as-if-single-run** wall (first run of each schedule,
or any subset) are both reconstructable offline; **as-if-single-run affects time only** —
speedups always use the full min-reduction.

(The first full run used a cheaper fixed budget — `NB_EXEC` = 10 / 3 / 1 by size — and is kept
under `results_full_v1_fixedreps_DONE/`; the 30-rep rerun supersedes it.)

**Predicted vs. executed (model-guided) — never conflated.** During the model-guided search
no program is run, so the progression log records the **predicted** best-so-far
(`predicted_speedup` / `best_predicted_speedup_so_far`, clearly labelled). The **executed**
number for this variant comes only from the separate **top-k execution phase**
(`topk_execution.jsonl`). We saw the expected inversion in testing (the top-1-by-prediction
is often not the fastest-measured), which is exactly why the top-k execution frontier is the
right comparison to our best-of-k / FilterM.

**Top-k mechanism.** During model-guided search we keep an independent **AST copy** of the
current top-k by predicted speedup (they survive beam pruning); after the search we execute
them with the same execution evaluator + wrapper (same `NB_EXEC` policy) and free the copies.
`k` is configurable (`--k` / `TOPK`, default 30 to match beam/best-of-30).

**Raw runtimes, normalize offline.** We log each schedule's measured runtime and the
`initial_execution_time`, not just a derived speedup, so the curves can be normalized offline
(vs. the initial program or vs. the final best) to match however the model's curve is
plotted.

**Per-schedule execution timeout (fairness).** Every schedule execution is capped at a total
wall budget of `max(10s, 1.2×initial)` — matching the schedule-generation model experiment's
`time_budget = max(10s, 1.2×initial)`. It is applied uniformly to execution-guided search
candidates, the model-guided top-k executions, and the final best-schedule measurement (set
via `SCHED_TIMEOUT_FACTOR=1.2` and a 10 s floor in the C++; `get_measurements` treats the
passed timeout as the *total* budget for the schedule, not per-run). A schedule with no
repetition completing inside the budget is recorded as timed-out and scored as fallback-to-
initial. The one-off initial baseline measurement uses a generous fixed cap (`INITIAL_TIMEOUT`,
default 1800 s) since it cannot be relative to itself.

**Fallback-to-initial (scoring).** In the cost-model-guided variant a top-k schedule can
execute *slower* than the untransformed program (the model ranks by prediction, not runtime).
We always score such a schedule as the initial program — you would simply keep the original —
so executed speedups are floored at 1.0. The reference baseline is the **execution-guided
run's initial execution time** for that kernel (read from its records; the model-guided run's
own initial is used only if a kernel has no execution-guided run). This is applied in the
aggregation (`analyze_looper_timing.py`), not in the raw logs, which keep the true measured
values as the source of truth.
**Note (superseded for cross-system comparison):** the paper's official convention has since moved
to **fallback on invalid only** (a legal-but-slower pick counts at its measured time) on the
**official PolyBench-OMP harness** — the head-to-head numbers against our model are produced by
`analyze_looper_official.py` under those conventions; see `OFFICIAL_HARNESS_COMPARISON.md`. The
floored scoring here remains valid for LOOPer's *internal* trajectory curves (time/budget axes).

**Budget counts.** `nb_legality_checks` (every `ast_is_legal()` test, legal or not),
`nb_executions` (real runs), `nb_model_evals` (cost-model predictions) — the portable budget
axis, comparable across variants and to the model experiment's check/execution counts.

**Timing alignment.** The progression timer starts at the top of `explore_schedules`, i.e.
the same point LOOPer starts its `search_time` clock; in model-guided mode LOOPer resets that
clock after the one-off initial measurement, so neither the initial measurement nor (for the
frontier) the top-k phase inflate the search elapsed time.

**Cache stance.** LOOPer has **no persistent / global lookup cache** that could hide real
executions or per-candidate model inference. The only cache is an in-process
program-representation cache in the interface (shared across candidates of the *same*
program; it does not memoise per-schedule predictions). That is benign for honest costs and
is recorded in every metadata row (`cache_stance`). Nothing needed to be turned off; there is
no cross-run cache.

**Threading / hardware comparability.** The cost-model interface runs with
`LOOPER_TORCH_THREADS=1` by default (matches the single-thread model-cost headline; the
interface itself notes that its default multi-threading is catastrophically slow on
many-core boxes). Executions use whatever parallelism the compiled schedule contains
(OpenMP). The machine (hostname / CPU / nproc) is recorded in every metadata row; run the
final measurements on the isolated machine so the wall-clock is comparable.

---

## 6. Validation done here

On `function_2mm_MINI`, `function_gemm_MEDIUM`, `function_gramschmidt_MEDIUM` (multi-nest),
both variants where applicable:
- the per-step log grows as expected (one row per explored schedule);
- best-so-far is monotonic (non-increasing runtime / non-decreasing speedup);
- per-run times are captured (`exec_times`, `NB_EXEC` entries), so as-if-single-run is
  reconstructable;
- the top-k execution phase runs and logs predicted vs. executed with the executed frontier
  (e.g. gemm_MEDIUM reached ~8.7× executed from the top-8, with predicted≠executed ordering);
- outputs are well-formed JSONL and self-describing;
- discovery skips missing/ill-formed kernels and per-run failures are isolated.

## 7. Official-harness quality re-scoring (see `OFFICIAL_HARNESS_COMPARISON.md`)

The quality numbers in `results_full/` were measured with LOOPer's own wrapper/policy. For the
paper's cross-system comparison, the **cost-model-guided top-k schedules were re-executed under the
official PolyBench-OMP harness** via the standard relay eval and scored with the official
conventions (representative time, fallback on invalid only, official topScheds baselines). Headline:
our single-shot beats LOOPer's blind cost-model pick **1.41×** (0.715 vs 1.006 vs expert, 145
programs). Full tables, validation trail, and the execution-guided-variant status live in
`OFFICIAL_HARNESS_COMPARISON.md` + `results_official/`.

**Skew-conversion correction:** `build_tiralib_eval_input.py`'s default first-2-factor Skew
conversion was found **lossy** (auto-completion can differ from LOOPer's explicit factors and can
even flip legality). The official re-execution uses `--skew keep4` with an extended LM parser
(4-factor `Skew`) in the staged eval dir
(`../Arch1-SemTokens/experiments/looper_model_topk_plbomp_20260905_170421/src/`); cluster-side
TiraLib accepts explicit 4-factor `S()` (probe-verified). The shipped
`looper_model_topk_predictions.json` (first2) is superseded by the keep4 JSON in that dir.

## 8. File map
```
looper_timing/
  README.md                     this file
  rebuild_autoscheduler.sh      rebuild libtiramisu_auto_scheduler.so after C++ edits
  run_looper_timing.py          batch runner (shardable) -> JSONL
  run_shard.sh                  launch one shard on a machine: run_shard.sh <id> <num_shards>
  monitor_progress.py           cross-shard progress (done/ok/fail/timeout/ETA)
  analyze_looper_timing.py      aggregate JSONL (all shards) -> summary/frontier CSVs + plots (fallback-to-initial; LOOPer-harness internal view)
  build_tiralib_eval_input.py   LOOPer top-k -> LM predictions JSON for the relay eval (use --skew keep4; see §7)
  looper_model_topk_predictions.json   first2 bridge output (SUPERSEDED by the keep4 JSON in the staged eval dir)
  analyze_looper_official.py    official-harness scorer (invalid-only, representative time) -> results_official/
  analyze_looper_exec_corrected.py   exec-guided endpoint-anchored correction (approximate; see OFFICIAL_HARNESS_COMPARISON.md §6)
  OFFICIAL_HARNESS_COMPARISON.md   cross-system comparison doc (official conventions)
  results_official/             persisted official-convention tables (summary + per-kernel CSVs)
  results_full/                 FULL sharded run outputs: {progression_steps,topk_execution,runs_meta,failures}_sIIofNN.jsonl + logs/
  results/                      validation-run outputs (progression_steps / topk_execution / runs_meta / failures .jsonl)
    summary_per_run.csv         per-run budgets, best speedup (fallback), full vs as-if wall
    frontier_speedup_vs_execs.csv   executed speedup after k executions (comparable to best-of-k)
    plots/                      speedup_vs_executions.png, speedup_vs_time_fullvsasif.png
  runs/                         per-(kernel,variant) build+run dirs (raw *_explored_schedules.json)
tiramisu_master/src/auto_scheduler/
  tiramisu_search_method.cpp    per-step progression + counters + top-k capture
  tiramisu_auto_scheduler.cpp   TOPK setup + progression/budget/top-k JSON + top-k execution
  ../../include/tiramisu/auto_scheduler/search_method.h   instrumentation members/helpers
```
