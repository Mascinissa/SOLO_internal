# LOOPer under the official PolyBench-OMP harness — cross-system quality comparison

**Status: model-guided (cost-model) variant complete (measured); execution-guided variant corrected
by endpoint-anchored interpolation (no new runs — approximate, see §6; to be re-measured for camera-ready).**

This document reports the quality of **LOOPer-with-cost-model** re-measured under the project's
**official PolyBench-OMP harness and scoring conventions**, so it is directly comparable to our
model's headline numbers. The timing / budget-count curves of the instrumented LOOPer runs
(`results_full/`, `README.md`) are **harness-invariant and unchanged**; only quality is re-scored here.

Produced by `analyze_looper_official.py` (tables persisted in `results_official/`). Raw official
measurements live in the staged experiment dir
`Arch1-SemTokens/experiments/looper_model_topk_plbomp_20260905_170421/`
(`eval_predictions_benchmarks_BS31.json` + `performance_results_benchmarks_BS31.json`).

---

## 1. Conventions (identical to the rest of the paper)

- **Harness:** official PolyBench-OMP; every measurement reduced to the **representative time**
  (drop min & max of the 5 runs, average the middle three).
- **Fallback on invalid only:** an illegal/unusable pick scores at the initial time; a
  legal-but-slower-than-initial pick counts at its **measured** time (no safety net). The legacy
  clipped variant is co-reported (§5).
- **Baselines:** expert + initial times from the official PlB-OMP topScheds
  (`topScheds_benchmarks_compMap_TlibRunLooperRank_PlB-OMP_autoSkewUnroll.json`).
- **Glitch guard:** representative speedup vs initial > 500× or zero time → unusable.
- **Program set:** the same **145 programs** as our model's Polybench evaluation (LOOPer's 150-kernel
  set restricted to it; full-150 numbers in §5). Programs where LOOPer produced **no schedule**
  (search kept the initial, or the run failed: 17/145) deploy the initial program — scored at the
  initial time, not counted as illegal.

**How the measurements were obtained.** LOOPer's cost-model-guided top-30 schedules per kernel
(from the instrumented campaign's `topk_execution` logs) were converted to the eval's LM schedule
format and executed once by the standard relay eval — **with lossless Skew conversion** (see §4;
this corrects the earlier first-2-factor bridge output).

---

## 2. Headline comparison (145 programs, invalid-only, geomean vs expert)

| tier | LOOPer (cost model) | ours (5-seed frontier) | ours / LOOPer |
|---|---|---|---|
| **blind top-1** (≙ our single-shot Greedy) | **0.7149** / 12 illegal | **1.0061** / 22.4 | **1.41×** |
| FilterM(M=2) | 0.8010 | 1.0778 | 1.35× |
| FilterM(M=5) | 0.8552 | 1.1290 | 1.32× |
| FilterM(M=10) | 0.8806 | 1.1699 | 1.33× |
| best-of-30 (execute all candidates) | 0.9178 / 5 | 1.2312 / 3.4 | 1.34× |

- Our values are the scaling-frontier numbers (5-seed means) under the same conventions; the
  FilterM rows are the Flavor-1 (beam-30 list) values from `scaling_frontier_experiment/RESULTS.md`.
- **Robust to the fallback convention:** under the legacy clipped variant the top-1 ratio is
  1.0341 / 0.7489 = **1.38×** (vs 1.41× official).
- LOOPer-with-cost-model **stays below the expert even executing all 30 candidates** (0.918);
  our FilterM crosses the expert at ~2 executions.

### Full LOOPer table (145 programs, invalid-only)

| tier | vs expert | vs initial | illegal |
|---|---|---|---|
| top1 (blind) | 0.7149 | 1.5071 | 12 |
| bestof-2 | 0.7832 | 1.6512 | 11 |
| bestof-3 | 0.8007 | 1.6881 | 11 |
| bestof-5 | 0.8367 | 1.7639 | 8 |
| bestof-10 | 0.8678 | 1.8296 | 6 |
| bestof-20 | 0.8936 | 1.8839 | 6 |
| bestof-30 | 0.9178 | 1.9350 | 5 |
| filterM-1 | 0.7322 | 1.5436 | 5 |
| filterM-2 | 0.8010 | 1.6887 | 5 |
| filterM-3 | 0.8191 | 1.7269 | 5 |
| filterM-5 | 0.8552 | 1.8029 | 5 |
| filterM-10 | 0.8806 | 1.8566 | 5 |

(`bestof-K` = execute all top-K, deploy fastest legal; `filterM-M` = execute first M legal in rank
order, deploy fastest — the same policy vocabulary as our frontier. `bestof-1` ≡ `top1`, sanity-checked.)

## 3. Failure-mode contrast (the robustness story behind the geomean)

The two systems fail differently, which is worth stating explicitly in the paper:

| top-1 (blind deploy), 145 programs | LOOPer cost model | our model |
|---|---|---|
| geomean vs expert | 0.7149 | 1.0061 |
| median vs expert | 0.9680 | ~1.0 |
| kernels beating the expert | 36/145 | — (majority at ≈ parity) |
| illegal picks | **12** | 22 |
| legal-but-**slower-than-initial** picks | **40** | (rare) |

LOOPer's cost model rarely proposes *illegal* schedules, but it systematically **mispredicts speed**:
40/145 of its blind picks are legal yet slower than the untransformed program, and those slow picks
carry the geomean down (median 0.97 vs geomean 0.71 — a heavy left tail). Our model's residual errors
are concentrated in *legality* (22 illegal, caught free at compile time by SafeGreedy-style checks),
not in catastrophic slowdowns. Per-kernel details: `results_official/looper_model_145_top1_per_kernel.csv`.

## 4. Validation trail

1. **Program identity / mapping:** the eval re-measured each program's initial (`""` prediction);
   measured initial ÷ official topScheds initial = median 1.000, **150/150 within ±25%**.
2. **Skew conversion is lossless (keep4).** The original bridge kept only LOOPer's first two skew
   factors and let TiraLib auto-complete the rest. The audit showed this is **lossy**: 127/596 skew
   tokens have an identity first row (all information in the dropped factors) and 13 factor-pairs
   appear with *multiple different* completions in LOOPer's own data (400/596 tokens) — no
   deterministic completion can reproduce them. A probe eval confirmed the damage is real (on
   `function_doitgen_SMALL` the true 4-factor schedule is **legal** while the auto-completed form is
   **illegal**; ~10–13% runtime shifts elsewhere) and that the cluster-side TiraLib **accepts explicit
   4-factor `S()`**. The staged experiment's parser copy was extended accordingly
   (`Skew(l1,l2,a,b,c,d)`), and the final bridge JSON regenerated with `--skew keep4`
   (452/3205 schedules affected; 0 convert/validate errors).
3. **Coverage:** 150 programs, 3,355 schedule entries, 3,095 legal — all with harness tags; relay
   eval wall ≈ 5.7 h (mostly cache-fresh).
4. `bestof-1` reproduces `top1` exactly.

## 5. Secondary tables

**Legacy clipped fallback (invalid-or-slower), 145 programs:** top1 0.7489 / 12; bestof-30 0.9331;
filterM-5 0.8757; filterM-10 0.9003. (Full table: `results_official/looper_model_145_legacy_summary.csv`.)

**All 150 LOOPer kernels (invalid-only):** top1 0.7213 / 12; bestof-30 0.9206; filterM-10 0.8830;
top-1 robustness: median 0.9666, 38/150 beat expert, 43 slower-than-initial picks.
(`results_official/looper_model_150_summary.csv`.)

## 6. Execution-guided variant — endpoint-anchored correction (approximate, no new runs)

The execution-guided trajectories were measured with LOOPer's own wrapper. Rather than re-executing
them, the curves are mapped onto the official scale using **two per-kernel anchor points that are
exact in official units by construction**:
- **eval 1**: the first schedule LOOPer executes is the empty one → best-so-far = the initial
  program (official initial time). (LOOPer's own step counter agrees: logged rows start at step 2.)
- **end of search**: the final best IS the expert schedule (the expert baseline is by definition
  execution-guided LOOPer's output) → vs-expert = 1.0.

**Correction** (`analyze_looper_exec_corrected.py`): per kernel, an affine map in log-speedup space
through the two anchors — i.e. the LOOPer-measured log-gain curve is rescaled by
γ = official expert log-gain ÷ LOOPer-measured total log-gain, preserving the measured *pacing* of
progress. Median γ = **0.853** (IQR 0.54–1.05), so the correction is material. Kernels with no
usable run, no measured improvement, or an official expert not faster than the initial stay flat at
expert/init (deploy the initial): 65/145, of which 46 are "expert ≈ initial" kernels contributing
~1.0 at every budget. **Mid-curve values are interpolation** (exact only at the anchors) — labelled
approximate; re-measure for camera-ready.

**Corrected exec-guided frontier (145 programs, geomean):**

| eval budget | 1 | 2 | 3 | 5 | 10 | 20 | 30 | 50 | 100 | end |
|---|---|---|---|---|---|---|---|---|---|---|
| vs expert | 0.474 | 0.496 | 0.507 | 0.574 | 0.627 | 0.759 | 0.836 | 0.930 | 0.982 | 0.996 |
| vs initial | 1.00 | 1.04 | 1.07 | 1.21 | 1.32 | 1.60 | 1.76 | 1.96 | 2.07 | 2.10 |

| search time | 30 s | 60 s | 5 min | 15 min | 1 h |
|---|---|---|---|---|---|
| vs expert | 0.546 | 0.635 | 0.823 | 0.897 | 0.990 |

Reading: execution-guided LOOPer needs ~**50–100 executions** (or ~**1 h** of search per kernel) to
approach the expert it ultimately produces — against our single-shot at 1.006 with **zero**
executions in ~61 ms, and our FilterM(M=5) at 1.129 with 5. (Time axis = LOOPer's own search
wall-clock, harness-invariant.)

*Rejected alternative (do not use):* a one-anchor **per-kernel ratio calibration** (scale every
schedule time by official/LOOPer initial ratio) was tested on the ~2,900 dual-measured model-side
schedules and rejected: ≈11% systematic bias (residual geomean 0.893, heavy tails) and end-to-end
frontier error +6% at k=1 / −15…−18% at k≥2 (the official harness re-ranks candidates, which
min-selection amplifies). The endpoint-anchored form above bounds this class of error by pinning
both ends. An exact re-measurement needs only the ~522 frontier-defining schedules (≈1 h of relay
time) — deferred to camera-ready.

## 7. Files

```
analyze_looper_official.py        official-convention scorer (model-guided; --fallback, --out-prefix)
analyze_looper_exec_corrected.py  exec-guided endpoint-anchored correction (§6; --out-prefix)
results_official/                 persisted tables: looper_model_145{,_legacy,→150}_summary.csv,
                                  *_top1_per_kernel.csv, looper_exec_corrected_{budget,time,gamma_per_kernel}.csv,
                                  run logs
../Arch1-SemTokens/experiments/looper_model_topk_plbomp_20260905_170421/
                                  staged eval dir: keep4 bridge JSON (BS31), official measurements,
                                  extended-parser src/, probe artifacts (BS3)
```
