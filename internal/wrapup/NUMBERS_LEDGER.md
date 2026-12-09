# Numbers Ledger — SOLO paper (PLDI submission)

Step 1 of `WRAPUP_MASTER_PLAN.md`. Each important number in `SOLO_paper.tex` is mapped to its source and an
action. Scope is deliberately limited to things that matter (author's guidance: no full redo of the paper).

v2, 2026-11-22. Incorporates the author's answers:
- `pearl_eval/` is discarded and nothing below relies on it.
- The CPU transfer report has been updated.
- gcc / Pluto / Pearl numbers are authoritative.
- Pointers given for the reranker, rounds, and offline variant.

---

## A. Worth fixing (headline numbers)

| # | Issue | Evidence | Action | Cost |
|---|---|---|---|---|
| A1 | **[DONE 2026-11-22 → official harness, 150 programs (deriche convention), trimmed mean, invalid-only: 0.843, 8 rejected, median 0.995. Text: 0.841 → 0.843; "7 rejected" → 8 (§5.1, Table 1, limitations "from 7"); "same median of 1.000" → "a median of 0.995" or "a median near 1.0". "Lifting by 20%" still holds (1.008 / 0.843 = +19.6%); "0.84× → parity" unchanged. The 8 rejections are atax_MINI, bicg_MINI, jacobi1d ×4, and 2 gramschmidt name failures (A3); old-harness jacobi2d_MINI now runs. Dir `experiments/wrapup_stage1_plbomp_20261122`]** **Table 1 stage-1 row (0.841, 7 rejected) was timed with the old harness**, while every other row uses the official PolyBench-OMP harness. It propagates to "0.84× → parity" (contributions), "lifting by 20%" (§5.1), and "7 → 23" rejections (§5.1, limitations). | `sft_baseline_repro_20260803_224608/performance_results_benchmarks_BS1.json`: no `harness` field (old). foldin s0–s6 report `polybench:openmp:static,1:close`. | Re-evaluate the **existing** predictions (`eval_predictions_benchmarks_BS1.json`) under the official harness. No retraining or inference needed. The rejection count (7) won't change. | 1 relay eval |
| A2 | **[SUPERSEDED 2026-11-23 → curve rebuilt from the expert's own search (`explrZip_benchmarks.zip`, complete and in execution order for all 150 programs). Rule: the expert-selection rule of `extract_top_schedules.py` applied to the first M executions; the held schedule is the first in LOOPer's ranking that runs; timed policy keeps the untransformed program if slower. Re-timed in 3 relay rounds (`wrapup_fig2_expertrun_r{1,2,3}_plbomp`). At the end of the search the held schedule equals the expert for 150/150 → exactly 1.0. Curve (150): M=0 0.486, 5 0.558, 10 0.628, **20 0.831**, 30 0.894, 40 0.935, 50 0.968, **57 0.988**, 100 0.996, end 1.000; first M reaching 0.98 = 51, 0.99 = 62. Scripts in `wrapup/fig2_expertrun/`.]** Previous note: [DONE 2026-11-22: measured curve in `wrapup/fig2_execguided/execguided_measured_curve.csv`, scorer `score_execguided.py`; 807/864 timings OK. Over 150 programs, falling back to LOOPer's previous runnable best when its held schedule can't run (same rule as the expert): M=0 0.486, 5 0.585, 10 0.651, **20 0.783**, 30 0.847, 40 0.926, 57 0.958, **100 0.952**, plateau ≈0.95 (end 0.950). With failures scored at t0: 20 0.771, 100 0.911, end 0.89. Paper: "0.76 after twenty, ~100 to reach 0.98" → measured: 0.78 after twenty, levels off at ≈0.95 by ~40–60 executions and never reaches 1.0. The instrumented runs are a separate run of LOOPer's search, so the endpoint is not the expert. Executions: mean 66 over the 134 runs (median 52) or ≈58–60 over 150 counting no-run programs as 0. The paper's 57 is roughly the latter; pick one definition.]** **Fig 2 execution-guided curve is interpolated** (best-so-far between measured points). | Fig 2 brief; `looper_timing/analyze_looper_exec_corrected.py`. The interpolation assumed the instrumented search ends exactly at the expert's schedule. It does not: the instrumented runs are a separate execution of LOOPer's search, and only 6/134 end at the expert's schedule. | **SUBMITTED 2026-11-22** (relay `15e95b0c`): 730 best-so-far schedules from 134 runs, in `experiments/looper_exec_bestsofar_plbomp_20261122` (builder: `wrapup/fig2_execguided/build_execguided_retime.py`). The measured curve's endpoint may not be exactly 1.0; check after the results arrive. | Cluster batch |
| A3 | **gemver and gramschmidt changed after the model's PolyBench inputs were built (only these two, confirmed 2026-11-23).** Source comparison of `generated_benchmarks.zip` / `explrZip_benchmarks.zip` (old) vs `cppsZip_benchmarksPlBH.zip` (executed): 28 of 30 kernels are identical. **gramschmidt:** the shared scalar `nrm` was replaced by accumulation into R(k,k) (`R_diag_init` / `R_diag_acc`); the comment says the old version diverged from PolyBench. **gemver:** a one-line buffer fix, `w_inp.store_in(&b_z)` → `&b_w`. **RETRACTED (2026-11-23):** "60 programs / 12 kernels stale" and the ×0.979 effect (1.008 → 0.987). The 10 extra kernels were an artifact of my extraction: the model input uses `simplified_expression_representation`, computed by the Tiramisu build at extraction time, and the local build orders operands differently (e.g. jacobi1d `(a+b)+c` vs `a+(b+c)`). That run therefore also measured the model's sensitivity to operand order, not a benchmark change. Side finding for the handoff: that sensitivity was up to −6% on one seed. | Source diffs; old vs local annotations. In progress: local extraction on the OLD sources, to calibrate the tool artifact (same tool on both sides). | **Author decision (2026-11-23):** original representation for 140 programs; new local annotations only for gemver + gramschmidt (`wrapup/rebuild_repr/v3/`, mapping updated for gramschmidt). **Effect (CPU picks old vs v3, timed by relay `6d883606`, applied to the paper's 150-program numbers):** SOLO@0 factor ×1.0033 (per seed +0.44 / +0.48 / +0.83 / +0.29 / −0.20 / −0.12 / +0.60%) → **1.008 → 1.011**; rejected 23.1 → **20.1** (all 3 gramschmidt failures per seed gone). Stage 1: ×1.0118 → **0.843 → 0.853**; rejected 8 → **6**. Other 135 programs: picks identical. Per program (s0): gemver LARGE 0.57 → 1.14, MEDIUM 0.90 → 0.41, SMALL 0.90 → 0.72; gramschmidt XLARGE 0.21 → 0.36, LARGE 0.40 → 0.50, MEDIUM 0.77 → 1.00. | Final numbers: either GPU re-predict the 10 programs (to match the original setup) or accept CPU picks for them. Then propagate to the beam-30 frontier (SOLO@M, Fig 4). | small |
| A4 | **Pluto per-kernel count**: the text says "Pluto on 8"; the data says 7 (with 5 ties under the ±5% band). | `fig5_data.csv`: 18 / 5 tie / 7. | Text fix: "…and Pluto on 7". | Text |
| A5 | **Cost-model LOOPer 0.710 (Table 1, §5.1)** uses **hard-coded, non-official deriche times** for LOOPer (`make_fig1.py: DERICHE`). The official eval measured LOOPer on all 150 programs (`looper_timing/results_official/looper_model_150_summary.csv`): **0.7213**, 12 failed picks. The deriche ratios differ a lot (official 1.23 / 0.71 / 0.93 / 0.80 / 1.09 vs hard-coded 0.53 / 0.21 / 0.84 / 0.78 / 0.90). | Same file. | RECOMPUTE: Table 1 → 0.721. Re-derive 1.42×, 72 / 27 / 51, 72 >5% slower, 45 slow picks, and the symmetric 0.755 / 1.37× on the official 150. | Script |


**deriche convention (author, 2026-11-22):** SOLO cannot build deriche's representation, so SOLO **always deploys
the untransformed program on all 5 deriche sizes, at every budget M** (scored at t0). Apply this everywhere,
including the Fig 2 SOLO@M curve, which is currently on 145. LOOPer (cost model and execution-guided) uses its
official measurements on deriche. Every PolyBench number is then over 150.

### A3 follow-up: beam-30 frontier with v3 inputs (DONE 2026-11-23)
CPU re-decodes for 5 seeds × 13 widths; only the 10 gemver/gramschmidt programs replaced, timed by relay `c969e8cf`
(514/574 run). Assembled copies are in `wrapup/frontier_v3/dirs/s*`; script `assemble_and_analyze.py`; curve
`solo_at_M_v3_150.csv`. Definition unchanged (FilterM on the beam-30 list; keep the untransformed program if
every timed candidate is slower); now over **150 programs** with deriche untransformed.

| | paper (145) | paper data, 150 | **v3, 150** |
|---|---|---|---|
| SOLO@1 | 1.042 | 1.039 | **1.042** |
| SOLO@2 | 1.089 | 1.085 | **1.085** |
| SOLO@5 | 1.137 | 1.130 | **1.131** |
| SOLO@10 | 1.173 | 1.166 | **1.167** |
| SOLO@20 | 1.217 | 1.208 | **1.211** |

Text: abstract/intro "SOLO@5 1.14×" → **1.13×**; §5.3 "1.09 / 1.14 / 1.22" → **1.09 / 1.13 / 1.21**. The shift comes almost
entirely from adding deriche (150); the v3 inputs change it by ≤0.3%.
Fig 4 (v3): best-of-K runnable 85.1 → **87.1%** (K=1), 89.7 → 91.2 (2), 92.3 → 93.6 (3); K≥5 unchanged
(95.3 / 97.1 / 97.7 / 99.1 / 99.7). K=1 inapplicable 2.13% → **0.13%**, because the 3 gramschmidt failures are gone.
Per schedule (beam-30): 72.0 / 17.8 / 6.9 / 3.3 → **72.7 / 18.2 / 5.8 / 3.3** (runnable / illegal / inapplicable / malformed).
§5.5 text: "20 illegal / 3 inapplicable" → ≈20 / ≈0; "85% → 95% → 99.7%" → **87% → 95% → 99.7%**; "72/18/7/3" → **73/18/6/3**.

## B. Secondary numbers: cheap text fixes, no runs

| # | Paper text | Finding | Proposed fix |
|---|---|---|---|
| B1 | Reranker "falls to 0.88 on PolyBench against 1.01" | Source: `old_experiments_copied/reranker_experiments/rerank_eval_b2_bench_lam00` (λ=0: runtime head only). 0.8789 is the **legacy** invalid-or-slower metric and old harness. 1.01 is the invalid-only metric. Under invalid-only, the reranker is **0.834**. (λ=0.3 / 0.5 bring rejections down from 29 to 12 / 11, matching "its legality head transfers", but lower the geomean further, to 0.76 / 0.72.) Synthetic "+3%": λ=0 gives 1.009 (legacy). | Make the metric consistent: "falls to 0.83 … against 1.01". The conclusion gets stronger. |
| B2 | Offline variant: "0.92 on PolyBench with 13 rejected" | Source: `old_experiments_copied/ablation_offline_only/tr_s0–s2` (offline target refresh = clone P_K weighted by q and opportunity, matching §4.4). Legacy metric: 0.906 / 0.923 / 0.931 (mean 0.920), rejected 15 / 13 / 14. **Invalid-only: 0.886 / 0.904 / 0.905 (mean 0.898)**. Old harness. | "reaches 0.90 on PolyBench with 14 rejected" (invalid-only, 3-seed mean). |
| B3 | Table 2 row "offline variant −4.6% / +57%" | **Not found.** `tr_s0–s2` were never evaluated on the synthetic set. The other offline runs don't match: `lw_*` (offline TR + listwise) give −14%; `ablat_offline` is the separate "main recipe on offline pool" row (−6.3%, verified); `rw_stage1_*` give −3.3 to −4.1%. Two on-policy calibration runs coincidentally hit −4.6% / −3.3%, so it may be a mislabel. | **DONE 2026-12-02:** rerun with the new TiraLib (synthetic programs use the old timing method; same cache). Relay `47535379` / `8e15077f` / `04adf7fc`. s0 0.8755 / 93, s1 0.8794 / 88, s2 0.8764 / 89 → **0.8771 ± 0.0020, 90.0 rejected → −6.0% / −11%** vs the main recipe. Earlier: **BLOCKED 2026-11-22:** all 3 relay jobs failed at the server link step: the old cluster TiraLib (`/scratch/mm12191/Tiralib7`, used by every Table 2 synthetic row) links `-lTiraLibCPP`, which is no longer in `/scratch/mm12191/tiramisu_merge_attempt_typecast/install/lib`. Predictions are ready; resubmit once the library is restored. Scoring is validated: an independent re-score of `ablat_offline_s0` reproduces its report exactly (0.8741 / 190; glitch guard required). Earlier note: **Running (author: evaluate).** `experiments/wrapup_tr_perfSet_s{0,1,2}`: CPU fp32 inference (no GPU in session; CPU vs original GPU agree on 131/145 PolyBench top-1). Relay `c73b80bf` / `2f74114d` / `6fa7165c`, same old-TiraLib config as the other Table 2 synthetic rows. |
| B4 | Rounds "+5%, 5%, 3% synthetic, PolyBench within seed noise" | Source: `old_experiments_copied/self_improve_rounds`, chain r2_fromCalib → r3_fromR2 → r4_fromR3. Synthetic invalid-only means 0.986 → 1.031 → 1.064 (+4.6% and +3.3% for rounds 3 and 4, matching "5%, 3%"; round 2's +5% implies a round-1 base of ≈0.94, which is plausible but wasn't checked). PolyBench (old harness) 0.93 → 1.00 → 1.01. | **OK.** Leave as is. |
| B5 | SOLO@20 cost: "~3 min" | Fig 3 brief: @20 executes 15.7 candidates on average, not 20. | Check that the text doesn't say "20 runs"; otherwise OK. |
| B6 | Cost-model LOOPer "0/150 rejected" | 12 of its picks fail to run under TiraLib and score at t0. "Never rejected by the legality check" is still true. | Leave as is. |

## C. Verified OK (no action)

- **Expert** (topScheds PlB-OMP). Sanity check passed: of the 62 empty experts, 15 had no LOOPer improvement at all, 18 had only ≤1.00× LOOPer schedules, and 29 had picks that are slower than t0 when re-timed. No lost wins.
- **SOLO@0** 1.008 ± 0.015 / 23 (foldin s0–s6, official harness, invalid-only). Derived §5.1 numbers (median, 35 / 74 / 41, 1.051, 1.42×, 72 / 27 / 51, symmetric 0.755 / 1.032 / 1.37×) come from the same data. Recompute only if A3 is done.
- **Cost-model LOOPer** 0.710; correlation / 2mm / trmm worst cases.
- **Second machine (§5.2)**: updated `CPU_TRANSFER_REPORT.md` gives ours vs native **0.892** (→ 0.89 ✓) and transferred / native = 1.95 / 2.26 = **0.863** (→ 0.86 ✓).
- **Pluto / gcc / Pearl**: authoritative per author. SOLO-side values (2.58, 2.47, 1.38 vs …) come from foldin.
- **Table 2** synthetic deltas (except B3): verified exactly against `ablation_results_invalid_only.md`.
- **Signal-source controls** (−1.5 / +2.5 / +11.6%), **DPO** (48%, −5.1%), **seed noise** (0.4%).
- **Cost numbers**: 61 ms, 56–67 ms, 14 s, ~90 checks / ~60 evals, 57 executions, 15 min, 4h+. These are measured search costs; the harness used for timing schedules doesn't affect them.
- **§5.5 feasibility** (20 / 3 / 0, 72 / 18 / 7 / 3%, 85 → 99.7%). Note that gramschmidt's 3 failures per seed are counted as "inapplicable", so A3 would move this split slightly.

## D. Accepted as is (not worth the time)

- **5 vs 7 seeds** in Figs 1, 4 and 5 (2.58 vs 2.65 is campaign noise). At most a caption mention.
- **Fig 2 SOLO@M curve**: keep the 5-seed frontier data and the timed-candidate rule, but move to 150 with the deriche convention (recompute, no runs).
- **500-epoch cost model (0.91×, 1.11×)**: no source found; low value. Keep unless the author knows where it lives.

---

## Proposed run package (small)
1. A1: re-evaluate the stage-1 predictions under the official harness (1 relay job).
2. A2: re-time the ~520 execution-guided best-so-far schedules (cluster batch).
3. A3: only if the author confirms the scope: rebuild gramschmidt's inputs, re-predict for 7 seeds, re-evaluate.
4. B3: only if option (a): evaluate `tr_s0–s2` on perfSet2k.

Everything else is text edits, tracked later in `CAMERA_READY_CHANGES.md`.
