# Camera-ready changes (final numbers)

All edits to `SOLO_paper.tex`, applied together. Every number below is produced by `wrapup/final_pass/run_all.sh final`
(outputs in `wrapup/final_pass/out/final/`). `run_all.sh paper` reproduces the submitted paper's values exactly; the
only exceptions are the ones explained in the "why" column. Evidence and history: `NUMBERS_LEDGER.md`.

Conventions behind every PolyBench number:
- **150 programs.** SOLO cannot represent deriche, so it deploys the untransformed program on deriche's 5 sizes at
  every budget.
- **Timing:** official PolyBench-OMP harness (trimmed mean of 5 runs).
- **Single-shot scoring (SOLO@0, cost-model top-1):** fallback on rejected picks only.
- **Timed policies (SOLO@M, both LOOPer curves):** keep the untransformed program when every timed candidate is
  slower.
- **gemver and gramschmidt:** model inputs rebuilt from the executed sources; CPU picks for their 10 programs.
- **Seeds:** 7 for Table 1, §5.1, Figs 1 and 5; 5 for Figs 2–4 (only 5 seeds have the beam-30 lists).

## Text

| Where | Submitted | Camera-ready | Why |
|---|---|---|---|
| Abstract, intro, conclusion: SOLO@0 vs expert | 1.01× | 1.01× (1.011) | unchanged |
| Abstract, intro: SOLO@5 | 1.14× | **1.13×** (1.131) | 150 programs (deriche included) |
| Contributions: stage 1 | 0.84× | **0.85×** (0.853) | official harness; gemver/gramschmidt inputs |
| Table 1: SOLO@0 | 1.008 ± 0.015, 23/150 | **1.011 ± 0.013, 20/150** | gemver/gramschmidt inputs |
| Table 1: stage 1 only | 0.841, 7/150 | **0.853, 6/150** | official harness; gemver/gramschmidt inputs |
| Table 1: cost-model LOOPer | 0.710, 0/150 | **0.721**, 0/150 | official deriche measurements |
| §5.1: SOLO@0 median | 1.000 | 1.000 | unchanged |
| §5.1: matches or beats expert on 109 (35 faster, 74 ties), falls short on 41 | 109 / 35 / 74 / 41 | **110 / 36 / 74 / 40** | |
| §5.1: legal-only geomean | 1.051 | **1.032** | gramschmidt picks now apply; some are slow |
| §5.1: "the 23 rejected predictions" | 23 | **20** | |
| §5.1: stage 1 "reaches only 0.841×, at the same median of 1.000×" | 0.841, 1.000 | **0.853, median 0.996** (suggest "a median near 1.0") | |
| §5.1: "With only 7 rejected predictions" | 7 | **6** | |
| §5.1: "raising the number of rejected predictions from 7 to 23 and lifting the geometric mean by 20%" | 7 → 23, 20% | **6 → 20, 19%** (1.011 / 0.853 = 1.185) | |
| §5.1: cost-model LOOPer | 0.710× | **0.721×** | |
| §5.1: SOLO@0 vs LOOPer per program | 1.42×; 72 to 27, 51 ties | **1.40×; 69 to 30, 51 ties** | |
| §5.1: LOOPer >5% slower than expert | 72 of 150 | **70 of 150** | |
| §5.1: LOOPer legal picks slower than untransformed | 45 | **43** | |
| §5.1: LOOPer worst cases | correlation 0.12, 2mm 0.28, trmm 0.35 | unchanged | |
| §5.1: symmetric rule | LOOPer 0.755 vs SOLO 1.032; gap 1.42 → 1.37 | **0.757 vs 1.037; gap 1.40 → 1.37** | |
| §5.1: 500-epoch cost model sentence | "a cost model trained five times longer … 0.91× … 1.11× faster" | **removed** (advisor) | §4 setup now states the cost model used (100 epochs on LOOPerSet-Ext, about 16 hours) and that it reaches 0.72× of execution-guided search, close to the 0.75× LOOPer reports |
| §5.1: 3mm | 3.12×, up to 7.3× | **3.15×**, up to 7.3× | 7 seeds |
| §5.1: adi | 0.30×; MINI 1.7×; expert 6–12× faster at the 3 largest sizes | unchanged | |
| §5.2 Pluto: over gcc -O3, SOLO@0 / expert / Pluto | 2.58 / 2.57 / 2.05 | **2.59** / 2.57 / 2.05 | 7 seeds; gemver/gramschmidt inputs |
| §5.2 Pluto: per kernel | SOLO faster on 18, Pluto on 8 | **SOLO faster on 19, Pluto on 6** (5 within ±5%) | "8" was not reproducible (data: 7); then the data changed |
| §5.2 Pluto: two largest sizes | LOOPer 0.48× / 0.36× of Pluto; SOLO 1.18× / 0.91× of LOOPer | LOOPer 0.48× / 0.36×; **SOLO 1.20× / 0.95×** | |
| §5.2 Pearl: SOLO@0 over gcc on Pearl's 17 kernels / all 30 | 2.47× / 2.58× | **2.45× / 2.59×** | 17 kernels = the rectangular ones; Pearl's 1.76× / 1.38× unchanged |
| §5.2 second machine | 0.89× / 0.86× | unchanged | matches the updated report |
| §5.3: SOLO@M at 2 / 5 / 20 | 1.09 / 1.14 / 1.22 | **1.09 / 1.13 / 1.21** | |
| §5.3: cost-model curve | 0.71 → 0.91 at M=20 | **0.72 → 0.91** | |
| §5.3: execution-guided curve | "0.76 after twenty executions and needs about a hundred to reach 0.98, … the average of 57 executions" | **"0.83 after twenty executions and needs about fifty to reach 0.98, … the average of about 60 executions"** | measured from the expert's own search; the curve ends at exactly 1.0, so "reaches 1.0 only when the search runs to completion" stays |
| §5.4: execution-guided search cost | "57 executions and 15 minutes per program on average … up to 4h+" | **"about 60 executions and 16 minutes per program on average"** (15.8 min, 149 runs); 4h+ unchanged (4.2 h) | |
| §5.4: 61 ms, 31 ms, 56–67 ms, 14 s, ~90 checks / ~60 evals, SOLO@5 ~1 min, SOLO@20 ~3 min | — | unchanged | cost measurements are unaffected |
| §5.5: K=1 split of the rejections | 20 illegal / 3 inapplicable / 0 malformed | **20 / 0 / 0** | the 3 inapplicable were gramschmidt |
| §5.5: best-of-K runnable | 85% → 95% → 99.7% | **87% → 95% → 99.7%** | |
| §5.5: per-schedule beam-30 | 72 / 18 / 7 / 3% | **73 / 18 / 6 / 3%** | |
| §5.6: reranker | 0.88 vs 1.01 | **0.83** vs 1.01 | same metric as 1.01 |
| §5.6: offline variant on PolyBench | 0.92, 13 rejected | **0.90, 14 rejected** | same metric |
| Table 2: offline-variant row | −4.6% / +57% | **−6.0% / −11%** | `tr_s0–s2` (§4.4 recipe, verified); the old row matched no run |
| §5.6: paragraph on the two offline rows | "… loses only 4.6% … a usable tier" | **needs rewording (author):** the offline variant loses about as much speed as the main recipe on the offline pool (−6.0% vs −6.3%) but keeps legality (−11% rejections vs +85%) | |
| §7 limitations: "23 of 150"; "from 7 under cloning alone" | 23; 7 | **20; 6** | |

## Figures (regenerated in `wrapup/final_pass/out/final/figs/`, file names as in `assets/`)

| Figure | Change |
|---|---|
| Fig 1 `fig1_per_benchmark_speedup_perkernel.pdf` | 7 seeds; gemver/gramschmidt inputs; official LOOPer deriche |
| Fig 2 `fig2_speedup_vs_executions.pdf` | 150 programs; SOLO@M with gemver/gramschmidt inputs; execution-guided curve measured from the expert's own search |
| Fig 3 `fig3_pareto_2.pdf` | 150 programs; SOLO@0 from Table 1's 7 seeds; full-search cost 15.8 min; expert line from data (was hard-coded) |
| Fig 4 `fig4_feasibility_extended_plus-1.pdf` | gemver/gramschmidt inputs |
| Fig 5 `fig5_pluto_comparison_perkernel.pdf` | 7 seeds; gemver/gramschmidt inputs |
| Captions, Figs 2–4 | mention 5 training seeds |

## Late edit (2026-12-10)
| Where | Before | After | Why |
|---|---|---|---|
| §5.7 (ablations and alternatives), reranker | "A learned reranker over the beam gains 3% on the synthetic set yet falls to 0.83 on PolyBench against 1.01 for the single model;" | "A learned reranker over the beam does not transfer: it falls to 0.83 on PolyBench against 1.01 for the single model;" | the +3% used the older invalid-or-slower metric; under the paper's invalid-only metric the reranker is 2-6% below the full recipe on the synthetic set. Backup: paper_edits/SOLO_paper.cameraready_before_reranker_fix.tex |
| §5.7, reranker on PolyBench | "it falls to $0.83$ on PolyBench" | "it falls to $0.86$ on PolyBench" | its picks re-timed under the official harness and scored like SOLO@0 (0.863, 28 rejected); 0.83 was old harness + expert time without the untransformed fallback |
| §5.7, offline variant on PolyBench | "It reaches $0.90$ on PolyBench with 14 rejected predictions" | "It reaches $0.89$ ..." (14 unchanged) | same re-timing (3 seeds: 0.888, 14.3 rejected over 150 programs; 0.905 on the 140 unchanged) |
| §5.7, offline variant on PolyBench (supersedes the row above) | "It reaches $0.89$ on PolyBench with 14 rejected predictions" | "It reaches $0.90$ on PolyBench with 12 rejected predictions" | gemver/gramschmidt re-predicted on the camera-ready inputs (CPU, like SOLO@0) and timed: 0.896, 12.3 rejected over 150 programs |
| §5.7, reranker on PolyBench (supersedes the row above) | "it falls to $0.86$ on PolyBench" | "it falls to $0.87$ on PolyBench" | gemver/gramschmidt re-predicted on the camera-ready inputs (stage-1 beam-25 on CPU + the rebuilt B2 reranker) and timed: 0.866, 26 rejected over 150 programs |
