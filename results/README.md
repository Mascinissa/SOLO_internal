# results/: frozen measurements behind the paper's numbers

Gzipped JSON, read by `paper/data.py`. Times are in milliseconds. A *measurement* is the evaluator's record for one
(program, schedule): `{"success": bool, "execution_times": [...], "harness": "polybench:openmp:static,1:close" | null,
"comment": str}`, or `null` if never measured. Score measurements only through `solo/evaluation/metrics.py`.

| File | Content |
|---|---|
| `polybench_baselines.json.gz` | per program: expert schedule and time, untransformed time `t0`, gcc -O3 and Pluto times, comp-name mapping |
| `solo0/seed{0..6}.json.gz` | SOLO@0 (beam-1) prediction + measurement per program, the 7 paper seeds (deriche absent: untransformed) |
| `stage1.json.gz` | the stage-1 (cloning-only) model's beam-1 predictions + measurements |
| `looper_costmodel_top30.json.gz` | cost-model-guided LOOPer: its 30 top-ranked schedules per program (real computation names), all measured |
| `frontier/seed{0..4}.json.gz` | SOLO decodes at widths 1-8,10,15,20,25,30 with rank, score and measurement of every candidate |
| `execguided_expert_search.json.gz` | the expert's own LOOPer search log (every execution, in order, with LOOPer's timing) + official timings of the schedules it would hold at each budget |
| `search_cost.json.gz` | instrumented LOOPer search times / executions per program; per-program wall-clock of the Fig 3 points |
| `synthetic_heldout/baselines.json.gz` | synthetic held-out set (2,133 programs): expert time and t0 per program |
| `synthetic_heldout/<row>.json.gz` | single-shot picks + measurements of every run behind Table 2 (`reference` = the 7 paper seeds, then one file per row) and the other §5.7 numbers (`signal_*`, `dpo`, `round2..4`, `reranker_lambda*`); `"seeds"` = one entry per run |
| `polybench_old_harness/` | the §5.7 PolyBench runs that were timed with the old harness (offline variant, reranker, rounds), with the baselines they were scored against (145 programs, expert time as listed); not comparable with `polybench_baselines.json.gz` |
| `polybench_retimed/` | the reranker (lambda 0) and offline-variant PolyBench picks re-timed under the official harness, gemver/gramschmidt re-predicted on the camera-ready inputs where available (the values the paper reports); score against `polybench_baselines.json.gz` |
| `second_machine.json` | §5.2 second machine (AMD EPYC 7742): summary values only (per-program measurements not available) |

Schedules are LM strings with comp-level names (`comp00.Unroll(L-1,8)+...`) except the cost-model list. Camera-ready
note: gemver and gramschmidt entries come from their rebuilt inputs (`"source"` field).
