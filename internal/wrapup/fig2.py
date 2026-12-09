#!/usr/bin/env python3
"""Fig 2 data: speedup vs number of executions M (0..20). Usage: python fig2.py {paper|final}
- SOLO@M: M=0 is the Table 1 SOLO@0 (7 seeds, untimed); M>=1 FilterM on the 5-seed beam-30 frontier (timed policy).
- cost-model LOOPer: M=0 top-1 untimed; M>=1 time its top-M ranked schedules, deploy the fastest (timed policy).
- execution-guided LOOPer: the expert's own search stopped after M executions (final only; the paper's curve was an
  interpolation, kept here only for the reproduction check)."""
import csv, os, sys, statistics as st
from sources import *
ver = sys.argv[1]
MS = [0, 1, 2, 3, 4, 5, 7, 10, 15, 20]
S0 = solo0(ver); g0 = [geomean(vs_expert({p: t for p, (t, r) in S0[s].items()}).values()) for s in S0]
lt1 = geomean(vs_expert({p: t for p, (t, r) in looper_top1(ver).items()}).values())
if ver == "final":
    EG = {int(r["M"]): float(r["execguided_geomean_150"]) for r in csv.DictReader(open("/workspace/wrapup/fig2_expertrun/execguided_expertrun_curve_150.csv"))}
else:
    EG = {int(r["M"]): float(r["execguided_geomean"]) for r in csv.DictReader(open("/workspace/paper_figures/fig2_speedup_vs_executions/fig2_data.csv"))}
rows = []
for M in MS:
    if M == 0:
        sm, sd = seed_stats(g0); lo = lt1
    else:
        gs = [geomean(vs_expert(d).values()) for d in solo_at_M(ver, M).values()]
        sm, sd = seed_stats(gs); lo = geomean(vs_expert(looper_best_of(M)).values())
    rows.append((M, round(sm, 4), round(sd, 4), round(lo, 4), round(EG[M], 4)))
os.makedirs(f"out/{ver}", exist_ok=True)
with open(f"out/{ver}/fig2_data.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["M", "solo_geomean", "solo_std", "looper_geomean", "execguided_geomean"]); w.writerows(rows)
for r in rows: print(r)
