#!/usr/bin/env python3
"""Fig 1 data (per-kernel and per-size bars) + the §5.1 per-kernel examples.
Usage: python fig1.py {paper|final} [n_seeds]   (paper figure used 5 seeds; final uses 7)
Bar = mean over seeds of the per-group geomean vs expert (the paper's convention)."""
import csv, json, os, sys, statistics as st
from sources import *
ver = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else (5 if ver == "paper" else 7)
S = solo0(ver, tuple(f"s{i}" for i in range(n)))
SM5 = solo_at_M(ver, 5)
L = vs_expert({p: t for p, (t, r) in looper_top1(ver).items()})
RS = {s: vs_expert({p: t for p, (t, r) in S[s].items()}) for s in S}
R5 = {s: vs_expert(d) for s, d in SM5.items()}
groups = [("kernel", k, [p for p in PROGRAMS if kernel(p) == k]) for k in sorted({kernel(p) for p in PROGRAMS})] + \
         [("size", z, [p for p in PROGRAMS if size(p) == z]) for z in SIZES]
rows = []
for panel, g, ps in groups:
    solo = st.mean(geomean(RS[s][p] for p in ps) for s in RS)
    s5 = st.mean(geomean(R5[s][p] for p in ps) for s in R5)
    lo = geomean(L[p] for p in ps)
    rows.append((panel, g, round(solo, 4), round(s5, 4), round(lo, 4), round(solo - lo, 4), len(ps)))
kern = sorted([r for r in rows if r[0] == "kernel"], key=lambda r: -r[2]); size_rows = [r for r in rows if r[0] == "size"]
os.makedirs(f"out/{ver}", exist_ok=True)
with open(f"out/{ver}/fig1_data.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["panel", "group", "SOLO@0_geomean", "SOLO@5_geomean", "model_guided_LOOPer_geomean", "solo_minus_looper", "n"])
    w.writerows(kern + size_rows)
# §5.1 examples: per-size SOLO@0 vs expert for the best and worst kernels
per = lambda k: {size(p): round(st.mean(RS[s][p] for s in RS), 2) for p in PROGRAMS if kernel(p) == k}
ex = {"best kernel": kern[0][:3], "worst kernel": kern[-1][:3], "3mm per size": per("3mm"), "adi per size": per("adi"),
      "adi: seeds predicting empty, per size": {size(p): sum(1 for s in S if json.load(open(f"{FOLDIN[s]}/eval_predictions_benchmarks_BS1.json"))[p]["top_predictions"][0] == "") for p in PROGRAMS if kernel(p) == "adi"},
      "adi expert speedup over untransformed, per size": {size(p): round(T0[p] / EXPERT[p], 1) for p in PROGRAMS if kernel(p) == "adi"},
      "per-size SOLO@0 / LOOPer": {r[1]: (r[2], r[4]) for r in size_rows}}
json.dump(ex, open(f"out/{ver}/fig1_examples.json", "w"), indent=1)
for k, v in ex.items(): print(f"{k}: {v}")
