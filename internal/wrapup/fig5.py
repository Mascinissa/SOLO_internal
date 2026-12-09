#!/usr/bin/env python3
"""Fig 5 data + §5.2 Pluto numbers. Usage: python fig5.py {paper|final} [n_seeds]
Speedup over gcc -O3; SOLO bar = mean over seeds of the per-group geomean; Pluto and the expert are single runs."""
import csv, os, sys, statistics as st
from sources import *
ver = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else (5 if ver == "paper" else 7)
S = solo0(ver, tuple(f"s{i}" for i in range(n)))
RS = {s: {p: GCC[p] / t for p, (t, r) in S[s].items()} for s in S}
PL = {p: GCC[p] / PLUTO[p] for p in PROGRAMS}; EX = {p: GCC[p] / EXPERT[p] for p in PROGRAMS}
groups = [("kernel", k, [p for p in PROGRAMS if kernel(p) == k]) for k in sorted({kernel(p) for p in PROGRAMS})] + \
         [("size", z, [p for p in PROGRAMS if size(p) == z]) for z in SIZES]
rows = [(pn, g, round(st.mean(geomean(RS[s][p] for p in ps) for s in RS), 4), round(geomean(PL[p] for p in ps), 4), len(ps)) for pn, g, ps in groups]
kern = sorted([r for r in rows if r[0] == "kernel"], key=lambda r: -r[2])
os.makedirs(f"out/{ver}", exist_ok=True)
with open(f"out/{ver}/fig5_data.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["panel", "group", "SOLO@0_geomean", "Pluto_geomean", "n"]); w.writerows(kern + [r for r in rows if r[0] == "size"])
solo_all = st.mean(geomean(RS[s].values()) for s in RS)
print(f"over gcc: SOLO@0 {solo_all:.3f}  expert {geomean(EX.values()):.3f}  Pluto {geomean(PL.values()):.3f}")
kw = [r[2] / r[3] for r in kern]
print("per kernel SOLO faster / tie (±5%) / Pluto faster:", wtl(kw), "| without tie band:", (sum(x > 1 for x in kw), sum(x < 1 for x in kw)))
for z in ("LARGE", "XLARGE"):
    ps = [p for p in PROGRAMS if size(p) == z]
    print(f"{z}: expert/Pluto {geomean(EX[p] for p in ps) / geomean(PL[p] for p in ps):.2f}   SOLO@0/expert {st.mean(geomean(RS[s][p] for p in ps) for s in RS) / geomean(EX[p] for p in ps):.2f}")
