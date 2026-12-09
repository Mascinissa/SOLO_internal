#!/usr/bin/env python3
"""Fig 3 data: quality (geomean speedup over gcc -O3, 150 programs) vs wall-clock cost per program.
Usage: python fig3.py final
x (cost): unchanged measured costs from the cost study (SOLO@0 61 ms; SOLO@5/@20 and LOOPer top-M from
paper_figures/fig3_pareto) except the execution-guided search, recomputed from the run metadata (successful
attempt per program; looper_timing/results_full/runs_meta*.jsonl).
y: SOLO@0 = Table 1's 7 seeds; SOLO@M = 5-seed frontier FilterM; LOOPer top-1 untimed, top-M timed; full search = expert."""
import csv, glob, json, os, sys, statistics as st
from sources import *
ver = sys.argv[1] if len(sys.argv) > 1 else "final"
pub = {(r["method"], r["label"]): float(r["wall_s"]) for r in csv.DictReader(open("/workspace/paper_figures/fig3_pareto/fig3_data.csv"))}
vg = lambda times: geomean(GCC[p] / times[p] for p in PROGRAMS)
best = {}
for f in glob.glob("/workspace/verbose-enigma/looper_timing/results_full/runs_meta*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r.get("variant") == "execution" and r.get("search_time_ms") is not None: best[r["kernel"]] = r
exec_wall = st.mean(r["search_time_ms"] / 1000 for r in best.values())
S0 = solo0(ver)
rows = [("SOLO", "@0", pub[("SOLO", "@0")], st.mean(vg({p: S0[s][p][0] for p in PROGRAMS}) for s in S0))]
for M in (5, 20):
    rows.append(("SOLO", f"@{M}", pub[("SOLO", f"@{M}")], st.mean(vg(d) for d in solo_at_M(ver, M).values())))
rows.append(("LOOPer", "top-1", pub[("LOOPer", "top-1")], vg({p: t for p, (t, r) in looper_top1(ver).items()})))
for M in (5, 20):
    rows.append(("LOOPer", f"top-{M}", pub[("LOOPer", f"top-{M}")], vg(looper_best_of(M))))
rows.append(("exec", "full search", round(exec_wall, 1), vg(EXPERT)))
os.makedirs(f"out/{ver}", exist_ok=True)
with open(f"out/{ver}/fig3_data.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["method", "label", "wall_s", "gcc_speedup"])
    w.writerows((m, l, x, round(y, 3)) for m, l, x, y in rows)
for r in rows: print(r[0], r[1], r[2], round(r[3], 3))
print(f"execution-guided search: {len(best)} completed runs, mean {exec_wall/60:.1f} min")
