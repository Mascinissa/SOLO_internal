#!/usr/bin/env python3
"""Measured execution-guided curve (Fig 2) from the expert's own search. See expertrun_common.py for the rule."""
import csv, glob, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from expertrun_common import *
T = {}
for f in glob.glob("/workspace/verbose-enigma/Arch1-SemTokens/experiments/wrapup_fig2_expertrun_r*_plbomp/performance_results_benchmarks_BS*.json"):
    for p, v in json.load(open(f)).items():
        for s, x in v.items():
            tt = x.get("execution_times")
            if x.get("success") and tt:
                r = sum(sorted(tt)[1:-1]) / (len(tt) - 2) if len(tt) >= 3 and (x.get("harness") or "").startswith("polybench") else min(tt)
                T[(p, s)] = r
            else:
                T.setdefault((p, s), None)
t0 = TS["initial_execution_times"]; EXP = {p: v[0] for p, v in TS["top_schedules_per_program"].items()}
progs = sorted(EXP); data = {p: load(p) for p in progs}; maxM = max(len(E) - 1 for _, E in data.values())

def held(p, M):
    init, E = data[p]
    for s in window(init, E, min(M, len(E) - 1)):
        if s == "": return "", t0[p]
        t = T.get((p, s))
        if t is None:
            assert (p, s) in T, ("untimed", p, s)
            continue                                        # can't run -> next in LOOPer's ranking
        return (s, t) if t <= t0[p] else ("", t0[p])        # timed: keep untransformed if slower
    return "", t0[p]

# end-of-search check against the expert list
mism = [(p, held(p, maxM)[0], EXP[p][0]) for p in progs if held(p, maxM)[0] != EXP[p][0]]
print("end of search: held schedule == expert schedule for", len(progs) - len(mism), "/", len(progs))
for m in mism[:10]: print("   mismatch", m)
curve = []
for M in range(0, maxM + 1):
    g = math.exp(sum(math.log(EXP[p][1] / held(p, M)[1]) for p in progs) / len(progs)); curve.append((M, g))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "execguided_expertrun_curve_150.csv"), "w") as f:
    w = csv.writer(f); w.writerow(["M", "execguided_geomean_150"]); w.writerows((M, round(g, 4)) for M, g in curve)
for M in (0, 1, 2, 3, 5, 10, 20, 30, 40, 50, 57, 60, 75, 100, 150, 200, 300, maxM):
    print(f"M={M:<4} {curve[M][1]:.4f}")
first = lambda x: next(M for M, g in curve if g >= x)
print("first M reaching 0.95:", first(0.95), " 0.98:", first(0.98), " 0.99:", first(0.99), " 1.0:", first(0.99995))
