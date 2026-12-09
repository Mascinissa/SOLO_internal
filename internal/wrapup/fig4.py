#!/usr/bin/env python3
"""Fig 4 data + §5.5 numbers. Usage: python fig4.py {paper|final}
Classification (reconstructed; reproduces the published Fig 4 exactly on the paper data): see frontier_v3/fig4_classify.py.
- per program, best outcome among the beam-K decode (5-seed frontier), 150 programs (deriche counts as runnable);
- per schedule, all beam-30 candidates (145 programs, deriche excluded);
- K=1 split of SOLO@0's rejections on the 7 Table-1 seeds."""
import collections, csv, json, os, sys, statistics as st
sys.path.insert(0, "/workspace/wrapup/frontier_v3")
from fig4_classify import classify, ORDER
from sources import *
ver = sys.argv[1]
KS = [1, 2, 3, 5, 10, 15, 20, 30]
byK = {K: collections.Counter() for K in KS}; per = collections.Counter()
for D in FRONTIER[ver]:
    for K in KS:
        m = json.load(open(f"{D}/beam_meta_benchmarks_BS{K}.json")); r = json.load(open(f"{D}/performance_results_benchmarks_BS{K}.json"))
        for p in m:
            cls = [classify(b["schedule"], r.get(p, {}).get(b["schedule"])) for b in m[p]["beams"]]
            byK[K][min(cls, key=lambda c: ORDER.index(c) if c in ORDER else 9)] += 1
            if K == 30: per.update(cls)
        byK[K]["runnable"] += len(DERICHE)
n = len(FRONTIER[ver])
rows = [(K, *[round(100 * byK[K][c] / (150 * n), 2) for c in ORDER]) for K in KS]
tp = sum(per[c] for c in ORDER); prow = ("beam30_per_schedule", *[round(100 * per[c] / tp, 2) for c in ORDER])
# K=1 split over the 7 Table-1 seeds (final: the 10 gemver/gramschmidt programs from the v3 timing run)
split = collections.Counter()
v3 = json.load(open(f"{E}/wrapup_reprfix_retime_plbomp_20261123/performance_results_benchmarks_BS15.json"))
picks = json.load(open("/workspace/wrapup/rebuild_repr/picks_old_vs_new.json"))
for s, d in FOLDIN.items():
    res = json.load(open(f"{d}/performance_results_benchmarks_BS1.json"))
    for p in PROGRAMS:
        if p in DERICHE: continue
        if ver == "final" and p in TEN:
            sc = picks[p][f"foldin_{s}_new"]; c = classify(sc, v3[p].get(sc))
        else:
            sc, x = next(iter(res[p].items())); c = classify(sc, x)
        if c != "runnable": split[c] += 1
os.makedirs(f"out/{ver}", exist_ok=True)
with open(f"out/{ver}/fig4_data_extended.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["K", "runnable", "illegal", "semantically_invalid", "syntactically_invalid"]); w.writerows(rows)
with open(f"out/{ver}/fig4_perschedule_beam30.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["scope", "runnable", "illegal", "semantically_invalid", "syntactically_invalid"]); w.writerow(prow)
for r in rows: print(r)
print(prow)
print("SOLO@0 K=1 split (7-seed mean per 150):", {c: round(split[c] / 7, 1) for c in ORDER[1:]})
