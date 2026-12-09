#!/usr/bin/env python3
"""Table 1 + §5.1 numbers. Usage: python table1_s51.py {paper|final}
7-seed counts are the mean over seeds of each per-seed count (the paper's convention), rounded."""
import json, os, sys, statistics as st
from sources import *
ver = sys.argv[1] if len(sys.argv) > 1 else "final"
S = solo0(ver); seeds = list(S); L = looper_top1(ver)
T = lambda d: {p: d[p][0] for p in PROGRAMS}
R = {s: vs_expert(T(S[s])) for s in seeds}; LR = vs_expert(T(L))
mean_seeds = lambda f: st.mean(f(s) for s in seeds)
out = {}
g = [geomean(R[s].values()) for s in seeds]
out["SOLO@0 geomean"], out["SOLO@0 pstd"] = seed_stats(g)
out["SOLO@0 rejected"] = mean_seeds(lambda s: sum(r for _, r in S[s].values()))
out["SOLO@0 median"] = mean_seeds(lambda s: st.median(R[s].values()))
out["SOLO@0 vs untransformed"] = mean_seeds(lambda s: summary(T(S[s]))["vs_t0"])
out["SOLO@0 vs gcc"] = mean_seeds(lambda s: summary(T(S[s]))["vs_gcc"])
w = [wtl(list(R[s].values())) for s in seeds]
out["SOLO@0 win/tie/loss vs expert"] = [round(st.mean(x[i] for x in w)) for i in range(3)]
out["SOLO@0 legal-only geomean"] = mean_seeds(lambda s: geomean(R[s][p] for p in PROGRAMS if not S[s][p][1]))
if ver == "final":
    S1 = stage1(ver); R1 = vs_expert(T(S1))
    out["stage1 geomean"] = geomean(R1.values()); out["stage1 median"] = st.median(R1.values())
    out["stage1 rejected"] = sum(r for _, r in S1.values())
    out["lift SOLO@0 / stage1"] = out["SOLO@0 geomean"] / out["stage1 geomean"]
out["LOOPer top-1 geomean"] = geomean(LR.values()); out["LOOPer median"] = st.median(LR.values())
out["LOOPer failed picks (scored at t0)"] = sum(r for _, r in L.values())
out["LOOPer win/tie/loss vs expert"] = list(wtl(list(LR.values())))
out["LOOPer >5% slower than expert"] = out["LOOPer win/tie/loss vs expert"][2]
out["LOOPer legal picks slower than untransformed"] = sum(1 for p in PROGRAMS if not L[p][1] and L[p][0] > T0[p])
out["LOOPer vs untransformed"] = summary(T(L))["vs_t0"]
out["SOLO@0 / LOOPer"] = out["SOLO@0 geomean"] / out["LOOPer top-1 geomean"]
h = [wtl([L[p][0] / S[s][p][0] for p in PROGRAMS]) for s in seeds]
out["head-to-head SOLO better/tie/LOOPer better"] = [round(st.mean(x[i] for x in h)) for i in range(3)]
sym = lambda t, p: min(t, T0[p])
out["symmetric SOLO@0"] = mean_seeds(lambda s: geomean(EXPERT[p] / sym(S[s][p][0], p) for p in PROGRAMS))
out["symmetric LOOPer"] = geomean(EXPERT[p] / sym(L[p][0], p) for p in PROGRAMS)
out["symmetric ratio"] = out["symmetric SOLO@0"] / out["symmetric LOOPer"]
kk = {}
for p in PROGRAMS: kk.setdefault(kernel(p), []).append(LR[p])
out["LOOPer worst kernels"] = sorted(((k, round(geomean(v), 3)) for k, v in kk.items()), key=lambda x: x[1])[:4]
os.makedirs(f"out/{ver}", exist_ok=True)
json.dump(out, open(f"out/{ver}/table1_s51.json", "w"), indent=1, default=float)
for k, v in out.items(): print(f"{k:45s} {round(v,4) if isinstance(v,float) else v}")
