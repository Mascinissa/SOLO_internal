#!/usr/bin/env python3
"""Regenerate every PolyBench number and figure-data file of the paper from the frozen results bundle.

    python paper/make_all.py            # writes paper/out/{numbers.json, fig1_data.csv, ..., fig5_data.csv}
    bash paper/plots/plot_all.sh        # renders the five figures from those CSVs

Seeds: Table 1, §5.2, Figs 1 and 5 use the 7 SOLO@0 seeds; Figs 2-4 use the 5 seeds with beam-30 decodes."""
import collections, csv, json, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.data import *
from solo.evaluation.metrics import geomean, win_tie_loss, seed_mean_std, usable_time

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(OUT, exist_ok=True)
T = lambda d: {p: d[p][0] for p in PROGRAMS}
vs_expert = lambda times: {p: EXPERT[p] / times[p] for p in PROGRAMS}
vs_gcc = lambda times: geomean(GCC[p] / times[p] for p in PROGRAMS)
N = {}

def write_csv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)

# ------------------------------------------------ Table 1 + §5.2 (main results) ------------------------------------------------
S = solo0(); seeds = list(S); L = looper_top1(); S1 = stage1()
R = {s: vs_expert(T(S[s])) for s in seeds}; LR = vs_expert(T(L)); R1 = vs_expert(T(S1))
m = lambda f: st.mean(f(s) for s in seeds)
N["SOLO@0 geomean"], N["SOLO@0 pstd"] = seed_mean_std([geomean(R[s].values()) for s in seeds])
N["SOLO@0 rejected"] = m(lambda s: sum(r for _, r in S[s].values()))
N["SOLO@0 median"] = m(lambda s: st.median(R[s].values()))
N["SOLO@0 win/tie/loss vs expert"] = [round(st.mean(win_tie_loss(list(R[s].values()))[i] for s in seeds)) for i in range(3)]
N["SOLO@0 legal-only geomean"] = m(lambda s: geomean(R[s][p] for p in PROGRAMS if not S[s][p][1]))
N["SOLO@0 vs untransformed"] = m(lambda s: geomean(T0[p] / S[s][p][0] for p in PROGRAMS))
N["stage1 geomean"] = geomean(R1.values()); N["stage1 median"] = st.median(R1.values())
N["stage1 rejected"] = sum(r for _, r in S1.values())
N["lift SOLO@0 / stage1"] = N["SOLO@0 geomean"] / N["stage1 geomean"]
N["LOOPer top-1 geomean"] = geomean(LR.values()); N["LOOPer median"] = st.median(LR.values())
N["LOOPer win/tie/loss vs expert"] = list(win_tie_loss(list(LR.values())))
N["LOOPer legal picks slower than untransformed"] = sum(1 for p in PROGRAMS if not L[p][1] and L[p][0] > T0[p])
N["SOLO@0 / LOOPer"] = N["SOLO@0 geomean"] / N["LOOPer top-1 geomean"]
N["head-to-head SOLO better/tie/LOOPer better"] = [round(st.mean(win_tie_loss([L[p][0] / S[s][p][0] for p in PROGRAMS])[i] for s in seeds)) for i in range(3)]
sym = lambda t, p: min(t, T0[p])
N["symmetric SOLO@0"] = m(lambda s: geomean(EXPERT[p] / sym(S[s][p][0], p) for p in PROGRAMS))
N["symmetric LOOPer"] = geomean(EXPERT[p] / sym(L[p][0], p) for p in PROGRAMS)
N["symmetric ratio"] = N["symmetric SOLO@0"] / N["symmetric LOOPer"]
kk = collections.defaultdict(list)
for p in PROGRAMS: kk[kernel(p)].append(LR[p])
N["LOOPer worst kernels"] = sorted(((k, round(geomean(v), 3)) for k, v in kk.items()), key=lambda x: x[1])[:3]

# ------------------------------------------------ Fig 1 (+ §5.2 examples) ------------------------------------------------
groups = [("kernel", k, [p for p in PROGRAMS if kernel(p) == k]) for k in sorted({kernel(p) for p in PROGRAMS})] + \
         [("size", z, [p for p in PROGRAMS if size(p) == z]) for z in SIZES]
R5 = {s: vs_expert(d) for s, d in solo_at_M(5).items()}
rows = []
for pn, g, ps in groups:
    solo, lo = st.mean(geomean(R[s][p] for p in ps) for s in R), geomean(LR[p] for p in ps)
    rows.append((pn, g, round(solo, 4), round(st.mean(geomean(R5[s][p] for p in ps) for s in R5), 4), round(lo, 4), round(solo - lo, 4), len(ps)))
kern = sorted([r for r in rows if r[0] == "kernel"], key=lambda r: -r[2])
write_csv("fig1_data.csv", ["panel", "group", "SOLO@0_geomean", "SOLO@5_geomean", "model_guided_LOOPer_geomean", "solo_minus_looper", "n"],
          kern + [r for r in rows if r[0] == "size"])
N["Fig1 best kernel"], N["Fig1 worst kernel"] = kern[0][1:3], kern[-1][1:3]
N["3mm per size"] = {size(p): round(st.mean(R[s][p] for s in R), 2) for p in PROGRAMS if kernel(p) == "3mm"}
N["adi per size"] = {size(p): round(st.mean(R[s][p] for s in R), 2) for p in PROGRAMS if kernel(p) == "adi"}

# ------------------------------------------------ Fig 2 ------------------------------------------------
from paper.execguided import curve as execguided_curve
EG = execguided_curve()
rows = []
for M in [0, 1, 2, 3, 4, 5, 7, 10, 15, 20]:
    if M == 0: sm, sd = N["SOLO@0 geomean"], N["SOLO@0 pstd"]; lo = N["LOOPer top-1 geomean"]
    else:
        sm, sd = seed_mean_std([geomean(vs_expert(d).values()) for d in solo_at_M(M).values()])
        lo = geomean(vs_expert(looper_best_of(M)).values())
    rows.append((M, round(sm, 4), round(sd, 4), round(lo, 4), round(EG[M], 4)))
write_csv("fig2_data.csv", ["M", "solo_geomean", "solo_std", "looper_geomean", "execguided_geomean"], rows)
N["SOLO@M at 1/2/5/20"] = [r[1] for r in rows if r[0] in (1, 2, 5, 20)]
N["cost-model LOOPer top-M at 0/20"] = [rows[0][3], rows[-1][3]]
N["execution-guided at 20"] = EG[20]
N["execution-guided first M reaching 0.98"] = next(M for M, g in sorted(EG.items()) if g >= 0.98)

# ------------------------------------------------ Fig 3 ------------------------------------------------
cost = load("search_cost.json.gz"); wall = cost["per_program_wall_s"]
ex_runs = cost["looper_runs"]["execution"]
exec_wall = st.mean(r["search_time_ms"] / 1000 for r in ex_runs.values())
N["execution-guided search: mean min / max h / mean executions"] = [exec_wall / 60, max(r["search_time_ms"] for r in ex_runs.values()) / 3.6e6,
                                                                     st.mean(r["budget_totals"]["nb_executions"] for r in ex_runs.values() if r.get("budget_totals"))]
rows = [("SOLO", "@0", wall["SOLO @0"], st.mean(vs_gcc(T(S[s])) for s in seeds))]
rows += [("SOLO", f"@{M}", wall[f"SOLO @{M}"], st.mean(vs_gcc(d) for d in solo_at_M(M).values())) for M in (5, 20)]
rows += [("LOOPer", "top-1", wall["LOOPer top-1"], vs_gcc(T(L)))]
rows += [("LOOPer", f"top-{M}", wall[f"LOOPer top-{M}"], vs_gcc(looper_best_of(M))) for M in (5, 20)]
rows += [("exec", "full search", round(exec_wall, 1), vs_gcc(EXPERT))]
write_csv("fig3_data.csv", ["method", "label", "wall_s", "gcc_speedup"], [(a, b, c, round(d, 3)) for a, b, c, d in rows])

# ------------------------------------------------ Fig 4 + §5.6 (rejected schedules) ------------------------------------------------
from paper.feasibility import classify, ORDER
KS = [1, 2, 3, 5, 10, 15, 20, 30]
byK = {K: collections.Counter() for K in KS}; per = collections.Counter()
for i in range(5):
    for K in KS:
        F = frontier(i, K)
        for p in F:
            cls = [classify(c["schedule"], c["measurement"]) for c in F[p]]
            byK[K][min(cls, key=ORDER.index)] += 1
            if K == 30: per.update(cls)
        byK[K]["runnable"] += len(DERICHE)
write_csv("fig4_data_extended.csv", ["K", "runnable", "illegal", "semantically_invalid", "syntactically_invalid"],
          [(K, *[round(100 * byK[K][c] / (150 * 5), 2) for c in ORDER]) for K in KS])
tp = sum(per.values())
write_csv("fig4_perschedule_beam30.csv", ["scope", "runnable", "illegal", "semantically_invalid", "syntactically_invalid"],
          [("beam30_per_schedule", *[round(100 * per[c] / tp, 2) for c in ORDER])])
split = collections.Counter()
for i in range(7):
    rec = load(f"solo0/seed{i}.json.gz")["programs"]
    for p, x in rec.items():
        c = classify(x["schedule"], x["measurement"])
        if c != "runnable": split[c] += 1
N["SOLO@0 rejections by cause (7-seed mean)"] = {c: round(split[c] / 7, 1) for c in ORDER[1:]}

# ------------------------------------------------ Fig 5 + Pluto / Pearl ------------------------------------------------
RG = {s: {p: GCC[p] / S[s][p][0] for p in PROGRAMS} for s in seeds}
PL = {p: GCC[p] / PLUTO[p] for p in PROGRAMS}; EX = {p: GCC[p] / EXPERT[p] for p in PROGRAMS}
rows = [(pn, g, round(st.mean(geomean(RG[s][p] for p in ps) for s in RG), 4), round(geomean(PL[p] for p in ps), 4), len(ps)) for pn, g, ps in groups]
kern5 = sorted([r for r in rows if r[0] == "kernel"], key=lambda r: -r[2])
write_csv("fig5_data.csv", ["panel", "group", "SOLO@0_geomean", "Pluto_geomean", "n"], kern5 + [r for r in rows if r[0] == "size"])
N["over gcc: SOLO@0 / expert / Pluto"] = [st.mean(geomean(RG[s].values()) for s in RG), geomean(EX.values()), geomean(PL.values())]
N["per kernel SOLO faster / tie / Pluto faster"] = list(win_tie_loss([r[2] / r[3] for r in kern5]))
for z in ("LARGE", "XLARGE"):
    ps = [p for p in PROGRAMS if size(p) == z]
    N[f"{z}: expert/Pluto, SOLO@0/expert"] = [geomean(EX[p] for p in ps) / geomean(PL[p] for p in ps),
                                               st.mean(geomean(RG[s][p] for p in ps) for s in RG) / geomean(EX[p] for p in ps)]
PEARL_KERNELS = {"2mm", "3mm", "adi", "atax", "bicg", "deriche", "doitgen", "fdtd_2d", "floyd_warshall", "gemm", "gemver",
                 "gesummv", "heat3d", "jacobi1d", "jacobi2d", "mvt", "seidel2d"}   # rectangular iteration domains
N["Pearl kernels: SOLO@0 over gcc on the 17 / on all 30"] = [st.mean(geomean(RG[s][p] for p in PROGRAMS if kernel(p) in PEARL_KERNELS) for s in RG),
                                                             N["over gcc: SOLO@0 / expert / Pluto"][0]]

# ------------------------------------------------ Table 2 + §5.7 (ablations), §5.2 second machine ------------------------------------------------
from ablations import compute as ablation_numbers
N.update(ablation_numbers())
json.dump(N, open(os.path.join(OUT, "numbers.json"), "w"), indent=1, default=float)
for k, v in N.items(): print(f"{k:55s} {v if not isinstance(v, float) else round(v, 4)}")
