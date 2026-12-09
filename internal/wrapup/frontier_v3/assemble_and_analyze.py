#!/usr/bin/env python3
"""Scaling frontier with v3 inputs: copy the paper's 5-seed frontier (all 13 widths) and replace only the 10
gemver/gramschmidt programs by the CPU re-decodes + their official-harness timings. Then recompute:
  - Fig 2 SOLO@M (FilterM on the beam-30 list; timed policy keeps the untransformed program if every timed
    candidate is slower = analyzer fallback "invalid-or-slower"), over 150 programs (deriche -> untransformed);
  - Fig 4 feasibility (per program best-of-K over 150 incl. deriche as runnable; per schedule beam-30 over 145).
Prints old (paper data, recomputed the same way) next to v3."""
import csv, glob, json, math, os, re, sys, statistics as st, collections
H = "/workspace/wrapup/frontier_v3"; A = "/workspace/verbose-enigma/Arch1-SemTokens"
sys.path.insert(0, f"{A}/scaling_frontier_experiment"); sys.path.insert(0, H)
import scaling_analyze_official as FA
from fig4_classify import classify, ORDER
TS = json.load(open("/workspace/verbose-enigma/data/topScheds_benchmarks_compMap_TlibRunLooperRank_PlB-OMP_autoSkewUnroll.json"))
V3MAP = json.load(open("/workspace/wrapup/rebuild_repr/v3/topScheds_benchmarks_PlB-OMP_v3mapping.json"))["mapping_dict"]
RES = json.load(open(f"{A}/experiments/wrapup_frontier_v3_retime_plbomp_20261123/performance_results_benchmarks_BS105.json"))
TEN = [f"function_{k}_{z}" for k in ("gemver", "gramschmidt") for z in ("MINI", "SMALL", "MEDIUM", "LARGE", "XLARGE")]
WIDTHS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30]
DER = {f"function_deriche_{z}": TS["top_schedules_per_program"][f"function_deriche_{z}"][0][1] / TS["initial_execution_times"][f"function_deriche_{z}"]
       for z in ("MINI", "SMALL", "MEDIUM", "LARGE", "XLARGE")}
real = lambda s, m: re.sub(r"\bcomp\d\d\b", lambda x: m[x.group(0)], s)

def assemble(s):
    src = glob.glob(f"{A}/experiments/scaling_frontier_l1_s{s}_*")[0]; out = f"{H}/dirs/s{s}"; os.makedirs(out, exist_ok=True)
    for B in WIDTHS:
        meta = json.load(open(f"{src}/beam_meta_benchmarks_BS{B}.json")); res = json.load(open(f"{src}/performance_results_benchmarks_BS{B}.json"))
        new = json.load(open(f"{H}/decode/s{s}/beam_meta_benchmarks_BS{B}.json"))
        for p in TEN:
            meta[p] = new[p]
            res[p] = {}
            for b in new[p]["beams"]:
                x = RES[p].get(real(b["schedule"], V3MAP[p]["new_name_to_orig_name"]))
                assert x is not None, (s, B, p, b["schedule"])
                res[p][b["schedule"]] = x
        json.dump(meta, open(f"{out}/beam_meta_benchmarks_BS{B}.json", "w")); json.dump(res, open(f"{out}/performance_results_benchmarks_BS{B}.json", "w"))
    return out

def solo_curve(D, Ms):
    FA.FALLBACK = "invalid-or-slower"
    m = FA.load_json(FA.meta_path(D, "benchmarks", 30)); progs = [p for p in m if m[p]["expert_time"] and m[p]["initial_time"]]
    E = {p: m[p]["expert_time"] for p in progs}; I = {p: m[p]["initial_time"] for p in progs}
    R = FA.ranked_records(D, "benchmarks", 30, progs, I)
    def bm(lst, M):
        ts = []
        for (r, s, lg, t) in lst:
            if lg and t is not None:
                ts.append(t)
                if len(ts) >= M: break
        return min(ts) if ts else None
    out = {}
    for M in Ms:
        g145 = FA.summarize({p: bm(R[p], M) for p in progs}, E, I)["ve"]
        # 150 programs: deriche always deploys the untransformed program (ratio = expert / initial)
        g150 = math.exp((len(progs) * math.log(g145) + sum(math.log(v) for v in DER.values())) / (len(progs) + len(DER)))
        out[M] = (g145, g150)
    return out, len(progs)

def fig4(D):
    byK = {}; per = collections.Counter()
    for K in (1, 2, 3, 5, 10, 15, 20, 30):
        m = json.load(open(f"{D}/beam_meta_benchmarks_BS{K}.json")); r = json.load(open(f"{D}/performance_results_benchmarks_BS{K}.json"))
        c = collections.Counter()
        for p in m:
            cls = [classify(b["schedule"], r.get(p, {}).get(b["schedule"])) for b in m[p]["beams"]]
            c[min(cls, key=lambda x: ORDER.index(x) if x in ORDER else 9)] += 1
            if K == 30:
                for x in cls: per[x] += 1
        c["runnable"] += 5; byK[K] = c
    return byK, per

if __name__ == "__main__":
    old = [glob.glob(f"{A}/experiments/scaling_frontier_l1_s{s}_*")[0] for s in range(5)]
    new = [assemble(s) for s in range(5)]
    Ms = [1, 2, 3, 5, 10, 20]
    rows = []
    for tag, dirs in (("paper data", old), ("v3", new)):
        cs = [solo_curve(D, list(range(1, 21)))[0] for D in dirs]
        m145 = {M: st.mean(c[M][0] for c in cs) for M in range(1, 21)}; m150 = {M: st.mean(c[M][1] for c in cs) for M in range(1, 21)}
        sd150 = {M: st.pstdev([c[M][1] for c in cs]) for M in range(1, 21)}
        print(f"SOLO@M {tag:10s} 145:", {M: round(m145[M], 4) for M in Ms}); print(f"SOLO@M {tag:10s} 150:", {M: round(m150[M], 4) for M in Ms})
        if tag == "v3": rows = [(M, round(m150[M], 4), round(sd150[M], 4)) for M in range(1, 21)]
        F = [fig4(D) for D in dirs]
        for K in (1, 2, 3, 5, 10, 15, 20, 30):
            t = sum(F[0][0][K].values())
            print(f"  Fig4 {tag} K={K:2d}", {c: round(100 * st.mean(f[0][K][c] for f in F) / t, 2) for c in ORDER})
        per = collections.Counter();  [per.update(f[1]) for f in F]; t = sum(per[c] for c in ORDER)
        print(f"  Fig4 {tag} per-schedule beam-30:", {c: round(100 * per[c] / t, 2) for c in ORDER})
    with open(f"{H}/solo_at_M_v3_150.csv", "w") as f:
        w = csv.writer(f); w.writerow(["M", "solo_geomean_150", "solo_pstd_150"]); w.writerows(rows)
