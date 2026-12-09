"""SOLO camera-ready: the single scoring module. Every table/figure script imports this.

Conventions (decided during the wrap-up audit, see wrapup/NUMBERS_LEDGER.md):
- Program set: the 150 PolyBench programs (30 kernels x 5 sizes). SOLO cannot represent deriche, so on its
  5 sizes SOLO always deploys the untransformed program (time = t0), at every budget.
- Times: official PolyBench-OMP harness; representative time = trimmed mean of the 5 runs (drop min & max)
  when the result carries a polybench harness tag, else min. Glitch guard: t == 0 or t0/t > 500 -> unusable.
- Baselines: expert time and t0 from topScheds_..._PlB-OMP (expert = LOOPer's highest-ranked runnable schedule,
  untransformed if that is slower).
- Untimed deployment (SOLO@0, cost-model top-1, stage 1): fallback on invalid only (a rejected/unusable pick
  deploys t0; a legal-but-slower pick counts at its measured time).
- Timed policies (SOLO@M, LOOPer top-M, execution-guided): keep the untransformed program if every timed
  candidate is slower (time = min(best timed, t0)).
- gcc -O3 / Pluto times (Figs 3, 5): pluto_numbers.csv (author: same machine / harness / benchmark versions).
"""
import csv, json, math, statistics as st

D = "/workspace/verbose-enigma/data"
TOPSCHEDS = f"{D}/topScheds_benchmarks_compMap_TlibRunLooperRank_PlB-OMP_autoSkewUnroll.json"
PLUTO_CSV = "/workspace/paper_figures/fig5_pluto_comparison/pluto_numbers.csv"
SIZES = ["MINI", "SMALL", "MEDIUM", "LARGE", "XLARGE"]
TIE = 0.05                                   # +-5% tie band for win/tie/loss counts

_TS = json.load(open(TOPSCHEDS))
EXPERT = {p: v[0][1] for p, v in _TS["top_schedules_per_program"].items()}
T0 = dict(_TS["initial_execution_times"])
PROGRAMS = sorted(EXPERT)
assert len(PROGRAMS) == 150
DERICHE = [p for p in PROGRAMS if p.startswith("function_deriche_")]
GCC, PLUTO = {}, {}
for r in csv.DictReader(open(PLUTO_CSV)):
    GCC[r["benchmark"]] = float(r["gcc-O3"]); PLUTO[r["benchmark"]] = float(r["Pluto"])

def kernel(p): return p[len("function_"):].rsplit("_", 1)[0]
def size(p): return p.rsplit("_", 1)[1]

def rep_time(entry):
    """official representative time of one measured schedule (None if it did not run)"""
    if not isinstance(entry, dict) or not entry.get("success"): return None
    ts = entry.get("execution_times")
    if not ts: return None
    if (entry.get("harness") or "").startswith("polybench") and len(ts) >= 3:
        return sum(sorted(ts)[1:-1]) / (len(ts) - 2)
    return min(ts)

def usable(entry, p):
    """representative time if the schedule ran and passes the glitch guard, else None (= rejected)"""
    t = rep_time(entry)
    if t is None or t == 0 or T0[p] / t > 500: return None
    return t

def deploy_untimed(t, p):  return T0[p] if t is None else t          # SOLO@0 / top-1: invalid-only fallback
def deploy_timed(t, p):    return T0[p] if t is None else min(t, T0[p])  # timed policies

def geomean(xs): xs = list(xs); return math.exp(sum(math.log(x) for x in xs) / len(xs))

def vs_expert(times):  return {p: EXPERT[p] / t for p, t in times.items()}
def summary(times, rejected=None):
    """times: {prog: deployed time} over all 150 programs"""
    assert set(times) == set(PROGRAMS), len(times)
    ve = vs_expert(times)
    out = {"geomean": geomean(ve.values()), "median": st.median(ve.values()),
           "vs_t0": geomean(T0[p] / t for p, t in times.items()),
           "vs_gcc": geomean(GCC[p] / t for p, t in times.items())}
    if rejected is not None: out["rejected"] = len(rejected)
    return out

def wtl(ratios):
    w = sum(r > 1 + TIE for r in ratios); l = sum(r < 1 - TIE for r in ratios)
    return w, len(ratios) - w - l, l

def seed_stats(vals):
    """mean, population std (the paper's +- convention for Table 1)"""
    return st.mean(vals), st.pstdev(vals)
