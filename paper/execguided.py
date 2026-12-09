"""Fig 2's execution-guided curve, measured from the search that produced the expert.

At budget M (candidate executions after the initial run), apply the expert-selection rule to the schedules LOOPer
has executed so far: rank them by LOOPer's own measured time; keep those within 10% of the best and faster than the
untransformed program by LOOPer's measurement; deploy the first that the toolchain can run, at its official time,
or the untransformed program if it is slower (timed policy). At the end of the search this is exactly the expert."""
from paper.data import load, PROGRAMS, EXPERT, T0
from solo.evaluation.metrics import usable_time, geomean

def window(init, entries, M, thr=0.1):
    srt = sorted(entries[:M + 1], key=lambda e: e[1])
    top = init / srt[0][1]; out = []
    for s, t in srt:
        sp = init / t
        if sp < top * (1 - thr) or sp < 1: break
        out.append(s)
    return out

def held_time(p, M, log, timings):
    init, E = log[p]["looper_initial_time"], [(s, t if t is not None else float("inf")) for s, t in log[p]["executions"]]
    for s in window(init, E, min(M, len(E) - 1)):
        if s == "": return T0[p]
        t = usable_time(timings.get(p, {}).get(s), T0[p])
        if t is None: continue                       # the toolchain cannot run it: next in LOOPer's ranking
        return min(t, T0[p])
    return T0[p]

def curve(max_M=None):
    d = load("execguided_expert_search.json.gz"); log, timings = d["search_log"], d["official_timings"]
    max_M = max_M or max(len(v["executions"]) - 1 for v in log.values())
    return {M: geomean(EXPERT[p] / held_time(p, M, log, timings) for p in PROGRAMS) for M in range(max_M + 1)}
