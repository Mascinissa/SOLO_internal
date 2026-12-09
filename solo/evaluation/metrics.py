"""SOLO's scoring rules: the single implementation every table, figure and test uses.

Measurement -> representative time:
  official PolyBench-OMP harness (record carries a "polybench..." harness tag, >= 3 runs): trimmed mean of the runs
  (drop min and max); otherwise the minimum. A schedule that did not run, or whose time is 0 or more than 500x
  faster than the untransformed program (measurement glitch), is unusable (None) and counts as rejected.
Deployment:
  untimed (single-shot SOLO@0, cost-model top-1, stage 1): a rejected pick deploys the untransformed program (t0);
    a legal but slower pick counts at its measured time ("fallback on invalid only").
  timed (SOLO@M, cost-model top-M, execution-guided search): the fastest timed candidate, or the untransformed
    program if every timed candidate is slower (time = min(best, t0)).
Aggregation: geometric mean over programs of expert_time / deployed_time ("speedup over the expert"); seeds are
averaged after aggregating; the +- is the population standard deviation over seeds; win/tie/loss use a +-5% band.
"""
import math, statistics as st

GLITCH_RATIO = 500.0
TIE = 0.05


def rep_time(m):
    if not isinstance(m, dict) or not m.get("success"): return None
    ts = m.get("execution_times")
    if not ts: return None
    if (m.get("harness") or "").startswith("polybench") and len(ts) >= 3:
        return sum(sorted(ts)[1:-1]) / (len(ts) - 2)
    return min(ts)


def usable_time(m, t0):
    """representative time, or None if the schedule is rejected / unusable"""
    t = rep_time(m)
    return None if t is None or t == 0 or t0 / t > GLITCH_RATIO else t


def deploy_untimed(t, t0): return t0 if t is None else t
def deploy_timed(t, t0):   return t0 if t is None else min(t, t0)


def geomean(xs):
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def win_tie_loss(ratios, tie=TIE):
    w = sum(r > 1 + tie for r in ratios); l = sum(r < 1 - tie for r in ratios)
    return w, len(ratios) - w - l, l


def seed_mean_std(vals):
    return st.mean(vals), st.pstdev(vals)
