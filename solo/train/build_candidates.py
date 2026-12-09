"""Build per-program candidate sets with metric-aligned rewards for score-ranking
calibration (no new measurement; uses on-policy BS5 + init + expert).

Per program, candidates = {legal BS5 generations} ∪ {expert} ∪ {empty}, each with
  eff_t   = t if (legal and t <= init) else init          (evaluator fallback rule)
  reward  = expert_t / eff_t                               (speedup vs expert; >1 beats expert)
Only in-vocab schedules; deduped (min runtime); programs kept only if >=2 candidates
with a reward spread (otherwise there is nothing to rank).

Output: {prog: {"cands": [[sched, reward], ...], "fallback_reward": r0}} (+ meta).
Opportunity weighting + reward-temperature are computed in train_calib.py so they
can be ablated without rebuilding.
"""
import argparse
import json
import statistics as st
import sys

# (package import; no sys.path hack)
from solo.schedules import lm_schedule_string_to_semantic_split  # noqa: E402


def load(p):
    with open(p) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onpolicy", default="../data/onPolicy_training_perf_measurments_BS5.json")
    ap.add_argument("--bsinit", default="../data/performance_results_training_BSinit.json")
    ap.add_argument("--topscheds", default="../data/topScheds_1000000-1136591_compMap_autoSkewUnroll.json")
    ap.add_argument("--vocab", default="sft_baseline/vocab.json")
    ap.add_argument("--min_spread", type=float, default=0.02,
                    help="keep program only if log(max reward)-log(min reward) >= this.")
    ap.add_argument("--pool", choices=["bs5", "both"], default="bs5",
                    help="bs5 = onpolicy BS5 + expert + empty; both = also the static pool.")
    ap.add_argument("--topk", type=int, default=0,
                    help="if >0, keep the top-k fastest candidates (+ empty), sorted by reward.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import math
    Vset = set(load(args.vocab))
    def in_vocab(s):
        return all(t in Vset for t in lm_schedule_string_to_semantic_split(s))

    onp = load(args.onpolicy)
    bsinit = load(args.bsinit)
    tps = load(args.topscheds)["top_schedules_per_program"]
    static = {}
    if args.pool == "both":
        print("loading static pool ...")
        static = load("../data/allScheds_1000000-1136591_compMap_autoSkewUnroll.json")["top_schedules_per_program"]

    def init_time(prog):
        e = bsinit.get(prog, {}).get("", {})
        ts = e.get("execution_times") if isinstance(e, dict) else None
        if ts:
            return st.median(ts)
        for src in ("expert_top5", "BS5_predictions"):
            t = onp.get(prog, {}).get(src, {}).get("")
            if t is not None:
                return t
        return None

    out = {}
    kept = skipped = 0
    ncands = []
    for prog, d in onp.items():
        it = init_time(prog)
        if it is None:
            skipped += 1
            continue
        # expert time (same-mechanism, from on-policy expert_top5; fall back to topScheds)
        exp_times = [t for t in d.get("expert_top5", {}).values() if t is not None]
        et = min(exp_times) if exp_times else (tps.get(prog, [[None, None]])[0][1])
        if et is None:
            skipped += 1
            continue
        raw = {}  # sched -> runtime
        for s, t in d.get("BS5_predictions", {}).items():
            if t is None or not in_vocab(s):
                continue
            if s not in raw or t < raw[s]:
                raw[s] = t
        # static pool (dense per-program measured schedules) as extra ranking candidates
        for e in static.get(prog, []):
            s, t = e[0], e[1]
            if t is None or s == "" or not in_vocab(s):
                continue
            if s not in raw or t < raw[s]:
                raw[s] = t
        # expert schedule + empty as anchors in the candidate set
        exp_sched = tps.get(prog, [["", None]])[0][0]
        if in_vocab(exp_sched):
            raw[exp_sched] = min(raw.get(exp_sched, float("inf")), et)
        raw[""] = it  # empty == do-nothing == init time

        cands = []
        for s, t in raw.items():
            eff = t if t <= it else it
            reward = et / eff
            cands.append([s, reward])
        rewards = [c[1] for c in cands]
        if len(cands) < 2 or (math.log(max(rewards)) - math.log(min(rewards))) < args.min_spread:
            skipped += 1
            continue
        if args.topk > 0 and len(cands) > args.topk:
            # keep the top-k fastest (highest reward), always retaining empty
            empty = [c for c in cands if c[0] == ""]
            nonempty = sorted((c for c in cands if c[0] != ""), key=lambda c: -c[1])[: args.topk - len(empty)]
            cands = sorted(nonempty + empty, key=lambda c: -c[1])
        out[prog] = {"cands": cands, "fallback_reward": et / it}
        kept += 1
        ncands.append(len(cands))

    meta = {"n_kept": kept, "n_skipped": skipped,
            "avg_cands": round(sum(ncands) / max(len(ncands), 1), 2),
            "max_cands": max(ncands) if ncands else 0}
    with open(args.out, "w") as f:
        json.dump({"programs": out, "meta": meta}, f)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
