#!/usr/bin/env python3
"""LOOPer-with-cost-model quality under the OFFICIAL PolyBench-OMP harness.

Scores LOOPer's cost-model top-k schedules (re-executed by the relay from the keep4 bridge JSON in
the staged experiment dir) with the project's official conventions:
  - representative time = PolyBench trimmed mean (harness field, >=3 runs), else min;
  - glitch guard: rep==0 or initial/rep > 500 -> unusable;
  - fallback on INVALID ONLY: illegal/unusable -> initial time; legal-but-slower counts at its
    measured time (--fallback invalid-or-slower reproduces the legacy clipped view);
  - baselines (expert, initial) = official PlB-OMP topScheds;
  - geomean across kernels, illegal count co-reported.

Deployment tiers (mirroring the model-side frontier):
  top1        LOOPer's blind cost-model pick (rank-1) — comparable to our single-shot Greedy.
  bestof-K    execute ALL top-K, deploy fastest legal (selection on official times) — our BlindBestK.
  filterM-M   execute the first M LEGAL in rank order, deploy fastest — our FilterM.

Programs with no LOOPer schedule (search kept the initial / run failed) deploy the initial program:
scored at the initial time (speedup vs expert = expert/initial), not counted as illegal.

Outputs the tables on stdout; optionally restricts to the program set of a reference predictions
file (--restrict-to) for strict same-set comparison with our model's numbers.
"""
import argparse, json, math, os, statistics as st

FALLBACK = "invalid"


def rep_time(entry):
    ts = entry.get("execution_times")
    if not ts:
        return None
    h = entry.get("harness") or ""
    if h.startswith("polybench") and len(ts) >= 3:
        return sum(sorted(ts)[1:-1]) / (len(ts) - 2)
    return min(ts)


def geomean(xs):
    return math.exp(st.mean(math.log(x) for x in xs)) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default="/workspace/verbose-enigma/Arch1-SemTokens/experiments/"
                    "looper_model_topk_plbomp_20260905_170421")
    ap.add_argument("--beam-size", type=int, default=31)
    ap.add_argument("--topscheds", default="/workspace/verbose-enigma/data/"
                    "topScheds_benchmarks_compMap_TlibRunLooperRank_PlB-OMP_autoSkewUnroll.json")
    ap.add_argument("--restrict-to", default="/workspace/verbose-enigma/Arch1-SemTokens/experiments/"
                    "foldin_l1_s0_20260815_160826/eval_predictions_benchmarks_BS1.json",
                    help="predictions file whose program set defines the comparison set ('' = all)")
    ap.add_argument("--ks", default="1,2,3,5,10,20,30")
    ap.add_argument("--ms", default="1,2,3,5,10")
    ap.add_argument("--fallback", choices=["invalid", "invalid-or-slower"], default="invalid")
    ap.add_argument("--out-prefix", default=None,
                    help="write <prefix>_summary.csv and <prefix>_top1_per_kernel.csv")
    args = ap.parse_args()
    global FALLBACK
    FALLBACK = args.fallback

    preds = json.load(open(os.path.join(args.exp_dir, f"eval_predictions_benchmarks_BS{args.beam_size}.json")))
    res = json.load(open(os.path.join(args.exp_dir, f"performance_results_benchmarks_BS{args.beam_size}.json")))
    ts = json.load(open(args.topscheds))
    tsp, inits = ts["top_schedules_per_program"], ts["initial_execution_times"]

    progs = sorted(set(preds) & set(tsp) & set(inits))
    if args.restrict_to:
        ref = set(json.load(open(args.restrict_to)))
        progs = [p for p in progs if p in ref]
    print(f"programs scored: {len(progs)} (fallback={FALLBACK}, reduce=representative_time)")

    # per program: ranked list of (legal, usable_time) for the transformed predictions (rank order,
    # duplicates collapse onto the same measurement)
    ranked = {}
    n_no_sched = 0
    for p in progs:
        init = inits[p]
        lst = []
        for sched in preds[p]["top_predictions"]:
            if sched == "":
                continue
            e = res.get(p, {}).get(sched)
            if e is None:
                lst.append((False, None))
                continue
            legal = e.get("success") is True
            t = rep_time(e) if legal else None
            if t is not None and (t == 0 or init / t > 500):
                t = None                      # glitch guard: legal but unusable
            lst.append((legal, t))
        ranked[p] = lst
        if not lst:
            n_no_sched += 1
    print(f"programs with no LOOPer schedule (deploy initial): {n_no_sched}")

    def score(p, t_pred):
        """(vs_expert, vs_initial, is_illegal) under the fallback convention."""
        exp, init = tsp[p][0][1], inits[p]
        if t_pred is None:
            return exp / init, 1.0, True
        if FALLBACK == "invalid":
            t = t_pred
        else:
            t = t_pred if t_pred <= init else init
        return exp / t, init / t, False

    summary_rows = []

    def table_row(label, picks):
        ve, vi, ill = [], [], 0
        for p in progs:
            a, b, bad = score(p, picks.get(p))
            ve.append(a); vi.append(b); ill += bad
        print(f"  {label:14} {geomean(ve):>8.4f} {geomean(vi):>8.4f} {ill:>8}")
        summary_rows.append({"tier": label, "vs_expert_geomean": round(geomean(ve), 4),
                             "vs_initial_geomean": round(geomean(vi), 4), "illegal": ill,
                             "n_programs": len(progs), "fallback": FALLBACK})
        return geomean(ve), ill

    print(f"\n  {'tier':14} {'vs_expert':>8} {'vs_init':>8} {'illegal':>8}")
    # top-1 blind deploy: rank-1 schedule; empty-only programs deploy initial (t=init, not illegal)
    picks = {}
    for p in progs:
        lst = ranked[p]
        if not lst:
            picks[p] = inits[p]               # deploys the initial program (a legal, real deployment)
        else:
            legal, t = lst[0]
            picks[p] = t                      # None -> illegal fallback
    table_row("top1 (blind)", picks)

    for K in [int(x) for x in args.ks.split(",")]:
        picks = {}
        for p in progs:
            lst = ranked[p][:K]
            usable = [t for (lg, t) in lst if lg and t is not None]
            picks[p] = min(usable) if usable else (inits[p] if not ranked[p] else None)
        table_row(f"bestof-{K}", picks)

    for M in [int(x) for x in args.ms.split(",")]:
        picks = {}
        for p in progs:
            usable = []
            for (lg, t) in ranked[p]:
                if lg and t is not None:
                    usable.append(t)
                    if len(usable) >= M:
                        break
            picks[p] = min(usable) if usable else (inits[p] if not ranked[p] else None)
        table_row(f"filterM-{M}", picks)

    # robustness co-reports for top-1
    ve_t1, slower, wins = [], 0, 0
    for p in progs:
        lst = ranked[p]
        t = (inits[p] if not lst else lst[0][1])
        a, b, bad = score(p, t)
        ve_t1.append(a)
        if t is not None and t > inits[p]:
            slower += 1
        if a > 1.0:
            wins += 1
    print(f"\n  top1 robustness: median vs_expert {st.median(ve_t1):.4f} | "
          f"kernels beating expert {wins}/{len(progs)} | legal-but-slower-than-initial picks {slower}")

    if args.out_prefix:
        with open(f"{args.out_prefix}_summary.csv", "w") as f:
            cols = ["tier", "vs_expert_geomean", "vs_initial_geomean", "illegal", "n_programs", "fallback"]
            f.write(",".join(cols) + "\n")
            for r in summary_rows:
                f.write(",".join(str(r[c]) for c in cols) + "\n")
        with open(f"{args.out_prefix}_top1_per_kernel.csv", "w") as f:
            f.write("kernel,vs_expert,vs_initial,illegal,slower_than_initial\n")
            for p in progs:
                lst = ranked[p]
                t = (inits[p] if not lst else lst[0][1])
                a, b, bad = score(p, t)
                slow = (t is not None and t > inits[p])
                f.write(f"{p},{a:.4f},{b:.4f},{int(bad)},{int(slow)}\n")
        print(f"  wrote {args.out_prefix}_summary.csv, {args.out_prefix}_top1_per_kernel.csv")


if __name__ == "__main__":
    main()
