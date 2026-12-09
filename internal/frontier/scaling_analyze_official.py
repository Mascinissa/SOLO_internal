"""Offline deployment-policy simulation for the beam-size frontier campaign (7-seed aggregate).

Joins beam_meta_<set>_BS<B>.json (rank + model score, per-program initial/expert) with
performance_results_<set>_BS<B>.json (per-schedule legality `success` + execution_times) and reports:

  Flavor 1 (one rich decode, execute deeper) — from the beam-30 ranked list:
    best_of_K            oracle: execute top-K, take fastest legal            (K = 1..30)
    legality_filter      deploy first legal within N legality checks          (N = 1..30)
    filter_best_of_M     first M legal in rank order, execute, take fastest   (M = 1..10)
  Flavor 2 (decode width = budget) — from independent beam-B decodes:
    best_of_width        execute all B candidates of the beam-B decode        (B in decoded sizes)
    top1_vs_width        rank-0 of the beam-B decode (deployed single-shot)   (B in decoded sizes)

Metrics per point: executed geomean speedup vs expert, illegal count (no usable legal candidate in
budget), geomean speedup vs initial. Aggregated over seeds as mean +/- std. B=1 (greedy) anchors the
width curves at the true single-shot deployment.

Fallback convention (--fallback): the official reporting metric is **fallback on invalid only** — an
illegal deployment scores at the initial time, but a legal-but-slower-than-initial pick counts at its
measured time (no safety net; this preserves the true cost of mispicks and matches a blind single-shot
deployment where legality is caught at compile time but slowness is not). Pass
--fallback invalid-or-slower for the legacy safety-net view (bad picks clipped at 1x vs initial).
"""
import argparse, glob, json, os, re, statistics as st

FALLBACK = "invalid"  # "invalid" (official) | "invalid-or-slower" (legacy); set from --fallback in main()


def load_json(p): return json.load(open(p)) if os.path.exists(p) else None
def meta_path(D, es, B): return os.path.join(D, f"beam_meta_{es}_BS{B}.json")
def res_path(D, es, B): return os.path.join(D, f"performance_results_{es}_BS{B}.json")


def cand_time(entry, initial):
    """(legal, representative execution time) using the OFFICIAL harness reduction + glitch filter.

    Matches dist_performance_eval.representative_time exactly: under the PolyBench harness with >=3
    measurements, the representative time is the trimmed mean (drop min & max, mean of the middle);
    otherwise the historical min. The glitch guard uses that representative time.
    """
    if not isinstance(entry, dict):
        return False, None
    legal = entry.get("success") is True
    times = entry.get("execution_times")
    if not (times and isinstance(times, list)):
        return legal, None
    harness = entry.get("harness")
    if harness and harness.startswith("polybench") and len(times) >= 3:
        rep = sum(sorted(times)[1:-1]) / (len(times) - 2)
    else:
        rep = min(times)
    if rep == 0 or (initial is not None and initial / rep > 500):
        return legal, None
    return legal, rep


def geomean(xs): return st.geometric_mean(xs) if xs else float("nan")


def summarize(t_preds, experts, initials):
    ve, vi, illegal = [], [], 0
    for p, tp in t_preds.items():
        exp, ini = experts[p], initials[p]
        if tp is None:
            illegal += 1
        if FALLBACK == "invalid":
            t = tp if tp is not None else ini          # official: no safety net on legal-but-slower
        else:
            t = tp if (tp is not None and tp <= ini) else ini  # legacy: clip bad picks at initial
        ve.append(exp / t); vi.append(ini / t)
    return {"ve": geomean(ve), "illegal": illegal, "vi": geomean(vi)}


def ranked_records(D, es, B, progs, initials):
    """per prog: [(rank, sched, legal, time)] for the beam-B decode."""
    meta, res = load_json(meta_path(D, es, B)), load_json(res_path(D, es, B))
    out = {}
    for p in progs:
        lst = [(b["rank"], b["schedule"], *cand_time(res.get(p, {}).get(b["schedule"], {}), initials[p]))
               for b in meta[p]["beams"]]
        out[p] = sorted(lst, key=lambda x: x[0])
    return out


def seed_curves(D, es, master=30):
    sizes = sorted(int(re.search(r"BS(\d+)\.json$", f).group(1))
                   for f in glob.glob(meta_path(D, es, "*")) if re.search(r"BS(\d+)\.json$", f))
    have = [B for B in sizes if load_json(res_path(D, es, B)) is not None]
    m = load_json(meta_path(D, es, max(sizes)))
    progs = [p for p in m if m[p]["expert_time"] and m[p]["initial_time"]]
    experts = {p: m[p]["expert_time"] for p in progs}
    initials = {p: m[p]["initial_time"] for p in progs}

    C = {"programs": len(progs), "have": have}
    MB = master if master in have else max(have)
    R = ranked_records(D, es, MB, progs, initials)
    maxK = max(len(R[p]) for p in progs)

    def firstlegal(lst, k):
        return next((t for (r, s, lg, t) in lst[:k] if lg and t is not None), None)
    def bestof(lst, k):
        ts = [t for (r, s, lg, t) in lst[:k] if lg and t is not None]
        return min(ts) if ts else None
    def best_m_legal(lst, m):
        ts = []
        for (r, s, lg, t) in lst:
            if lg and t is not None:
                ts.append(t)
                if len(ts) >= m: break
        return min(ts) if ts else None

    C["best_of_K"] = {K: summarize({p: bestof(R[p], K) for p in progs}, experts, initials) for K in range(1, maxK + 1)}
    C["legality_filter"] = {N: summarize({p: firstlegal(R[p], N) for p in progs}, experts, initials) for N in range(1, maxK + 1)}
    C["filter_best_of_M"] = {M: summarize({p: best_m_legal(R[p], M) for p in progs}, experts, initials) for M in range(1, 11)}

    # greedy (beam-1 rank-0) legality+time, for the hybrid policy
    RB1 = ranked_records(D, es, 1, progs, initials)
    greedy_lt = {p: (RB1[p][0][2], RB1[p][0][3]) for p in progs}

    bw, t1, lf, hyb = {}, {}, {}, {}
    for B in have:
        RB = ranked_records(D, es, B, progs, initials)
        bw[B] = summarize({p: bestof(RB[p], B) for p in progs}, experts, initials)
        t1[B] = summarize({p: (RB[p][0][3] if (RB[p] and RB[p][0][2]) else None) for p in progs}, experts, initials)
        lf[B] = summarize({p: firstlegal(RB[p], B) for p in progs}, experts, initials)
        # hybrid: keep greedy when legal, else first legal in the beam-B decode
        hyb[B] = summarize({p: (greedy_lt[p][1] if (greedy_lt[p][0] and greedy_lt[p][1] is not None)
                                else firstlegal(RB[p], B)) for p in progs}, experts, initials)
    C["best_of_width"] = bw
    C["top1_vs_width"] = t1
    C["legality_filter_width"] = lf   # decode width B, deploy first legal in beam-B rank order
    C["hybrid_greedy_then_legal"] = hyb   # greedy if legal, else first legal of beam-B

    # cost accounting per beam width B (budget = up to B executions, legality-filtered):
    #   legality check = one compile per candidate (cheap, tells legal/illegal)
    #   execution      = one timed run, only for LEGAL candidates (expensive)
    # best-of policy: compile all B, run every legal one, take fastest.
    # first-legal policy: compile in rank order until first legal, run just that one.
    cost = {}
    for B in have:
        RB = ranked_records(D, es, B, progs, initials)
        def legal_ranks(p):
            return [i for i, (r, s, lg, t) in enumerate(RB[p]) if lg and t is not None]
        n_cand = st.mean([len(RB[p]) for p in progs])                                  # candidates available
        exec_bestof = st.mean([len(legal_ranks(p)) for p in progs])                    # runs for best-of-all-legal
        chk_bestof = n_cand                                                            # compile every candidate
        # first-legal: checks until first legal (or all if none), runs 1 if a legal exists
        chk_first = st.mean([(legal_ranks(p)[0] + 1) if legal_ranks(p) else len(RB[p]) for p in progs])
        exec_first = st.mean([1 if legal_ranks(p) else 0 for p in progs])
        cost[B] = {"n_cand": n_cand, "exec_bestof": exec_bestof, "chk_bestof": chk_bestof,
                   "chk_first": chk_first, "exec_first": exec_first}
    C["cost"] = cost
    return C


def agg(curves, key, xs):
    """mean+/-std of ve and mean illegal across seeds, per x."""
    out = {}
    for x in xs:
        ve = [c[key][x]["ve"] for c in curves if x in c[key]]
        il = [c[key][x]["illegal"] for c in curves if x in c[key]]
        vi = [c[key][x]["vi"] for c in curves if x in c[key]]
        if ve:
            out[x] = (st.mean(ve), st.pstdev(ve), st.mean(il), st.mean(vi))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--eval_set", default="benchmarks")
    ap.add_argument("--master_beam", type=int, default=30)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fallback", choices=["invalid", "invalid-or-slower"], default="invalid",
                    help="invalid (official): legal-but-slower picks count at their measured time; "
                         "invalid-or-slower (legacy): bad picks clipped at the initial time.")
    args = ap.parse_args()
    global FALLBACK
    FALLBACK = args.fallback
    print(f"fallback convention: {FALLBACK}")

    curves = [seed_curves(d, args.eval_set, args.master_beam) for d in args.dirs]
    print(f"seeds: {len(curves)}  programs: {curves[0]['programs']}  beam sizes: {curves[0]['have']}")

    def show(key, xs, label, xlabel):
        a = agg(curves, key, xs)
        print(f"\n===== {label}  (geomean vs expert mean±std / illegal / vs-initial) =====")
        print(f"  {xlabel:>4}   geomean_vs_expert     illegal   vs_init")
        for x in xs:
            if x in a:
                ve, sd, il, vi = a[x]
                print(f"  {x:>4}   {ve:.4f} ± {sd:.4f}   {il:5.1f}    {vi:.4f}")

    Kx = [1, 2, 3, 5, 10, 15, 20, 25, 30]
    widths = curves[0]["have"]
    print("\n########## FLAVOR 2 (MAIN) — budget = decode width B; independent beam-B decodes ##########")
    show("best_of_width", widths, "best-of-ALL: decode B, execute all, take fastest legal", "B")
    show("hybrid_greedy_then_legal", widths, "HYBRID: deploy greedy if legal, else first legal of beam-B", "B")
    show("legality_filter_width", widths, "legality-filter: decode B, deploy FIRST legal (rank order)", "B")
    show("top1_vs_width", widths, "top-1 (rank-0) of beam-B decode (deployed single-shot)", "B")
    print("\n########## FLAVOR 1 (reference) — one beam-30 decode, execute deeper ##########")
    show("best_of_K", Kx, "best-of-K from the beam-30 list (execute top-K)", "K")
    show("legality_filter", Kx, "legality-filter: first legal within N checks (beam-30 list)", "N")
    show("filter_best_of_M", list(range(1, 11)), "filter -> best-of-M legal (beam-30 list)", "M")

    # cost accounting: mean executions (runs) vs legality checks (compiles) per program
    print("\n########## COST — mean per program (over seeds), budget = up to B executions ##########")
    print("  best-of-B: compile all candidates, RUN every legal one, take fastest")
    print("  first-legal: compile in rank order until first legal, RUN just that one")
    print(f"  {'B':>3} | {'best-of geomean/ill':>19} | {'runs':>5} {'compiles':>8} || {'first-legal geo/ill':>19} | {'runs':>5} {'compiles':>8}")
    for B in widths:
        bo = agg(curves, "best_of_width", [B])[B]
        lfw = agg(curves, "legality_filter_width", [B])[B]
        cc = [c["cost"][B] for c in curves]
        ex_bo = st.mean([c["exec_bestof"] for c in cc]); chk_bo = st.mean([c["chk_bestof"] for c in cc])
        ex_f = st.mean([c["exec_first"] for c in cc]); chk_f = st.mean([c["chk_first"] for c in cc])
        print(f"  {B:>3} | {bo[0]:.4f} / {bo[2]:>4.1f}    | {ex_bo:>5.2f} {chk_bo:>8.2f} || "
              f"{lfw[0]:.4f} / {lfw[2]:>4.1f}    | {ex_f:>5.2f} {chk_f:>8.2f}")

    if args.out:
        json.dump({"dirs": args.dirs, "seed_curves": curves}, open(args.out, "w"), indent=2)
        print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
