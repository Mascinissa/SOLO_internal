"""Table 2 and the other §5.7 numbers, from results/synthetic_heldout/ and results/polybench_old_harness/.

Synthetic held-out set: single-shot picks scored with the paper's rule (solo.evaluation.metrics: rejected picks
deploy the untransformed program; geometric mean of expert / deployed time), per seed, then averaged over seeds.
Table 2 reports each row relative to the full recipe: geomean ratio - 1 and mean-rejected ratio - 1.

The reranker's synthetic-set gain under the older invalid-or-slower metric is kept for the record (the paper no longer
states it); PolyBench values for the reranker and the offline variant come from their official-harness re-timing.
    python paper/ablations.py          # prints; paper/make_all.py merges these into paper/out/numbers.json
"""
import gzip, json, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solo.evaluation.metrics import usable_time, deploy_untimed, deploy_timed, geomean, seed_mean_std

RESULTS = os.environ.get("SOLO_RESULTS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
load = lambda name: json.load(gzip.open(os.path.join(RESULTS, name), "rt"))
TABLE2 = ["no_anchor", "no_ranking", "no_opportunity_weight", "no_legality", "cloning_only", "main_recipe_offline_pool",
          "offline_variant", "symbol_level_penalty", "legality_weight_x2"]


def seed_scores(seed, base, timed=False):
    """(geomean of expert / deployed, rejected count) for one run's picks"""
    R, rej = [], 0
    for p, b in base.items():
        if p not in seed: continue
        t = usable_time(seed[p]["measurement"], b["t0"]); rej += t is None
        R.append(b["expert_time"] / (deploy_timed if timed else deploy_untimed)(t, b["t0"]))
    return geomean(R), rej


def row(name, base, folder="synthetic_heldout", timed=False):
    s = [seed_scores(x, base, timed) for x in load(f"{folder}/{name}.json.gz")["seeds"]]
    return st.mean(g for g, _ in s), st.mean(r for _, r in s), [g for g, _ in s]


def compute():
    N, pct = {}, lambda a, b: round(100 * (a / b - 1), 1) + 0.0   # + 0.0: no "-0.0"
    base = load("synthetic_heldout/baselines.json.gz")["programs"]
    g0, r0, gs = row("reference", base)
    N["Table 2 reference geomean / rejected"] = [round(g0, 4), round(r0, 1)]
    N["§5.7 seed-noise floor (pstd / mean, %)"] = round(100 * seed_mean_std(gs)[1] / g0, 2)
    for k in TABLE2:
        g, r, _ = row(k, base)
        N[f"Table 2 {k} (delta geomean %, delta rejected %)"] = [pct(g, g0), round(100 * (r / r0 - 1))]
    gc, _, _ = row("cloning_only", base)
    for k in ("signal_reimitate_expert", "signal_own_most_likely", "signal_own_fastest"):
        N[f"§5.7 {k} vs cloning (%)"] = pct(row(k, base)[0], gc)
    d = load("synthetic_heldout/dpo.json.gz")["seeds"][0]
    N["§5.7 dpo empty-schedule share (%)"] = round(100 * sum(v["schedule"] == "" for v in d.values()) / len(d))
    N["§5.7 dpo vs full recipe (%)"] = pct(row("dpo", base)[0], g0)
    r2, r3, r4 = (row(k, base)[0] for k in ("round2", "round3", "round4"))
    N["§5.7 rounds: round 2 vs full recipe, round 3 vs 2, round 4 vs 3 (%)"] = [pct(r2, g0), pct(r3, r2), pct(r4, r3)]
    # reranker, synthetic: published +3% used the older "invalid or slower" metric (timed fallback) at lambda 0.3
    g0t = row("reference", base, timed=True)[0]
    N["§5.7 reranker lambda 0.3 vs full recipe, invalid-or-slower metric (%), submitted version"] = pct(row("reranker_lambda0.3", base, timed=True)[0], g0t)
    N["§5.7 reranker vs full recipe, invalid-only metric, lambda 0 / 0.3 / 0.5 (%)"] = \
        [pct(row(f"reranker_lambda{l}", base)[0], g0) for l in ("0", "0.3", "0.5")]
    # PolyBench: the reranker / offline-variant picks re-timed under the official harness, scored like SOLO@0 over the
    # 150 programs (deriche untransformed). The paper reports these (camera-ready, Dec 2026).
    from data import single_shot, PROGRAMS, EXPERT
    for k, label in (("reranker_lambda0", "reranker (lambda 0)"), ("offline_variant", "offline variant")):
        S = [single_shot({"programs": seed}) for seed in load(f"polybench_retimed/{k}.json.gz")["seeds"]]
        N[f"§5.7 PolyBench {label}: geomean, rejected (official harness, 150 programs)"] = [
            round(st.mean(geomean(EXPERT[p] / x[p][0] for p in PROGRAMS) for x in S), 3),
            round(st.mean(sum(r for _, r in x.values()) for x in S))]
    # the same picks as first published: old harness, expert time as listed (history; superseded by the above)
    ob = load("polybench_old_harness/baselines.json.gz")["programs"]
    for k, label in (("reranker_lambda0", "reranker (lambda 0)"), ("offline_variant", "offline variant")):
        g, r, _ = row(k, ob, "polybench_old_harness")
        N[f"§5.7 PolyBench {label}: geomean, rejected (old harness, submitted version)"] = [round(g, 3), round(r)]
    N["§5.7 rounds on PolyBench (old harness): round 2 / 3 / 4 geomean"] = \
        [round(row(k, ob, "polybench_old_harness")[0], 3) for k in ("round2", "round3", "round4")]
    sm = json.load(open(os.path.join(RESULTS, "second_machine.json")))
    N["§5.2 second machine: SOLO@0 vs native expert, transferred expert vs native"] = [sm["solo0_vs_native_expert"], sm["transferred_vs_native_expert"]]
    return N


if __name__ == "__main__":
    for k, v in compute().items(): print(f"{k}: {v}")
