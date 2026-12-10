#!/usr/bin/env python3
"""INTERNAL: export the measurements behind Table 2 and the other §5.7 numbers into results/ (read by paper/ablations.py).

Same record format as export_results.py: per program the model's single-shot pick ("schedule") and the evaluator's
record of it ("measurement"). Reads the research workspace (internal/README.md); run once, the output is frozen.

    python internal/export_ablation_results.py --out results
"""
import argparse, glob, gzip, json, os

VE = "/workspace/verbose-enigma"; A = f"{VE}/Arch1-SemTokens"; E = f"{A}/experiments"
AB = f"{A}/ablation_experiments"; OLD = f"{A}/old_experiments_copied"

# Synthetic held-out set (perfSet2k in the research runs). key: (paper item, [run folders])
SYNTHETIC = {
    "reference":                ("Table 2 reference: the full recipe (the paper's 7 seeds)", f"{E}/foldin_l1_s[0-6]_*"),
    "no_anchor":                ("Table 2: no anchor", f"{AB}/ablat_noanchor_s*"),
    "no_ranking":               ("Table 2: no ranking term", f"{AB}/ablat_norank_s*"),
    "no_opportunity_weight":    ("Table 2: no opportunity weight", f"{AB}/ablat_oppuni_s*"),
    "no_legality":              ("Table 2: no legality term", f"{E}/foldin_l0_s*"),
    "cloning_only":             ("Table 2: cloning only (the stage-1 model)", f"{E}/sft_baseline_repro_20260803_224608"),
    "main_recipe_offline_pool": ("Table 2: main recipe on the offline pool", f"{AB}/ablat_offline_s*"),
    "offline_variant":          ("Table 2: offline variant of §4.6 (CPU predictions; current TiraLib)", f"{E}/wrapup_tr_perfSet_s*"),
    "symbol_level_penalty":     ("Table 2: symbol-level penalty", f"{AB}/ablat_tokpen_s*"),
    "legality_weight_x2":       ("Table 2: lambda_leg doubled", f"{E}/foldin_l2_s*"),
    "signal_reimitate_expert":  ("§5.7: from cloning, re-imitate the expert", f"{E}/ctrl_expert_s*"),
    "signal_own_most_likely":   ("§5.7: from cloning, imitate the model's own most likely candidate", f"{E}/ctrl_beam1_s*"),
    "signal_own_fastest":       ("§5.7: from cloning, imitate the model's own fastest measured candidate", f"{E}/relabel_runtime_s*"),
    "dpo":                      ("§5.7: pairwise preference optimization (DPO)", f"{E}/dpo_s0_*"),
    "round2":                   ("§5.7: self-improvement round 2", f"{OLD}/self_improve_rounds/r2_fromCalib_s*"),
    "round3":                   ("§5.7: self-improvement round 3", f"{OLD}/self_improve_rounds/r3_fromR2_s*"),
    "round4":                   ("§5.7: self-improvement round 4", f"{OLD}/self_improve_rounds/r4_fromR3_s*"),
    "reranker_lambda0":         ("§5.7: learned reranker over the stage-1 beam-25, runtime head only", f"{OLD}/reranker_experiments/rerank_eval_b2_lam0"),
    "reranker_lambda0.3":       ("§5.7: learned reranker, runtime + 0.3 x legality head", f"{OLD}/reranker_experiments/rerank_eval_b2_lam03"),
    "reranker_lambda0.5":       ("§5.7: learned reranker, runtime + 0.5 x legality head", f"{OLD}/reranker_experiments/rerank_eval_b2_lam05"),
}
# PolyBench runs timed with the OLD harness (min of runs, before the official PolyBench-OMP harness), 145 programs
POLYBENCH_OLD = {
    "offline_variant":    ("§5.7: offline variant on PolyBench", f"{OLD}/ablation_offline_only/tr_s*"),
    "reranker_lambda0":   ("§5.7: reranker on PolyBench, runtime head only", f"{OLD}/reranker_experiments/rerank_eval_b2_bench_lam00"),
    "reranker_lambda0.3": ("§5.7: reranker on PolyBench, lambda 0.3", f"{OLD}/reranker_experiments/rerank_eval_b2_bench_lam03"),
    "reranker_lambda0.5": ("§5.7: reranker on PolyBench, lambda 0.5", f"{OLD}/reranker_experiments/rerank_eval_b2_bench_lam05"),
    "round2":             ("§5.7: self-improvement round 2 on PolyBench", f"{OLD}/self_improve_rounds/r2_fromCalib_s*"),
    "round3":             ("§5.7: self-improvement round 3 on PolyBench", f"{OLD}/self_improve_rounds/r3_fromR2_s*"),
    "round4":             ("§5.7: self-improvement round 4 on PolyBench", f"{OLD}/self_improve_rounds/r4_fromR3_s*"),
}
# The same PolyBench picks re-timed under the official PolyBench-OMP harness (Dec 2026): the values the paper reports
POLYBENCH_RETIMED = {
    "offline_variant":  ("§5.7: offline variant on PolyBench (official harness; gemver/gramschmidt picks from the camera-ready inputs)",
                         f"{E}/wrapup_retime_tr_s[0-2]_plbomp_20261210"),
    "reranker_lambda0": ("§5.7: reranker on PolyBench, runtime head only (official harness)", f"{E}/wrapup_retime_reranker_l0_plbomp_20261210"),
}
RETIMED_NOTES = ("official harness; the picks of the old-harness runs, with gemver/gramschmidt re-predicted on the camera-ready "
                 "inputs where a *_v3inputs run exists (otherwise the old-input picks: gramschmidt's old computation names "
                 "make some fail); score against polybench_baselines.json.gz")
SYN_EXPERT = f"{VE}/data/topScheds_perfSet2k_1136919-1139519_compMap_TiralibRun-TiralibRank_autoSkewUnroll.json"
OLD_EXPERT = f"{VE}/data/topScheds_benchmarks_compMap_TiralibRunLooperRank_autoSkewUnroll.json"


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(obj, f)
    print(f"wrote {path} ({os.path.getsize(path)/1e6:.2f} MB)")


def slim(e):
    return None if e is None else {k: e.get(k) for k in ("success", "execution_times", "harness", "comment")}


def picks(run, es):
    pred = json.load(open(f"{run}/eval_predictions_{es}_BS1.json")); perf = json.load(open(f"{run}/performance_results_{es}_BS1.json"))
    return {p: {"schedule": v["top_predictions"][0], "measurement": slim(perf.get(p, {}).get(v["top_predictions"][0]))}
            for p, v in pred.items()}


TEN = [f"function_{k}_{z}" for k in ("gemver", "gramschmidt") for z in ("MINI", "SMALL", "MEDIUM", "LARGE", "XLARGE")]


def with_v3(run, seed):
    """the run's picks, with gemver/gramschmidt replaced by the picks from the camera-ready inputs when those exist
    (<run>_v3inputs sibling: CPU predictions on the rebuilt inputs, like SOLO@0's), as the camera-ready does"""
    v3 = run.replace("_plbomp_", "_v3inputs_plbomp_")
    if os.path.isdir(v3):
        seed = {p: v for p, v in seed.items() if p not in TEN}; seed.update(picks(v3, "benchmarks"))
    return seed


def export(table, es, out, notes, merge_v3=False):
    for key, (item, pat) in table.items():
        runs = sorted(glob.glob(pat)); assert runs, pat
        seeds = [with_v3(r, picks(r, es)) if merge_v3 else picks(r, es) for r in runs]
        dump({"item": item, "runs": [os.path.basename(r) for r in runs], "notes": notes, "seeds": seeds}, f"{out}/{key}.json.gz")


def baselines(path, expert_fallback):
    ts = json.load(open(path)); out = {}
    for p, top in ts["top_schedules_per_program"].items():
        t0 = ts["initial_execution_times"][p]; e = top[0][1] if top else t0
        out[p] = {"expert_time": min(e, t0) if expert_fallback else e, "t0": t0}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); R = ap.parse_args().out
    dump({"programs": baselines(SYN_EXPERT, True), "units": "milliseconds",
          "notes": "synthetic held-out set (2,133 programs scored). expert_time = the expert's re-timed schedule, or the "
                   "untransformed program if slower; t0 = untransformed program. Synthetic programs are timed as the minimum of runs."},
         f"{R}/synthetic_heldout/baselines.json.gz")
    export(SYNTHETIC, "perfSet2k", f"{R}/synthetic_heldout", "single-shot (beam-1) picks; one entry of 'seeds' per run")
    dump({"programs": baselines(OLD_EXPERT, False), "units": "milliseconds",
          "notes": "PolyBench, OLD harness (before the official PolyBench-OMP harness), 145 programs (no deriche). The "
                   "expert time is used as listed, without the untransformed fallback: the definition these runs were "
                   "scored with in the paper. Not comparable with polybench_baselines.json.gz."},
         f"{R}/polybench_old_harness/baselines.json.gz")
    export(POLYBENCH_OLD, "benchmarks", f"{R}/polybench_old_harness", "OLD harness; single-shot picks; one entry per run")
    export(POLYBENCH_RETIMED, "benchmarks", f"{R}/polybench_retimed", RETIMED_NOTES, merge_v3=True)


if __name__ == "__main__":
    main()
