"""Where every system's deployed times come from. `version="paper"` rebuilds the data behind the submitted paper
(for the reproduction check); `version="final"` applies the audit fixes:
  - gemver + gramschmidt: model inputs rebuilt from the executed sources; their 10 programs use CPU picks timed by
    relay 6d883606 (wrapup/rebuild_repr); the other 140 keep the original GPU picks.
  - stage 1: official-harness re-eval (wrapup_stage1_plbomp_20261122) instead of the old-harness run.
  - cost-model LOOPer: official measurements on all 150 (incl. deriche) instead of hard-coded deriche times."""
import glob, json, re
from solo_metrics import *

E = "/workspace/verbose-enigma/Arch1-SemTokens/experiments"
FOLDIN = {f"s{i}": glob.glob(f"{E}/foldin_l1_s{i}_*")[0] for i in range(7)}
TEN = [p for p in PROGRAMS if kernel(p) in ("gemver", "gramschmidt")]
_V3PICKS = "/workspace/wrapup/rebuild_repr/picks_old_vs_new.json"
_V3RES = f"{E}/wrapup_reprfix_retime_plbomp_20261123/performance_results_benchmarks_BS15.json"

def _pred_entry(results, p):
    v = results.get(p) or {}
    assert len(v) <= 1, p
    return next(iter(v.values())) if v else None

_V3 = {}
def _v3_time(model_key, p):
    if not _V3: _V3.update(picks=json.load(open(_V3PICKS)), res=json.load(open(_V3RES)))
    s = _V3["picks"][p][f"{model_key}_new"]
    return T0[p] if s == "" else usable(_V3["res"][p].get(s), p)

def single_shot(results_file, version, v3_key=None):
    """{prog: (deployed time, rejected?)} over 150 programs for one beam-1 prediction set"""
    r = json.load(open(results_file)); out = {}
    for p in PROGRAMS:
        if p in DERICHE: out[p] = (T0[p], False); continue
        if version == "final" and v3_key and p in TEN:
            t = _v3_time(v3_key, p)
        else:
            t = usable(_pred_entry(r, p), p)
        out[p] = (deploy_untimed(t, p), t is None)
    return out

def solo0(version, seeds=tuple(FOLDIN)):
    return {s: single_shot(f"{FOLDIN[s]}/performance_results_benchmarks_BS1.json", version, f"foldin_{s}") for s in seeds}

def stage1(version):
    f = f"{E}/wrapup_stage1_plbomp_20261122/performance_results_benchmarks_BS1.json"
    return single_shot(f, version, "stage1")

# ---------------- cost-model-guided LOOPer (top-30 ranked list, executed under the official harness) ----------
_LDIR = f"{E}/looper_model_topk_plbomp_20260905_170421"
_DERICHE_PAPER = {"function_deriche_MINI": 0.1589, "function_deriche_SMALL": 2.2483, "function_deriche_MEDIUM": 8.0934,
                  "function_deriche_LARGE": 268.364, "function_deriche_XLARGE": 876.7189}   # make_fig1.py hard-coded (paper)

def looper_ranked():
    preds = json.load(open(f"{_LDIR}/eval_predictions_benchmarks_BS31.json"))
    res = json.load(open(f"{_LDIR}/performance_results_benchmarks_BS31.json"))
    return {p: [usable(res.get(p, {}).get(s), p) for s in preds[p]["top_predictions"] if s != ""] for p in PROGRAMS}

def looper_top1(version):
    R = looper_ranked(); out = {}
    for p in PROGRAMS:
        if version == "paper" and p in DERICHE: out[p] = (_DERICHE_PAPER[p], False); continue
        if not R[p]: out[p] = (T0[p], False); continue        # LOOPer kept the initial program
        t = R[p][0]; out[p] = (deploy_untimed(t, p), t is None)
    return out

def looper_best_of(M):
    """time the top-M ranked schedules, deploy the fastest (timed policy)"""
    R = looper_ranked(); out = {}
    for p in PROGRAMS:
        ts = [t for t in R[p][:M] if t is not None]
        out[p] = deploy_timed(min(ts) if ts else None, p)
    return out

# ---------------- SOLO@M from the 5-seed scaling frontier (beam-30 list, FilterM, timed policy) ----------------
import sys as _sys
_sys.path.insert(0, "/workspace/verbose-enigma/Arch1-SemTokens/scaling_frontier_experiment")
import scaling_analyze_official as _FA
FRONTIER = {"paper": [glob.glob(f"{E}/scaling_frontier_l1_s{i}_*")[0] for i in range(5)],
            "final": [f"/workspace/wrapup/frontier_v3/dirs/s{i}" for i in range(5)]}

def frontier_records(D, B=30):
    m = _FA.load_json(_FA.meta_path(D, "benchmarks", B))
    progs = [p for p in m if m[p]["expert_time"] and m[p]["initial_time"]]
    R = _FA.ranked_records(D, "benchmarks", B, progs, {p: T0[p] for p in progs})
    return {p: [(lg, t) for (_r, _s, lg, t) in R[p]] for p in progs}

def solo_at_M(version, M):
    """{seed: {prog: deployed time}} over 150; FilterM: legality-check in rank order, time the first M legal,
    keep the fastest, or the untransformed program if all are slower. Deriche -> t0."""
    out = {}
    for i, D in enumerate(FRONTIER[version]):
        R = frontier_records(D); d = {}
        for p in PROGRAMS:
            if p in DERICHE or p not in R: d[p] = T0[p]; continue
            ts = [t for (lg, t) in R[p] if lg and t is not None][:M]
            d[p] = deploy_timed(min(ts) if ts else None, p)
        out[f"s{i}"] = d
    return out
