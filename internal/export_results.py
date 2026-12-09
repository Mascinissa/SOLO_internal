#!/usr/bin/env python3
"""INTERNAL: export the frozen PolyBench results behind the paper into results/ (the bundle the paper scripts read).

Reads the lab workspace (/workspace/verbose-enigma, /workspace/wrapup); writes gzipped JSON with one schema:
a "measurement" is the raw evaluator record {"success", "execution_times", "harness", "comment"} or null if the
schedule was never measured. Schedules are LM strings with comp-level names (compNN), as the model emits them,
except the cost-model LOOPer list, which uses real computation names (see each file's "notes").

    python internal/export_results.py --out results
"""
import argparse, csv, glob, gzip, json, os, re, sys

VE = "/workspace/verbose-enigma"; E = f"{VE}/Arch1-SemTokens/experiments"; W = "/workspace/wrapup"
TS = f"{VE}/data/topScheds_benchmarks_compMap_TlibRunLooperRank_PlB-OMP_autoSkewUnroll_cameraready.json"
TEN = [f"function_{k}_{z}" for k in ("gemver", "gramschmidt") for z in ("MINI", "SMALL", "MEDIUM", "LARGE", "XLARGE")]


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(obj, f)
    print(f"wrote {path} ({os.path.getsize(path)/1e6:.1f} MB)")


def slim(e):
    return None if e is None else {k: e.get(k) for k in ("success", "execution_times", "harness", "comment")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); a = ap.parse_args(); R = a.out
    ts = json.load(open(TS))
    progs = sorted(ts["top_schedules_per_program"])
    # ---- baselines ----
    gcc = {r["benchmark"]: (float(r["gcc-O3"]), float(r["Pluto"])) for r in csv.DictReader(open("/workspace/paper_figures/fig5_pluto_comparison/pluto_numbers.csv"))}
    base = {p: {"expert_schedule": ts["top_schedules_per_program"][p][0][0], "expert_time": ts["top_schedules_per_program"][p][0][1],
                "t0": ts["initial_execution_times"][p], "gcc_O3": gcc[p][0], "pluto": gcc[p][1],
                "name_mapping": ts["mapping_dict"][p]["new_name_to_orig_name"]} for p in progs}
    dump({"programs": base, "units": "milliseconds",
          "notes": "expert = LOOPer execution-guided search: its highest-ranked schedule the toolchain can run, re-timed under "
                   "the official PolyBench-OMP harness (untransformed if slower). gcc -O3 / Pluto: same machine and harness."},
         f"{R}/polybench_baselines.json.gz")

    # ---- single-shot predictions (camera-ready inputs: gemver + gramschmidt picks from the rebuilt inputs, CPU) ----
    picks = json.load(open(f"{W}/rebuild_repr/picks_old_vs_new.json"))
    v3res = json.load(open(f"{E}/wrapup_reprfix_retime_plbomp_20261123/performance_results_benchmarks_BS15.json"))
    n2o = {p: ts["mapping_dict"][p]["new_name_to_orig_name"] for p in progs}
    o2n = {p: {v: k for k, v in m.items()} for p, m in n2o.items()}
    def to_comp(s, p):
        if not s: return s
        s = re.sub(r"\b[A-Za-z_]\w*(?=\.)", lambda m: o2n[p].get(m.group(0), m.group(0)), s)
        return re.sub(r"Fuse\(([A-Za-z_]\w*),", lambda m: f"Fuse({o2n[p].get(m.group(1), m.group(1))},", s)

    def single_shot(results_file, model_key):
        r = json.load(open(results_file)); out = {}
        for p in progs:
            if p.startswith("function_deriche_"): continue                     # SOLO cannot represent deriche
            if p in TEN:
                s_real = picks[p][f"{model_key}_new"]
                out[p] = {"schedule": to_comp(s_real, p), "measurement": slim(v3res[p].get(s_real)) if s_real else None,
                          "source": "camera-ready rebuilt input (CPU pick)"}
            else:
                (s, e), = r[p].items()
                out[p] = {"schedule": s, "measurement": slim(e)}
        return out
    for i in range(7):
        d = glob.glob(f"{E}/foldin_l1_s{i}_*")[0]
        dump({"model": f"checkpoints/stage2/seed{i}", "programs": single_shot(f"{d}/performance_results_benchmarks_BS1.json", f"foldin_s{i}")},
             f"{R}/solo0/seed{i}.json.gz")
    dump({"model": "checkpoints/stage1", "programs": single_shot(f"{E}/wrapup_stage1_plbomp_20261122/performance_results_benchmarks_BS1.json", "stage1")},
         f"{R}/stage1.json.gz")

    # ---- cost-model-guided LOOPer: its top-30 ranked schedules, all executed (real names) ----
    L = f"{E}/looper_model_topk_plbomp_20260905_170421"
    lp, lr = json.load(open(f"{L}/eval_predictions_benchmarks_BS31.json")), json.load(open(f"{L}/performance_results_benchmarks_BS31.json"))
    dump({"programs": {p: [{"rank": i + 1, "schedule": s, "measurement": slim(lr.get(p, {}).get(s))}
                           for i, s in enumerate([x for x in lp[p]["top_predictions"] if x != ""])] for p in progs},
          "untransformed": {p: slim(lr.get(p, {}).get("")) for p in progs},
          "notes": "rank order = LOOPer cost-model prediction; schedules use real computation names"},
         f"{R}/looper_costmodel_top30.json.gz")

    # ---- SOLO@M frontier: 5 seeds x 13 decode widths (camera-ready: gemver/gramschmidt re-decoded) ----
    for i in range(5):
        D = f"{W}/frontier_v3/dirs/s{i}"; out = {}
        for f in sorted(glob.glob(f"{D}/beam_meta_benchmarks_BS*.json")):
            B = int(re.search(r"BS(\d+)", f).group(1))
            meta, res = json.load(open(f)), json.load(open(f"{D}/performance_results_benchmarks_BS{B}.json"))
            out[f"BS{B}"] = {p: [{"rank": b["rank"], "schedule": b["schedule"], "score": b.get("score"),
                                  "measurement": slim(res.get(p, {}).get(b["schedule"]))} for b in meta[p]["beams"]] for p in meta}
        dump({"model": f"checkpoints/stage2/seed{i}", "decodes": out}, f"{R}/frontier/seed{i}.json.gz")

    # ---- execution-guided LOOPer: the expert's own search log + official timings of the schedules it would hold ----
    sys.path.insert(0, f"{W}/fig2_expertrun")
    from expertrun_common import load
    timings = {}
    for f in glob.glob(f"{E}/wrapup_fig2_expertrun_r*_plbomp/performance_results_benchmarks_BS*.json"):
        for p, v in json.load(open(f)).items():
            for s, e in v.items(): timings.setdefault(p, {})[s] = slim(e)
    log = {}
    for p in progs:
        init, entries = load(p)
        log[p] = {"looper_initial_time": init, "executions": [[s, t] for s, t in entries]}
    dump({"search_log": log, "official_timings": timings,
          "notes": "executions[0] is the initial run; times are LOOPer's own (min over its runs); schedules are comp-mapped "
                   "LM strings (autoUnrollLevel + autoSkewFactors, as in the expert list). official_timings: PolyBench-OMP."},
         f"{R}/execguided_expert_search.json.gz")

    # ---- search cost (Fig 3 / §5.4) ----
    runs = {}
    for f in glob.glob(f"{VE}/looper_timing/results_full/runs_meta*.jsonl"):
        for l in open(f):
            m = json.loads(l)
            if m.get("search_time_ms") is not None:
                runs.setdefault(m["variant"], {})[m["kernel"]] = {"search_time_ms": m["search_time_ms"], "budget_totals": m.get("budget_totals")}
    fig3 = list(csv.DictReader(open("/workspace/paper_figures/fig3_pareto/fig3_data.csv")))
    dump({"looper_runs": runs, "per_program_wall_s": {(r["method"] + " " + r["label"]): float(r["wall_s"]) for r in fig3},
          "notes": "looper_runs: instrumented LOOPer campaign (successful attempt per program). per_program_wall_s: SOLO and "
                   "cost-model points of Fig 3 from the wall-clock study (SOLO@0 = 61 ms forward pass)."},
         f"{R}/search_cost.json.gz")


if __name__ == "__main__":
    main()
