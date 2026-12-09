"""Stage-2 data collection: measure the stage-1 model's own candidates once, offline.

This produced the three measurement files the paper's stage 2 consumes (shipped in the data release, so you only
need this to re-collect, e.g. for a new compiler, expert or machine):
  onPolicy_training_perf_measurments_BS5.json  {prog: {"expert_top5": {sched: t}, "BS5_predictions": {sched: t|null}}}
  onPolicy_training_feasibility_BS15.json      {prog: {sched: "Runnable" | "invalid/illegal"}}
  performance_results_training_BSinit.json     {prog: {"": <evaluator record of the untransformed program>}}
where t = minimum over the timed runs (the measurement policy of the paper's training data) and null = rejected.
expert_top5 holds the expert's top 5 and the untransformed program "", re-timed, minus those > 10% slower than the
fastest of them.

Workflow (each step is a separate command; the measurements are the expensive part, run them on a cluster):
  1. decode   python -m solo.infer.predict --exp_dir RUN --ckpt_name best_model.pt --eval_set training --beam_size 5
              python -m solo.infer.predict --exp_dir RUN --ckpt_name best_model.pt --eval_set training --beam_size 15
              python -m solo.train.collect_candidates expert --exp_dir RUN      # LOOPer's top-5 + "" per program
  2. measure  python -m solo.measure.performance --exp_dir RUN --eval_set training --beam_size 5   [--local]
              python -m solo.measure.performance --exp_dir RUN --eval_set training --beam_size 6   [--local] (expert list)
              python -m solo.measure.feasibility --exp_dir RUN --eval_set training --beam_size 15  [--local]
  3. convert  python -m solo.train.collect_candidates convert --exp_dir RUN --out DIR
RUN is a directory with config.yaml (data + model) and the stage-1 checkpoint (best_model.pt, vocab.json).
"""
import argparse, json, os


def _min_time(rec):
    ts = (rec or {}).get("execution_times")
    return min(ts) if rec and rec.get("success") and ts else None


def write_expert_predictions(exp_dir, k=5):
    """predictions file (BS6) listing, per training program, the empty schedule + LOOPer's top-k schedules"""
    import yaml
    cfg = yaml.safe_load(open(os.path.join(exp_dir, "config.yaml")))
    ts = json.load(open(cfg["data"]["schedules_json"]))
    train = set(json.load(open(cfg["data"]["splits_json"]))["training_program_names"])
    out = {p: {"top_predictions": list(dict.fromkeys([""] + [s for s, _ in v[:k]])), "top_targets": [],
               "mapping_dict": ts["mapping_dict"][p]}
           for p, v in ts["top_schedules_per_program"].items() if p in train}
    path = os.path.join(exp_dir, f"eval_predictions_training_BS{k + 1}.json")
    json.dump(out, open(path, "w")); print(f"wrote {path} ({len(out)} programs)")


def convert(exp_dir, out_dir, k=5):
    r5 = json.load(open(os.path.join(exp_dir, "performance_results_training_BS5.json")))
    rx = json.load(open(os.path.join(exp_dir, f"performance_results_training_BS{k + 1}.json")))
    f15 = json.load(open(os.path.join(exp_dir, "feasibility_results_training_BS15.json")))
    os.makedirs(out_dir, exist_ok=True)
    perf, init, feas = {}, {}, {}
    for p in r5:
        ex = rx.get(p, {})
        # the expert's re-timed top-k plus the untransformed program (""), keeping those within 10% of the fastest
        # (the logic of the original notebook, baseline_repro_claudeExp71v33_20260620_154841/OnPol_json_gen1.ipynb)
        expert = {s: t for s, rec in ex.items() if (t := _min_time(rec)) is not None}
        best = min(expert.values(), default=None)
        perf[p] = {"expert_top5": {s: t for s, t in expert.items() if best / t >= 0.90} if best else {},
                   "BS5_predictions": {s: _min_time(rec) for s, rec in r5[p].items()}}
        if "" in ex: init[p] = {"": ex[""]}
    for p, v in f15.items():
        feas[p] = {s: ("Runnable" if rec.get("is_runnable") else "invalid/illegal") for s, rec in v.items()}
    for name, obj in (("onPolicy_training_perf_measurments_BS5.json", perf), ("onPolicy_training_feasibility_BS15.json", feas),
                      ("performance_results_training_BSinit.json", init)):
        json.dump(obj, open(os.path.join(out_dir, name), "w")); print(f"wrote {out_dir}/{name} ({len(obj)} programs)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["expert", "convert"])
    ap.add_argument("--exp_dir", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    write_expert_predictions(a.exp_dir) if a.step == "expert" else convert(a.exp_dir, a.out or os.path.join(a.exp_dir, "stage2_measurements"))
