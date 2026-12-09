"""Stage 1 data prep — runtime-ranked self-distillation targets.

For each training program, the target is the fastest *measured* schedule among the
model's own beam-5 generations, the expert, and the empty (do-nothing) schedule,
under the evaluator's fallback rule (a schedule slower than the initial time is
replaced by doing nothing). Output matches the topScheds schema, so it drops into
`train.py` as `schedules_json`.

Inputs (all shipped in the default data folder):
  --onpolicy   onPolicy_training_perf_measurments_BS5.json  (model gens + runtimes)
  --bsinit     performance_results_training_BSinit.json      (initial runtimes)
  --topscheds  topScheds_..._autoSkewUnroll.json             (expert schedule per program)
"""
import argparse
import json
import statistics as st


def load(p):
    with open(p) as f:
        return json.load(f)


def init_time(prog, bsinit, onp):
    e = bsinit.get(prog, {}).get("", {})
    ts = e.get("execution_times") if isinstance(e, dict) else None
    if ts:
        return st.median(ts)
    for src in ("expert_top5", "BS5_predictions"):
        t = onp.get(prog, {}).get(src, {}).get("")
        if t is not None:
            return t
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onpolicy", required=True)
    ap.add_argument("--bsinit", required=True)
    ap.add_argument("--topscheds", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    top = load(args.topscheds)
    tps = top["top_schedules_per_program"]
    onp = load(args.onpolicy)
    bsinit = load(args.bsinit)

    out_tps = {}
    n_relabel = n_expert_kept = n_empty = 0
    for prog, entries in tps.items():
        expert = entries[0] if entries else ["", None]
        if prog not in onp:
            out_tps[prog] = [expert]
            n_expert_kept += 1
            continue
        it = init_time(prog, bsinit, onp)
        # candidate schedule -> best legal measured runtime
        cands = {}
        d = onp[prog]
        for source in ("BS5_predictions", "expert_top5"):
            for s, t in d.get(source, {}).items():
                if t is not None and (s not in cands or t < cands[s]):
                    cands[s] = t
        if it is not None:
            cands[""] = min(cands.get("", float("inf")), it)  # empty == do-nothing
        if not cands:
            out_tps[prog] = [expert]
            n_expert_kept += 1
            continue
        best = min(cands, key=lambda s: cands[s])
        if it is not None and cands[best] >= it:  # nothing beats doing nothing
            best = ""
        out_tps[prog] = [[best, cands.get(best, it)]]
        n_relabel += 1
        if best == "":
            n_empty += 1

    with open(args.out, "w") as f:
        json.dump({"top_schedules_per_program": out_tps,
                   "meta": {"n_relabeled": n_relabel, "n_expert_kept": n_expert_kept,
                            "n_empty_target": n_empty}}, f)
    print(f"wrote {args.out}: relabeled={n_relabel} expert_kept={n_expert_kept} empty={n_empty}")


if __name__ == "__main__":
    main()
