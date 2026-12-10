"""Stage-2 data: the anchor target y+(x) of every training program (paper, §4.5).

y+(x) is the fastest schedule measured for the program among the stage-1 model's top-5 candidates, the expert's
schedules and the empty schedule (no transformation). A schedule slower than the untransformed program counts as the
empty schedule. The anchor term of stage 2 imitates y+(x).

Inputs (configs/data.yaml: stage2_measurements and data.schedules_json):
  --top5_runtimes           runtimes of the model's top-5 candidates and of the expert's top 5
  --untransformed_runtimes  t0(x), runtime of the untransformed program (median of its runs)
  --expert                  the expert's schedules (fallback when a program has no measurement)
Output: {"top_schedules_per_program": {prog: [[y+, time]]}, ...} (same schema as the expert file);
stage 2 reads entry [0][0]. Run by solo.pipeline (step anchor_targets).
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
    ap.add_argument("--top5_runtimes", required=True)
    ap.add_argument("--untransformed_runtimes", required=True)
    ap.add_argument("--expert", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    top = load(args.expert)
    tps = top["top_schedules_per_program"]
    onp = load(args.top5_runtimes)
    bsinit = load(args.untransformed_runtimes)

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
