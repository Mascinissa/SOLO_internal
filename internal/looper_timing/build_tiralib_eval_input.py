#!/usr/bin/env python3
"""Build a TiraLib-eval input JSON from LOOPer's model-guided top-k schedules.

For each program we take the top-k schedules (ranked by the LOOPer model's predicted speedup,
from results_full/topk_execution*.jsonl), convert each LOOPer `tiralib_sched_str` (TiraLib-native
format) into the "LM" schedule-string format the eval consumes, and emit:

    { program: { "top_predictions": [lm_str, ... (rank order)],
                 "top_targets": [],
                 "mapping_dict": { "new_name_to_orig_name": {name: name, ...},   # identity
                                   "orig_name_to_new_name": {name: name, ...} } } }

Conversion notes (LOOPer native -> LM), verified against the eval's own parser
`lm_schedule_string_to_tiralib` in new_agent_repro_code/src/schedule_string_utils.py:
  - `|`-separated actions -> `+`-separated LM tokens.
  - Multi-comp actions are EXPANDED to one token per computation (the LM parser requires a
    single `comp.` prefix per token, and the model represents same-action-on-N-comps as N tokens).
  - Abbreviations -> full names: R->Reverse, I->Interchange, P->Parallelize, T2->Tile2D,
    T3->Tile3D, U->Unroll, F(loop,comps=[a,b]) -> a.Fuse(b,loop).
  - SKEW: LOOPer emits 4 factors; the eval's Skew takes 2. We keep the two skewed loops and
    LOOPer's FIRST TWO factors -> `Skew(l1,l2,f1,f2)`; TiraLib auto-computes the last two.
    (Set --skew keep4 to instead keep all 4 factors; the eval will NOT parse those.)

Identity mapping_dict: the LM strings carry the REAL computation names, so new_name_to_orig_name
maps each name to itself (the eval applies it to every comp name in the string).

Usage:
  python3 build_tiralib_eval_input.py                 # -> looper_model_topk_predictions.json
  python3 build_tiralib_eval_input.py --k 10          # only top-10 per program
"""
import argparse
import glob
import json
import os
import re
import sys

SRC = "/workspace/verbose-enigma/new_agent_repro_code/src"
sys.path.insert(0, SRC)
from schedule_string_utils import lm_schedule_string_to_tiralib  # eval's own parser, for validation

ABBREV_TO_NAME = {"R": "Reverse", "I": "Interchange", "P": "Parallelize",
                  "T2": "Tile2D", "T3": "Tile3D", "U": "Unroll", "S": "Skew"}
TOKEN_RE = re.compile(r"^(?P<op>[A-Z][0-9]?)\((?P<args>.*),comps=\[(?P<comps>.*)\]\)$")


def convert_action(tok, skew_mode):
    """One LOOPer native action -> list of LM tokens (one per comp; Fuse -> single token)."""
    m = TOKEN_RE.match(tok)
    if not m:
        raise ValueError(f"unparseable action: {tok!r}")
    op, args, comps_raw = m.group("op"), m.group("args"), m.group("comps")
    comps = [c.strip().strip("'\"") for c in comps_raw.split(",") if c.strip()]
    if op == "F":  # fusion: args is the loop; comps=[first, second] -> first.Fuse(second, loop)
        if len(comps) != 2:
            raise ValueError(f"fusion needs 2 comps: {tok!r}")
        return [f"{comps[0]}.Fuse({comps[1]},{args})"]
    if op == "S":  # skew: keep the two loops + the FIRST TWO factors; TiraLib auto-computes the rest
        parts = args.split(",")
        if skew_mode == "keep4":
            args = ",".join(parts[:2] + parts[2:6])  # all 4 factors (the eval parser will NOT accept these)
        else:  # "first2" (default) — Skew(l1,l2,f1,f2), last two auto-computed
            args = ",".join(parts[:2] + parts[2:4])
    name = ABBREV_TO_NAME.get(op)
    if name is None:
        raise ValueError(f"unknown op {op!r} in {tok!r}")
    return [f"{c}.{name}({args})" for c in comps]


def tlib_to_lm(sched_str, skew_mode):
    if not sched_str:
        return ""
    lm_tokens = []
    for action in sched_str.split("|"):
        action = action.strip()
        if action:
            lm_tokens.extend(convert_action(action, skew_mode))
    return "+".join(lm_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="/workspace/looper_timing/results_full")
    ap.add_argument("--out", default="/workspace/looper_timing/looper_model_topk_predictions.json")
    ap.add_argument("--k", type=int, default=30, help="max schedules per program (rank order)")
    ap.add_argument("--skew", choices=["first2", "keep4"], default="first2",
                    help="first2: Skew(l1,l2,f1,f2) keep LOOPer's first two factors (eval-parseable, "
                         "last two auto-computed); keep4: keep all 4 factors (eval will NOT parse)")
    ap.add_argument("--dedup", action="store_true", help="drop duplicate schedules within a program (keep rank order)")
    ap.add_argument("--benchmarks-dir", default="/workspace/generated_benchmarks")
    ap.add_argument("--no-empty", action="store_true",
                    help="do NOT prepend the empty schedule '' (which the eval runs to get the initial time)")
    args = ap.parse_args()

    # gather ranked top-k tiralib_sched_str per program
    prog = {}
    for f in glob.glob(os.path.join(args.results_dir, "topk_execution*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            prog.setdefault(r["run_id"], []).append((r["rank"], r.get("tiralib_sched_str") or ""))

    out = {}
    n_sched = n_skip_empty = 0
    convert_errors = []
    validate_errors = []
    for run_id, ranked in sorted(prog.items()):
        name = run_id[:-len("__model")] if run_id.endswith("__model") else run_id  # program name
        ranked.sort(key=lambda x: x[0])
        preds, seen = [], set()
        for rank, tlib in ranked[:args.k]:
            if not tlib:
                n_skip_empty += 1
                continue
            try:
                lm = tlib_to_lm(tlib, args.skew)
            except Exception as e:  # noqa
                convert_errors.append((name, rank, str(e), tlib))
                continue
            # validate: the eval's parser must accept it (identity mapping)
            try:
                lm_schedule_string_to_tiralib(lm)
            except Exception as e:  # noqa
                validate_errors.append((name, rank, type(e).__name__, lm, tlib))
                continue
            if args.dedup and lm in seen:
                continue
            seen.add(lm)
            preds.append(lm)
            n_sched += 1
        if not preds:
            continue
        comp_names = sorted({n for p in preds for n in re.findall(r"(\w+)\.", p)}
                            | {n for p in preds for n in re.findall(r"\.Fuse\((\w+),", p)})
        ident = {n: n for n in comp_names}
        out[name] = {"top_predictions": preds, "top_targets": [],
                     "mapping_dict": {"new_name_to_orig_name": ident, "orig_name_to_new_name": ident}}

    # Prepend the empty schedule "" (untransformed program) to EVERY program's top_predictions so
    # the eval measures the initial execution time, and add programs that had no model schedule
    # (cholesky/ludcmp/trisolv kept the initial; doitgen MINI/XLARGE crashed) so they get a baseline too.
    add_empty = not args.no_empty
    bench = sorted(os.path.basename(p.rstrip("/")) for p in glob.glob(os.path.join(args.benchmarks_dir, "*/")))
    n_empty_only = 0
    if add_empty:
        for progname in bench:
            if progname in out:
                out[progname]["top_predictions"] = [""] + out[progname]["top_predictions"]
            else:
                out[progname] = {"top_predictions": [""], "top_targets": [],
                                 "mapping_dict": {"new_name_to_orig_name": {}, "orig_name_to_new_name": {}}}
                n_empty_only += 1
    out = {k: out[k] for k in sorted(out)}

    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)

    print(f"wrote {args.out}")
    print(f"  programs: {len(out)} (empty-only added: {n_empty_only}) | transformed schedules: {n_sched} "
          f"| empty '' baseline prepended: {add_empty}")
    print(f"  convert errors: {len(convert_errors)} | validate (eval-parser) errors: {len(validate_errors)}")
    for name, rank, etype, lm, tlib in validate_errors[:8]:
        print(f"    VALIDATE {name} rank{rank}: {etype}\n      lm={lm}\n      tlib={tlib}")
    for name, rank, err, tlib in convert_errors[:8]:
        print(f"    CONVERT {name} rank{rank}: {err}\n      tlib={tlib}")


if __name__ == "__main__":
    main()
