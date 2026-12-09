#!/usr/bin/env python3
"""Build a timing round: for every budget M, walk the expert-rule window in LOOPer rank order and take the first
schedule whose runnability is unknown (stop at the first known-runnable one). Round 1 = first in each window."""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from expertrun_common import *
rnd = int(sys.argv[1])
known = {}                                    # (p, sched) -> runnable?  from earlier rounds
for f in glob.glob("/workspace/verbose-enigma/Arch1-SemTokens/experiments/wrapup_fig2_expertrun_r*_plbomp/performance_results_benchmarks_BS*.json"):
    for p, v in json.load(open(f)).items():
        for s, x in v.items(): known[(p, s)] = bool(x.get("success") and x.get("execution_times"))
need = {}
for p in sorted(TS["top_schedules_per_program"]):
    init, E = load(p)
    for M in range(len(E)):
        for s in window(init, E, M):
            if s == "": break
            k = known.get((p, s))
            if k is None: need.setdefault(p, set()).add(s); break
            if k: break
out = {p: {"top_predictions": [""] + sorted(v), "top_targets": [], "mapping_dict": TS["mapping_dict"][p]} for p, v in need.items()}
if not out: print("nothing left"); sys.exit()
bs = max(len(v["top_predictions"]) for v in out.values())
d = f"/workspace/verbose-enigma/Arch1-SemTokens/experiments/wrapup_fig2_expertrun_r{rnd}_plbomp"
os.makedirs(d, exist_ok=True)
json.dump(out, open(f"{d}/eval_predictions_benchmarks_BS{bs}.json", "w"), indent=1)
print(f"round {rnd}: programs {len(out)}, schedules {sum(len(v) for v in need.values())}, BS {bs}, dir {d}")
