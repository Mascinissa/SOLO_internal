"""Fig 2 execution-guided curve from the search that produced the expert (explrZip_benchmarks.zip).
At budget M (executions after the initial run), apply the expert-selection rule of extract_top_schedules.py
(LOOPer rank by its own min time; 10% window; stop at LOOPer speedup < 1; autoUnrollLevel + autoSkewFactors)
to the schedules executed so far; the held schedule is the first one in that window the toolchain can run
(official harness); if it runs slower than the untransformed program -> untransformed."""
import json, sys, zipfile
sys.path.insert(0, "/workspace/verbose-enigma/Arch1-SemTokens")
import re
from extract_top_schedules import tiralib_sched_str_to_lm_sched_str, get_comp_name_mappings
X = zipfile.ZipFile("/workspace/verbose-enigma/data/explrZip_benchmarks.zip")
TS = json.load(open("/workspace/verbose-enigma/data/topScheds_benchmarks_compMap_TlibRunLooperRank_PlB-OMP_autoSkewUnroll.json"))

def lm(sched_str, o2n):
    s = tiralib_sched_str_to_lm_sched_str(sched_str, o2n)
    s = re.sub(r"Unroll\([Ll]-?\d+,(\d+)\)", r"Unroll(L-1,\1)", s)
    return re.sub(r"Skew\(([Ll]-?\d+),([Ll]-?\d+),-?\d+,-?\d+\)", r"Skew(\1,\2,0,0)", s)

def load(p):
    d = json.loads(X.read(f"{p}/{p}_explored_schedules.json"))
    o2n = get_comp_name_mappings(d["program_annotation"], "comp_level")["orig_name_to_new_name"]
    entries = []
    for s in d["schedules_list"]:
        t = min(s["execution_times"]) if s.get("execution_times") else float("inf")
        entries.append((lm(s.get("tiralib_schedule_str") or "", o2n), t))
    return d["initial_execution_time"], entries

def window(init, entries, M, thr=0.1):
    """expert rule on the first M executions (+ the initial run at index 0)"""
    srt = sorted(entries[:M + 1], key=lambda e: e[1])
    top_sp = init / srt[0][1]; out = []
    for s, t in srt:
        sp = init / t
        if sp < top_sp * (1 - thr) or sp < 1: break
        out.append(s)
    return out
