#!/usr/bin/env python3
"""Cluster input to time, for the 60 programs whose inputs changed, every distinct top-1 pick made with the old and
with the corrected inputs (CPU predictions, all 8 models). Schedules are written with real computation names:
old-input picks through the old mapping (as in the paper), new-input picks through the corrected mapping."""
import json, re, glob
H = "/workspace/wrapup/rebuild_repr"
TS = json.load(open("/workspace/verbose-enigma/data/topScheds_benchmarks_compMap_TlibRunLooperRank_PlB-OMP_autoSkewUnroll.json"))
NEWMAP = json.load(open(f"{H}/work_plbh/comp_mappings_from_new_sources.json"))
diff = [l.split("\t")[0] for l in open(f"{H}/work_plbh/repr/compare_vs_reference.txt") if "\tDIFFERS" in l]
real = lambda s, m: re.sub(r"\bcomp\d\d\b", lambda x: m[x.group(0)], s)
picks, out = {}, {}
for w in sorted(glob.glob(f"{H}/predict/*_*")):
    name, tag = w.rsplit("/", 1)[1].rsplit("_", 1)
    P = json.load(open(f"{w}/eval_predictions_benchmarks_BS1.json"))
    for p in diff:
        m = (NEWMAP[p] if tag == "new" else TS["mapping_dict"][p])["new_name_to_orig_name"]
        s = real(P[p]["top_predictions"][0], m)
        picks.setdefault(p, {})[f"{name}_{tag}"] = s
for p, d in picks.items():
    scheds = list(dict.fromkeys([""] + list(d.values())))
    names = sorted(set(NEWMAP[p]["new_name_to_orig_name"].values()) | set(TS["mapping_dict"][p]["new_name_to_orig_name"].values()))
    ident = {n: n for n in names}
    out[p] = {"top_predictions": scheds, "top_targets": [], "mapping_dict": {"new_name_to_orig_name": ident, "orig_name_to_new_name": ident}}
bs = max(len(v["top_predictions"]) for v in out.values())
json.dump(out, open(f"{H}/eval_predictions_benchmarks_BS{bs}.json", "w"), indent=1)
json.dump(picks, open(f"{H}/picks_old_vs_new.json", "w"), indent=1)
print("programs", len(out), "schedules", sum(len(v["top_predictions"]) for v in out.values()), "BS", bs)
