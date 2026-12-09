#!/usr/bin/env python3
"""One cluster input with every distinct candidate the v3 decodes produce for the 10 gemver/gramschmidt programs
(5 seeds x 13 widths), written with real computation names (v3 mapping) and an identity mapping."""
import glob, json, re
V3 = json.load(open("/workspace/wrapup/rebuild_repr/v3/topScheds_benchmarks_PlB-OMP_v3mapping.json"))["mapping_dict"]
TEN = [f"function_{k}_{z}" for k in ("gemver", "gramschmidt") for z in ("MINI", "SMALL", "MEDIUM", "LARGE", "XLARGE")]
real = lambda s, m: re.sub(r"\bcomp\d\d\b", lambda x: m[x.group(0)], s)
cands = {p: [""] for p in TEN}
for f in sorted(glob.glob("decode/s*/beam_meta_benchmarks_BS*.json")):
    M = json.load(open(f))
    for p in TEN:
        for b in M[p]["beams"]:
            cands[p].append(real(b["schedule"], V3[p]["new_name_to_orig_name"]))
out = {}
for p, l in cands.items():
    l = list(dict.fromkeys(l)); names = sorted(set(V3[p]["new_name_to_orig_name"].values()))
    ident = {n: n for n in names}
    out[p] = {"top_predictions": l, "top_targets": [], "mapping_dict": {"new_name_to_orig_name": ident, "orig_name_to_new_name": ident}}
bs = max(len(v["top_predictions"]) for v in out.values())
json.dump(out, open(f"eval_predictions_benchmarks_BS{bs}.json", "w"), indent=1)
print("schedules", sum(len(v["top_predictions"]) for v in out.values()), "BS", bs, {p: len(v["top_predictions"]) for p, v in out.items()})
