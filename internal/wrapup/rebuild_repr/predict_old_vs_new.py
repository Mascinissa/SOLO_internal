#!/usr/bin/env python3
"""Effect of the stale PolyBench inputs on predictions: CPU fp32 beam-1 predictions of each model with
(a) the original inputs (progRepr_benchmarks.pkl) and (b) inputs rebuilt from the executed sources
(cppsZip_benchmarksPlBH.zip), the 60 differing programs replaced. Same precision for both, so only the input differs.
Experiment folders are never written: each run gets its own work dir with symlinked weights.
"""
import glob, json, os, pickle, re, shutil, subprocess, sys
H = "/workspace/wrapup/rebuild_repr"
E = "/workspace/verbose-enigma/Arch1-SemTokens/experiments"
REF = "/workspace/verbose-enigma/autoEncoders/program_autoencoder/experiments/baseline_pretrain_1.5m_20260418_111226/progRepr_benchmarks.pkl"
TS = "/workspace/verbose-enigma/data/topScheds_benchmarks_compMap_TlibRunLooperRank_PlB-OMP_autoSkewUnroll.json"

# corrected inputs: reference with the differing programs replaced by the rebuilt ones
diff = [l.split("\t")[0] for l in open(f"{H}/work_plbh/repr/compare_vs_reference.txt") if "\tDIFFERS" in l]
ONLY = os.environ.get("ONLY_KERNELS")          # v3: replace only these kernels (author, 2026-11-23)
if ONLY: diff = [p for p in diff if any(p.startswith(f"function_{k}_") for k in ONLY.split(","))]
V = os.environ.get("VTAG", "v2")
ref = pickle.load(open(REF, "rb")); new = pickle.load(open(f"{H}/work_plbh/repr/progRepr_benchmarksPlBH.pkl", "rb"))
v2 = dict(ref); v2.update({p: new[p] for p in diff})
os.makedirs(f"{H}/{V}", exist_ok=True)
pickle.dump(v2, open(f"{H}/{V}/progRepr_benchmarks_{V}.pkl", "wb"), protocol=pickle.HIGHEST_PROTOCOL)
ts = json.load(open(TS)); maps = json.load(open(f"{H}/work_plbh/comp_mappings_from_new_sources.json"))
for p in ts["mapping_dict"]:
    if p.startswith("function_gramschmidt_"): ts["mapping_dict"][p] = maps[p]   # only gramschmidt's names changed
json.dump(ts, open(f"{H}/{V}/topScheds_benchmarks_PlB-OMP_{V}mapping.json", "w"))
print(f"{V} inputs: {len(diff)} programs replaced")

SEED_RE = re.compile(r"_(s\d)_")
MODELS = {"foldin_" + SEED_RE.search(d).group(1): (d, "last_model.pt") for d in sorted(glob.glob(f"{E}/foldin_l1_s*_*"))}
MODELS["stage1"] = (f"{E}/sft_baseline_repro_20260803_224608", "best_model.pt")
for name, (src, ckpt) in MODELS.items():
    for tag, pkl, tsj in (("old", REF, TS), ("new", f"{H}/{V}/progRepr_benchmarks_{V}.pkl", f"{H}/{V}/topScheds_benchmarks_PlB-OMP_{V}mapping.json")):
        w = f"{H}/predict/{name}_{tag}" if tag == "old" else f"{H}/predict_{V}/{name}_{tag}"
        if os.path.exists(f"{w}/eval_predictions_benchmarks_BS1.json"): continue
        os.makedirs(w, exist_ok=True)
        shutil.copytree(f"{src}/src", f"{w}/src", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(f"{src}/vocab.json", w)
        if not os.path.exists(f"{w}/{ckpt}"): os.symlink(f"{src}/{ckpt}", f"{w}/{ckpt}")
        cfg = open(f"{src}/config.yaml").read()
        cfg = re.sub(r'(benchmarks:\s*\n\s*schedules_json:\s*)"?[^"\n]+"?', lambda m: m.group(1) + f'"{tsj}"', cfg)
        cfg = re.sub(r'(benchmarks:\s*\n\s*schedules_json:[^\n]*\n\s*program_representation_pkl:\s*)"?[^"\n]+"?', lambda m: m.group(1) + f'"{pkl}"', cfg)
        assert tsj in cfg and pkl in cfg, name
        open(f"{w}/config.yaml", "w").write(cfg)
        r = subprocess.run([sys.executable, "src/evaluate.py", "--exp_dir", ".", "--ckpt_name", ckpt, "--eval_set", "benchmarks",
                            "--beam_size", "1", "--device", "cpu"], cwd=w, capture_output=True, text=True)
        print(name, tag, "exit", r.returncode, r.stderr[-300:] if r.returncode else "")
