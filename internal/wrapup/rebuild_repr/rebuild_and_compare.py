#!/usr/bin/env python3
"""Rebuild the model's PolyBench input (program representation) from an annotations zip and compare it, program by
program, with the representation the paper's models used (progRepr_benchmarks.pkl).

Pipeline = the one that built progRepr_benchmarks.pkl: annotations -> computation representation -> computation
embeddings (computation AE baseline_pretrain_1.5m_20260417_190351, CPU) -> program representation.
Usage: python rebuild_and_compare.py <annot_zip> <work_dir>
"""
import os, pickle, subprocess, sys, shutil
import numpy as np
annot, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
HERE = os.path.dirname(os.path.abspath(__file__))
COMPAE = os.path.join(HERE, "compAE")                       # copy of the comp-AE experiment (config device=cpu)
PAE = "/workspace/verbose-enigma/autoEncoders/program_autoencoder"
REF = f"{PAE}/experiments/baseline_pretrain_1.5m_20260418_111226/progRepr_benchmarks.pkl"
stem = os.path.splitext(os.path.basename(annot))[0].split("_", 1)[1]

def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-2000:], r.stderr[-2000:]); sys.exit(1)
    return r.stdout

run([sys.executable, "src/generate_computation_representation.py", "--exp_dir", ".", "--data_zip", annot], COMPAE)
run([sys.executable, "src/generate_computation_embedding.py", "--exp_dir", ".", "--data_pkl", f"compRepr_{stem}.pkl"], COMPAE)
os.makedirs(work, exist_ok=True)
shutil.copy(f"{PAE}/config.yaml", work)
for f in (f"compRepr_{stem}.pkl", f"compEmbedd_{stem}.pkl"):
    shutil.move(os.path.join(COMPAE, f), os.path.join(work, f))
out = run([sys.executable, f"{PAE}/generate_program_representation.py", "--exp_dir", work,
           "--data_zip_paths", annot, "--comp_embed_paths", os.path.join(work, f"compEmbedd_{stem}.pkl")], PAE)
print("\n".join(l for l in out.splitlines() if "Exception" in l))
new = pickle.load(open(os.path.join(work, f"progRepr_{stem}.pkl"), "rb"))
ref = pickle.load(open(REF, "rb"))

def flat(v):
    return np.concatenate([np.asarray(x, dtype=float).ravel() for x in v]) if isinstance(v, (list, tuple)) else np.asarray(v, float).ravel()
def maxdiff(a, b):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b): return float("inf")
        return max((maxdiff(x, y) for x, y in zip(a, b)), default=0.0)
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.abs(a - b).max()) if a.shape == b.shape and a.size else (0.0 if a.shape == b.shape else float("inf"))

rows = []
for p in sorted(set(new) | set(ref)):
    if p not in new: rows.append((p, "MISSING in rebuild")); continue
    if p not in ref: rows.append((p, "not in reference")); continue
    d = maxdiff(new[p], ref[p]); rows.append((p, "same" if d < 1e-4 else f"DIFFERS (max|diff| {d:.3g})"))
with open(os.path.join(work, "compare_vs_reference.txt"), "w") as f:
    for p, s in rows: f.write(f"{p}\t{s}\n")
same = sum(s == "same" for _, s in rows)
print(f"rebuilt {len(new)}, reference {len(ref)}: same {same}")
for p, s in rows:
    if s != "same": print(" ", p, s)
