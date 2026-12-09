#!/usr/bin/env python3
"""Re-decode the scaling-frontier beams (5 seeds x 13 widths) with the v3 PolyBench inputs (original representation,
except gemver + gramschmidt rebuilt from the executed sources; gramschmidt name mapping updated). CPU fp32 (author:
CPU picks accepted). Only the 10 gemver/gramschmidt programs are used downstream; the rest is kept from the paper's
GPU decodes. Work dirs only; experiment folders are not written."""
import glob, os, re, subprocess, sys
A = "/workspace/verbose-enigma/Arch1-SemTokens"
V3 = "/workspace/wrapup/rebuild_repr/v3"
W = "/workspace/wrapup/frontier_v3/decode"
BEAMS = [int(b) for b in os.environ.get("BEAMS", "1 2 3 4 5 6 7 8 10 15 20 25 30").split()]
SEEDS = os.environ.get("SEEDS", "0 1 2 3 4").split()
for s in SEEDS:
    src = glob.glob(f"{A}/experiments/scaling_frontier_l1_s{s}_*")[0]
    w = f"{W}/s{s}"; os.makedirs(w, exist_ok=True)
    cfg = open(f"{src}/config.yaml").read()
    cfg = re.sub(r'(benchmarks:\s*\n\s*schedules_json:\s*)"?[^"\n]+"?', lambda m: m.group(1) + f'"{V3}/topScheds_benchmarks_PlB-OMP_v3mapping.json"', cfg)
    cfg = re.sub(r'(benchmarks:\s*\n\s*schedules_json:[^\n]*\n\s*program_representation_pkl:\s*)"?[^"\n]+"?', lambda m: m.group(1) + f'"{V3}/progRepr_benchmarks_v3.pkl"', cfg)
    assert "progRepr_benchmarks_v3.pkl" in cfg
    open(f"{w}/config.yaml", "w").write(cfg)
    for f in ("last_model.pt", "vocab.json"):
        if not os.path.exists(f"{w}/{f}"): os.symlink(f"{src}/{f}", f"{w}/{f}")
    for B in BEAMS:
        if os.path.exists(f"{w}/beam_meta_benchmarks_BS{B}.json"): continue
        r = subprocess.run([sys.executable, f"{A}/scaling_frontier_experiment/scaling_decode.py", "--exp_dir", w, "--config", f"{w}/config.yaml",
                            "--eval_set", "benchmarks", "--beam_size", str(B), "--device", "cpu"], capture_output=True, text=True)
        print(f"s{s} BS{B} exit {r.returncode}", r.stderr[-400:] if r.returncode else "", flush=True)
