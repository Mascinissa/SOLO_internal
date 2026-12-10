"""Offline variant (tr_s0..s2): CPU fp32 beam-1 PolyBench predictions with the original and the camera-ready (v3)
inputs, like predict_old_vs_new.py did for SOLO@0 / stage 1. Work dirs under predict_v3/tr_s*_{old,new}."""
import json, os, shutil, subprocess, sys, yaml
E = "/workspace/verbose-enigma/Arch1-SemTokens/experiments"; H = "/workspace/wrapup/rebuild_repr"
INPUTS = {"old": ("/workspace/verbose-enigma/autoEncoders/program_autoencoder/experiments/baseline_pretrain_1.5m_20260418_111226/progRepr_benchmarks.pkl",
                  "/workspace/verbose-enigma/data/topScheds_benchmarks_compMap_TlibRunLooperRank_PlB-OMP_autoSkewUnroll.json"),
          "new": (f"{H}/v3/progRepr_benchmarks_v3.pkl", f"{H}/v3/topScheds_benchmarks_PlB-OMP_v3mapping.json")}
for s in range(3):
    src = f"{E}/wrapup_tr_perfSet_s{s}"
    for tag, (pkl, ts) in INPUTS.items():
        w = f"{H}/predict_v3/tr_s{s}_{tag}"
        if os.path.exists(f"{w}/eval_predictions_benchmarks_BS1.json"): continue
        os.makedirs(w, exist_ok=True)
        shutil.copytree(f"{src}/src", f"{w}/src", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(f"{src}/vocab.json", w)
        if not os.path.exists(f"{w}/best_model.pt"): os.symlink(f"{src}/best_model.pt", f"{w}/best_model.pt")
        c = yaml.safe_load(open(f"{src}/config.yaml"))
        c["data"]["custom_eval_sets"]["benchmarks"] = {"schedules_json": ts, "program_representation_pkl": pkl}
        yaml.safe_dump(c, open(f"{w}/config.yaml", "w"), sort_keys=False)
        r = subprocess.run([sys.executable, "src/evaluate.py", "--exp_dir", ".", "--ckpt_name", "best_model.pt", "--eval_set", "benchmarks",
                            "--beam_size", "1", "--device", "cpu"], cwd=w, capture_output=True, text=True)
        print(f"tr_s{s} {tag} exit {r.returncode}", r.stderr[-300:] if r.returncode else "", flush=True)
