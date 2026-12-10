"""SOLO end to end: stage 1 (behavioral cloning) -> stage-2 data -> stage 2 (self-improvement) -> SOLO@0 predictions.

    python -m solo.pipeline --out runs/seed0 --seed 0                 # stage 2 from the paper's stage-1 checkpoint
    python -m solo.pipeline --out runs/full --stage1 train --seed 0   # stage 1 from scratch, then stage 2
    python -m solo.pipeline --out runs/seed0 --only predict           # one step
    python -m solo.pipeline --out runs/smoke --smoke --device cpu     # 1-epoch wiring check

Steps (each skipped if its output exists, unless --force). Names follow the paper (§4.4-4.5):
  stage1          stage 1, behavioral cloning of the expert, into OUT/stage1 + its SOLO@0 predictions
                  (solo.train.behavioral_cloning). Only with --stage1 train; by default stage 2 starts from
                  checkpoints/stage1, the paper's stage-1 model
  anchor_targets  anchor target y+ per program: the fastest of the stage-1 model's measured top-5 candidates, the
                  expert y* and the empty schedule              -> generated/anchor_targets.json  (solo.train.build_anchor_targets)
  legal_set       legal set L(x): measured legal candidates + y* + empty, each with its reward r(x, y)
                                                                -> generated/legal_set.json  (solo.train.build_legal_set)
  rejected_set    rejected set R(x): the program's own rejected top-15 candidates the stage-1 model scores highest
                  (at most max_rejected), added to L(x)        -> generated/legal_and_rejected_sets.json  (solo.train.build_rejected_set)
  stage2          stage 2, self-improvement: one pass of anchor + ranking + legality terms from the stage-1 model
                                                                -> last_model.pt  (solo.train.self_improvement)
  predict         SOLO@0 (beam-1) predictions for the evaluation sets  (solo.infer.predict)

Configs: configs/data.yaml (paths, relative to data_root), configs/model.yaml, configs/stage1_behavioral_cloning.yaml,
configs/stage2_self_improvement.yaml. --seed applies to stage 2; stage 1 uses its config's seed (the paper's 7 stage-2
seeds share one stage-1 model).

Stage-2 measurements (configs/data.yaml: stage2_measurements) are the paper stage-1 model's own candidates, measured once.
A retrained stage-1 model uses them as is only if it equals the paper's (it does on an A100, see docs/PROVENANCE.md);
otherwise re-collect them for the new model (solo.train.measure_candidates) and point data.yaml at the new files.
"""
import argparse, copy, os, subprocess, sys
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = ["stage1", "anchor_targets", "legal_set", "rejected_set", "stage2", "predict"]


def load_yaml(p):
    with open(p) as f:
        return yaml.safe_load(f)


def resolve(d, root):
    """make every relative path string in the data config absolute w.r.t. data_root"""
    if isinstance(d, dict): return {k: resolve(v, root) for k, v in d.items()}
    if isinstance(d, list): return [resolve(v, root) for v in d]
    if isinstance(d, str) and not os.path.isabs(d) and ("/" in d or d.endswith((".json", ".pkl"))):
        return os.path.join(root, d)
    return d


def run(module, *args):
    cmd = [sys.executable, "-m", module, *map(str, args)]
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="run directory (generated data + model + predictions)")
    ap.add_argument("--data_config", default=os.path.join(REPO, "configs/data.yaml"))
    ap.add_argument("--model_config", default=os.path.join(REPO, "configs/model.yaml"))
    ap.add_argument("--stage1_config", default=os.path.join(REPO, "configs/stage1_behavioral_cloning.yaml"))
    ap.add_argument("--stage2_config", default=os.path.join(REPO, "configs/stage2_self_improvement.yaml"))
    ap.add_argument("--data_root", default=None, help="overrides data_root in the data config")
    ap.add_argument("--stage1", choices=["checkpoint", "train"], default="checkpoint",
                    help="checkpoint: start stage 2 from --stage1_ckpt (default: the paper's); train: train stage 1 "
                         "from scratch into OUT/stage1 and start stage 2 from it")
    ap.add_argument("--stage1_ckpt", default=os.path.join(REPO, "checkpoints/stage1/best_model.pt"))
    ap.add_argument("--stage1_vocab", default=os.path.join(REPO, "checkpoints/stage1/vocab.json"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eval_sets", nargs="+", default=["synthetic_heldout", "polybench"])
    ap.add_argument("--only", choices=STEPS, default=None)
    ap.add_argument("--force", action="store_true", help="rerun steps whose outputs already exist")
    ap.add_argument("--smoke", action="store_true", help="1 epoch, no warmup: wiring check only")
    ap.add_argument("--from_checkpoint", default=None,
                    help="dir with a trained stage-2 model (last_model.pt + vocab.json), e.g. checkpoints/stage2/seed0: "
                         "skip training and only predict with it")
    args = ap.parse_args()
    if args.only == "stage1": args.stage1 = "train"

    dcfg = load_yaml(args.data_config)
    root = os.path.join(REPO, args.data_root or dcfg["data_root"])   # a relative data_root is relative to the repo
    data = resolve(dcfg["data"], root)
    meas = resolve(dcfg["stage2_measurements"], root)
    tools = dcfg.get("tools") or {}   # TiraLib / TiraStore paths, copied into each run's config for solo.measure
    model = load_yaml(args.model_config)["model"]
    training = load_yaml(args.stage2_config)["training"]
    if args.seed is not None: training["seed"] = args.seed
    training["device"] = args.device
    training1 = load_yaml(args.stage1_config)["training"]
    training1["device"] = args.device
    if args.smoke:
        training.update(epochs=1, warmup_epochs=0, rank_ramp_epochs=0)
        training1.update(epochs=1, warmup_epochs=0)

    out = os.path.abspath(args.out); gen = os.path.join(out, "generated"); os.makedirs(gen, exist_ok=True)
    if args.from_checkpoint:
        import shutil
        for f in ("last_model.pt", "vocab.json"):
            shutil.copy(os.path.join(args.from_checkpoint, f), out)
        args.only = "predict"
    f_anchor, f_legal, f_sets = (os.path.join(gen, n) for n in ("anchor_targets.json", "legal_set.json", "legal_and_rejected_sets.json"))
    steps = [args.only] if args.only else STEPS
    todo = lambda step, path: step in steps and (args.force or not os.path.exists(path))

    if args.stage1 == "train":
        s1 = os.path.join(out, "stage1"); os.makedirs(s1, exist_ok=True)
        with open(os.path.join(s1, "config.yaml"), "w") as f:
            yaml.safe_dump({**tools, "model": copy.deepcopy(model), "training": training1, "data": data}, f, sort_keys=False)
        if todo("stage1", os.path.join(s1, "results.json")):
            run("solo.train.behavioral_cloning", "--exp_dir", s1)
        if "stage1" in steps:
            for es in args.eval_sets:
                if args.force or not os.path.exists(os.path.join(s1, f"eval_predictions_{es}_BS1.json")):
                    run("solo.infer.predict", "--exp_dir", s1, "--ckpt_name", "best_model.pt", "--eval_set", es,
                        "--beam_size", 1, "--device", args.device)
        args.stage1_ckpt, args.stage1_vocab = os.path.join(s1, "best_model.pt"), os.path.join(s1, "vocab.json")
        print("[stage1] stage 2 starts from", args.stage1_ckpt, "; stage-2 measurements:", meas["top5_runtimes"],
              "(the paper stage-1 model's candidates; see the module docstring)", flush=True)

    if todo("anchor_targets", f_anchor):
        run("solo.train.build_anchor_targets", "--top5_runtimes", meas["top5_runtimes"], "--untransformed_runtimes", meas["untransformed_runtimes"],
            "--expert", data["schedules_json"], "--out", f_anchor)
    if todo("legal_set", f_legal):
        run("solo.train.build_legal_set", "--top5_runtimes", meas["top5_runtimes"], "--untransformed_runtimes", meas["untransformed_runtimes"],
            "--expert", data["schedules_json"], "--vocab", args.stage1_vocab, "--out", f_legal)
    if todo("rejected_set", f_sets):
        score_cfg = os.path.join(gen, "score_model_config.yaml")
        with open(score_cfg, "w") as f:
            yaml.safe_dump({"model": model, "data": {"program_representation_pkls": data["program_representation_pkls"]}}, f)
        run("solo.train.build_rejected_set", "--legal_set", f_legal, "--top15_legality", meas["top15_legality"],
            "--top5_runtimes", meas["top5_runtimes"], "--vocab", args.stage1_vocab, "--model_config", score_cfg,
            "--stage1_ckpt", args.stage1_ckpt, "--length_exponent", training["length_exponent"],
            "--max_rejected", training["max_rejected"], "--device", args.device, "--out", f_sets)

    cfg = {**tools, "model": copy.deepcopy(model),
           "training": dict(training, warm_start_ckpt=args.stage1_ckpt, fixed_vocab_json=args.stage1_vocab),
           "data": dict(data, anchor_targets_file=f_anchor, legal_and_rejected_sets_file=f_sets)}
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    if todo("stage2", os.path.join(out, "last_model.pt")):
        run("solo.train.self_improvement", "--exp_dir", out)
    if "predict" in steps:
        for es in args.eval_sets:
            if args.force or not os.path.exists(os.path.join(out, f"eval_predictions_{es}_BS1.json")):
                run("solo.infer.predict", "--exp_dir", out, "--ckpt_name", "last_model.pt", "--eval_set", es,
                    "--beam_size", 1, "--device", args.device)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
