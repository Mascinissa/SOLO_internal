"""SOLO end-to-end pipeline: stage-2 data building -> self-improvement training -> single-shot predictions.

    python -m solo.pipeline --out runs/seed0 --seed 0                 # full stage 2 from the shipped stage-1 checkpoint
    python -m solo.pipeline --out runs/seed0 --only predict           # one step
    python -m solo.pipeline --out runs/smoke --smoke --device cpu     # 1-epoch wiring check

Steps (each skipped if its output exists, unless --force):
  targets    anchor targets: fastest measured schedule among the stage-1 model's beam-5 generations, the expert
             and the empty schedule                                       (solo.train.build_targets)
  candidates legal candidates with their runtime-graded rewards          (solo.train.build_candidates)
  illegal    each program's own illegal generations, scored by the stage-1 model, top 8 kept
                                                                          (solo.train.build_illegal)
  train      one self-improvement pass from the stage-1 checkpoint       (solo.train.self_improve)
  predict    beam-1 predictions for the evaluation sets                  (solo.infer.predict)

Configs: configs/data.yaml (paths, relative to data_root), configs/model.yaml, configs/stage2_self_improve.yaml.
Stage 1 (cloning) is not rerun here: its checkpoint ships in checkpoints/stage1/. To retrain it, see solo.train.sft.
"""
import argparse, copy, os, subprocess, sys
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = ["targets", "candidates", "illegal", "train", "predict"]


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
    ap.add_argument("--stage_config", default=os.path.join(REPO, "configs/stage2_self_improve.yaml"))
    ap.add_argument("--data_root", default=None, help="overrides data_root in the data config")
    ap.add_argument("--stage1_ckpt", default=os.path.join(REPO, "checkpoints/stage1/best_model.pt"))
    ap.add_argument("--stage1_vocab", default=os.path.join(REPO, "checkpoints/stage1/vocab.json"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eval_sets", nargs="+", default=["perfSet2k", "benchmarks"])
    ap.add_argument("--only", choices=STEPS, default=None)
    ap.add_argument("--force", action="store_true", help="rerun steps whose outputs already exist")
    ap.add_argument("--smoke", action="store_true", help="1 epoch, no warmup: wiring check only")
    ap.add_argument("--from_checkpoint", default=None,
                    help="dir with a trained stage-2 model (last_model.pt + vocab.json), e.g. checkpoints/stage2/seed0: "
                         "skip training and only predict with it")
    args = ap.parse_args()

    dcfg = load_yaml(args.data_config)
    root = args.data_root or dcfg["data_root"]
    data = resolve(dcfg["data"], root)
    meas = resolve(dcfg["measurements"], root)
    model = load_yaml(args.model_config)["model"]
    training = load_yaml(args.stage_config)["training"]
    if args.seed is not None: training["seed"] = args.seed
    training["device"] = args.device
    if args.smoke: training.update(epochs=1, warmup_epochs=0, calib_rank_warmup_epochs=0)

    out = os.path.abspath(args.out); gen = os.path.join(out, "generated"); os.makedirs(gen, exist_ok=True)
    if args.from_checkpoint:
        import shutil
        for f in ("last_model.pt", "vocab.json"):
            shutil.copy(os.path.join(args.from_checkpoint, f), out)
        args.only = "predict"
    f_targets, f_cands, f_illegal = (os.path.join(gen, n) for n in ("targets_runtime.json", "candidates_legal.json", "candidates_legality.json"))
    steps = [args.only] if args.only else STEPS
    todo = lambda step, path: step in steps and (args.force or not os.path.exists(path))

    if todo("targets", f_targets):
        run("solo.train.build_targets", "--onpolicy", meas["onpolicy_bs5_json"], "--bsinit", meas["bsinit_json"],
            "--topscheds", data["schedules_json"], "--out", f_targets)
    if todo("candidates", f_cands):
        run("solo.train.build_candidates", "--onpolicy", meas["onpolicy_bs5_json"], "--bsinit", meas["bsinit_json"],
            "--topscheds", data["schedules_json"], "--vocab", args.stage1_vocab, "--out", f_cands)
    if todo("illegal", f_illegal):
        score_cfg = os.path.join(gen, "score_model_config.yaml")
        with open(score_cfg, "w") as f:
            yaml.safe_dump({"model": model, "data": {"program_representation_pkls": data["program_representation_pkls"]}}, f)
        run("solo.train.build_illegal", "--calib", f_cands, "--feas", meas["feasibility_bs15_json"],
            "--onpolicy", meas["onpolicy_bs5_json"], "--vocab", args.stage1_vocab, "--model_config", score_cfg,
            "--score_ckpt", args.stage1_ckpt, "--len_penalty", training["len_penalty"],
            "--n_illegal", training["calib_maxi"], "--device", args.device, "--out", f_illegal)

    cfg = {"model": copy.deepcopy(model),
           "training": dict(training, warm_start_ckpt=args.stage1_ckpt, fixed_vocab_json=args.stage1_vocab),
           "data": dict(data, anchor_file=f_targets, calib_file=f_illegal)}
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    if todo("train", os.path.join(out, "last_model.pt")):
        run("solo.train.self_improve", "--exp_dir", out)
    if "predict" in steps:
        for es in args.eval_sets:
            if args.force or not os.path.exists(os.path.join(out, f"eval_predictions_{es}_BS1.json")):
                run("solo.infer.predict", "--exp_dir", out, "--ckpt_name", "last_model.pt", "--eval_set", es,
                    "--beam_size", 1, "--device", args.device)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
