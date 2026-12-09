"""Reference orchestrator for the scaling / deployment-policy campaign.

Given one or more TRAINED model directories (each with last_model.pt, vocab.json, config.yaml, src/),
this: (1) sets up a self-contained "scaling dir" per model, (2) decodes every beam width locally,
(3) runs the executed eval for every (dir, beam) through the Slurm relay, ONE AT A TIME (the concurrency
bug — see README §Gotchas — requires serial evals per directory; this script is fully serial and safe),
(4) checks measurement integrity and re-runs any corrupted cell.

It is intentionally simple and path-driven; read it top to bottom and adjust the constants / CLI for your
environment. The individual scripts (scaling_decode.py, check_integrity.py, scaling_analyze.py,
plot_scaling.py) can also be run by hand — see README.md — this just chains them.

Example (reproduce the paper's 5-seed campaign):
  python run_campaign.py \
    --model-dirs ../experiments/foldin_l1_s0_* ../experiments/foldin_l1_s1_* ../experiments/foldin_l1_s2_* \
                 ../experiments/foldin_l1_s3_* ../experiments/foldin_l1_s4_* \
    --out-root runs --beams 1 2 3 4 5 6 7 8 10 15 20 25 30

Stages can be run selectively with --stages (default: setup,decode,eval,verify).
"""
import argparse, glob, json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BEAMS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30]
# Path prefix the training/relay pipeline may have baked into configs that does NOT exist locally; it is
# rewritten to /workspace so scaling_decode can read the data. The relay re-translates /workspace back to
# its own mount at eval time. Adjust if your configs use a different cluster prefix.
DEFAULT_CLUSTER_PREFIX = "/scratch/mm12191/claude-code-hpc/claude_reproPerfSet_integrate22_legalityPushRetry/verbose-enigma"
DEFAULT_RELAY = "/workspace/verbose-enigma/general_utils/slurm_eval_relay/relay_client.py"


def sh(cmd, **kw):
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, **kw)


def setup_scaling_dir(model_dir, out_root, cluster_prefix):
    """Create a self-contained scaling dir: src/ (for the relay), a /workspace-path config, and the ckpt."""
    name = "scaling_" + os.path.basename(model_dir.rstrip("/"))
    d = os.path.join(out_root, name)
    os.makedirs(d, exist_ok=True)
    # src/ is required by the relay (it runs src/dist_performance_eval.py from the exp dir)
    if os.path.isdir(os.path.join(model_dir, "src")):
        shutil.copytree(os.path.join(model_dir, "src"), os.path.join(d, "src"), dirs_exist_ok=True)
    # config with LOCAL (/workspace) data paths: used by the relay (which re-translates) and, via a private
    # copy, by the decoder (immune to the relay rewriting config.yaml in place during eval).
    cfg = open(os.path.join(model_dir, "config.yaml")).read().replace(cluster_prefix, "/workspace/verbose-enigma")
    open(os.path.join(d, "config.yaml"), "w").write(cfg)
    open(os.path.join(d, "_decode_config.yaml"), "w").write(cfg)
    for f in ("last_model.pt", "vocab.json"):
        shutil.copy(os.path.join(model_dir, f), os.path.join(d, f))
    return d


def decode_all(scaling_dir, beams, eval_set):
    for b in beams:
        sh([sys.executable, os.path.join(HERE, "scaling_decode.py"),
            "--exp_dir", scaling_dir, "--config", os.path.join(scaling_dir, "_decode_config.yaml"),
            "--eval_set", eval_set, "--beam_size", str(b)], check=True)


def relay_eval(relay, scaling_dir, beam, eval_set, num_jobs):
    """Submit ONE eval and block until it finishes. Serial-per-dir is mandatory (see README §Gotchas)."""
    r = sh([sys.executable, relay, "submit", "--eval-type", "performance",
            "--experiment-path", os.path.abspath(scaling_dir), "--eval-set", eval_set,
            "--beam-size", str(beam), "--num-jobs", str(num_jobs)], check=True, capture_output=True, text=True)
    rid = r.stdout.strip().splitlines()[-1]
    print(f"  submitted {os.path.basename(scaling_dir)} BS{beam} -> {rid}; waiting…", flush=True)
    sh([sys.executable, relay, "wait", rid, "--poll-interval", "30"], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dirs", nargs="+", required=True, help="trained model dirs (globs allowed)")
    ap.add_argument("--out-root", default="runs", help="where to create the per-seed scaling dirs")
    ap.add_argument("--beams", nargs="+", type=int, default=DEFAULT_BEAMS)
    ap.add_argument("--eval-set", default="benchmarks", help="'benchmarks' = Polybench")
    ap.add_argument("--num-jobs", type=int, default=64)
    ap.add_argument("--relay", default=DEFAULT_RELAY)
    ap.add_argument("--cluster-prefix", default=DEFAULT_CLUSTER_PREFIX)
    ap.add_argument("--stages", default="setup,decode,eval,verify",
                    help="comma list of: setup,decode,eval,verify")
    args = ap.parse_args()
    stages = set(args.stages.split(","))

    model_dirs = [p for g in args.model_dirs for p in sorted(glob.glob(g))] or args.model_dirs
    os.makedirs(args.out_root, exist_ok=True)

    scaling_dirs = []
    for md in model_dirs:
        if "setup" in stages:
            print(f"[setup] {md}")
            d = setup_scaling_dir(md, args.out_root, args.cluster_prefix)
        else:
            d = os.path.join(args.out_root, "scaling_" + os.path.basename(md.rstrip("/")))
        scaling_dirs.append(d)
        if "decode" in stages:
            print(f"[decode] {d}")
            decode_all(d, args.beams, args.eval_set)

    if "eval" in stages:
        for d in scaling_dirs:                     # FULLY SERIAL: never two evals of the same dir at once.
            for b in args.beams:                   # (Different SEEDS may be parallelized by running one
                print(f"[eval] {os.path.basename(d)} BS{b}")   # run_campaign per seed — but not two beams
                relay_eval(args.relay, d, b, args.eval_set, args.num_jobs)  # of one seed concurrently.)

    if "verify" in stages:
        print("[verify] integrity check")
        rc = sh([sys.executable, os.path.join(HERE, "check_integrity.py"),
                 "--dirs", *scaling_dirs, "--eval-set", args.eval_set,
                 "--beams", *map(str, args.beams)]).returncode
        if rc != 0:
            print("[verify] corruption found — re-run the listed cells serially, e.g.:")
            print(f"         python {os.path.join(HERE,'run_campaign.py')} --model-dirs <that seed> "
                  f"--stages eval,verify --beams <that beam>")
        else:
            print("[verify] all clean.")

    print("\nDone. Analyze + plot with:")
    print(f"  python {os.path.join(HERE,'scaling_analyze.py')} --dirs {' '.join(scaling_dirs)} "
          f"--eval_set {args.eval_set} --out scaling_frontier.json")
    print(f"  python {os.path.join(HERE,'plot_scaling.py')} --dirs {' '.join(scaling_dirs)} "
          f"--eval-set {args.eval_set} --out scaling_plots")


if __name__ == "__main__":
    main()
