#!/usr/bin/env python3
"""Batch runner for the LOOPer time-and-budget instrumentation experiment.

For each Polybench kernel and each requested variant (model-guided / execution-guided),
this compiles and runs the (instrumented) LOOPer autoscheduler, then flattens the per-run
`*_explored_schedules.json` into raw JSONL rows for offline aggregation. It never
pre-aggregates: one row per explored-schedule step, one row per top-k execution, plus one
metadata row per (kernel, variant) run.

What the instrumented autoscheduler adds to the JSON (see the C++ changes under
tiramisu_master/src/auto_scheduler/):
  - "progression_log": one object per explored (legal) schedule, with cumulative
        elapsed_ms, budget counts, this schedule's raw per-run times ("exec_times"),
        and the best-so-far (executed runtime for execution-guided; predicted speedup
        for model-guided, clearly labelled).
  - "topk_execution": model-guided only. The top-k explored schedules by *predicted*
        speedup, executed on hardware, each with predicted vs executed speedup, raw
        per-run times, and the executed best-so-far vs budget (k executions) and time.
  - "budget_totals": total legality checks / executions / model evaluations.

Measurement policy (matches the model-cost experiment; reduce = MIN, raw per-run times
kept so the full-policy and the as-if-single-run wall are both reconstructable offline):
  max_runs (NB_EXEC) = 30 for all sizes; the per-schedule time budget max(10s, 1.2x initial)
  adaptively caps reps for slow kernels (override with --nb-exec-map). This matches the
  schedule-generation model experiment's repeat-and-reduce policy exactly.

Cache stance: LOOPer has no persistent / global lookup cache that could hide real
executions or per-candidate model inference. The cost-model interface keeps only an
in-process program-representation cache (shared across candidates of the *same* program;
it does not memoise per-schedule predictions), which is benign for honest costs. This is
recorded in every metadata row.

Robustness: each (kernel, variant) run is isolated; a failure (compile error, crash,
timeout) is logged to failures.jsonl and a status="failed" metadata row, and the batch
continues unattended.

Usage examples:
  source /opt/conda/bin/activate && conda activate tiramisu_env3
  python3 run_looper_timing.py --kernels function_gemm_MINI,function_2mm_MEDIUM
  python3 run_looper_timing.py --variant model --k 30
  python3 run_looper_timing.py --sizes MINI,SMALL            # only small sizes
"""
import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

REPO = "/workspace/LOOPerTutorial"
DEFAULT_BENCH_DIR = "/workspace/generated_benchmarks"
DEFAULT_OUT = "/workspace/looper_timing/results"
DEFAULT_RUNS = "/workspace/looper_timing/runs"
DEFAULT_TMPDIR = "/workspace/tmp"
SIZES = ["MINI", "SMALL", "MEDIUM", "LARGE", "XLARGE"]
# heaviest-first, so round-robin sharding spreads the expensive kernels evenly across machines
SIZE_ORDER = {"XLARGE": 0, "LARGE": 1, "MEDIUM": 2, "SMALL": 3, "MINI": 4, "UNKNOWN": 5}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmarks-dir", default=DEFAULT_BENCH_DIR)
    ap.add_argument("--kernels", default=None,
                    help="comma-separated kernel folder names to run (default: all in --benchmarks-dir)")
    ap.add_argument("--sizes", default=None,
                    help="comma-separated size filter (MINI,SMALL,MEDIUM,LARGE,XLARGE)")
    ap.add_argument("--variant", choices=["model", "execution", "both"], default="both")
    ap.add_argument("--k", type=int, default=30, help="top-k executions for model-guided (default 30)")
    ap.add_argument("--beam", type=int, default=3, help="beam size (default 3)")
    ap.add_argument("--nb-exec-map", default="MINI=30,SMALL=30,MEDIUM=30,LARGE=30,XLARGE=30",
                    help="max measurement repeats per schedule (all sizes 30 = model experiment's "
                         "max_runs). The per-schedule time budget max(10s,1.2x initial) adaptively "
                         "caps reps for slow kernels; reduce=min; raw per-run times always logged")
    # --- sharding across machines (shared workspace) ---
    ap.add_argument("--num-shards", type=int, default=1,
                    help="split the kernels across N machines (each runs one shard)")
    ap.add_argument("--shard-id", type=int, default=0,
                    help="which shard THIS machine runs, 0-based (0..num-shards-1)")
    ap.add_argument("--claim", action="store_true",
                    help="work-stealing mode: ignore --shard-id/--num-shards and pull runs from a "
                         "shared pool (atomic claim files), skipping runs already completed by any "
                         "machine. Run this on every machine to balance the tail dynamically.")
    ap.add_argument("--torch-threads", type=int, default=1,
                    help="LOOPER_TORCH_THREADS for the cost-model interface (default 1, matches the "
                         "single-thread model-cost headline)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT, help="where the JSONL logs are written")
    ap.add_argument("--runs-dir", default=DEFAULT_RUNS, help="per-run build/output dirs (keep the raw JSON)")
    ap.add_argument("--tmpdir", default=DEFAULT_TMPDIR, help="TMPDIR for the compiler (must be on a big FS)")
    ap.add_argument("--timeout", type=int, default=21600,
                    help="per-(kernel,variant) wall-clock timeout in seconds (default 21600 = 6h)")
    ap.add_argument("--sched-timeout-factor", type=float, default=1.2,
                    help="per-schedule execution budget = max(factor x initial, 10s); default 1.2 to "
                         "match the model experiment's max(10s, 1.2 x initial)")
    ap.add_argument("--initial-timeout", type=int, default=1800,
                    help="wall-clock budget (s) for the one-off initial baseline measurement (default 1800)")
    ap.add_argument("--sched-timeout-floor", type=float, default=10.0,
                    help="floor (s) of the per-schedule budget max(factor x initial, floor); default 10")
    ap.add_argument("--keep-going", action="store_true", default=True,
                    help="continue on per-kernel failure (default on)")
    ap.add_argument("--dry-run", action="store_true", help="list what would run and exit")
    return ap.parse_args()


def size_of(kernel):
    tok = kernel.rsplit("_", 1)
    return tok[1] if len(tok) == 2 and tok[1] in SIZES else "UNKNOWN"


def machine_info():
    cpu = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    return {
        "hostname": socket.gethostname(),
        "cpu_model": cpu,
        "nproc": os.cpu_count(),
        "platform": platform.platform(),
    }


def discover_kernels(bench_dir, kernels_arg, sizes_arg):
    if kernels_arg:
        names = [k.strip() for k in kernels_arg.split(",") if k.strip()]
    else:
        names = sorted(d for d in os.listdir(bench_dir)
                       if os.path.isdir(os.path.join(bench_dir, d)))
    if sizes_arg:
        keep = {s.strip().upper() for s in sizes_arg.split(",")}
        names = [n for n in names if size_of(n) in keep]
    # keep only kernels with the 4 required autoscheduler-ready files
    valid = []
    for n in names:
        d = os.path.join(bench_dir, n)
        need = [f"{n}_generator.cpp", f"{n}_autoscheduler.cpp", f"{n}_wrapper.cpp", f"{n}_wrapper.h"]
        if all(os.path.isfile(os.path.join(d, f)) for f in need):
            valid.append(n)
        else:
            print(f"  [skip] {n}: missing autoscheduler-ready files", file=sys.stderr)
    return valid


def run_one(kernel, variant, args, nb_exec_map, base_env, out_files, mach, cache_note):
    bench = os.path.join(args.benchmarks_dir, kernel)
    size = size_of(kernel)
    nb_exec = nb_exec_map.get(size, 10)
    rundir = os.path.join(args.runs_dir, f"{kernel}_{variant}")
    run_id = f"{kernel}__{variant}"
    shutil.rmtree(rundir, ignore_errors=True)
    os.makedirs(rundir, exist_ok=True)

    env = dict(base_env)
    env["TMPDIR"] = args.tmpdir
    env["TOPK"] = str(args.k if variant == "model" else 0)
    env["LOOPER_TORCH_THREADS"] = str(args.torch_threads)
    # Per-schedule execution budget = max(1.2 x initial, 10s), matching the model experiment's
    # max(10s, 1.2 x initial). INITIAL_TIMEOUT is the (generous) budget for the one-off initial
    # baseline measurement, which cannot be relative to itself.
    env["SCHED_TIMEOUT_FACTOR"] = str(args.sched_timeout_factor)
    env["SCHED_TIMEOUT_FLOOR"] = str(args.sched_timeout_floor)
    env["INITIAL_TIMEOUT"] = str(args.initial_timeout)

    cmd = [os.path.join(REPO, "scripts", "autoschedule.sh"), bench,
           "--mode", variant, "--beam", str(args.beam), "--nb-exec", str(nb_exec),
           "--out", rundir]
    ts = datetime.now(timezone.utc).isoformat()
    t0 = time.time()
    status, err = "ok", ""
    log_path = os.path.join(rundir, "runner_console.log")
    try:
        with open(log_path, "w") as logf:
            subprocess.run(cmd, cwd=REPO, env=env, stdout=logf, stderr=subprocess.STDOUT,
                           timeout=args.timeout, check=True)
    except subprocess.TimeoutExpired:
        status, err = "timeout", f"exceeded {args.timeout}s"
    except subprocess.CalledProcessError as e:
        status, err = "failed", f"autoschedule.sh exit {e.returncode}"
    except Exception as e:  # noqa
        status, err = "failed", f"{type(e).__name__}: {e}"
    wall = time.time() - t0

    meta = {
        "run_id": run_id, "kernel": kernel, "size": size, "variant": variant,
        "beam": args.beam, "nb_exec": nb_exec, "k": args.k if variant == "model" else 0,
        "reduce": "min", "cache_stance": cache_note,
        "torch_threads": args.torch_threads,
        "shard_id": args.shard_id, "num_shards": args.num_shards,
        "timestamp_utc": ts, "wall_seconds": round(wall, 2),
        "status": status, "error": err, "rundir": rundir, "machine": mach,
    }

    jpath = os.path.join(rundir, f"{kernel}_explored_schedules.json")
    n_steps = n_topk = 0
    if status == "ok" and os.path.isfile(jpath):
        try:
            d = json.load(open(jpath))
            meta["initial_execution_time"] = d.get("initial_execution_time")
            meta["search_time_ms"] = d.get("search_time")
            meta["best_evaluation"] = d.get("best_schedule", {}).get("actual_exec_time")
            meta["best_schedule_str"] = d.get("best_schedule", {}).get("sched_str")
            meta["budget_totals"] = d.get("budget_totals")
            meta["eval_mode"] = d.get("parameters", {}).get("eval_mode")
            common = {"run_id": run_id, "kernel": kernel, "size": size, "variant": variant,
                      "beam": args.beam, "nb_exec": nb_exec, "k": meta["k"],
                      "initial_execution_time": d.get("initial_execution_time")}
            for row in d.get("progression_log", []):
                out_files["steps"].write(json.dumps({**common, **row}) + "\n")
                n_steps += 1
            for row in d.get("topk_execution", []):
                out_files["topk"].write(json.dumps({**common, **row}) + "\n")
                n_topk += 1
            out_files["steps"].flush()
            out_files["topk"].flush()
        except Exception as e:  # noqa
            status = meta["status"] = "parse_failed"
            meta["error"] = f"{type(e).__name__}: {e}"
    elif status == "ok":
        status = meta["status"] = "no_json"
        meta["error"] = "explored_schedules.json missing"

    meta["n_progression_rows"] = n_steps
    meta["n_topk_rows"] = n_topk
    out_files["meta"].write(json.dumps(meta) + "\n")
    out_files["meta"].flush()
    if status != "ok":
        out_files["fail"].write(json.dumps(meta) + "\n")
        out_files["fail"].flush()
    return status, n_steps, n_topk, wall


def completed_run_ids(out_dir):
    """run_ids with a terminal status recorded by ANY machine (all runs_meta*.jsonl)."""
    import glob
    done = set()
    for p in glob.glob(os.path.join(out_dir, "runs_meta*.jsonl")):
        try:
            for l in open(p):
                r = json.loads(l)
                # "failed" is NOT terminal: a failed run is re-runnable (e.g. after a fix), so a
                # fresh worker will re-claim it. Only "ok" / "timeout" count as done. (A failed
                # run's later successful re-run supersedes it — the analyzer dedups by run_id.)
                if r.get("status") in ("ok", "timeout"):
                    done.add(r["run_id"])
        except Exception:
            pass
    return done


def try_claim(claims_dir, run_id, host, stale_after_s):
    """Atomically claim a run. Returns True if THIS machine may run it. A claim is a file
    created O_EXCL; if it already exists it belongs to someone else, unless it is stale
    (older than stale_after_s and the run never completed), in which case we steal it."""
    path = os.path.join(claims_dir, run_id + ".claim")
    payload = f"{host} {datetime.now(timezone.utc).isoformat()}\n"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.write(fd, payload.encode()); os.close(fd)
        return True
    except FileExistsError:
        try:
            if (time.time() - os.path.getmtime(path)) > stale_after_s:
                with open(path, "w") as f:
                    f.write(payload)  # steal a stale claim (owner likely died)
                return True
        except Exception:
            pass
        return False


def claim_loop(args, nb_exec_map, base_env, mach, cache_note, all_kernels, variants, out_files):
    """Pull (kernel, variant) work items from the shared pool until none remain claimable."""
    claims_dir = os.path.join(args.out_dir, "claims")
    os.makedirs(claims_dir, exist_ok=True)
    host = mach["hostname"]
    done = completed_run_ids(args.out_dir)
    work = [(k, v) for k in all_kernels for v in variants]  # heaviest-first order (LPT)
    print(f"[claim@{host}] pool={len(work)} runs, {len(done)} already done -> "
          f"{sum(1 for k,v in work if f'{k}__{v}' not in done)} to attempt")
    n_ok = n_bad = n_ran = 0
    for i, (kernel, variant) in enumerate(work, 1):
        rid = f"{kernel}__{variant}"
        if rid in done:
            continue
        if not try_claim(claims_dir, rid, host, args.timeout + 900):
            continue
        n_ran += 1
        print(f"[claim@{host} {n_ran}] {kernel} [{variant}] ...", end=" ", flush=True)
        status, n_steps, n_topk, wall = run_one(
            kernel, variant, args, nb_exec_map, base_env, out_files, mach, cache_note)
        if status == "ok":
            n_ok += 1; print(f"ok ({n_steps} steps, {n_topk} topk, {wall:.0f}s)")
        else:
            n_bad += 1; print(f"{status.upper()} ({wall:.0f}s) — logged, continuing")
    print(f"\n[claim@{host}] done: ran {n_ran} ({n_ok} ok, {n_bad} failed); pool exhausted for this machine")


def main():
    args = parse_args()
    # Resolve to absolute paths: autoschedule.sh runs with cwd=LOOPerTutorial, so a relative
    # --out-dir/--runs-dir would be written under the wrong directory and the JSON not found.
    args.out_dir = os.path.abspath(args.out_dir)
    args.runs_dir = os.path.abspath(args.runs_dir)
    args.tmpdir = os.path.abspath(args.tmpdir)
    args.benchmarks_dir = os.path.abspath(args.benchmarks_dir)
    nb_exec_map = {}
    for kv in args.nb_exec_map.split(","):
        k, v = kv.split("=")
        nb_exec_map[k.strip().upper()] = int(v)

    if not os.path.isfile(os.path.join(REPO, "config.env")):
        sys.exit(f"error: {REPO}/config.env not found — create it first (see README).")

    if not args.dry_run:  # a dry-run must not create output/runs/tmp dirs
        os.makedirs(args.out_dir, exist_ok=True)
        os.makedirs(args.runs_dir, exist_ok=True)
        os.makedirs(args.tmpdir, exist_ok=True)

    if not (0 <= args.shard_id < args.num_shards):
        sys.exit(f"error: --shard-id must be in [0, {args.num_shards - 1}]")

    all_kernels = discover_kernels(args.benchmarks_dir, args.kernels, args.sizes)
    # Balance shards: sort heaviest-first, then round-robin, so each machine gets an even
    # share of XLARGE/LARGE kernels (the expensive ones) rather than one machine getting them all.
    all_kernels = sorted(all_kernels, key=lambda k: (SIZE_ORDER.get(size_of(k), 5), k))
    if args.num_shards > 1:
        kernels = [k for i, k in enumerate(all_kernels) if i % args.num_shards == args.shard_id]
    else:
        kernels = all_kernels
    variants = ["model", "execution"] if args.variant == "both" else [args.variant]
    mach = machine_info()
    cache_note = ("no_global_lookup_cache; cost-model interface keeps only an in-process "
                  "per-program representation cache (does not memoise per-schedule predictions "
                  "or executions)")

    # ---- work-stealing mode: pull from a shared pool, per-host output files ----
    if args.claim:
        host = mach["hostname"]
        suf = f"_claim_{host}"
        total = len(all_kernels) * len(variants)
        done = completed_run_ids(args.out_dir)
        print(f"[claim mode on {host}] pool={total} runs | {len(done)} already done by any machine "
              f"| {total - sum(1 for k in all_kernels for v in variants if f'{k}__{v}' in done)} remaining")
        print(f"  nb_exec map: {nb_exec_map} | k={args.k} | beam={args.beam} | timeout={args.timeout}s")
        if args.dry_run:
            return
        base_env = dict(os.environ)
        out_files = {
            "steps": open(os.path.join(args.out_dir, f"progression_steps{suf}.jsonl"), "a"),
            "topk": open(os.path.join(args.out_dir, f"topk_execution{suf}.jsonl"), "a"),
            "meta": open(os.path.join(args.out_dir, f"runs_meta{suf}.jsonl"), "a"),
            "fail": open(os.path.join(args.out_dir, f"failures{suf}.jsonl"), "a"),
        }
        try:
            claim_loop(args, nb_exec_map, base_env, mach, cache_note, all_kernels, variants, out_files)
        finally:
            for f in out_files.values():
                f.close()
        return

    plan = [(k, v) for k in kernels for v in variants]
    shard_str = f"shard {args.shard_id}/{args.num_shards} on {mach['hostname']}"
    print(f"[{shard_str}] {len(kernels)} kernels x {len(variants)} variant(s) = {len(plan)} runs "
          f"(of {len(all_kernels)} total kernels)")
    print(f"  nb_exec map: {nb_exec_map} | k={args.k} | beam={args.beam} | "
          f"torch_threads={args.torch_threads} | timeout={args.timeout}s")
    print(f"  out: {args.out_dir}")
    if args.dry_run:
        for k, v in plan:
            print(f"  would run: {k:32s} {v:9s} size={size_of(k):6s} nb_exec={nb_exec_map.get(size_of(k),10)}")
        return

    # Per-shard output files so machines on the shared workspace never write to the same file.
    suf = f"_s{args.shard_id:02d}of{args.num_shards:02d}" if args.num_shards > 1 else ""
    base_env = dict(os.environ)
    out_files = {
        "steps": open(os.path.join(args.out_dir, f"progression_steps{suf}.jsonl"), "a"),
        "topk": open(os.path.join(args.out_dir, f"topk_execution{suf}.jsonl"), "a"),
        "meta": open(os.path.join(args.out_dir, f"runs_meta{suf}.jsonl"), "a"),
        "fail": open(os.path.join(args.out_dir, f"failures{suf}.jsonl"), "a"),
    }
    # Cooperative even in static mode: skip runs already completed by ANY machine, and claim
    # each run before starting it, so a claim-mode worker never duplicates this shard's work
    # (and vice-versa). Lets machines switch to --claim as they finish, with no double-work.
    claims_dir = os.path.join(args.out_dir, "claims")
    os.makedirs(claims_dir, exist_ok=True)
    n_ok = n_bad = n_skip = 0
    try:
        for i, (kernel, variant) in enumerate(plan, 1):
            rid = f"{kernel}__{variant}"
            if rid in completed_run_ids(args.out_dir):
                n_skip += 1
                print(f"[{i}/{len(plan)}] {kernel} [{variant}] — already done elsewhere, skip")
                continue
            if not try_claim(claims_dir, rid, mach["hostname"], args.timeout + 900):
                n_skip += 1
                print(f"[{i}/{len(plan)}] {kernel} [{variant}] — claimed by another machine, skip")
                continue
            print(f"[{i}/{len(plan)}] {kernel} [{variant}] ...", end=" ", flush=True)
            status, n_steps, n_topk, wall = run_one(
                kernel, variant, args, nb_exec_map, base_env, out_files, mach, cache_note)
            if status == "ok":
                n_ok += 1
                print(f"ok ({n_steps} steps, {n_topk} topk, {wall:.0f}s)")
            else:
                n_bad += 1
                print(f"{status.upper()} ({wall:.0f}s) — logged, continuing")
    finally:
        for f in out_files.values():
            f.close()
    print(f"\ndone: {n_ok} ok, {n_bad} failed, {n_skip} skipped. Logs in {args.out_dir}")


if __name__ == "__main__":
    main()
