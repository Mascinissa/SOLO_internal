"""
Slurm-eval relay runner.

Runs on the HPC login node. Monitors <relay_dir>/pending/ for evaluation
requests written by a coding agent and executes them one at a time via
dist_performance_eval.py or dist_feasibility_eval.py.

The relay folder must live at <verbose-enigma>/general_utils/slurm_eval_relay/.
The runner derives the host-side mount of the agent's /workspace by walking
the script's own path upward until a directory named 'verbose-enigma' is
found; the workspace mount is its parent.

Usage:
    conda activate tiramisu_merge_attempt2
    python relay_runner.py [--relay-dir /path/to/dir] [--interval 30]

If --relay-dir is omitted, the runner uses its own directory.

State lives in <relay_dir>/ as four sibling subdirectories alongside the
runner/client code:
    pending/      written by the agent (one JSON per request)
    in_progress/  currently executing request (at most one)
    done/         completed successfully
    failed/       terminal failure (not retried)

State transitions are atomic os.rename() moves between these directories.
A heartbeat file is touched every loop so the agent can detect a dead runner.
"""
import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE_PLACEHOLDER = "/workspace"
HEARTBEAT_FILENAME = "heartbeat"
LOG_FILENAME = "runner.log"
TAIL_LINES = 200
STATE_DIRS = ("pending", "in_progress", "done", "failed")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def setup_dirs(relay_dir: Path) -> None:
    for sub in STATE_DIRS:
        (relay_dir / sub).mkdir(parents=True, exist_ok=True)


def pick_next_request(relay_dir: Path) -> Path | None:
    """Return the oldest pending request, by client-supplied `created_at`.

    Falls back to mtime for any file whose payload is unreadable or missing
    `created_at`. Sorting by `created_at` (microsecond-resolution ISO-8601
    UTC) gives strict submission order; mtime ties when multiple files are
    written within the same filesystem-mtime resolution window.
    """
    pending = relay_dir / "pending"

    def sort_key(p: Path):
        try:
            created = json.loads(p.read_text()).get("created_at")
        except (json.JSONDecodeError, OSError):
            created = None
        if created:
            return (0, created)
        return (1, p.stat().st_mtime)

    files = sorted(pending.glob("*.json"), key=sort_key)
    return files[0] if files else None


def tail(text: str, n: int = TAIL_LINES) -> str:
    return "\n".join((text or "").splitlines()[-n:])


def translate_workspace_path(path_str: str, workspace_mount: Path) -> str:
    if path_str.startswith(WORKSPACE_PLACEHOLDER):
        return path_str.replace(WORKSPACE_PLACEHOLDER, str(workspace_mount), 1)
    return path_str


def find_workspace_mount() -> Path:
    """Host path corresponding to the agent's /workspace.

    Walk this script's path upward until we find a 'verbose-enigma' directory;
    its parent is the workspace mount.
    """
    script = Path(__file__).resolve()
    for p in script.parents:
        if p.name == "verbose-enigma":
            return p.parent
    raise RuntimeError(
        f"could not locate 'verbose-enigma' ancestor of {script}; "
        f"this script must live under .../verbose-enigma/..."
    )


def run_request(req_path: Path, workspace_mount: Path, relay_dir: Path, log: logging.Logger) -> None:
    req_id = req_path.stem

    try:
        request = json.loads(req_path.read_text())
    except (json.JSONDecodeError, FileNotFoundError) as e:
        log.warning(f"[{req_id}] unreadable request, skipping this cycle: {e}")
        return

    in_progress_path = relay_dir / "in_progress" / req_path.name
    req_path.rename(in_progress_path)
    log.info(
        f"[{req_id}] picked up: eval_type={request.get('eval_type')} "
        f"eval_set={request.get('eval_set', 'benchmarks')} "
        f"beam_size={request.get('beam_size')} exp={request.get('experiment_path')}"
    )

    result: dict = {
        "id": req_id,
        "request": request,
        "started_at": now_iso(),
    }

    config_path: Path | None = None
    config_backup: Path | None = None
    status = "failed"

    try:
        eval_type = request["eval_type"]
        if eval_type not in ("performance", "feasibility"):
            raise ValueError(f"invalid eval_type: {eval_type!r}")
        eval_set = request.get("eval_set", "benchmarks")
        beam_size = int(request["beam_size"])
        num_jobs = int(request.get("num_jobs", 64))
        use_c2 = bool(request.get("use_c2_reservation", True))

        exp_dir = Path(translate_workspace_path(request["experiment_path"], workspace_mount)).resolve()
        if not exp_dir.is_dir():
            raise FileNotFoundError(f"experiment dir not found: {exp_dir}")
        if not (exp_dir / "src").is_dir():
            raise FileNotFoundError(f"experiment src/ not found in {exp_dir}")

        prereq = exp_dir / f"eval_predictions_{eval_set}_BS{beam_size}.json"
        if not prereq.is_file():
            raise FileNotFoundError(f"prerequisite predictions file missing: {prereq}")

        config_path = exp_dir / "config.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(f"config.yaml not found: {config_path}")
        config_backup = exp_dir / "config.yaml.relay_bak"
        shutil.copy2(config_path, config_backup)
        original_config = config_path.read_text()
        rewritten = original_config.replace(WORKSPACE_PLACEHOLDER, str(workspace_mount))
        config_path.write_text(rewritten)
        log.info(f"[{req_id}] rewrote config.yaml (backup: {config_backup.name})")

        script_name = f"dist_{eval_type}_eval.py"
        cmd = [sys.executable, f"src/{script_name}"]
        if use_c2:
            cmd.append("--use_c2_reservation")
        cmd += [
            "--num_jobs", str(num_jobs),
            "--eval_set", eval_set,
            "--beam_size", str(beam_size),
        ]
        result["command"] = cmd
        result["cwd"] = str(exp_dir)
        log.info(f"[{req_id}] running: {' '.join(cmd)} (cwd={exp_dir})")

        proc = subprocess.run(cmd, cwd=exp_dir, capture_output=True, text=True)

        result["exit_code"] = proc.returncode
        result["stdout_tail"] = tail(proc.stdout)
        result["stderr_tail"] = tail(proc.stderr)

        if proc.returncode == 0:
            status = "done"
            log.info(f"[{req_id}] completed successfully")
        else:
            result["error"] = f"non-zero exit code: {proc.returncode}"
            log.error(f"[{req_id}] failed with exit code {proc.returncode}")

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        log.error(f"[{req_id}] error: {e}")

    finally:
        if config_path is not None and config_backup is not None and config_backup.exists():
            shutil.move(str(config_backup), str(config_path))
            log.info(f"[{req_id}] reverted config.yaml")

    result["status"] = status
    result["finished_at"] = now_iso()

    final_path = relay_dir / status / req_path.name
    final_path.write_text(json.dumps(result, indent=2))
    in_progress_path.unlink()
    log.info(f"[{req_id}] result -> {final_path}")


def main() -> None:
    default_relay_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Slurm-eval relay runner for agent-requested evals.")
    parser.add_argument(
        "--relay-dir", type=Path, default=default_relay_dir,
        help=f"Relay directory holding pending/, in_progress/, done/, failed/ "
             f"(default: this script's directory, {default_relay_dir}).",
    )
    parser.add_argument(
        "--interval", type=int, default=30,
        help="Seconds to sleep between pending-queue scans.",
    )
    args = parser.parse_args()

    relay_dir = args.relay_dir.resolve()
    if not relay_dir.is_dir():
        sys.exit(f"relay dir does not exist: {relay_dir}")

    workspace_mount = find_workspace_mount()
    setup_dirs(relay_dir)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(relay_dir / LOG_FILENAME),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger("relay-runner")
    log.info(f"watching {relay_dir} (workspace_mount={workspace_mount}, interval={args.interval}s)")

    heartbeat = relay_dir / HEARTBEAT_FILENAME

    while True:
        heartbeat.touch()
        req = pick_next_request(relay_dir)
        if req is None:
            time.sleep(args.interval)
            continue
        try:
            run_request(req, workspace_mount, relay_dir, log)
        except Exception as e:
            log.exception(f"unexpected error processing {req.name}: {e}")


if __name__ == "__main__":
    main()
