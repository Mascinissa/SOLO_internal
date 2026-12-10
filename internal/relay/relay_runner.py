"""
Evaluation relay runner: executes evaluation requests that agents cannot run themselves.

Why: an agent working inside a container (e.g. on a GPU node) often cannot submit Slurm jobs or reach the machine
that has the Tiramisu toolchain. The agent writes a request file (relay_client.py submit); this runner, started by a
human on a machine that can run the evaluations (e.g. the cluster login node), picks requests up one at a time, runs
them and writes the result back. Both sides only need to see the same relay directory.

Usage (on the machine that runs the evaluations, in an environment with TiraLib's and this repo's requirements):
    source internal/lab_env.sh              # optional: Slurm settings for solo.measure (constraint, reservation)
    python internal/relay/relay_runner.py [--relay-dir DIR] [--path-map /workspace=/host/path/to/workspace] [--interval 30]

--path-map CONTAINER=HOST (repeatable): the agent's paths start with CONTAINER, the runner sees the same files under
HOST. Applied to the request's experiment path and, while the evaluation runs, to its config.yaml (restored after).
Omit it when the agent and the runner see the same paths.

Two kinds of experiment directory:
  run of this repo (no src/)      -> python -m solo.measure.<performance|feasibility> --exp_dir ... (cwd = this repo)
  research-workspace run (src/)   -> python src/dist_<performance|feasibility>_eval.py ...           (cwd = the run)
Request fields (relay_client.py writes them): eval_type, experiment_path, eval_set, beam_size, num_jobs,
use_c2_reservation (pass --use_c2_reservation: the reservation named by $SOLO_SLURM_RESERVATION), local (repo runs
only: measure on this machine, no Slurm).

State: <relay_dir>/{pending,in_progress,done,failed}/<request id>.json, moved atomically; <relay_dir>/heartbeat is
touched every loop (an agent can tell the runner is alive from its mtime); <relay_dir>/runner.log.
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

REPO = Path(__file__).resolve().parents[2]
HEARTBEAT_FILENAME = "heartbeat"
LOG_FILENAME = "runner.log"
TAIL_LINES = 200
STATE_DIRS = ("pending", "in_progress", "done", "failed")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def pick_next_request(relay_dir: Path) -> Path | None:
    """Oldest pending request by client-supplied created_at (mtime if missing)."""
    def sort_key(p: Path):
        try:
            created = json.loads(p.read_text()).get("created_at")
        except (json.JSONDecodeError, OSError):
            created = None
        return (0, created) if created else (1, p.stat().st_mtime)
    files = sorted((relay_dir / "pending").glob("*.json"), key=sort_key)
    return files[0] if files else None


def tail(text: str, n: int = TAIL_LINES) -> str:
    return "\n".join((text or "").splitlines()[-n:])


def translate(text: str, path_map: list[tuple[str, str]]) -> str:
    for container, host in path_map:
        text = text.replace(container, host)
    return text


def build_command(request: dict, exp_dir: Path) -> tuple[list[str], Path]:
    eval_type = request["eval_type"]
    if eval_type not in ("performance", "feasibility"):
        raise ValueError(f"invalid eval_type: {eval_type!r}")
    common = ["--eval_set", request.get("eval_set", "polybench"), "--beam_size", str(int(request["beam_size"])),
              "--num_jobs", str(int(request.get("num_jobs", 64)))]
    if request.get("use_c2_reservation"):
        common.append("--use_c2_reservation")
    if (exp_dir / "src").is_dir():  # research-workspace run: its own copy of the evaluators
        return [sys.executable, f"src/dist_{eval_type}_eval.py", *common], exp_dir
    cmd = [sys.executable, "-m", f"solo.measure.{eval_type}", "--exp_dir", str(exp_dir), *common]
    if request.get("local"):
        cmd.append("--local")
    return cmd, REPO


def run_request(req_path: Path, path_map, relay_dir: Path, log: logging.Logger) -> None:
    req_id = req_path.stem
    try:
        request = json.loads(req_path.read_text())
    except (json.JSONDecodeError, FileNotFoundError) as e:
        log.warning(f"[{req_id}] unreadable request, skipping this cycle: {e}")
        return
    in_progress_path = relay_dir / "in_progress" / req_path.name
    req_path.rename(in_progress_path)
    log.info(f"[{req_id}] picked up: {request.get('eval_type')} {request.get('eval_set')} BS{request.get('beam_size')} "
             f"exp={request.get('experiment_path')}")
    result: dict = {"id": req_id, "request": request, "started_at": now_iso()}
    config_path = config_backup = None
    status = "failed"
    try:
        exp_dir = Path(translate(request["experiment_path"], path_map)).resolve()
        if not exp_dir.is_dir():
            raise FileNotFoundError(f"experiment dir not found: {exp_dir}")
        prereq = exp_dir / f"eval_predictions_{request.get('eval_set', 'polybench')}_BS{int(request['beam_size'])}.json"
        if not prereq.is_file():
            raise FileNotFoundError(f"prerequisite predictions file missing: {prereq}")
        config_path = exp_dir / "config.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(f"config.yaml not found: {config_path}")
        if path_map:
            config_backup = exp_dir / "config.yaml.relay_bak"
            shutil.copy2(config_path, config_backup)
            config_path.write_text(translate(config_path.read_text(), path_map))
            log.info(f"[{req_id}] rewrote config.yaml paths (backup: {config_backup.name})")
        cmd, cwd = build_command(request, exp_dir)
        result.update(command=cmd, cwd=str(cwd))
        log.info(f"[{req_id}] running: {' '.join(cmd)} (cwd={cwd})")
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        result.update(exit_code=proc.returncode, stdout_tail=tail(proc.stdout), stderr_tail=tail(proc.stderr))
        if proc.returncode == 0:
            status = "done"; log.info(f"[{req_id}] completed successfully")
        else:
            result["error"] = f"non-zero exit code: {proc.returncode}"; log.error(f"[{req_id}] exit code {proc.returncode}")
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        log.error(f"[{req_id}] error: {e}")
    finally:
        if config_backup is not None and config_backup.exists():
            shutil.move(str(config_backup), str(config_path))
            log.info(f"[{req_id}] restored config.yaml")
    result.update(status=status, finished_at=now_iso())
    final_path = relay_dir / status / req_path.name
    final_path.write_text(json.dumps(result, indent=2))
    in_progress_path.unlink()
    log.info(f"[{req_id}] result -> {final_path}")


def main() -> None:
    default_relay_dir = Path(__file__).resolve().parent / "queue"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--relay-dir", type=Path, default=default_relay_dir,
                    help=f"directory holding pending/ in_progress/ done/ failed/ (default: {default_relay_dir})")
    ap.add_argument("--path-map", action="append", default=[], metavar="CONTAINER=HOST",
                    help="translate the agent's path prefix CONTAINER to HOST (repeatable)")
    ap.add_argument("--interval", type=int, default=30, help="seconds between scans of pending/")
    args = ap.parse_args()
    path_map = [tuple(m.split("=", 1)) for m in args.path_map]
    relay_dir = args.relay_dir.resolve()
    for sub in STATE_DIRS:
        (relay_dir / sub).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(relay_dir / LOG_FILENAME), logging.StreamHandler(sys.stdout)])
    log = logging.getLogger("relay-runner")
    log.info(f"watching {relay_dir} (path_map={path_map}, repo={REPO}, interval={args.interval}s)")
    heartbeat = relay_dir / HEARTBEAT_FILENAME
    while True:
        heartbeat.touch()
        req = pick_next_request(relay_dir)
        if req is None:
            time.sleep(args.interval); continue
        try:
            run_request(req, path_map, relay_dir, log)
        except Exception as e:
            log.exception(f"unexpected error processing {req.name}: {e}")


if __name__ == "__main__":
    main()
