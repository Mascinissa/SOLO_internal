"""
Agent-side CLI for the Slurm-eval relay.

The coding agent runs this script to request a performance/feasibility eval
and (optionally) wait for the result. Request files land in the relay
folder's pending/ subdir; the host-side runner (relay_runner.py in the same
folder, running on the login node) picks them up, runs the eval on Slurm,
and writes the result into done/ or failed/.

By default the relay folder is this script's own directory
(/workspace/new_agent_workspace/verbose-enigma/general_utils/slurm_eval_relay).

Usage:
    python relay_client.py submit --eval-type performance \\
        --experiment-path /workspace/new_agent_workspace/verbose-enigma/Arch1-SemTokens/<exp> \\
        --beam-size 5
        # prints <req_id> on stdout

    python relay_client.py status <req_id>
        # prints one of: pending, in_progress, done, failed, unknown

    python relay_client.py wait <req_id> [--poll-interval 60]
        # blocks until done/failed, prints the full result JSON

Prerequisite: eval_predictions_{eval_set}_BS{beam_size}.json must already exist
in the experiment directory (produced by evaluate.py) before submitting.
"""
import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_RELAY_DIR = Path(__file__).resolve().parent
STATE_DIRS = ("pending", "in_progress", "done", "failed")


def submit(args: argparse.Namespace) -> None:
    relay_dir = Path(args.relay_dir)
    pending = relay_dir / "pending"
    pending.mkdir(parents=True, exist_ok=True)

    req_id = str(uuid.uuid4())
    payload = {
        "id": req_id,
        "eval_type": args.eval_type,
        "experiment_path": args.experiment_path,
        "eval_set": args.eval_set,
        "beam_size": args.beam_size,
        "num_jobs": args.num_jobs,
        "use_c2_reservation": not args.no_c2_reservation,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (pending / f"{req_id}.json").write_text(json.dumps(payload, indent=2))
    print(req_id)


def _find_state(relay_dir: Path, req_id: str) -> str:
    for state in STATE_DIRS:
        if (relay_dir / state / f"{req_id}.json").exists():
            return state
    return "unknown"


def status(args: argparse.Namespace) -> None:
    print(_find_state(Path(args.relay_dir), args.req_id))


def wait(args: argparse.Namespace) -> None:
    relay_dir = Path(args.relay_dir)
    while True:
        state = _find_state(relay_dir, args.req_id)
        if state in ("done", "failed"):
            path = relay_dir / state / f"{args.req_id}.json"
            try:
                print(path.read_text())
                sys.exit(0 if state == "done" else 1)
            except FileNotFoundError:
                # Race: the file showed up in the listing but got moved between
                # listdir and read. Just loop again.
                pass
        elif state == "unknown":
            sys.exit(f"error: request {args.req_id} not found in {relay_dir}")
        time.sleep(args.poll_interval)


def main() -> None:
    parser = argparse.ArgumentParser(description="Slurm-eval relay client.")
    parser.add_argument(
        "--relay-dir", default=str(DEFAULT_RELAY_DIR),
        help=f"Relay directory (default: {DEFAULT_RELAY_DIR}).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_submit = sub.add_parser("submit", help="Submit a new eval request.")
    p_submit.add_argument("--eval-type", required=True, choices=["performance", "feasibility"])
    p_submit.add_argument("--experiment-path", required=True,
                          help="Path to the experiment dir (e.g. /workspace/new_agent_workspace/verbose-enigma/Arch1-SemTokens/<exp>).")
    p_submit.add_argument("--eval-set", default="benchmarks",
                          help="Which dataset to evaluate on (e.g., benchmarks, perfSet).")
    p_submit.add_argument("--beam-size", required=True, type=int)
    p_submit.add_argument("--num-jobs", type=int, default=64)
    p_submit.add_argument("--no-c2-reservation", action="store_true",
                          help="Disable --use_c2_reservation when invoking the eval.")
    p_submit.set_defaults(func=submit)

    p_status = sub.add_parser("status", help="Print the current state of a request.")
    p_status.add_argument("req_id")
    p_status.set_defaults(func=status)

    p_wait = sub.add_parser("wait", help="Block until a request terminates, then print its result JSON.")
    p_wait.add_argument("req_id")
    p_wait.add_argument("--poll-interval", type=int, default=60)
    p_wait.set_defaults(func=wait)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
