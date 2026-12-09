# Slurm-eval relay: requesting performance / feasibility evals

## Why this exists

You (the coding agent) run inside a Singularity container on a GPU node and
have no access to `slurm` commands. But the most important evaluations in this
project — **performance** and **feasibility** — must be launched via Slurm
(`dist_performance_eval.py` and `dist_feasibility_eval.py`). The Slurm-eval
relay lets you hand those evals off to a runner process on the login node
that does have Slurm access.

The flow is simple:

1. You write a request JSON into `/workspace/new_agent_workspace/verbose-enigma/general_utils/slurm_eval_relay/pending/`.
2. A runner on the login node picks it up, runs the eval, and writes the
   result JSON into `/workspace/new_agent_workspace/verbose-enigma/general_utils/slurm_eval_relay/done/` or
   `/workspace/new_agent_workspace/verbose-enigma/general_utils/slurm_eval_relay/failed/`.
3. You poll for the result.

One runner per project; requests are executed **one at a time, FIFO**.

## Prerequisite

Before requesting an eval, the corresponding predictions file **must already
exist** in the experiment directory:

```
<experiment_path>/eval_predictions_<eval_set>_BS<beam_size>.json
```

This is the file produced by `evaluate.py`. If it isn't there, the request
will land in `failed/` immediately.

## How to use it

The client is a small CLI: `general_utils/slurm_eval_relay/relay_client.py`. Three subcommands.

### Submit

```bash
python /workspace/new_agent_workspace/verbose-enigma/general_utils/slurm_eval_relay/relay_client.py submit \
    --eval-type performance \
    --experiment-path /workspace/new_agent_workspace/verbose-enigma/Arch1-SemTokens/<your_experiment_dir> \
    --eval-set benchmarks \
    --beam-size 5
# → prints <req_id> on stdout, then exits
```

Flags:
- `--eval-type` : `performance` or `feasibility`
- `--experiment-path` : full path to the experiment dir (use `/workspace/...`)
- `--eval-set` : dataset to evaluate on, e.g., `benchmarks` (default) or `perfSet`
- `--beam-size` : beam size used for prediction (matches the `BS<N>` in the predictions filename)
- `--num-jobs` : Slurm jobs to spread the eval over (default 64)
- `--no-c2-reservation` : disable the `--use_c2_reservation` flag (on by default)

### Check status

```bash
python /workspace/new_agent_workspace/verbose-enigma/general_utils/slurm_eval_relay/relay_client.py status <req_id>
# → prints one of: pending | in_progress | done | failed | unknown
```

### Wait for the result

```bash
python /workspace/new_agent_workspace/verbose-enigma/general_utils/slurm_eval_relay/relay_client.py wait <req_id>
# blocks until the request terminates, then prints the result JSON on stdout
# exit code: 0 if done, 1 if failed
```

`wait` may block for a long time (hours) — node availability on the cluster is
unpredictable and there is no timeout. Default poll interval is 60s; override
with `--poll-interval <seconds>`.

## Result format

A terminated request is a JSON file in either `done/` or `failed/`:

```json
{
  "id": "...",
  "status": "done" | "failed",
  "request": { ...the original request... },
  "started_at": "...",
  "finished_at": "...",
  "command": ["python", "src/dist_performance_eval.py", "..."],
  "cwd": "/full/path/to/experiment",
  "exit_code": 0,
  "stdout_tail": "...last 200 lines...",
  "stderr_tail": "...last 200 lines...",
  "error": "...only present on failure..."
}
```

The actual eval output (speedup numbers, etc.) is written by the eval script
into the experiment directory itself — read it from there using the normal
project paths.

## Things to know

- **Failures are terminal.** A request in `failed/` is not retried. If you want
  to retry, submit a new request.
- **One runner, one eval at a time.** If someone else's request is in
  `in_progress/`, yours will sit in `pending/` until it finishes.
- **Check the runner is alive.** The runner touches
  `/workspace/new_agent_workspace/verbose-enigma/general_utils/slurm_eval_relay/heartbeat` every loop. If its mtime is more
  than a few minutes stale, the runner is probably down — surface that to the
  user instead of waiting silently.
- **Runner logs** live in `/workspace/new_agent_workspace/verbose-enigma/general_utils/slurm_eval_relay/runner.log` if you need
  to debug.
