# Evaluation relay: running timing / legality evaluations you cannot run yourself

## Why it exists
Evaluating a schedule means compiling and running it with the Tiramisu toolchain (TiraLib), at scale through Slurm.
An agent working in a container (e.g. on a GPU node) usually has neither Slurm nor the toolchain. The relay splits
the job: the agent writes a request file; a **runner**, started by a human on a machine that can run the evaluations
(typically the cluster login node), executes requests one at a time and writes the result back. The two sides share
only a directory.

```
agent (container)                         shared relay directory                 runner (login node, human-started)
relay_client.py submit  --->  queue/pending/<id>.json  --->  relay_runner.py: solo.measure.* --> Slurm jobs
relay_client.py wait    <---  queue/done|failed/<id>.json <---  result written; outputs land in the run directory
```

## For humans: starting the runner
Once per session on the evaluation machine (it must see the relay directory and the run directories):
1. An environment with TiraLib's requirements and this repo's `requirements.txt` (TiraLib/Tiramisu at the pinned
   versions, DEPENDENCIES.md); `tools.tiralib_path` etc. set in `configs/data.yaml` for that machine.
2. Slurm settings for `solo.measure` (optional): `source internal/lab_env.sh` or set `SOLO_SLURM_CONSTRAINT`,
   `SOLO_SLURM_EXCLUDE`, `SOLO_SLURM_RESERVATION` yourself.
3. Start it (in `tmux`/`screen`, it runs until killed):
   ```bash
   python internal/relay/relay_runner.py                                         # same paths on both sides
   python internal/relay/relay_runner.py --path-map /workspace=/scratch/<you>/ws  # agent's /workspace is /scratch/<you>/ws here
   ```
   `--relay-dir` defaults to `internal/relay/queue/` of this checkout; the client uses the same default.
The runner touches `queue/heartbeat` every loop and logs to `queue/runner.log`.

## For agents: requesting an evaluation
Prerequisites: the run directory holds `config.yaml` (written by `solo.pipeline`) and the predictions to evaluate,
`eval_predictions_<set>_BS<k>.json` (from `solo.infer.predict` or `solo.infer.ranked`).

```bash
python internal/relay/relay_client.py submit --eval-type performance \
    --experiment-path /abs/path/to/runs/seed0 --eval-set polybench --beam-size 1 [--num-jobs 30] [--local]
# -> prints <req_id>
python internal/relay/relay_client.py status <req_id>    # pending | in_progress | done | failed | unknown
python internal/relay/relay_client.py wait <req_id>      # blocks; prints the result JSON; exit 1 if failed
```
- `--eval-type performance` times the schedules (`solo.measure.performance` -> `performance_results_<set>_BS<k>.json`);
  `feasibility` only checks legality (`solo.measure.feasibility` -> `feasibility_results_<set>_BS<k>.json`).
- `--eval-set`: `polybench` or `synthetic_heldout` (research-workspace runs use their old names, `benchmarks` and
  `perfSet2k`).
- `--local`: measure on the runner's own machine instead of submitting Slurm jobs (a handful of programs only).
- Then **score with `solo.evaluation.metrics`** (or `paper/data.py`'s helpers), never with the report text.
- Research-workspace runs (folders with their own `src/`) still work: the runner calls their `src/dist_*_eval.py`.

## Result format
`queue/done/<id>.json` or `queue/failed/<id>.json`:
```json
{"id": "...", "status": "done" | "failed", "request": {...}, "started_at": "...", "finished_at": "...",
 "command": ["python", "-m", "solo.measure.performance", "--exp_dir", "...", "..."], "cwd": "...",
 "exit_code": 0, "stdout_tail": "last 200 lines", "stderr_tail": "last 200 lines", "error": "only on failure"}
```
The measurements themselves are written into the run directory.

## Things to know
- **Failures are terminal**: resubmit to retry. Typical causes: missing predictions file, wrong `--eval-set`, a
  `config.yaml` whose `tools.tiralib_path` is not valid on the runner's machine.
- **One request at a time, FIFO.** Submit one request per seed and wait for it; a big request blocks the queue.
- **Is the runner alive?** If `queue/heartbeat` is more than a few minutes old, the runner is down: tell the user,
  do not wait silently. Debug with `queue/runner.log`.
- **Paths**: submit absolute paths as you see them; the runner translates them with its `--path-map`.
- The TiraStore cache (`tools.tirastore_*`) makes re-timing an already-measured (program, schedule) free; without it
  every request measures from scratch.
