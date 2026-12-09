#!/usr/bin/env bash
#
# Run one shard of the full LOOPer timing batch on THIS machine.
# All machines share the same Lustre workspace; each shard writes to its own files, so
# they never overwrite each other. Run one shard per machine (inside screen/tmux):
#
#   # on machine 0:   ./run_shard.sh 0 5
#   # on machine 1:   ./run_shard.sh 1 5
#   # ...             ./run_shard.sh 2 5   /   3 5   /   4 5
#
# Args:  <shard_id 0-based>  <num_shards = number of machines>
# The kernel set is partitioned deterministically (heaviest-first, round-robin) so each
# machine gets an even share of the expensive XLARGE/LARGE kernels. Config (both variants,
# k=30, nb_exec MINI/SMALL/MEDIUM=10 LARGE=3 XLARGE=1, 6h timeout) matches run_looper_timing.py
# defaults; override by passing extra flags after the two positional args.
# NB: no `set -u` — conda's gcc activation scripts reference unbound vars (SYS_SYSROOT).
set -eo pipefail

SHARD_ID="${1:?usage: run_shard.sh <shard_id> <num_shards> [extra run_looper_timing.py flags]}"
NUM_SHARDS="${2:?usage: run_shard.sh <shard_id> <num_shards> [extra run_looper_timing.py flags]}"
shift 2

ROOT=/workspace/looper_timing
OUT="$ROOT/results_full"
RUNS="$ROOT/runs_full/shard_${SHARD_ID}"          # per-shard build dir (isolated)
TMP="/workspace/tmp/shard_${SHARD_ID}"            # per-shard compiler temp (isolated, big FS)
LOGDIR="$OUT/logs"
LOG="$LOGDIR/shard_${SHARD_ID}of${NUM_SHARDS}.log"

mkdir -p "$OUT" "$RUNS" "$TMP" "$LOGDIR"

# Tiramisu toolchain + model-interface deps.
source /opt/conda/bin/activate && conda activate tiramisu_env3

echo "=== shard ${SHARD_ID}/${NUM_SHARDS} on $(hostname) starting $(date -u +%FT%TZ) ===" | tee -a "$LOG"
cd "$ROOT"
# stdbuf keeps the log flushing line-by-line so `tail -f` and the monitor stay current.
stdbuf -oL -eL python3 run_looper_timing.py --variant both \
    --num-shards "$NUM_SHARDS" --shard-id "$SHARD_ID" \
    --out-dir "$OUT" --runs-dir "$RUNS" --tmpdir "$TMP" \
    "$@" >> "$LOG" 2>&1
echo "=== shard ${SHARD_ID}/${NUM_SHARDS} done $(date -u +%FT%TZ) ===" | tee -a "$LOG"
