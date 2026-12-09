#!/usr/bin/env bash
#
# Work-stealing launcher: this machine pulls runs from the SHARED pool until it's empty,
# skipping anything already completed by any machine (atomic claim files under
# results_full/claims/). Run it on EVERY machine to balance the tail dynamically — a machine
# that finishes its share automatically helps with whatever is left, so no machine idles.
#
#   /workspace/looper_timing/run_claim.sh              # just run it on each machine (in screen)
#
# Safe to start while other machines are also in claim mode; the atomic claims prevent two
# machines from running the same (kernel,variant). Do NOT mix with the static run_shard.sh
# (those don't create claims). Extra run_looper_timing.py flags may be passed through.
# NB: no `set -u` — conda's gcc activation scripts reference unbound vars (SYS_SYSROOT).
set -eo pipefail

ROOT=/workspace/looper_timing
OUT="$ROOT/results_full"
# NB: use MACHINE, not HOST — conda's activation exports HOST=x86_64-conda-linux-gnu and would
# clobber it. The Python side tags its output files with socket.gethostname() independently.
MACHINE="$(hostname)"
RUNS="$ROOT/runs_full/claim_${MACHINE}"
TMP="/workspace/tmp/claim_${MACHINE}"
LOGDIR="$OUT/logs"
LOG="$LOGDIR/claim_${MACHINE}.log"

mkdir -p "$OUT" "$RUNS" "$TMP" "$LOGDIR" "$OUT/claims"
source /opt/conda/bin/activate && conda activate tiramisu_env3

echo "=== claim worker on ${MACHINE} starting $(date -u +%FT%TZ) ===" | tee -a "$LOG"
cd "$ROOT"
stdbuf -oL -eL python3 run_looper_timing.py --claim --variant both \
    --out-dir "$OUT" --runs-dir "$RUNS" --tmpdir "$TMP" \
    "$@" >> "$LOG" 2>&1
echo "=== claim worker on ${MACHINE} done $(date -u +%FT%TZ) ===" | tee -a "$LOG"
