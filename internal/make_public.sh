#!/usr/bin/env bash
# Export the public repository from this (internal) one.
#   bash internal/make_public.sh /path/to/solo-public
# Copies the tracked files except the lab-only parts, replaces the lab data_root, and runs the checks that must hold
# in the public tree (no lab paths, imports work, paper numbers regenerate from results/). The destination is a
# plain directory; commit it to the public GitHub repo yourself.
set -euo pipefail
SRC=$(cd "$(dirname "$0")/.." && pwd); DST=${1:?usage: make_public.sh DEST}
[ -e "$DST" ] && { echo "refusing to overwrite $DST"; exit 1; }
mkdir -p "$DST"

# lab-only content
EXCLUDE='^(internal/|scripts/gpu_reproduction_check\.sh|docs/PROVENANCE\.md|AGENTS\.md)'
cd "$SRC" && git ls-files | grep -v -E "$EXCLUDE" | while read -r f; do mkdir -p "$DST/$(dirname "$f")"; cp -p "$f" "$DST/$f"; done

# public data_root: the data release unpacked in the repo root; tool paths left for the user
sed -i -E -e 's|^data_root: .*|data_root: solo-data   # the data release (see README), relative to the repo root|' \
  -e 's|^(  tiralib_path:).*|\1 ""          # TiraLib checkout at the pinned commit (DEPENDENCIES.md)|' \
  -e 's|^(  tirastore_path:).*|\1 ""        # optional measurement cache: TiraStore checkout ...|' \
  -e 's|^(  tirastore_db_path:).*|\1 ""     # ... and its database|' \
  -e 's|^(  tirastore_source_project:).*|\1 ""|' "$DST/configs/data.yaml"

# checks
cd "$DST"
if grep -rn -I -E "/workspace/|/scratch/|mm12191|verbose-enigma|dalma|dn105" --exclude-dir=results . ; then
  echo "ERROR: lab paths left in the public tree (above)"; exit 1; fi
python3 -c "import solo.pipeline, solo.infer.predict, solo.infer.ranked, solo.measure.performance, solo.representation.build, solo.evaluation.metrics" && echo "imports ok"
python3 paper/make_all.py > /dev/null && python3 -m pytest -q tests/test_paper_numbers.py && echo "public export ok: $DST"
