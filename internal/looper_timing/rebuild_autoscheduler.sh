#!/usr/bin/env bash
#
# Rebuild ONLY libtiramisu_auto_scheduler.so after editing files under
# tiramisu_master/src/auto_scheduler/. The CMake cache in build/ was configured on a
# machine with a different conda-home path, so `make` fails looking for a compiler that
# doesn't exist here. This script recompiles the changed auto_scheduler sources with the
# *current* conda toolchain (using the exact flags CMake baked in) and relinks the .so,
# reusing the already-built objects for the unchanged sources and linking against the
# already-built tiramisu core + Halide + isl. It does NOT rebuild the tiramisu core.
#
# Usage:
#   source /opt/conda/bin/activate && conda activate tiramisu_env3
#   scripts/rebuild_autoscheduler.sh                 # recompile the instrumented sources
#   scripts/rebuild_autoscheduler.sh all             # recompile all 7 auto_scheduler sources
#
set -euo pipefail

# The default TMPDIR (/tmpdata) is a tiny overlay FS; the compiler's temp .s/.o files must go
# on the big shared disk or the assembler fails with ENOSPC.
export TMPDIR="${LOOPER_BUILD_TMPDIR:-/workspace/tmp}"
mkdir -p "$TMPDIR"

TIRAMISU_ROOT="${TIRAMISU_ROOT:-/workspace/tiramisu_master}"
AS_SRC="$TIRAMISU_ROOT/src/auto_scheduler"
OBJDIR="$TIRAMISU_ROOT/build/src/auto_scheduler/CMakeFiles/tiramisu_auto_scheduler.dir"

[ -n "${CONDA_PREFIX:-}" ] || { echo "activate tiramisu_env3 first"; exit 1; }
CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++"
[ -x "$CXX" ] || CXX="$CONDA_PREFIX/bin/g++"

DEFINES="-DHALIDE_ENABLE_RTTI -DHALIDE_WITH_EXCEPTIONS -Dtiramisu_auto_scheduler_EXPORTS"
INCLUDES="-I$AS_SRC/3rdParty/isl/build/include -I$TIRAMISU_ROOT/include -I$TIRAMISU_ROOT/src/3rdParty/isl/build/include -isystem $TIRAMISU_ROOT/install/include -isystem $TIRAMISU_ROOT/install/share/tools"
FLAGS="-std=c++17 -Wall -Wno-sign-compare -g -O0 -fPIC -pthread"

# Keep the installed headers in sync with the edited source headers. The benchmark
# generators are compiled with -Iinstall/include BEFORE -Iinclude, so a stale installed
# search_method.h would give the benchmark a different object layout than this .so ->
# heap corruption. Syncing avoids that.
cp -f "$TIRAMISU_ROOT/include/tiramisu/auto_scheduler/"*.h \
      "$TIRAMISU_ROOT/install/include/tiramisu/auto_scheduler/" 2>/dev/null || true

ALL_SRCS=(tiramisu_ast tiramisu_auto_scheduler tiramisu_dnn_accesses tiramisu_evaluator \
          tiramisu_optimization_info tiramisu_schedules_generator tiramisu_search_method)
# By default only the instrumented translation units need recompiling (they are the only
# ones that use the new search_method members); pass "all" to recompile everything.
if [ "${1:-}" = "all" ]; then
    SRCS=("${ALL_SRCS[@]}")
else
    SRCS=(tiramisu_auto_scheduler tiramisu_search_method tiramisu_evaluator)
fi

for f in "${SRCS[@]}"; do
    echo ">> compiling $f.cpp"
    # shellcheck disable=SC2086
    "$CXX" $DEFINES $INCLUDES $FLAGS -c "$AS_SRC/$f.cpp" -o "$OBJDIR/$f.cpp.o"
done

echo ">> linking libtiramisu_auto_scheduler.so"
OBJS=""
for f in "${ALL_SRCS[@]}"; do OBJS="$OBJS $OBJDIR/$f.cpp.o"; done
# shellcheck disable=SC2086
# NB: `-shared` must come EARLY (before -L / the other -Wl flags); with the conda c++ driver,
# a late `-shared` links an executable instead ("undefined reference to main"). Rebuild only
# when no autoscheduler process on any machine is using this shared .so (they mmap it from the
# shared disk). rpath carries the tiramisu/Halide/isl locations; LD_LIBRARY_PATH also set at run.
# Build to a temp file whose name still ends in .so (so the conda driver links a shared lib),
# then atomically mv it into place. This makes a HOT-SWAP safe: autoscheduler processes running
# on other machines keep the old inode for their current run and pick up the new lib on the
# next run — no in-place overwrite / SIGBUS.
TMP_SO="$TIRAMISU_ROOT/build/libtiramisu_auto_scheduler.hotswap.so"
"$CXX" -fPIC -shared -Wl,-soname,libtiramisu_auto_scheduler.so \
    -L"$CONDA_PREFIX/lib" -Wl,-rpath,"$CONDA_PREFIX/lib" \
    -o "$TMP_SO" \
    $OBJS \
    -Wl,-rpath,"$TIRAMISU_ROOT/build:$TIRAMISU_ROOT/install/lib64:$TIRAMISU_ROOT/install/lib:" \
    "$TIRAMISU_ROOT/build/libtiramisu.so" \
    "$TIRAMISU_ROOT/install/lib64/libHalide.so.14.0.1" -pthread \
    "$TIRAMISU_ROOT/install/lib/libisl.so"
mv -f "$TMP_SO" "$TIRAMISU_ROOT/build/libtiramisu_auto_scheduler.so"
cp -f "$TIRAMISU_ROOT/build/libtiramisu_auto_scheduler.so" "$TIRAMISU_ROOT/install/lib/libtiramisu_auto_scheduler.so.hotswap"
mv -f "$TIRAMISU_ROOT/install/lib/libtiramisu_auto_scheduler.so.hotswap" "$TIRAMISU_ROOT/install/lib/libtiramisu_auto_scheduler.so"
echo ">> done (hot-swapped): $TIRAMISU_ROOT/build/libtiramisu_auto_scheduler.so"
