#!/usr/bin/env bash
# Build the link-time and profile-guided optimized (LTO + PGO) binaries of one
# commit: the recipe of Code/Source/solver/FE/Docs/BuildOptimization.md in one
# job.  The results are bitwise identical to the default build of the same
# commit; only the speed changes.
#
#   tools/build_ltopgo.sh [KEY=VALUE ...] [-- <configure arguments>]
#
# Stages (STAGES, run in this order; any subset):
#   generate  instrumented build (SV_PGO=GENERATE, no LTO) of GENERATE_TARGETS
#             in <WORK>/build-pgo-generate.
#   train     runs the training set (TRAINING, a benchmark-set file read by the
#             set mode of run_validation_matrix.py) with the instrumented
#             binaries.  Every process that exits normally merges its counts
#             into <WORK>/pgo-counts-<commit>; a run that aborts or is killed
#             adds nothing, so the stage stores the profile only when every
#             run ended with exit code 0.  The profile (.gcda files and a
#             README.md) is stored in <PROFILE_ROOT>/<commit>, never over an
#             existing one.
#   use       optimized build (SV_ENABLE_LTO=ON, SV_PGO=USE) of TARGETS in
#             <WORK>/build-ltopgo with the profile PROFILE, then a copy of the
#             binaries in INSTALL with SHA256SUMS and BUILD.txt.
#
# Keys (also read from the environment; an argument wins):
#   SRC=<worktree>       clean checkout of the commit (default: this checkout);
#                        its HEAD is the commit that is built
#   COMMIT=<rev>         abort unless SRC's HEAD is this commit (optional)
#   WORK=<dir>           build and training directory (default: ./ltopgo-<commit>)
#   JOBS=<n>             parallel compile jobs (default: the CPUs this process may
#                        run on)
#   SLOTS=<n>            CPUs the training runs share (default: JOBS)
#   GENERATE_TARGETS     default "svmultiphysics test_application" (the training
#                        set runs both)
#   TARGETS              default "svmultiphysics"; each target is built on its
#                        own, so only one LTO link runs at a time
#   TRAINING=<file>      default tools/ltopgo_training_set.json of SRC
#   TRAINING_SET=<name>  default "training"
#   PROFILE_ROOT=<dir>   default <WORK>/profiles
#   PROFILE=<commit>|<dir>  the profile stage use reads (default: the one stage
#                        train stores for this commit).  A profile of an older
#                        commit is allowed: results are unchanged, and functions
#                        whose code changed are optimized as without a profile
#                        (BUILD.txt counts them as coverage mismatches).
#   INSTALL=<dir>        default <WORK>/bin
#   PYTHON=<python3>     interpreter of the generators and runners (NumPy)
#   LAUNCHER=<mpiexec>   MPI launcher of the training runs (default mpiexec); a
#                        name is resolved on PATH, since the frozen runners
#                        take the launcher as a path
#   ENV=<file>           sourced first (toolchain), for sbatch --export=NONE
#   TIMEOUT=<seconds>    limit of each training run (default 7200)
#
# The configure arguments after "--" are those of the default build (compilers,
# dependency paths, FE_ENABLE_LLVM_JIT, the test switches).  Every stage uses
# the same ones, so that each translation unit is compiled with the same flags;
# this script adds CMAKE_BUILD_TYPE=Release and the SV_ENABLE_LTO and SV_PGO
# options.  GCC names the profile files after the object paths relative to the
# build directory, so a use build in any directory configured the same way
# reads them.
#
# Example (Slurm, from the source root):
#   sbatch --export=NONE -c 16 --mem=64G -t 4:00:00 --wrap "tools/build_ltopgo.sh \
#     ENV=<toolchain file> WORK=<dir> TARGETS='svmultiphysics test_fe_levelset' -- \
#     -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DFE_ENABLE_LLVM_JIT=ON ..."
set -uo pipefail

KEYS="STAGES SRC COMMIT WORK JOBS SLOTS GENERATE_TARGETS TARGETS TRAINING TRAINING_SET PROFILE_ROOT PROFILE INSTALL PYTHON LAUNCHER ENV TIMEOUT"
CONFIGURE_ARGS=()
while [ $# -gt 0 ]; do
  case $1 in
    --) shift; CONFIGURE_ARGS=("$@"); break ;;
    [A-Z]*=*)
      key=${1%%=*}
      [[ " $KEYS " == *" $key "* ]] || { echo "build_ltopgo.sh: unknown key $key" >&2; exit 2; }
      printf -v "$key" '%s' "${1#*=}" ;;
    *) echo "build_ltopgo.sh: arguments are KEY=VALUE, then -- and the configure arguments; got: $1" >&2; exit 2 ;;
  esac
  shift
done
if [ -n "${ENV:-}" ]; then
  # shellcheck disable=SC1090
  source "$ENV" || { echo "build_ltopgo.sh: cannot source $ENV" >&2; exit 2; }
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=$(cd "${SRC:-$SCRIPT_DIR/..}" && pwd) || exit 2
STAGES=${STAGES:-generate,train,use}
HEAD=$(git -C "$SRC" rev-parse --verify HEAD) || exit 2
SHORT=${HEAD:0:9}
WORK=${WORK:-$PWD/ltopgo-$SHORT}
# (GNU nproc counts the CPUs of the affinity mask, but honours OMP_NUM_THREADS.)
JOBS=${JOBS:-$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)}
SLOTS=${SLOTS:-$JOBS}
GENERATE_TARGETS=${GENERATE_TARGETS:-svmultiphysics test_application}
TARGETS=${TARGETS:-svmultiphysics}
TRAINING=${TRAINING:-$SRC/tools/ltopgo_training_set.json}
TRAINING_SET=${TRAINING_SET:-training}
PROFILE_ROOT=${PROFILE_ROOT:-$WORK/profiles}
INSTALL=${INSTALL:-$WORK/bin}
PYTHON=${PYTHON:-python3}
LAUNCHER=${LAUNCHER:-mpiexec}
LAUNCHER_PATH=$(command -v "$LAUNCHER") || { echo "build_ltopgo.sh: no MPI launcher $LAUNCHER" >&2; exit 2; }
LAUNCHER=$LAUNCHER_PATH
TIMEOUT=${TIMEOUT:-7200}
RUNNER=$SRC/tests/cases/fluid/open_vessel_free_surface/unfitted_level_set/run_validation_matrix.py

GEN_BUILD=$WORK/build-pgo-generate
USE_BUILD=$WORK/build-ltopgo
COUNTS=$WORK/pgo-counts-$SHORT
STORED=$PROFILE_ROOT/$SHORT
case ${PROFILE:-} in
  "") PROFILE_USE=$STORED ;;
  */*) PROFILE_USE=$PROFILE ;;
  *) PROFILE_USE=$PROFILE_ROOT/$PROFILE ;;
esac

mkdir -p "$WORK/logs" || exit 2
SUMMARY=$WORK/logs/summary.txt
note() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$SUMMARY"; }
has_stage() { [[ ",$STAGES," == *",$1,"* ]]; }
cpu_model() {
  local m
  m=$(grep -m1 -E '^model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')
  echo "${m:-$(uname -m)}"
}

if [ -n "${COMMIT:-}" ]; then
  want=$(git -C "$SRC" rev-parse --verify "$COMMIT^{commit}") || { note "ABORT: $COMMIT is not a commit"; exit 1; }
  [ "$want" = "$HEAD" ] || { note "ABORT: $SRC is at $HEAD, not $want"; exit 1; }
fi
if [ -n "$(git -C "$SRC" status --porcelain --untracked-files=no)" ]; then
  note "ABORT: $SRC has uncommitted changes; the binaries must be those of $HEAD"; exit 1
fi
TOOLCHAIN="$(c++ --version | head -1) | $("$LAUNCHER" --version 2>&1 | head -1) | $(cmake --version | head -1)"
note "commit $HEAD source $SRC work $WORK stages $STAGES jobs $JOBS host $(hostname) cpu \"$(cpu_model)\" job ${SLURM_JOB_ID:-none}"
note "toolchain: $TOOLCHAIN; launcher $LAUNCHER"
note "configure arguments: ${CONFIGURE_ARGS[*]+${CONFIGURE_ARGS[*]}}"

configure() {  # <build dir> <log> <stage options...>
  local build=$1 log=$2; shift 2
  cmake -S "$SRC/Code" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    ${CONFIGURE_ARGS[@]+"${CONFIGURE_ARGS[@]}"} "$@" > "$log" 2>&1
}

build_targets() {  # <build dir> <log> <targets...>: one target at a time, so one LTO link at a time
  local build=$1 log=$2 t rc; shift 2
  : > "$log"
  for t in "$@"; do
    echo "=== target $t" >> "$log"
    cmake --build "$build" -j "$JOBS" --target "$t" >> "$log" 2>&1
    rc=$?
    [ $rc -eq 0 ] || { echo "=== target $t failed: $rc" >> "$log"; return $rc; }
  done
}

# ---- generate: instrumented build -------------------------------------------
if has_stage generate; then
  if [ -d "$COUNTS" ] && [ -n "$(ls -A "$COUNTS" 2>/dev/null)" ]; then
    old=$COUNTS.prev-$(date +%Y%m%d%H%M%S)
    mv "$COUNTS" "$old" && note "generate: moved earlier counts to $old"
  fi
  mkdir -p "$COUNTS"
  configure "$GEN_BUILD" "$WORK/logs/configure-generate.log" \
    -DSV_ENABLE_LTO=OFF -DSV_PGO=GENERATE -DSV_PGO_PROFILE_DIR="$COUNTS"
  rc=$?
  note "generate: configure exit=$rc (log $WORK/logs/configure-generate.log)"
  [ $rc -eq 0 ] || exit $rc
  start=$(date +%s)
  # shellcheck disable=SC2086
  build_targets "$GEN_BUILD" "$WORK/logs/build-generate.log" $GENERATE_TARGETS
  rc=$?
  note "generate: build of $GENERATE_TARGETS exit=$rc seconds=$(( $(date +%s) - start )) (log $WORK/logs/build-generate.log)"
  [ $rc -eq 0 ] || exit $rc
fi

# ---- train: the training set with the instrumented binaries -------------------
if has_stage train; then
  [ -x "$GEN_BUILD/bin/svmultiphysics" ] || { note "ABORT: no instrumented solver in $GEN_BUILD/bin (stage generate)"; exit 1; }
  [ -e "$STORED" ] && { note "ABORT: $STORED exists; rename or delete it to train $SHORT again"; exit 1; }
  OUT=$WORK/train-$SHORT
  [ -e "$OUT" ] && mv "$OUT" "$OUT.prev-$(date +%Y%m%d%H%M%S)"
  mkdir -p "$OUT" "$COUNTS"
  set_args=(-B "$RUNNER" --benchmark-sets "$TRAINING" --set "$TRAINING_SET" --source-root "$SRC"
            --set-python "$PYTHON" --set-launcher "$LAUNCHER" --set-output "$OUT")
  "$PYTHON" "${set_args[@]}" --benchmark-action render > "$OUT/render.txt" 2>&1
  rc=$?
  note "train: render exit=$rc of set $TRAINING_SET in $TRAINING ($(sha256sum "$TRAINING" | cut -c1-16)) (log $OUT/render.txt)"
  [ $rc -eq 0 ] || exit $rc
  start=$(date +%s)
  SVMP_JIT_CACHE_DIR=$OUT/jitcache "$PYTHON" "${set_args[@]}" --benchmark-action run \
    --bin-dir "$GEN_BUILD/bin" --slots "$SLOTS" --timeout-per-case "$TIMEOUT" > "$OUT/run.txt" 2>&1
  rc=$?
  "$PYTHON" "${set_args[@]}" --benchmark-action prune > /dev/null 2>&1
  # Keep what the README records; the outputs of the runs are not needed.
  "$PYTHON" - "$OUT/runs.json" > "$OUT/runs.txt" <<'EOF'
import json, sys
for run in sorted(json.load(open(sys.argv[1])), key=lambda item: item["id"]):
    print(f"{run['id']} ranks={run['ranks']} steps={run.get('steps')} exit={run['rc']} seconds={run['seconds']}")
EOF
  nruns=$(wc -l < "$OUT/runs.txt")
  nfail=$(grep -vc ' exit=0 ' "$OUT/runs.txt")
  ngcda=$(find "$COUNTS" -name '*.gcda' | wc -l)
  note "train: run exit=$rc seconds=$(( $(date +%s) - start )) runs=$nruns failed=$nfail gcda=$ngcda size=$(du -sh "$COUNTS" | cut -f1)"
  sed 's/^/    /' "$OUT/runs.txt" | tee -a "$SUMMARY"
  if [ "$nruns" -eq 0 ] || [ "$nfail" -ne 0 ] || [ "$ngcda" -eq 0 ]; then
    note "ABORT: training incomplete; profile not stored (counts kept in $COUNTS, runs in $OUT)"; exit 1
  fi
  mkdir -p "$PROFILE_ROOT"
  tmp=$STORED.tmp-$$
  mkdir -p "$tmp" && cp -r "$COUNTS"/. "$tmp"/ || { note "ABORT: copy to $tmp failed"; exit 1; }
  {
    echo "# PGO profile of svMultiPhysics commit $HEAD"
    echo
    echo "Recorded $(date -u +"%Y-%m-%d %H:%M") UTC by tools/build_ltopgo.sh on $(hostname) ($(cpu_model)), job ${SLURM_JOB_ID:-none}."
    echo
    echo "Toolchain: $TOOLCHAIN."
    echo
    echo "Instrumented build: CMake Release, SV_ENABLE_LTO=OFF, SV_PGO=GENERATE, targets $GENERATE_TARGETS, with:"
    echo "    ${CONFIGURE_ARGS[*]+${CONFIGURE_ARGS[*]}}"
    echo
    echo "Use it with the same configure arguments and"
    echo "    -DSV_ENABLE_LTO=ON -DSV_PGO=USE -DSV_PGO_PROFILE_DIR=$STORED"
    echo "(tools/build_ltopgo.sh STAGES=use PROFILE=$STORED)."
    echo
    echo "Training set $TRAINING_SET of $TRAINING (sha256 $(sha256sum "$TRAINING" | cut -c1-64)),"
    echo "default JIT settings, $SLOTS CPUs; case, ranks, steps, exit code, seconds:"
    sed 's/^/    /' "$OUT/runs.txt"
    echo
    echo "Files: $ngcda .gcda files.  A profile never changes results.  Record a new one after changes"
    echo "to the code the training runs; functions whose code changed lose their profile."
  } > "$tmp/README.md"
  mv "$tmp" "$STORED" || { note "ABORT: could not move $tmp to $STORED"; exit 1; }
  note "train: profile stored in $STORED ($(du -sh "$STORED" | cut -f1))"
  find "$OUT" -mindepth 1 -maxdepth 1 -type d -exec rm -rf {} +
fi

# ---- use: optimized build -----------------------------------------------------
if has_stage use; then
  if [ ! -d "$PROFILE_USE" ] || [ -z "$(find "$PROFILE_USE" -name '*.gcda' -print -quit)" ]; then
    note "ABORT: no profile in $PROFILE_USE (stage train)"; exit 1
  fi
  [ "$PROFILE_USE" = "$STORED" ] || note "use: profile of another commit or directory: $PROFILE_USE"
  fresh=1; [ -f "$USE_BUILD/CMakeCache.txt" ] && fresh=0
  configure "$USE_BUILD" "$WORK/logs/configure-use.log" \
    -DSV_ENABLE_LTO=ON -DSV_PGO=USE -DSV_PGO_PROFILE_DIR="$PROFILE_USE"
  rc=$?
  note "use: configure exit=$rc (log $WORK/logs/configure-use.log) $(grep 'build optimization' "$WORK/logs/configure-use.log" | sed 's/^-- //')"
  [ $rc -eq 0 ] || exit $rc
  # CMake does not track the profile files: an existing tree is rebuilt from scratch.
  [ $fresh = 1 ] || cmake --build "$USE_BUILD" --target clean > /dev/null 2>&1
  start=$(date +%s)
  # shellcheck disable=SC2086
  build_targets "$USE_BUILD" "$WORK/logs/build-use.log" $TARGETS
  rc=$?
  note "use: build of $TARGETS exit=$rc seconds=$(( $(date +%s) - start )) coverage_mismatch_warnings=$(grep -c 'coverage.mismatch' "$WORK/logs/build-use.log") (log $WORK/logs/build-use.log)"
  [ $rc -eq 0 ] || exit $rc
  nuse=$(grep -c -- "-fprofile-use=$PROFILE_USE" "$USE_BUILD/compile_commands.json")
  nlto=$(grep -c -- '-flto' "$USE_BUILD/compile_commands.json")
  note "use: compile commands with -fprofile-use: $nuse, with -flto: $nlto"
  mkdir -p "$INSTALL" || exit 1
  for t in $TARGETS; do
    cp -p "$USE_BUILD/bin/$t" "$INSTALL/$t" || { note "ABORT: install of $t failed"; exit 1; }
  done
  cp -p "$USE_BUILD/CMakeCache.txt" "$INSTALL/"
  # shellcheck disable=SC2086
  (cd "$INSTALL" && sha256sum $TARGETS > SHA256SUMS)
  {
    echo "commit $HEAD"
    echo "profile $PROFILE_USE"
    echo "options SV_ENABLE_LTO=ON SV_PGO=USE"
    echo "coverage_mismatch_warnings $(grep -c 'coverage.mismatch' "$WORK/logs/build-use.log")"
    echo "toolchain $TOOLCHAIN"
    echo "host $(hostname) ($(cpu_model)) job ${SLURM_JOB_ID:-none} date $(date -Is)"
  } > "$INSTALL/BUILD.txt"
  note "use: installed $TARGETS in $INSTALL"
fi
note "done"
