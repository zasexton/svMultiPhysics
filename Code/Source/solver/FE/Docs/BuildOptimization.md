# Build Configuration And JIT Code Generation

This note records how the solver is compiled today, the opt-in build options
that make it faster without changing results, and the JIT code-generation
settings.  The measurements use the free-surface reference cases (static and
sessile drops, capillary wave, sloshing, 3D tanks and the first step of the 3D
sphere proxy), serial runs, on Intel Skylake (Xeon Gold 5118) nodes.

## Production Build

The default build is CMake `Release` with GCC 12.4.0 for the compiler's
generic x86-64 target: `-O3 -DNDEBUG`, no `-march`, no link-time optimization
(LTO), no profile-guided optimization (PGO).  Binaries for benchmark and
production runs add LTO and PGO on top of it (decision D16, see
[Production LTO + PGO Binaries](#production-lto--pgo-binaries)).  Some FE
translation units add `-ftree-vectorize -funroll-loops` (FSILS, assembly,
basis), and `Interfaces/detail/ProducerArithmeticAssessment.cpp` is pinned to
`-ffp-contract=off -fno-lto -msse2`.  Every GCC build compiles with
`-ffp-contract=off` (`Code/CMake/SimVascularBuildOptimization.cmake`; FE's
standalone project applies the same rule in `FE/CMakeLists.txt`): GCC's
default `-ffp-contract=fast` fuses multiply-adds wherever the target has FMA
instructions (arm64, or x86 with `-march`), so results would depend at
round-off on inlining and LTO/PGO builds would no longer be bitwise identical
to plain builds.  The generic x86-64 target has no FMA instructions, so the
flag changes nothing there.  On arm64 (Apple M5 Pro VM, 2026-10-18) it costs
no measurable time.  LLVM 17 is
linked statically; its own code generation speed is not affected by these
options.

## Build Options

All options are off by default and apply to every C and C++ target
(`Code/CMake/SimVascularBuildOptimization.cmake`; the top-level superbuild
forwards them).

| Option | Values | Effect |
|--------|--------|--------|
| `SV_ENABLE_LTO` | `OFF`, `ON` | Link-time optimization (`CMAKE_INTERPROCEDURAL_OPTIMIZATION`; GCC `-flto=auto -fno-fat-lto-objects`). |
| `SV_PGO` | `OFF`, `GENERATE`, `USE` | Profile-guided optimization, GCC 11 or newer.  `GENERATE` builds an instrumented solver; `USE` compiles with the recorded profile and `-fprofile-partial-training`, so code the training did not run stays optimized normally. |
| `SV_PGO_PROFILE_DIR` | path | Profile directory (default `<build>/pgo-profile`).  Profile files are named relative to the build directory, so a `USE` build in another directory with the same layout finds them. |

The existing `FE_ENABLE_IPO` option enables LTO for the FE library only.

## Recommended Configuration

`SV_ENABLE_LTO=ON` with `SV_PGO=USE`, generic instruction set, default JIT
settings.  Outputs are bitwise identical to the default build, with the
same accepted steps, outer passes, Newton and linear iterations.  In the study
below the reference cases ran 8.5-11% faster (3-4% on cases outside the
training set); at `39c88f74` a step takes 6-18% less time, at `9bf95942b`
1-13% on x86 and 3-7% on arm64 (next section).

Recipe (configure arguments as in the default build, from `Code/`):

```bash
# 1. Instrumented build.
cmake -S Code -B build-pgo-gen -DCMAKE_BUILD_TYPE=Release <usual arguments> \
      -DSV_PGO=GENERATE -DSV_PGO_PROFILE_DIR=$PROFILE
cmake --build build-pgo-gen -j 12 --target svmultiphysics

# 2. Training: run representative cases with build-pgo-gen/bin/svmultiphysics.
#    Every process that exits normally merges its counts into $PROFILE
#    (concurrent runs are safe).  Runs killed by a time limit add nothing.

# 3. Optimized build, any build directory.
cmake -S Code -B build-opt -DCMAKE_BUILD_TYPE=Release <usual arguments> \
      -DSV_ENABLE_LTO=ON -DSV_PGO=USE -DSV_PGO_PROFILE_DIR=$PROFILE
cmake --build build-opt -j 12 --target svmultiphysics
```

The study trained on the eight 2D reference cases, `tank3d_L8` and the first
step of the sphere proxy.  The instrumented solver is 3 to 5 times slower
(the sphere step took 82 minutes then, 14 minutes at `39c88f74`).  A stale
profile never changes results: functions whose source changed lose their
profile and are optimized as without PGO (GCC prints a coverage-mismatch
warning), so the gain decays as the code moves on.  The production training
set and the refresh policy are in the next section.

LTO alone is bitwise identical but gives no measurable speed-up; it shrinks the
solver by 10% and its build is not slower.  With LTO, every test executable is
also linked with LTO, which makes test builds slower.

## Production LTO + PGO Binaries

Benchmark and production binaries use `SV_ENABLE_LTO=ON` and `SV_PGO=USE` with
a profile trained on the same commit (decision D16), first at `39c88f74`.  One
job runs the whole recipe, on any host (from the source root):

```bash
tools/build_ltopgo.sh [STAGES=generate,train,use] [WORK=<dir>] [TARGETS="<targets>"] \
    [PROFILE_ROOT=<dir>] [PROFILE=<commit>|<dir>] [INSTALL=<dir>] [ENV=<toolchain file>] \
    -- <configure arguments of the default build>
```

It builds the instrumented solver and `test_application` (`SV_PGO=GENERATE`),
runs the training set with them, stores the profile, builds the requested
targets with LTO and the profile (one target at a time, so only one LTO link
runs at once) and copies them with `SHA256SUMS` and `BUILD.txt` to `INSTALL`.
The keys, which can also be set in the environment, are listed at the top of
the script; under `sbatch --export=NONE`, `ENV` names the file that sets up the
toolchain.  The source tree must be clean: the binaries are those of its
`HEAD`.  For `39c88f74` the recipe took 1 h 42 min with 16 CPUs on a Skylake
node: 7 min instrumented build, 69 min training, 25 min optimized build with
tests.

Training set: `tools/ltopgo_training_set.json`, a set file of the benchmark-set
mode of `run_validation_matrix.py` (the runner of the validation sets).  The
decks are written by the generators and frozen runners of the commit being
built and capped to short runs; default JIT settings, the runs share the
job's CPUs.

| Case | Source | Steps | Ranks |
|------|--------|-------|-------|
| sessile drop, R/h = 16, 60°, generalized-α | `sessile_drop_2d --level 16 --contact-angle 60` | 300 | 1 and 4 |
| sessile drop, R/h = 16, 60°, backward Euler | the same with `--time-integration backward_euler` | 300 | 1 |
| sessile drop, R/h = 16, 120° | `sessile_drop_2d --level 16 --contact-angle 120` | 300 | 1 |
| 3D sessile drop, R/h = 8 | `sessile_drop_3d --level 8` | 5 | 1 |
| Ren-E, R/h = 8, advancing | `ren_e_2d --level 8 --case advancing` | 200 | 1 and 2 |
| Ren-E, R/h = 8, receding, backward Euler | `ren_e_2d --level 8 --case receding`, backward Euler | 200 | 1 |
| static drop, R/h = 8 | `static_drop_2d --level 8 --laplace-number 12` | 200 | 1 |
| static drop, R/h = 16 | `static_drop_2d --level 16 --laplace-number 12` | 100 | 4 |
| linear sloshing, L/h = 32 | `linear_sloshing_2d --level 32` | 128 | 1 |
| capillary wave, λ/h = 32 | `capillary_wave_2d --level 32` | 100 | 1 and 4 |
| 3D tank at rest, 1/h = 8 | `tank_at_rest --dim 3 --level 8` | 40 | 1 |
| two-fluid constant state, hydrostatic, pressure jump and viscous jump | the four WP-10 runners, each over its matrix | 1 | 1 and 2 |
| two-fluid builder deck | `open_vessel_free_surface/unfitted_level_set/two_fluid_builder` | 1 | 1 |
| carried material interface | `test_application`, `OpenVesselExamples.Carried*:OpenVesselExamples.QuiescentCarried*` | | 1 |

The decks cover both time integrators, PDE transport and maintenance,
kinematic reconciliation, contact lines, surface tension, two-fluid jumps and
the carried interface; the FSILS decks also run on several ranks for the
distributed paths, and sloshing and the 3D tank use the serial direct solver.
Every run must end by itself with exit code 0: a process that aborts or is
killed writes no counts, so otherwise the script stores no profile and keeps
the counts and the runs for inspection.  The `39c88f74` measurements below used
an earlier set of 11 runs of the protocol decks alone (no backward-Euler, Ren-E,
two-fluid or carried-interface runs).

Profile policy:

- Profiles are kept in group storage on Sherlock,
  `PROFILE_ROOT=/home/groups/amarsden/zsexton/svmp-pgo` (one directory per
  commit): the `.gcda` files (559 files, 14 MB for `39c88f74`) and a
  `README.md` with the commit, toolchain, training runs and date.  Not on
  scratch, which is purged, and never in the repository.
- One profile per trained commit and host type (arm64 and x86 profiles differ).
  On a host without group storage (the arm64 VM), keep the profile beside the
  binaries it built.
  Delete a profile once binaries no longer need it; group storage is nearly
  full.  The script never overwrites an existing profile.
- Retrain after changes to the hot paths (assembly, cut-volume integration,
  geometry and cut-context rebuilds, curvature, level-set maintenance, the
  linear solve) and after toolchain changes.  For a commit that does not touch
  them, `STAGES=use PROFILE=<trained commit>` reuses the older profile.  A stale
  profile never changes results; `BUILD.txt` counts the functions that lost
  their profile (`coverage_mismatch_warnings`).
- Before production use: outputs bitwise identical to the default binary of the
  same commit on the benchmark decks, serial and on 2 and 4 ranks, with default
  JIT settings.  Some Application tests look for `tests/cases/...` above the
  build directory, so CTest in a build directory outside the source tree needs
  a `tests` link next to it.

Checks for `39c88f74`: the nine reference cases are bitwise identical to the
baseline job `46134332`; sessile drop R/h = 16 (60 steps) and capillary wave
λ/h = 32 (50 steps) are bitwise identical to the default binary on 2 and 4
ranks; CTest passes 87 of 87 entries (FE 51, Physics 25, Application 11).

Speed of the `39c88f74` LTO + PGO binary against the default binary of the
same commit, in one job on one Skylake node (job `46866398`).  Both binaries
ran each case at the same time on separate bound cores and swapped cores on
every repetition.  Seconds per step are taken from the rank-0 log time stamps
from the end of step 1 to the end of the run, so the first step, which
includes JIT compilation, is excluded; the time-loop totals give the same
ratios within 1%.  Speed-up is the mean default time over the mean LTO + PGO
time; single repetitions vary by up to 3% around it.

| Case | Ranks | Steps | Repetitions | Default s/step | LTO + PGO s/step | Speed-up |
|------|-------|-------|-------------|----------------|------------------|----------|
| sessile drop, R/h = 16, 60° | 1 | 200 | 4 | 0.922 | 0.783 | 1.18 |
| sessile drop, R/h = 16, 60° | 4 | 200 | 4 | 0.594 | 0.531 | 1.12 |
| capillary wave, λ/h = 32 | 1 | 100 | 4 | 1.002 | 0.822 | 1.22 |
| capillary wave, λ/h = 64 | 1 | 40 | 4 | 7.86 | 6.59 | 1.19 |
| static drop, `SurfaceStress`, R/h = 32 (first 40 steps) | 1 | 40 | 2 | 24.1 | 21.2 | 1.14 |
| 3D tank at rest, 1/h = 8 | 1 | 50 | 2 | 0.465 | 0.437 | 1.06 |
| 3D sphere proxy, R/h = 8 (second step) | 1 | 2 | 4 | 134.6 | 122.4 | 1.10 |

The capillary wave at λ/h = 64 and the static drop at R/h = 32 are resolutions
the training did not run.  Over both of its steps the sphere proxy takes 143.3
against 129.7 s per step (1.10); in the study the sphere step gained 1.6%,
when 74% of it was geometry work outside Newton.  The outputs of both binaries
are bitwise identical in all of these runs.

Checks and speed at `9bf95942b` (2026-12-24), with the training set above, on
an x86 node (Xeon Gold 5118) and on the arm64 development VM (Apple silicon,
18 virtual CPUs):

| Host | CPUs | Instrumented build | Training | Optimized build | Coverage mismatches |
|------|------|--------------------|----------|-----------------|---------------------|
| x86 | 24 | 645 s | 2570 s (longest run 42 min) | 1113 s, 8 targets | 0 |
| arm64 | 8 | 506 s | 706 s (longest run 12 min) | 613 s, 6 targets | 0 |

- x86: the validation gate set (`benchmark_sets.json`, set `gate`: 99 run
  directories, serial and on 2 and 4 ranks) gives byte-identical rank
  streams, VTK files and records with the default and the LTO + PGO binaries
  (`compare_run_outputs.py --exact`), and its 736 reported values and
  verdicts are equal.
- arm64: of the 82 entries of the free-surface deck list (solver decks serial
  and on 2 ranks, the WP-10 runners, FS-16, the carried-interface and WP-8
  test groups), 80 are byte-identical.  In the other two, `test_application`
  and `test_fe_timestepping` run the same tests in another order: LTO orders
  the static initializers that register GoogleTest tests differently, and
  GoogleTest runs them in registration order.  Each test's output is
  identical and every test passes.  The default binaries of this commit
  reproduce the deck base recorded at `b7e33546a` in all 82 entries.
- The speed runs below give identical outputs too.

Speed, measured as for `39c88f74` (both binaries at the same time on separate
cores, swapping cores on every repetition, four repetitions, seconds per step
from the end of step 1; the phase transport is a `test_fe_levelset` release
point timed whole):

| Case | Ranks | Steps | x86 default | x86 LTO + PGO | x86 speed-up | arm64 default | arm64 LTO + PGO | arm64 speed-up |
|------|-------|-------|-------------|---------------|--------------|---------------|-----------------|----------------|
| sessile drop, R/h = 32, 60° | 1 | 60 | 3.54 | 3.12 | 1.13 (0.97-1.33) | 0.875 | 0.821 | 1.066 (1.060-1.068) |
| sessile drop, R/h = 64, 60° | 1 | 20 | 34.9 | 32.6 | 1.07 (0.98-1.12) | 7.98 | 7.77 | 1.028 (1.019-1.038) |
| sessile drop, R/h = 64, 60° | 4 | 20 | 15.9 | 15.6 | 1.02 (1.00-1.04) | | | |
| 3D sessile drop, R/h = 8 | 1 | 20 | 13.9 | 12.8 | 1.09 (1.00-1.20) | 4.12 | 3.89 | 1.059 (1.056-1.062) |
| 3D phase transport, Enright, 32³, CFL 0.5 | 1 | 426 | 0.294 | 0.291 | 1.010 (1.006-1.015) | 0.0794 | 0.0764 | 1.040 (1.028-1.047) |

The ranges are those of the four paired repetitions.  The x86 node also ran
the gate-set job, and its repetitions vary by up to 30%; on arm64 they agree
within 2%.  Only the R/h = 16 sessile drops and the 3D sessile drop are in
the training set, and the gain falls as the linear solve takes a larger share
of the step (R/h = 64, several ranks); the phase transport runs code the
training covers only through the solver's own transport.  Whole runs show
the same order: the deck list on arm64 took 3883 s with the default binaries
and 3272 s with LTO + PGO (82 entries, 8 at a time, one run after the other),
and the gate set on x86 4124 s and 3454 s (the first run also compiled the
JIT kernels).

## Measured Effect

In the study (2026-10-05, before the speed-up merges), fourteen variants ran
each case at the same time on one node (so all saw the same load), first with
an empty JIT object cache (cold) and then reusing it (warm).  Wall times are
sums over the nine reference cases; speed-up is base time over variant time.
Build times are for the solver target with 12 jobs.

| Variant | Flags | Cold s | Warm s | Speed-up cold / warm | Held-out cold / warm | Bitwise | Build s | Size MB |
|---------|-------|--------|--------|----------------------|----------------------|---------|---------|---------|
| base | default (`Release`) | 752.1 | 649.5 | 1 / 1 | 1 / 1 | yes (= reference job) | 422 | 101.6 |
| lto | `SV_ENABLE_LTO=ON` | 752.8 | 647.4 | 0.999 / 1.003 | 0.983 / 1.003 | yes | 346 | 91.6 |
| pgo | `SV_PGO=USE` | 702.4 | 601.0 | 1.071 / 1.081 | 1.010 / 1.024 | yes | 466 | 109.1 |
| ltopgo | LTO + PGO | 692.8 | 586.3 | 1.085 / 1.108 | 1.027 / 1.044 | yes | 365 | 98.9 |
| v3 | `-march=x86-64-v3 -ffp-contract=off` | 772.7 | 670.1 | 0.973 / 0.969 | 0.949 / 0.945 | no | - | 102.6 |
| v3fma | `-march=x86-64-v3` | 765.6 | 664.0 | 0.982 / 0.978 | 0.992 / 0.983 | no | - | 102.5 |
| ltopgov3 | LTO + PGO + v3 | 720.3 | 612.0 | 1.044 / 1.061 | 0.947 / 0.936 | no | 375 | 99.6 |

Held-out cases are `tank3d_L16` and `tank3d_L16_wet`, which the PGO training
did not run.  Repeated runs of identical code differ by about 1%.

First step of the 3D sphere proxy (`sphere_proxy_L8_kagl`, 6.4 GB, run in
pairs beside other work): LTO with PGO took 1530 s against 1554 s for base in
the same pair (1.6%).  Newton time drops by 9% and the cut-quadrature backend
by 23%, but 74% of the step is geometry work outside Newton, which gains under
1%.  An earlier perf profile of this case puts most of that work in the
certified interval arithmetic of `Interfaces/detail/ProducerArithmeticAssessment.cpp`
(compiled with pinned flags and without LTO) and in curvature sample
collection.  LTO, PGO and LTO with PGO all give bitwise identical sphere
outputs.

On an AMD Milan node (EPYC 7543, cold runs beside a test build, so timings
vary by up to 5% between identical binaries), LTO with PGO was 6.1% faster on
the reference cases (2.6% held out).  The same options applied through
`SV_ENABLE_LTO=ON SV_PGO=USE` to a newer source tree, with the profile of the
older one, were 4.6% faster than the generic build of that tree (4.1% held
out).

Per phase (sums over the nine reference cases, warm cache, seconds):

| Variant | Setup | Newton | Assembly | Cut volumes | Linear solve | Outside Newton |
|---------|-------|--------|----------|-------------|--------------|----------------|
| base | 40.6 | 255.9 | 138.9 | 82.2 | 65.8 | 347.8 |
| ltopgo | 40.0 | 214.6 | 114.2 | 66.5 | 58.3 | 326.8 |

"Outside Newton" is the time-loop time outside the Newton solves: cut and
geometry rebuild, curvature projection, constraints and diagnostics.  LTO with
PGO cuts assembly by 18%, cut volumes by 19%, the linear solve by 11% and the
work outside Newton by 6%.  JIT kernel execution is below 0.1% of the samples
in perf profiles of these cases.

## Instruction Set

`-march=x86-64-v3` (AVX2 and FMA, available on both the Skylake and the Milan
nodes) is 2-3% slower (5-8% on the 3D tanks; assembly takes 8-15% longer) and
not bitwise identical, even with `-ffp-contract=off`.  Two things change
besides the compiler's own code generation:

- Eigen uses 4-wide packets and FMA intrinsics, which changes the order of
  its reductions;
- the JIT hardware profile reads the SIMD width from the compiler's
  instruction-set macros, so a v3 build reports 256-bit SIMD and switches the
  JIT SIMD batch path (qualified for two lanes only) off.

The JIT part is not the cause of the slowdown: a v3 build whose hardware
profile was compiled for the generic target is just as slow.  The build options
therefore offer no instruction-set setting.

The largest field difference over the reference cases is 4e-9 relative to the
field scale (parasitic velocity in `drop_L8_kagc`); all others are below 4e-12,
and step, outer-pass, Newton and linear-iteration counts are unchanged.  The 3D
tanks are at rest: their exact velocity is zero and the computed one is
round-off of about 2e-14, which changes by up to 1e-14 in absolute terms.

On the arm64 development VM (Apple silicon; GCC 12.4 with the system
assembler, binutils 2.35.2), `-mcpu=native` cannot be used as it is
(2026-12-24, `9bf95942b`):

- GCC expands it to `.arch armv8-a+crypto+crc+lse+rcpc+rdma+dotprod+sha3+fp16fml+sb+sve2+i8mm+bf16+flagm`,
  and the assembler rejects the first dot-product instruction under the
  `armv8-a` base ("selected processor does not support `udot`").  The same
  list on an `armv8.2-a` base assembles and defines exactly the predefined
  macros of `-mcpu=native`.
- GCC takes `+sve2` from the `sve2` flag of `/proc/cpuinfo`, but the VM raises
  SIGILL on every SVE instruction (one `cntb` suffices), so that build stops
  at its first SVE instruction.

Without `+sve2`,
`-march=armv8.2-a+crypto+crc+lse+rcpc+rdma+dotprod+sha3+fp16fml+sb+i8mm+bf16+flagm`
is the native set the VM executes.  Measured as above, all four builds side by
side, against the default (generic `armv8-a`) build of the same commit: 1.000
(3D sessile drop), 1.006 (sessile drop R/h = 32), 1.000 (R/h = 64) and 0.999
(phase transport).  With LTO + PGO on top (the generic build's profile, no
coverage mismatch): 1.052, 1.061, 1.030 and 1.038, the same as LTO + PGO alone
in the same runs (1.056, 1.062, 1.025, 1.053).  The outputs of all four builds
were byte-identical in these runs.  On arm64, too, the instruction set is not
worth a build option.

## JIT Code Generation

Current settings (`Forms/JIT/JITEngine.cpp`, `LLVMGen.cpp`, `HardwareProfile.cpp`):

- optimization level 3 from `PhysicsJITPolicy` (O3 IR pipeline, aggressive
  code generator);
- target: the host CPU with all host features (`skylake-avx512` or `znver3`);
- contract-only floating point (`JITFastMathMode::ContractOnly`; see the
  measurements below): any multiply that feeds an add may fuse into FMA on
  both node types, and reassociation stays forbidden.  Before, strict
  floating point (`JITFastMathMode::Strict`) fused only the `llvm.fmuladd`
  that LLVMGen emits for scalar `a*b + c` at level 2 and above;
- the hardware profile of a generic build reports 128-bit SIMD and 16
  registers, so the IR pipeline has no target machine (loop and SLP
  vectorization are effectively off) and the SIMD batch path is two lanes wide.

Measured with environment overrides (`Forms/JIT/README.md`), against the same
binary with the default settings of the time (strict floating point):

| Setting | Cold / warm speed-up | JIT compilation | Bitwise |
|---------|----------------------|-----------------|---------|
| `SVMP_JIT_OPT_LEVEL=2` | 1.001 / 1.001 | unchanged | yes |
| `SVMP_JIT_OPT_LEVEL=1` | 1.021 / 1.002 | -14% | no (no `fmuladd`) |
| `SVMP_JIT_TARGET_AWARE=1` | 0.853 / 0.996 | 2.2 times longer | yes |
| `SVMP_JIT_CPU=x86-64-v3` | 0.998 / 1.006 | unchanged | yes |
| `SVMP_JIT_FP_CONTRACT=on` | 1.007 / 1.007 (3D tanks 1.03-1.05) | unchanged | no |
| `SVMP_JIT_FP_CONTRACT=off` | 0.996 / 0.998 | unchanged | no |

On these mostly small 2D cases no JIT setting was worth changing by default.
Contraction everywhere (`SVMP_JIT_FP_CONTRACT=on`) speeds up cut-volume
assembly of the 3D tanks by about 12% but changes round-off; the largest field
difference is the same 4e-9 of `drop_L8_kagc`, and the counts are unchanged.
Where the kernels take a larger share of the time loop (19-21%), contraction
cut the kernel time of a plain-flow VMS run (iliac artery, 75,819 Tet4) by 13%
and of a 3D sessile drop by 9%, and the runs by 3.5% and 1.6% (EPYC 7543), with
the same iteration counts and outcomes and fields within 3e-11 and 8e-7 of
their scale.  Contraction is therefore the default; `SVMP_JIT_FP_CONTRACT=off`
compiles the kernels without any fused multiply-add.

JIT compilation costs 10-15 seconds per run with an empty object cache, 14% of
the cold wall time of the reference cases and up to half of a short run.  A
shared, persistent `SVMP_JIT_CACHE_DIR` removes it; warm and cold runs are
bitwise identical.

## Object Cache Across Node Types

Every kernel cache key includes the CPU name and the full feature list of the
code-generation target, and the hardware profile (cache sizes).  With the
default host target, objects compiled on an AVX-512 node are never loaded on an
AVX2 node, even in a shared cache directory.  To share objects between node
types, set `SVMP_JIT_CPU=x86-64-v3` and the same `SVMP_CACHE_PROFILE` on all
nodes.  Checked with one cache directory: with the host target a Milan run
after a Skylake run compiled every kernel again (no disk hits); with
`SVMP_JIT_CPU=x86-64-v3` and a pinned `SVMP_CACHE_PROFILE` it loaded every
kernel the Skylake run had compiled.  All four runs gave bitwise identical
outputs.
