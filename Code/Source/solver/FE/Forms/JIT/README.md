# FE/Forms - LLVM OrcJIT Backend

This folder contains the LLVM OrcJIT backend for accelerating FE assembly of
Forms kernels.

## Support Matrix

- LLVM: >= 15.0. The implementation has compatibility paths for LLVM 15+
  APIs, including newer LLVM 18+ and 20+ API variants.
- OS: Linux / macOS / Windows
- Compilers: Clang / GCC / MSVC

## Enabling The Build

The JIT backend is part of FE/Forms, so you must enable the Assembly module.

Example (standalone FE build):

`cmake -S Code/Source/solver/FE -B build-fe -DFE_ENABLE_ASSEMBLY=ON -DFE_ENABLE_LLVM_JIT=ON -DLLVM_DIR=...`

`LLVM_DIR` should point at LLVM’s CMake package directory (usually `<prefix>/lib/cmake/llvm`), for example:
- Linux (Debian/Ubuntu packaging example): `/usr/lib/llvm-16/lib/cmake/llvm`
- macOS (Homebrew): `$(brew --prefix llvm)/lib/cmake/llvm`
- Windows (official installer): `C:/Program Files/LLVM/lib/cmake/llvm`

## Status

This backend is active and can execute LLVM-JIT kernels for supported Forms
expressions. It includes:

- KernelIR lowering, validation, optimization, and stable hashing
- LLVM IR generation for cell, boundary, interior-face, interface-face, and
  functional-total kernels
- ORC/LLJIT runtime with in-memory and filesystem object cache
- Generic and size-specialized kernels
- Optional tensor lowering, basis baking, SIMD batch execution,
  monolithic/coupled kernels, and colocated modules
- Interpreter fallback on validation, compilation, lookup, or runtime failure

Known limitations:

- SIMD batch is currently qualified only for the implemented two-lane helper
  layout; wider hardware vectors fall back to scalar batch execution until the
  helper ABI is generalized.
- Runtime coefficients on boundary paths currently fall back in the wrapper.
- Coupled helper splitting infrastructure exists but remains disabled pending
  requalification.
- Numerical behavior is controlled by `JITOptions::fast_math_mode`;
  contract-only mode is the default (multiply-adds may fuse; no reassociation),
  with strict and relaxed modes available when callers choose the
  performance/semantics tradeoff explicitly.

## Object Cache

Compiled kernel objects are cached in memory and, by default, on disk so later
runs can skip LLVM code generation.  The on-disk cache directory is chosen as:

1. `JITOptions::cache_directory`, when set in code;
2. otherwise, when `JITOptions::cache_kernels` is true, the environment
   variable `SVMP_JIT_CACHE_DIR`, when set and non-empty;
3. otherwise `$HOME/.cache/svMultiPhysics/jit_cache/<code-generator fingerprint>`.

For example, `export SVMP_JIT_CACHE_DIR=$SCRATCH/svmp-jit-cache` moves the
cache off a small home filesystem, and a per-job directory isolates concurrent
jobs.  `JITEngine::objectCacheDirectory()` reports the directory in use.

If the directory was created by a different LLVM version, objects go to an
`llvm-<version>` subdirectory.  Objects are stored under `objects-v3/`, one
`<module>.objcache` file per module, each with a header recording the module
id, the code-generator fingerprint, the object size and an FNV-1a 64-bit checksum of the id and object
(`JITObjectCacheFile.h`).  On load, a file whose generator fingerprint, header, size, module id or
checksum does not match is rejected, deleted and recompiled (with a warning),
so a truncated or corrupted object is never linked or executed.  Raw objects
left in the cache root by earlier builds are ignored.

The directory may be shared by processes on many hosts, for example on a
parallel filesystem.  Objects are published by writing an exclusively created
temporary file named
`<module>.objcache.tmp.<host>.<pid>.<random>.<counter>` and renaming it into
place, so concurrent writers never share a temporary file and readers only see
complete files.  Stale temporary files left by killed processes are harmless
and can be deleted while no job is using the cache.

Kernel cache keys include the target triple, the data layout, the code
generation CPU and its full feature list, the LLVM version, the hardware
profile (cache sizes, SIMD width, register count, bytes of code per op) and
the code-generation options below.  An object compiled on one node type is
therefore never loaded on another node type: with the default host target,
AVX-512 and AVX2 nodes use different keys, even when they share one cache
directory.

A kernel's code-size decisions (whether its quadrature and dof loops are
unrolled, how its terms are split into helper functions, which kernels share a
module) estimate its machine code as KernelIR op counts times a fixed bytes per
op of the target (`HardwareProfile::code_bytes_per_op`, or
`JITSpecializationOptions::bytes_per_op_estimate` when it is positive).  Both
are key inputs and nothing measured from earlier compiles enters them, so one
key always maps to one object, whatever the process compiled or loaded before
it and however its compiles overlap.

## Code Generation Target And Floating-Point Contraction

By default the JIT compiles for the host CPU with every host feature
(`JITTargetMachineBuilder::detectHost()`), at the optimization level requested
by the physics (`PhysicsJITPolicy::optimization_level`, 3).  Floating-point
semantics are contract-only (`JITFastMathMode::ContractOnly`): every
floating-point instruction carries LLVM's contraction flag, so the code
generator may fuse any multiply that feeds an add into one FMA instruction on
CPUs that have them; reassociation and signed-zero behavior stay strict.  In
strict mode (`JITFastMathMode::Strict`) only the `llvm.fmuladd` that LLVMGen
emits for scalar `a*b + c` patterns at optimization level 2 and above may
fuse.  Strict kernels keep their cache keys, and strict and contracted
objects never share one.

The hardware profile's SIMD width, register count and target-aware pipeline
flag come from the instruction set the solver itself was compiled for, not
from the run-time CPU.  A generic x86-64 build therefore runs the two-lane
SIMD batch path and builds the IR pipeline without a target machine, even on
AVX-512 nodes.  A build with `-march=x86-64-v3` or wider reports a 256-bit
SIMD width and switches the SIMD batch path off (see Known limitations).

Environment overrides for performance studies (unset variables change
nothing; every override is a cache-key input):

| Variable | Values | Effect |
|----------|--------|--------|
| `SVMP_JIT_OPT_LEVEL` | `0`..`3` | Replaces the requested optimization level (IR pipeline and code generator). Levels below 2 also stop the explicit `fmuladd` emission. |
| `SVMP_JIT_CPU` | `host`, `x86-64`, `x86-64-v2`, `x86-64-v3`, `x86-64-v4` | Compiles for a generic x86-64 level instead of the host CPU.  A level the host cannot execute is refused with a warning. |
| `SVMP_JIT_FP_CONTRACT` | `off`, `on` | `off`: no fused multiply-add in JIT code (a contract-only mode becomes `JITFastMathMode::Strict` and `fmuladd` is split; a caller's relaxed mode keeps its flags).  `on`: a strict mode becomes `JITFastMathMode::ContractOnly`, the default, so every multiply-add may fuse. |
| `SVMP_JIT_TARGET_AWARE` | `0`, `1` | Builds the IR pipeline with the target machine (cost-model driven loop and SLP vectorization). |
| `SVMP_CACHE_PROFILE` | `L1d:<bytes>,L1i:<bytes>,L2:<bytes>,L3:<bytes>` | Replaces the cache sizes read from sysfs in the hardware profile. |

One cache directory can serve several node types only when the keys agree:
`SVMP_JIT_CPU=x86-64-v3` together with the same `SVMP_CACHE_PROFILE` on every
node makes AVX2 and AVX-512 nodes share objects.  Measured effects are in
`FE/Docs/BuildOptimization.md`.

## Naming JIT Code For Profilers

Sampling profilers see JIT code as anonymous memory.  With
`SVMP_JIT_PERF_MAP=1` (a diagnostic name: it changes no object, no cache key
and no result) every engine appends one line `START SIZE NAME` (hexadecimal,
without `0x`) per function of every object it links, freshly compiled or read
from the object cache, to `/tmp/perf-<pid>.map`, the map Linux `perf` reads
when it reports samples in JIT code.  Kernels then appear under their symbols
(`svmp_fe_jit_kernel_<key>` and its split helpers `..._g<n>` and
`..._b<k>_g<n>`).  The map is kept after the run, because `perf report` reads
it then; each MPI rank writes its own.  `tools/run_fe_assembly_perf.sh` sets
the name for its `perf record` runs, keeps the maps beside each profile and
summarizes the samples per kernel.

This listener needs nothing from the LLVM build.  LLVM's own perf listener
(`JITEventListener::createPerfJITEventListener`, jitdump format) exists only
in LLVM builds with `LLVM_USE_PERF`; the installed LLVM 17.0.6 has it off.  On
an LLVM upgrade, check LLVM's own ORC perf support (perf map or jitdump) as the
alternative before extending this listener.
