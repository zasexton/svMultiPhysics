#ifndef SVMP_FE_FORMS_JIT_HARDWARE_PROFILE_H
#define SVMP_FE_FORMS_JIT_HARDWARE_PROFILE_H

/**
 * @file HardwareProfile.h
 * @brief Hardware cache hierarchy discovery for JIT code generation budgets
 *
 * Reads the local CPU cache layout (L1d, L1i, L2, L3) from Linux sysfs and
 * derives default budgets for:
 *   - QP shared-cache buffer sizing (from L1d stack budget)
 *   - Colocated module grouping (from L1i capacity)
 *   - Specialization, tiling, and unroll limits (from cache + SIMD width)
 *
 * Falls back to conservative defaults when sysfs is not available (non-Linux
 * platforms, containers with restricted /sys access, etc.).
 *
 * Every budget is a function of the profile and the JIT options only, and the
 * profile enters every kernel cache key (stableHash64()), so a kernel's code
 * depends on its cache key alone, never on the kernels compiled before it.
 */

#include <cstdint>

namespace svmp {
namespace FE {
namespace forms {
namespace jit {

struct CacheLevel {
    std::uint32_t size_bytes{0};    // Total cache size in bytes
    std::uint32_t line_size{64};    // Cache line size in bytes
    std::uint32_t ways{0};          // Associativity
};

struct HardwareProfile {
    CacheLevel l1d{};               // L1 data cache (per-core)
    CacheLevel l1i{};               // L1 instruction cache (per-core)
    CacheLevel l2{};                // L2 cache (per-core or shared)
    CacheLevel l3{};                // L3 / LLC (package-wide)
    std::uint32_t simd_width_bytes{16};  // SIMD register width (SSE2=16, AVX2=32, AVX-512=64)
    std::uint32_t fp_register_count{16}; // Number of FP/SIMD registers (x86-64=16, AVX-512=32)
    bool target_aware_pipeline{false};   // Pass TargetMachine to LLVM PassBuilder for
                                         // target-specific vectorization/cost decisions.
                                         // Safe on server CPUs; disabled on mobile (throttling).
    std::uint32_t code_bytes_per_op{kCodeBytesPerOpX86_64}; // Bytes of machine code per KernelIR op
                                         // that the code-size budgets assume: the fixed value
                                         // of the target's instruction set (see below).

    /// Number of doubles that fit in one SIMD register.
    /// 2 for SSE2 (16 bytes), 4 for AVX2 (32 bytes), 8 for AVX-512 (64 bytes).
    [[nodiscard]] std::uint32_t simdDoubles() const noexcept
    {
        return simd_width_bytes / 8u;
    }

    // ----- Derived budgets -----

    /// Maximum QP cache entries (doubles) that fit in ~1/4 of L1d.
    /// Used to size the shared QP intermediate cache allocas.
    [[nodiscard]] std::uint32_t qpCacheBudgetDoubles() const noexcept
    {
        // Reserve ~1/4 of L1d for QP cache (rest for basis, solution, etc.)
        const auto quarter = l1d.size_bytes / 4u;
        return quarter / 8u; // sizeof(double) == 8
    }

    /// Per-pool byte budget for one cache pool (QP shared cache or
    /// cross-block CSE cache).  Each pool gets ~1/4 of L1d independently;
    /// the caller is responsible for allocating separate budget counters
    /// per pool.
    [[nodiscard]] std::uint32_t qpCacheBudgetBytes() const noexcept
    {
        return l1d.size_bytes / 4u;
    }

    /// Maximum .text bytes per colocated module group.
    /// Sized to fit within L1i to avoid instruction cache thrashing.
    [[nodiscard]] std::uint32_t colocationTextBudgetBytes() const noexcept
    {
        // Use ~3/4 of L1i — leave room for the assembly/caller code
        return (l1i.size_bytes * 3u) / 4u;
    }

    /// Per-helper .text budget for term-group splitting inside coupled kernels.
    /// Sized to fit comfortably within L1i (3/4 of L1i capacity).
    [[nodiscard]] std::uint32_t helperTextBudgetBytes() const noexcept
    {
        return (l1i.size_bytes * 3u) / 4u;
    }

    /// Minimum estimated .text size for marking helper functions NoInline.
    /// Helpers smaller than this threshold are left inlineable so LLVM can
    /// merge them into the caller when profitable.  Tied to L1i: ~1/4 of
    /// the helper text budget (i.e. ~3/16 of L1i).
    [[nodiscard]] std::uint32_t noInlineThresholdBytes() const noexcept
    {
        return helperTextBudgetBytes() / 4u;
    }

    /// Maximum trip count for full loop unrolling.
    /// Derived from L1i budget and estimated bytes per unrolled iteration.
    [[nodiscard]] std::uint32_t maxUnrollTripCount() const noexcept
    {
        // Conservative: 16 on typical 32KB L1i, scale linearly
        const auto l1i_kb = l1i.size_bytes / 1024u;
        if (l1i_kb <= 16u) return 8u;
        if (l1i_kb <= 32u) return 16u;
        return 32u;
    }

    /// Default tile size for loop tiling (from L1d line count).
    [[nodiscard]] std::uint32_t defaultTileSize() const noexcept
    {
        // Tile to keep working set in ~1/2 of L1d
        const auto half_lines = l1d.size_bytes / (2u * l1d.line_size);
        if (half_lines <= 16u) return 16u;
        if (half_lines <= 32u) return 32u;
        return 64u;
    }

    /// Minimum aggregate cost × reuse to justify trial-only caching.
    /// Derived from L1d: on smaller caches the store/load overhead is
    /// proportionally higher, so the savings threshold is raised.
    /// Linear: 12 @16KB, 8 @32KB, clamped to [6, 16].
    [[nodiscard]] std::uint32_t trialOnlyMinSavings() const noexcept
    {
        const auto l1d_kb = l1d.size_bytes / 1024u;
        const auto raw = (l1d_kb >= 64u) ? 0u : (16u - l1d_kb / 4u);
        return (raw < 6u) ? 6u : (raw > 16u ? 16u : raw);
    }

    /// Minimum number of trial-only ops required to consider caching.
    /// Even if cost × reuse passes the threshold, fewer than this many
    /// distinct cacheable ops makes the overhead of the cache setup
    /// disproportionate.  Binary: 3 on tight caches (<24KB), else 2.
    [[nodiscard]] std::uint32_t trialOnlyMinOps() const noexcept
    {
        return (l1d.size_bytes / 1024u < 24u) ? 3u : 2u;
    }

    /// Minimum subtree cost for cross-block CSE caching.
    /// Ops below this cost are cheaper to recompute than store/load.
    /// Linear: 6 @16KB, 4 @32KB, clamped to [3, 8].
    [[nodiscard]] std::uint32_t crossBlockCostThreshold() const noexcept
    {
        const auto l1d_kb = l1d.size_bytes / 1024u;
        const auto raw = (l1d_kb >= 64u) ? 2u : (8u - l1d_kb / 8u);
        return (raw < 3u) ? 3u : (raw > 8u ? 8u : raw);
    }

    /// Default n_test DOF estimate when not specialized at codegen time.
    /// Used for trial-only caching reuse estimation.  Binary: 3 on tight
    /// caches (<24KB L1d), else 4.
    [[nodiscard]] std::uint32_t defaultTestDofEstimate() const noexcept
    {
        return (l1d.size_bytes / 1024u < 24u) ? 3u : 4u;
    }

    /// .text budget for DOF-loop unrolling suppression (~3× L1i).
    /// Fully-unrolled kernels exceeding this trigger loop-based DOF iteration.
    [[nodiscard]] std::uint32_t textBudgetBytes() const noexcept
    {
        return l1i.size_bytes * 3u;  // 96KB for 32KB L1i
    }

    /// Maximum number of terms that can be fused into a single DOF loop.
    /// Fusion puts all terms' trial-only values (~10 per term) live across
    /// the test DOF loop.  With N terms × 10 values, the register allocator
    /// spills values exceeding the FP register count.  Spill overhead >
    /// CSE savings when spills exceed ~30% of live values.
    /// Returns 0 to disable fusion (when register pressure is too high).
    [[nodiscard]] std::uint32_t maxFusedTerms() const noexcept
    {
        // ~10 trial-only values per term + ~6 registers for loop vars/scratch
        // Available for trial values: fp_register_count - 6
        // Max terms before spills: (fp_register_count - 6) / 10
        if (fp_register_count <= 16u) return 0u; // 16 XMM: fusion never profitable
        const auto available = fp_register_count - 6u;
        return available / 10u; // 32 ZMM → 2; 64 regs → 5
    }

    /// Stable hash of the hardware profile fields that affect codegen decisions.
    /// Used to key JIT disk caches so that kernels compiled for one hardware
    /// profile are not reused on a different machine with different cache sizes.
    [[nodiscard]] std::uint64_t stableHash64() const noexcept
    {
        // FNV-1a
        std::uint64_t h = 14695981039346656037ULL;
        auto mix = [&](std::uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(l1d.size_bytes);
        mix(l1i.size_bytes);
        mix(l2.size_bytes);
        mix(l3.size_bytes);
        mix(simd_width_bytes);
        mix(fp_register_count);
        mix(target_aware_pipeline ? 1u : 0u);
        mix(code_bytes_per_op);
        return h;
    }

    /// Bytes of machine code per KernelIR op for the code-size budgets (the
    /// unroll policy, helper splitting and colocation grouping): @p requested
    /// when it is positive (JITSpecializationOptions::bytes_per_op_estimate),
    /// otherwise this target's code_bytes_per_op.  Both are cache-key inputs,
    /// so the same key always yields the same object.
    [[nodiscard]] std::uint64_t bytesPerOp(std::uint32_t requested) const noexcept
    {
        return (requested > 0u) ? requested : code_bytes_per_op;
    }

    // ----- Codegen calibration constants -----
    // These are empirical values from LLVM codegen output, NOT derived from
    // the CPU cache hierarchy. They depend on the compiler (LLVM 14-18),
    // the KernelIR op mix, and the unrolling strategy. Centralized here so
    // that all FE/JIT consumers share the same defaults.

    /// The fixed code_bytes_per_op of each instruction set, chosen by the
    /// instruction set the solver is built for (as the SIMD width and register
    /// count are).  Each is the mean object size per KernelIR op (whole
    /// objects, unrolled loops included, over the kernels' op counts before
    /// unrolling) of every kernel that a set of reference decks compiles on
    /// that instruction set: x86-64 156 (16,338,256 object bytes over 104,864
    /// ops of 1,024 kernels, LLVM 17, Xeon Gold 5118); AArch64 118, the x86-64
    /// value times the ratio 111/147 of the two instruction sets' means on one
    /// reference deck compiled by one code generator.  Re-measure them when
    /// the code generator changes the size of its code a lot (the
    /// SVMP_JIT_TELEMETRY budget lines and the object cache's file sizes give
    /// both counts).  A fixed value replaces a running average over the
    /// kernels the process had compiled, with which a kernel's unroll and
    /// split decisions, and so its object, depended on the compile order, on
    /// the objects a warm cache supplied and on concurrent compiles.
    static constexpr std::uint32_t kCodeBytesPerOpX86_64 = 156;
    static constexpr std::uint32_t kCodeBytesPerOpAArch64 = 118;

    /// Raw bytes per KernelIR op for the un-unrolled instruction stream.
    /// Unlike code_bytes_per_op (object bytes of kernels whose unrolled loops
    /// already repeat the DOF/QP body), this estimates only
    /// the per-iteration instruction encoding.  Used by the text budget
    /// estimator where the formula already multiplies by nq*nt*nj explicitly,
    /// avoiding the double-counting that previously disabled the budget path.
    /// Empirical: ~8-12 x86-64 bytes per FMA-heavy IR op (mov+fma+store).
    static constexpr std::uint64_t kRawBytesPerOp = 10;

    /// Conservative fallback KernelIR op count per FormIR term, used when
    /// actual lowering is unavailable (e.g. FormIR not compiled, lowering
    /// throws). Chosen from representative medium-complexity FE terms.
    static constexpr std::uint64_t kFallbackOpsPerTerm = 180;
};

/// Discover the hardware profile from the local system.
/// On Linux, reads /sys/devices/system/cpu/cpu0/cache/indexN/.
/// On other platforms or on failure, returns conservative defaults.
[[nodiscard]] HardwareProfile discoverHardwareProfile();

/// Return a cached singleton hardware profile (thread-safe, discovered once).
[[nodiscard]] const HardwareProfile& hardwareProfile();

} // namespace jit
} // namespace forms
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_FORMS_JIT_HARDWARE_PROFILE_H
