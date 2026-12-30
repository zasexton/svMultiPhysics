/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Forms/JIT/JITCompiler.h"

#include "Core/Logger.h"

#include "Assembly/JIT/KernelArgs.h"
#include "Forms/JIT/HardwareProfile.h"
#include "Forms/JIT/JITCacheKey.h"
#include "Forms/JIT/JITEngine.h"
#include "Forms/JIT/KernelIR.h"
#include "Forms/JIT/LLVMGen.h"
#include "Forms/JIT/LLVMJITBuildInfo.h"
#include "Forms/Tensor/TensorIR.h"
#include "Core/EnvironmentNames.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <list>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef SVMP_FE_ENABLE_LLVM_JIT
#define SVMP_FE_ENABLE_LLVM_JIT 0
#endif

namespace svmp {
namespace FE {
namespace forms {
namespace jit {

namespace {

constexpr std::uint64_t kFNVOffset = kCacheKeyFNVOffset;

inline void hashMix(std::uint64_t& h, std::uint64_t v) noexcept
{
    mixCacheKey(h, v);
}

[[nodiscard]] std::string trimmedEnvironmentValue(const char* name)
{
    const char* raw = environment::value(name);
    if (raw == nullptr) {
        return {};
    }
    std::string value(raw);
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1u);
}

/// Opt-in environment overrides of the requested JIT options, for build and
/// JIT performance studies.  Unset variables change nothing.
///   SVMP_JIT_OPT_LEVEL=0..3     JITOptions::optimization_level
///   SVMP_JIT_FP_CONTRACT=on     fast_math_mode Strict -> ContractOnly (every
///                               floating-point multiply-add may fuse, as in
///                               the default mode)
///   SVMP_JIT_FP_CONTRACT=off    fast_math_mode ContractOnly -> Strict (no
///                               instruction carries the contraction flag)
/// SVMP_JIT_FP_CONTRACT=off also splits llvm.fmuladd in the code generator, and
/// SVMP_JIT_CPU selects its target; both are handled by JITEngine.  All of them
/// are cache-key inputs.
[[nodiscard]] JITOptions applyEnvironmentOverrides(JITOptions options)
{
    static std::atomic<bool> logged{false};
    std::string applied;

    if (const std::string level = trimmedEnvironmentValue("SVMP_JIT_OPT_LEVEL"); !level.empty()) {
        if (level.size() == 1u && level[0] >= '0' && level[0] <= '3') {
            const int requested = level[0] - '0';
            if (requested != options.optimization_level) {
                applied += " optimization_level " + std::to_string(options.optimization_level) + "->" + level;
                options.optimization_level = requested;
            }
        } else if (!logged.load()) {
            FE_LOG_WARNING("LLVM JIT: ignoring SVMP_JIT_OPT_LEVEL='" + level + "' (expected 0, 1, 2 or 3)");
        }
    }

    const std::string contraction = trimmedEnvironmentValue("SVMP_JIT_FP_CONTRACT");
    if (contraction == "on" && options.fast_math_mode == JITFastMathMode::Strict) {
        options.fast_math_mode = JITFastMathMode::ContractOnly;
        applied += " fast_math_mode Strict->ContractOnly";
    } else if (contraction == "off" && options.fast_math_mode == JITFastMathMode::ContractOnly) {
        options.fast_math_mode = JITFastMathMode::Strict;
        applied += " fast_math_mode ContractOnly->Strict";
    }

    if (!applied.empty() && !logged.exchange(true)) {
        FE_LOG_INFO("LLVM JIT: environment overrides:" + applied);
    }
    return options;
}

[[nodiscard]] bool containsTestOrTrial(const FormExprNode& node) noexcept
{
    if (node.type() == FormExprType::TestFunction || node.type() == FormExprType::TrialFunction) {
        return true;
    }
    for (const auto& child : node.childrenShared()) {
        if (child && containsTestOrTrial(*child)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool containsPreviousSolutionRef(const FormExprNode& node) noexcept
{
    if (node.type() == FormExprType::PreviousSolutionRef) {
        return true;
    }
    for (const auto& child : node.childrenShared()) {
        if (child && containsPreviousSolutionRef(*child)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] std::optional<FormExprNode::SpaceSignature>
inferFunctionalReferenceSpaceSignature(const FormExprNode& node,
                                       int dim_hint,
                                       bool& out_conflict) noexcept
{
    out_conflict = false;
    std::optional<FormExprNode::SpaceSignature> sig;
    int reference_topological_dim = 0;

    const auto visit = [&](const auto& self, const FormExprNode& n) -> void {
        if (out_conflict) {
            return;
        }

        if (n.type() == FormExprType::DiscreteField || n.type() == FormExprType::StateField) {
            if (const auto* s = n.spaceSignature()) {
                if (s->topological_dimension > 0) {
                    if (reference_topological_dim == 0) {
                        reference_topological_dim = s->topological_dimension;
                    } else if (reference_topological_dim != s->topological_dimension) {
                        out_conflict = true;
                        return;
                    }
                }
                if (!sig) {
                    sig = *s;
                } else if (sig->topological_dimension != dim_hint &&
                           s->topological_dimension == dim_hint) {
                    sig = *s;
                }
            }
        }

        for (const auto& child : n.childrenShared()) {
            if (child) {
                self(self, *child);
            }
        }
    };

    visit(visit, node);
    return sig;
}

#if SVMP_FE_ENABLE_LLVM_JIT
[[nodiscard]] const char* toString(IntegralDomain d) noexcept
{
    switch (d) {
        case IntegralDomain::Cell:
            return "Cell";
        case IntegralDomain::Boundary:
            return "Boundary";
        case IntegralDomain::InteriorFace:
            return "InteriorFace";
        case IntegralDomain::InterfaceFace:
            return "InterfaceFace";
        case IntegralDomain::CutVolume:
            return "CutVolume";
        default:
            return "Unknown";
    }
}
#endif

[[nodiscard]] std::uint64_t hashString(std::string_view s) noexcept
{
    return hashStringForCacheKey(s);
}

#if SVMP_FE_ENABLE_LLVM_JIT
[[nodiscard]] bool hasCpuFeature(std::string_view features, std::string_view needle) noexcept
{
    std::size_t pos = 0;
    while (pos <= features.size()) {
        const auto end = features.find(',', pos);
        std::string_view tok =
            (end == std::string_view::npos) ? features.substr(pos) : features.substr(pos, end - pos);
        while (!tok.empty() && tok.front() == ' ') {
            tok.remove_prefix(1);
        }
        while (!tok.empty() && tok.back() == ' ') {
            tok.remove_suffix(1);
        }
        if (!tok.empty() && (tok.front() == '+' || tok.front() == '-')) {
            tok.remove_prefix(1);
        }
        if (tok == needle) {
            return true;
        }
        if (end == std::string_view::npos) {
            break;
        }
        pos = end + 1;
    }
    return false;
}

[[nodiscard]] bool envFlagEnabled(const char* name) noexcept
{
    const char* value = environment::value(name);
    if (value == nullptr) {
        return false;
    }
    while (*value == ' ' || *value == '\t' || *value == '\n' || *value == '\r') {
        ++value;
    }
    return *value != '\0' && *value != '0';
}

[[nodiscard]] bool cacheDiagnosticsEnabled(const JITOptions& options) noexcept
{
    return options.cache_diagnostics || envFlagEnabled("SVMP_JIT_CACHE_DIAGNOSTICS");
}

[[nodiscard]] int preferredVectorWidthFromCpuFeatures(std::string_view cpu_features) noexcept
{
    if (hasCpuFeature(cpu_features, "avx512f")) {
        return 8;
    }
    if (hasCpuFeature(cpu_features, "avx2") || hasCpuFeature(cpu_features, "avx")) {
        return 4;
    }
    if (hasCpuFeature(cpu_features, "sse2") ||
        hasCpuFeature(cpu_features, "neon") ||
        hasCpuFeature(cpu_features, "sve") ||
        hasCpuFeature(cpu_features, "sve2")) {
        return 2;
    }
    return 1;
}
#endif

#if SVMP_FE_ENABLE_LLVM_JIT
[[nodiscard]] std::uint64_t hashTensorOptions(const TensorJITOptions& opt) noexcept
{
    return hashTensorOptionsForCacheKey(opt);
}

[[nodiscard]] std::uint64_t hashSpecializationCodegenOptions(const JITSpecializationOptions& opt) noexcept
{
    return hashSpecializationCodegenOptionsForCacheKey(opt);
}

struct SpaceSigHash {
    std::uint64_t h{0};
};

[[nodiscard]] SpaceSigHash hashSpaceSig(const std::optional<FormExprNode::SpaceSignature>& sig)
{
    std::uint64_t h = kFNVOffset;
    if (!sig) {
        hashMix(h, 0ULL);
        return SpaceSigHash{h};
    }

    hashMix(h, static_cast<std::uint64_t>(sig->space_type));
    hashMix(h, static_cast<std::uint64_t>(sig->field_type));
    hashMix(h, static_cast<std::uint64_t>(sig->continuity));
    hashMix(h, static_cast<std::uint64_t>(static_cast<std::uint32_t>(sig->value_dimension)));
    hashMix(h, static_cast<std::uint64_t>(static_cast<std::uint32_t>(sig->topological_dimension)));
    hashMix(h, static_cast<std::uint64_t>(static_cast<std::uint32_t>(sig->polynomial_order)));
    hashMix(h, static_cast<std::uint64_t>(sig->element_type));
    return SpaceSigHash{h};
}

[[nodiscard]] std::string formatValidationIssue(const ValidationIssue& issue)
{
    std::ostringstream oss;
    oss << issue.message;
    if (!issue.subexpr.empty()) {
        oss << " (subexpr: " << issue.subexpr << ")";
    }
    return oss.str();
}

struct GroupKey {
    IntegralDomain domain{IntegralDomain::Cell};
    int boundary_marker{-1};
    int interface_marker{-1};
    std::optional<CutVolumeSide> interior_facet_side{};
    CutVolumeSide cut_volume_side{CutVolumeSide::Negative};

    friend bool operator==(const GroupKey& a, const GroupKey& b) noexcept
    {
        return a.domain == b.domain &&
               a.boundary_marker == b.boundary_marker &&
               a.interface_marker == b.interface_marker &&
               a.interior_facet_side == b.interior_facet_side &&
               a.cut_volume_side == b.cut_volume_side;
    }
};

struct GroupKeyHash {
    std::size_t operator()(const GroupKey& k) const noexcept
    {
        std::uint64_t h = kFNVOffset;
        hashMix(h, static_cast<std::uint64_t>(k.domain));
        hashMix(h, static_cast<std::uint64_t>(static_cast<std::int64_t>(k.boundary_marker)));
        hashMix(h, static_cast<std::uint64_t>(static_cast<std::int64_t>(k.interface_marker)));
        hashMix(h, k.interior_facet_side.has_value() ? 1u : 0u);
        if (k.interior_facet_side.has_value()) {
            hashMix(h, static_cast<std::uint64_t>(*k.interior_facet_side));
        }
        hashMix(h, static_cast<std::uint64_t>(k.cut_volume_side));
        return static_cast<std::size_t>(h);
    }
};

struct KernelGroupPlan {
    GroupKey key{};
    std::uint64_t cache_key{0};
    bool cacheable{true};
    std::vector<std::size_t> term_indices{};
};

struct CompilationPlan {
    bool ok{false};
    bool cacheable{true};
    std::string message{};
    std::vector<KernelGroupPlan> groups{};
};

[[nodiscard]] CompilationPlan buildPlan(const FormIR& ir,
                                       const ValidationOptions& validation,
                                       const JITOptions& jit_options,
                                       std::string_view target_triple,
                                       std::string_view data_layout,
                                       std::string_view cpu_name,
                                       std::string_view cpu_features,
                                       std::string_view codegen_options,
                                       std::string_view llvm_version,
                                       const JITCompileSpecialization* specialization)
{
    CompilationPlan plan;
    plan.ok = false;
    plan.cacheable = true;

    if (!ir.isCompiled()) {
        plan.message = "JITCompiler: FormIR is not compiled";
        return plan;
    }

    const auto vr = canCompile(ir, validation);
    if (!vr.ok) {
        plan.message = "JITCompiler: FormIR is not JIT-compatible";
        if (vr.first_issue) {
            plan.message += ": " + formatValidationIssue(*vr.first_issue);
        }
        plan.cacheable = false;
        return plan;
    }

    plan.cacheable = plan.cacheable && vr.cacheable;

    std::unordered_map<GroupKey, KernelGroupPlan, GroupKeyHash> groups_by_key;
    groups_by_key.reserve(ir.terms().size());

    for (std::size_t i = 0; i < ir.terms().size(); ++i) {
        const auto& term = ir.terms()[i];
        GroupKey key;
        key.domain = term.domain;
        key.boundary_marker = term.boundary_marker;
        key.interface_marker = term.interface_marker;
        if (term.domain == IntegralDomain::InteriorFace) {
            key.interior_facet_side = term.interior_facet_side;
        }
        if (term.domain == IntegralDomain::CutVolume) {
            key.cut_volume_side = term.cut_volume_side;
        }

        auto& g = groups_by_key[key];
        g.key = key;
        g.term_indices.push_back(i);
    }

    const auto test_sig_hash = hashSpaceSig(ir.testSpace());
    const auto trial_sig_hash = hashSpaceSig(ir.trialSpace());
    const int preferred_vector_width = preferredVectorWidthFromCpuFeatures(cpu_features);

    plan.groups.reserve(groups_by_key.size());

    for (auto& [key, group] : groups_by_key) {
        std::uint64_t combined_ir_hash = kFNVOffset;
        bool cacheable = true;

        for (const auto idx : group.term_indices) {
            const auto& term = ir.terms()[idx];
            std::uint64_t term_hash = 0;
            bool term_cacheable = true;

            if (jit_options.tensor.mode != TensorLoweringMode::Off) {
                tensor::TensorIRLoweringOptions tensor_opts;
                tensor_opts.enable_cache = true;
                tensor_opts.force_loop_nest =
                    (jit_options.tensor.mode == TensorLoweringMode::On) || jit_options.tensor.force_loop_nest;
                tensor_opts.log_decisions = jit_options.tensor.log_decisions;

                tensor_opts.loop.enable_symmetry_lowering = jit_options.tensor.enable_symmetry_lowering;
                tensor_opts.loop.enable_optimal_contraction_order = jit_options.tensor.enable_optimal_contraction_order;
                tensor_opts.loop.enable_vectorization_hints = jit_options.vectorize;
                tensor_opts.loop.preferred_vector_width = preferred_vector_width;
                tensor_opts.loop.enable_delta_shortcuts = jit_options.tensor.enable_delta_shortcuts;
                tensor_opts.loop.scalar_expansion_term_threshold = jit_options.tensor.scalar_expansion_term_threshold;

                tensor_opts.alloc.stack_max_entries = jit_options.tensor.temp_stack_max_entries;
                tensor_opts.alloc.alignment_bytes = jit_options.tensor.temp_alignment_bytes;
                tensor_opts.alloc.enable_reuse = jit_options.tensor.temp_enable_reuse;

                const auto tl = tensor::lowerToTensorIR(term.integrand, tensor_opts);
                if (!tl.ok) {
                    throw std::runtime_error(tl.message.empty() ? "JITCompiler: tensor lowering failed" : tl.message);
                }

                if (tl.used_loop_nest) {
                    term_hash = tl.ir.stableHash64();
                    term_cacheable = tl.cacheable;
                } else {
                    const auto effective =
                        tl.fallback_expr.isValid() ? tl.fallback_expr : term.integrand;
                    auto lowered = lowerToKernelIR(effective);
                    lowered.ir.optimize();
                    term_hash = lowered.ir.stableHash64();
                    term_cacheable = lowered.cacheable;
                }
            } else {
                auto lowered = lowerToKernelIR(term.integrand);
                lowered.ir.optimize();
                term_hash = lowered.ir.stableHash64();
                term_cacheable = lowered.cacheable;
            }

            cacheable = cacheable && term_cacheable;
            hashMix(combined_ir_hash, term_hash);
            hashMix(combined_ir_hash, static_cast<std::uint64_t>(static_cast<std::int64_t>(term.time_derivative_order)));
            hashMix(
                combined_ir_hash,
                term.exterior_boundary_measure.has_value() ? 1u : 0u);
            if (term.exterior_boundary_measure.has_value()) {
                const auto& measure =
                    *term.exterior_boundary_measure;
                hashMix(
                    combined_ir_hash,
                    static_cast<std::uint64_t>(measure.scope()));
                hashMix(
                    combined_ir_hash,
                    static_cast<std::uint64_t>(
                        static_cast<std::int64_t>(
                            measure.physicalBoundaryMarker())));
                hashMix(
                    combined_ir_hash,
                    static_cast<std::uint64_t>(
                        static_cast<std::int64_t>(
                            measure
                                .generatedActiveBoundaryMarker())));
            }
        }

        group.cacheable = cacheable;
        group.cache_key = computeKernelCacheKey(KernelCacheKeyInputs{
            .abi_version = kernelArgsABIVersion(jit_options, group.key.domain),
            .abi_layout_revision = assembly::jit::kKernelArgsABILayoutRevisionV6,
            .form_kind = ir.kind(),
            .domain = group.key.domain,
            .boundary_marker = group.key.boundary_marker,
            .interface_marker = group.key.interface_marker,
            .interior_facet_side = group.key.interior_facet_side,
            .cut_volume_side = group.key.cut_volume_side,
            .combined_ir_hash = combined_ir_hash,
            .test_space_hash = test_sig_hash.h,
            .trial_space_hash = trial_sig_hash.h,
            .jit_options = jit_options,
            .target_triple = target_triple,
            .data_layout = data_layout,
            .cpu_name = cpu_name,
            .cpu_features = cpu_features,
            .codegen_options = codegen_options,
            .llvm_version = llvm_version,
            .hardware_profile_hash = hardwareProfile().stableHash64(),
            .specialization = specialization,
        });
        plan.cacheable = plan.cacheable && group.cacheable;
        plan.groups.push_back(std::move(group));
    }

    plan.ok = true;
    return plan;
}
#endif

} // namespace

struct JITCompiler::Impl {
    explicit Impl(JITOptions options_in)
        : options(std::move(options_in))
    {
        options.enable = true;
        engine = JITEngine::create(options);
    }

    struct KernelCacheEntry {
        JITCompiledKernel kernel{};
        std::list<std::uint64_t>::iterator lru_it{};
    };

#if SVMP_FE_ENABLE_LLVM_JIT
    [[nodiscard]] JITCompileResult compileFormIR(const FormIR& ir,
                                                 const ValidationOptions& validation,
                                                 const JITCompileSpecialization* specialization);

    [[nodiscard]] JITCompileResult compileMonolithicFormIR(
        std::span<const JITCompiler::MonolithicBlockSpec> blocks,
        const ValidationOptions& validation);
#endif

    JITOptions options{};
    std::unique_ptr<JITEngine> engine{};

    mutable std::mutex mutex{};
    std::unordered_map<std::uint64_t, KernelCacheEntry> kernel_cache{};
    std::list<std::uint64_t> kernel_cache_lru{};
    JITKernelCacheStats kernel_cache_stats{};
    std::atomic<std::uint64_t> unique_symbol_counter{0};
};

JITCompiler::JITCompiler(JITOptions options)
    : impl_(std::make_unique<Impl>(std::move(options)))
{
}

std::uint32_t kernelArgsABIVersion(const JITOptions& options, IntegralDomain domain) noexcept
{
    return (domain == IntegralDomain::Cell && options.vectorize)
        ? assembly::jit::kCellKernelBatchArgsABIV1
        : assembly::jit::kKernelArgsABIVersionV6;
}

std::shared_ptr<JITCompiler> JITCompiler::getOrCreate(const JITOptions& requested_options)
{
    const JITOptions options = applyEnvironmentOverrides(requested_options);

    struct CompilerKey {
        int optimization_level{2};
        bool vectorize{true};
        bool simd_batch{true};
        bool cache_kernels{true};
        std::string cache_directory{};
        bool cache_diagnostics{false};
        std::size_t max_in_memory_kernels{0};
        bool dump_kernel_ir{false};
        bool dump_llvm_ir{false};
        bool dump_llvm_ir_optimized{false};
        bool debug_info{false};
        std::string dump_directory{};
        JITFastMathMode fast_math_mode{JITFastMathMode::Strict};
        bool specialization_enable{false};
        bool specialization_specialize_n_qpts{true};
        bool specialization_specialize_dofs{false};
        std::uint32_t specialization_max_specialized_n_qpts{32};
        std::uint32_t specialization_max_specialized_dofs{64};
        std::size_t specialization_max_variants_per_kernel{8};
        bool specialization_enable_loop_unroll_metadata{true};
        std::uint32_t specialization_max_unroll_trip_count{32};
        std::uint32_t specialization_text_budget_bytes{0};
        std::uint32_t specialization_helper_text_budget_bytes{0};
        std::uint32_t specialization_bytes_per_op_estimate{58};
        std::uint32_t specialization_raw_bytes_per_op_estimate{10};
        JITBasisBakeOptions basis_baking{};
        TensorJITOptions tensor{};

        bool operator==(const CompilerKey& other) const noexcept
        {
            return optimization_level == other.optimization_level &&
                   vectorize == other.vectorize &&
                   simd_batch == other.simd_batch &&
                   cache_kernels == other.cache_kernels &&
                   cache_directory == other.cache_directory &&
                   cache_diagnostics == other.cache_diagnostics &&
                   max_in_memory_kernels == other.max_in_memory_kernels &&
                   dump_kernel_ir == other.dump_kernel_ir &&
                   dump_llvm_ir == other.dump_llvm_ir &&
                   dump_llvm_ir_optimized == other.dump_llvm_ir_optimized &&
                   debug_info == other.debug_info &&
                   dump_directory == other.dump_directory &&
                   fast_math_mode == other.fast_math_mode &&
                   specialization_enable == other.specialization_enable &&
                   specialization_specialize_n_qpts == other.specialization_specialize_n_qpts &&
                   specialization_specialize_dofs == other.specialization_specialize_dofs &&
                   specialization_max_specialized_n_qpts == other.specialization_max_specialized_n_qpts &&
                   specialization_max_specialized_dofs == other.specialization_max_specialized_dofs &&
                   specialization_max_variants_per_kernel == other.specialization_max_variants_per_kernel &&
                   specialization_enable_loop_unroll_metadata == other.specialization_enable_loop_unroll_metadata &&
                   specialization_max_unroll_trip_count == other.specialization_max_unroll_trip_count &&
                   specialization_text_budget_bytes == other.specialization_text_budget_bytes &&
                   specialization_helper_text_budget_bytes ==
                       other.specialization_helper_text_budget_bytes &&
                   specialization_bytes_per_op_estimate == other.specialization_bytes_per_op_estimate &&
                   specialization_raw_bytes_per_op_estimate == other.specialization_raw_bytes_per_op_estimate &&
                   basis_baking.enable == other.basis_baking.enable &&
                   basis_baking.force_dof_specialization == other.basis_baking.force_dof_specialization &&
                   basis_baking.max_baked_qpts == other.basis_baking.max_baked_qpts &&
                   basis_baking.max_baked_dofs == other.basis_baking.max_baked_dofs &&
                   basis_baking.max_baked_entries == other.basis_baking.max_baked_entries &&
                   tensor.mode == other.tensor.mode &&
                   tensor.force_loop_nest == other.tensor.force_loop_nest &&
                   tensor.enable_symmetry_lowering == other.tensor.enable_symmetry_lowering &&
                   tensor.enable_optimal_contraction_order == other.tensor.enable_optimal_contraction_order &&
                   tensor.enable_vectorization_hints == other.tensor.enable_vectorization_hints &&
                   tensor.enable_delta_shortcuts == other.tensor.enable_delta_shortcuts &&
                   tensor.scalar_expansion_term_threshold == other.tensor.scalar_expansion_term_threshold &&
                   tensor.temp_stack_max_entries == other.tensor.temp_stack_max_entries &&
                   tensor.temp_alignment_bytes == other.tensor.temp_alignment_bytes &&
                   tensor.temp_enable_reuse == other.tensor.temp_enable_reuse &&
                   tensor.enable_polly == other.tensor.enable_polly &&
                   tensor.enable_loop_tiling == other.tensor.enable_loop_tiling &&
                   tensor.tile_size == other.tensor.tile_size &&
                   tensor.min_tiling_extent == other.tensor.min_tiling_extent;
        }
    };

    struct CompilerKeyHash {
        std::size_t operator()(const CompilerKey& k) const noexcept
        {
            std::uint64_t h = kFNVOffset;
            hashMix(h, static_cast<std::uint64_t>(static_cast<std::int64_t>(k.optimization_level)));
            hashMix(h, static_cast<std::uint64_t>(k.vectorize ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.simd_batch ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.cache_kernels ? 1u : 0u));
            hashMix(h, hashString(k.cache_directory));
            hashMix(h, static_cast<std::uint64_t>(k.cache_diagnostics ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.max_in_memory_kernels));
            hashMix(h, static_cast<std::uint64_t>(k.dump_kernel_ir ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.dump_llvm_ir ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.dump_llvm_ir_optimized ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.debug_info ? 1u : 0u));
            hashMix(h, hashString(k.dump_directory));
            hashMix(h, static_cast<std::uint64_t>(k.fast_math_mode));
            hashMix(h, static_cast<std::uint64_t>(k.specialization_enable ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.specialization_specialize_n_qpts ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.specialization_specialize_dofs ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.specialization_max_specialized_n_qpts));
            hashMix(h, static_cast<std::uint64_t>(k.specialization_max_specialized_dofs));
            hashMix(h, static_cast<std::uint64_t>(k.specialization_max_variants_per_kernel));
            hashMix(h, static_cast<std::uint64_t>(k.specialization_enable_loop_unroll_metadata ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.specialization_max_unroll_trip_count));
            hashMix(h, static_cast<std::uint64_t>(k.specialization_text_budget_bytes));
            hashMix(h, static_cast<std::uint64_t>(k.specialization_helper_text_budget_bytes));
            hashMix(h, static_cast<std::uint64_t>(k.specialization_bytes_per_op_estimate));
            hashMix(h, static_cast<std::uint64_t>(k.specialization_raw_bytes_per_op_estimate));
            hashMix(h, static_cast<std::uint64_t>(k.basis_baking.enable ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.basis_baking.force_dof_specialization ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.basis_baking.max_baked_qpts));
            hashMix(h, static_cast<std::uint64_t>(k.basis_baking.max_baked_dofs));
            hashMix(h, static_cast<std::uint64_t>(k.basis_baking.max_baked_entries));
            hashMix(h, static_cast<std::uint64_t>(k.tensor.mode));
            hashMix(h, static_cast<std::uint64_t>(k.tensor.force_loop_nest ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.tensor.enable_symmetry_lowering ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.tensor.enable_optimal_contraction_order ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.tensor.enable_vectorization_hints ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.tensor.enable_delta_shortcuts ? 1u : 0u));
            hashMix(h, k.tensor.scalar_expansion_term_threshold);
            hashMix(h, static_cast<std::uint64_t>(k.tensor.temp_stack_max_entries));
            hashMix(h, static_cast<std::uint64_t>(k.tensor.temp_alignment_bytes));
            hashMix(h, static_cast<std::uint64_t>(k.tensor.temp_enable_reuse ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.tensor.enable_polly ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.tensor.enable_loop_tiling ? 1u : 0u));
            hashMix(h, static_cast<std::uint64_t>(k.tensor.tile_size));
            hashMix(h, static_cast<std::uint64_t>(k.tensor.min_tiling_extent));
            return static_cast<std::size_t>(h);
        }
    };

    // NOTE: Keep the registry alive for the lifetime of the process.
    //
    // LLVM/ORC teardown is sensitive to static-destruction order on some
    // platforms/LLVM builds, and can segfault if LLJIT instances are destroyed
    // during global teardown. Keeping the registry (and thus compilers/engines)
    // alive avoids running LLJIT destructors at process exit.
    static auto* registry_mutex = new std::mutex();
    static auto* registry =
        new std::unordered_map<CompilerKey, std::shared_ptr<JITCompiler>, CompilerKeyHash>();

    CompilerKey key;
    key.optimization_level = options.optimization_level;
    key.vectorize = options.vectorize;
    key.simd_batch = options.simd_batch;
    key.cache_kernels = options.cache_kernels;
    key.cache_directory = options.cache_directory;
    key.cache_diagnostics = options.cache_diagnostics;
    key.max_in_memory_kernels = options.max_in_memory_kernels;
    key.dump_kernel_ir = options.dump_kernel_ir;
    key.dump_llvm_ir = options.dump_llvm_ir;
    key.dump_llvm_ir_optimized = options.dump_llvm_ir_optimized;
    key.debug_info = options.debug_info;
    key.dump_directory = options.dump_directory;
    key.fast_math_mode = options.fast_math_mode;
    key.specialization_enable = options.specialization.enable;
    key.specialization_specialize_n_qpts = options.specialization.specialize_n_qpts;
    key.specialization_specialize_dofs = options.specialization.specialize_dofs;
    key.specialization_max_specialized_n_qpts = options.specialization.max_specialized_n_qpts;
    key.specialization_max_specialized_dofs = options.specialization.max_specialized_dofs;
    key.specialization_max_variants_per_kernel = options.specialization.max_variants_per_kernel;
    key.specialization_enable_loop_unroll_metadata = options.specialization.enable_loop_unroll_metadata;
    key.specialization_max_unroll_trip_count = options.specialization.max_unroll_trip_count;
    key.specialization_text_budget_bytes = options.specialization.text_budget_bytes;
    key.specialization_helper_text_budget_bytes =
        options.specialization.helper_text_budget_bytes;
    key.specialization_bytes_per_op_estimate = options.specialization.bytes_per_op_estimate;
    key.specialization_raw_bytes_per_op_estimate = options.specialization.raw_bytes_per_op_estimate;
    key.basis_baking = options.basis_baking;
    key.tensor = options.tensor;

    std::lock_guard<std::mutex> lock(*registry_mutex);
    if (auto it = registry->find(key); it != registry->end()) {
        return it->second;
    }

    JITOptions opt = options;
    opt.enable = true;

    auto compiler = std::shared_ptr<JITCompiler>(new JITCompiler(std::move(opt)));
    (*registry)[key] = compiler;
    return compiler;
}

#if SVMP_FE_ENABLE_LLVM_JIT
JITCompileResult JITCompiler::Impl::compileFormIR(const FormIR& ir,
                                                  const ValidationOptions& validation,
                                                  const JITCompileSpecialization* specialization)
{
    JITCompileResult out;
    out.ok = false;
    out.cacheable = true;

    std::lock_guard<std::mutex> lock(mutex);

    if (!engine || !engine->available()) {
        out.message = "JITCompiler: LLVM JIT engine is not available at runtime";
        out.cacheable = false;
        return out;
    }

    const std::string target_triple = engine->targetTriple();
    const std::string data_layout = engine->dataLayoutString();
    const std::string cpu_name = engine->cpuName();
    const std::string cpu_features = engine->cpuFeaturesString();
    const std::string codegen_options = engine->codegenOptionsString();
    const std::string llvm_version = llvmVersionString();

    CompilationPlan plan;
    try {
        plan = buildPlan(ir,
                         validation,
                         options,
                         target_triple,
                         data_layout,
                         cpu_name,
                         cpu_features,
                         codegen_options,
                         llvm_version,
                         specialization);
    } catch (const std::exception& e) {
        out.message = std::string("JITCompiler: failed to lower FormIR to KernelIR: ") + e.what();
        out.message += "\n\nFormIR dump:\n" + ir.dump();
        out.cacheable = false;
        return out;
    }

    if (!plan.ok) {
        out.message = std::move(plan.message);
        out.message += "\n\nFormIR dump:\n" + ir.dump();
        out.cacheable = false;
        return out;
    }

    out.cacheable = out.cacheable && plan.cacheable;

    std::uint64_t local_hits = 0;
    std::uint64_t local_symbol_hits = 0;
    std::uint64_t local_misses = 0;
    std::uint64_t local_stores = 0;
    std::uint64_t local_evictions = 0;

    const auto touch = [&](KernelCacheEntry& entry) {
        kernel_cache_lru.splice(kernel_cache_lru.begin(),
                                     kernel_cache_lru,
                                     entry.lru_it);
        entry.lru_it = kernel_cache_lru.begin();
    };

    const auto evict_if_needed = [&]() {
        const std::size_t max_entries = options.max_in_memory_kernels;
        if (max_entries == 0u) {
            return;
        }

        while (kernel_cache.size() > max_entries) {
            const std::uint64_t victim = kernel_cache_lru.back();
            kernel_cache_lru.pop_back();
            kernel_cache.erase(victim);
            ++local_evictions;
            kernel_cache_stats.evictions += 1u;
        }
    };

    for (const auto& group : plan.groups) {
        JITCompiledKernel k;
        k.domain = group.key.domain;
        k.boundary_marker = group.key.boundary_marker;
        k.interface_marker = group.key.interface_marker;
        k.interior_facet_side = group.key.interior_facet_side;
        k.cut_volume_side = group.key.cut_volume_side;
        k.cache_key = group.cache_key;
        k.cacheable = group.cacheable;

        const bool enable_cache = options.cache_kernels && group.cacheable;
        if (enable_cache) {
            if (auto it = kernel_cache.find(group.cache_key); it != kernel_cache.end()) {
                ++local_hits;
                kernel_cache_stats.hits += 1u;
                touch(it->second);
                out.kernels.push_back(it->second.kernel);
                continue;
            }

            std::uintptr_t addr = 0;
            const std::string stable_symbol = stableSymbolForKernel(group.cache_key);
            if (engine && engine->tryLookup(stable_symbol, addr)) {
                k.symbol = stable_symbol;
                k.address = addr;

                kernel_cache_lru.push_front(group.cache_key);
                KernelCacheEntry entry;
                entry.kernel = k;
                entry.lru_it = kernel_cache_lru.begin();
                kernel_cache.emplace(group.cache_key, std::move(entry));
                ++local_symbol_hits;
                ++local_stores;
                kernel_cache_stats.engine_symbol_hits += 1u;
                kernel_cache_stats.stores += 1u;
                evict_if_needed();

                out.kernels.push_back(k);
                continue;
            }

            ++local_misses;
            kernel_cache_stats.misses += 1u;
        }

        std::string symbol = stableSymbolForKernel(group.cache_key);
        if (!enable_cache) {
            const auto id = unique_symbol_counter.fetch_add(1, std::memory_order_relaxed);
            symbol += "_inst" + std::to_string(id);
        }

        try {
            std::uintptr_t addr = 0;

            if (enable_cache && engine && engine->tryLoadFromObjectCache(symbol)) {
                if (engine->tryLookup(symbol, addr)) {
                    k.symbol = symbol;
                    k.address = addr;
                }
            }

            if (k.address == 0) {
                LLVMGen gen(options);

                const JITCompileSpecialization* group_spec = nullptr;
                if (specialization != nullptr && specialization->domain == group.key.domain) {
                    group_spec = specialization;
                }

                const auto r = gen.compileAndAddKernel(*engine,
                                                       ir,
                                                       group.term_indices,
                                                       group.key.domain,
                                                       group.key.boundary_marker,
                                                       group.key.interface_marker,
                                                       symbol,
                                                       addr,
                                                       group_spec);
                if (!r.ok) {
                    throw std::runtime_error(r.message.empty() ? "LLVMGen: kernel generation failed" : r.message);
                }
                k.symbol = symbol;
                k.address = addr;
            }
        } catch (const std::exception& e) {
            out.message = std::string("JITCompiler: LLVM compilation failed: ") + e.what();
            out.message += "\nKernel symbol: " + symbol;
            out.message += "\nDomain: ";
            out.message += toString(group.key.domain);
            out.message += "\nBoundary marker: " + std::to_string(group.key.boundary_marker);
            out.message += "\nInterface marker: " + std::to_string(group.key.interface_marker);
            for (const auto term_index : group.term_indices) {
                const auto& term = ir.terms()[term_index];
                if (!term.exterior_boundary_measure.has_value()) {
                    continue;
                }
                const auto& measure =
                    *term.exterior_boundary_measure;
                out.message +=
                    "\nExterior boundary selection: " +
                    std::string(
                        measure.isFullPhysical()
                            ? "FullPhysical"
                            : "GeneratedActiveSubset") +
                    " physical=" +
                    std::to_string(
                        measure.physicalBoundaryMarker()) +
                    " generated=" +
                    std::to_string(
                        measure.generatedActiveBoundaryMarker());
            }
            out.message += "\nCache key: 0x" + cacheKeyToHex(group.cache_key);
            out.message += "\n\nFormIR dump:\n" + ir.dump();
            out.cacheable = false;
            return out;
        }

        out.kernels.push_back(k);
        if (enable_cache) {
            kernel_cache_lru.push_front(group.cache_key);
            KernelCacheEntry entry;
            entry.kernel = k;
            entry.lru_it = kernel_cache_lru.begin();
            kernel_cache.emplace(group.cache_key, std::move(entry));
            ++local_stores;
            kernel_cache_stats.stores += 1u;
            evict_if_needed();
        }
    }

    if (cacheDiagnosticsEnabled(options)) {
        std::ostringstream oss;
        const auto object_stats = engine ? engine->objectCacheStats() : JITObjectCacheStats{};
        oss << "[svMultiPhysics::FE] JITCompiler diagnostic=jit_cache"
            << " groups=" << plan.groups.size()
            << " local_hits=" << local_hits
            << " local_symbol_hits=" << local_symbol_hits
            << " local_misses=" << local_misses
            << " local_stores=" << local_stores
            << " local_evictions=" << local_evictions
            << " kernel_cache_size=" << kernel_cache.size()
            << " kernel_cache_hits=" << kernel_cache_stats.hits
            << " kernel_cache_misses=" << kernel_cache_stats.misses
            << " kernel_cache_symbol_hits=" << kernel_cache_stats.engine_symbol_hits
            << " kernel_cache_stores=" << kernel_cache_stats.stores
            << " kernel_cache_evictions=" << kernel_cache_stats.evictions
            << " object_cache_entries=" << object_stats.in_memory_entries
            << " object_cache_notify_compiled=" << object_stats.notify_compiled
            << " object_cache_gets=" << object_stats.get_calls
            << " object_cache_mem_hits=" << object_stats.mem_hits
            << " object_cache_disk_hits=" << object_stats.disk_hits
            << " object_cache_misses=" << object_stats.misses
            << " object_cache_bytes_written=" << object_stats.bytes_written
            << " object_cache_bytes_read=" << object_stats.bytes_read;
        FE_LOG_INFO(oss.str());
    }

    out.ok = true;
    return out;
}

JITCompileResult JITCompiler::Impl::compileMonolithicFormIR(
    std::span<const JITCompiler::MonolithicBlockSpec> blocks,
    const ValidationOptions& validation)
{
    JITCompileResult out;
    out.ok = false;
    out.cacheable = true;

    std::lock_guard<std::mutex> lock(mutex);

    if (!engine || !engine->available()) {
        out.message = "JITCompiler(monolithic): LLVM JIT engine is not available at runtime";
        out.cacheable = false;
        return out;
    }

    if (blocks.empty()) {
        out.message = "JITCompiler(monolithic): no blocks provided";
        out.cacheable = false;
        return out;
    }

    // Validate all block FormIRs
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto& block = blocks[i];
        if (block.want_matrix && block.tangent_ir) {
            const auto vr = canCompile(*block.tangent_ir, validation);
            if (!vr.ok) {
                out.message = "JITCompiler(monolithic): block " + std::to_string(i) +
                              " tangent IR not JIT-compatible";
                out.cacheable = false;
                return out;
            }
        }
        if (block.want_vector && block.residual_ir) {
            const auto vr = canCompile(*block.residual_ir, validation);
            if (!vr.ok) {
                out.message = "JITCompiler(monolithic): block " + std::to_string(i) +
                              " residual IR not JIT-compatible";
                out.cacheable = false;
                return out;
            }
        }
    }

    // Build cache key with monolithic discriminator
    const std::string cpu_features = engine->cpuFeaturesString();
    const std::string target_triple = engine->targetTriple();
    const std::string data_layout = engine->dataLayoutString();
    const std::string cpu_name = engine->cpuName();
    const std::string llvm_version = llvmVersionString();
    const int preferred_vector_width = preferredVectorWidthFromCpuFeatures(cpu_features);

    std::uint64_t combined_hash = 0xC0B1'0C00'0000'0000ULL; // "COBLOC" discriminator
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto& block = blocks[i];
        hashMix(combined_hash, static_cast<std::uint64_t>(block.want_matrix ? 1u : 0u));
        hashMix(combined_hash, static_cast<std::uint64_t>(block.want_vector ? 1u : 0u));

        auto hashIR = [&](const FormIR& ir) {
            for (std::size_t tidx = 0; tidx < ir.terms().size(); ++tidx) {
                const auto& term = ir.terms()[tidx];
                if (term.domain != IntegralDomain::Cell) continue;
                std::uint64_t term_hash = 0;
                if (options.tensor.mode != TensorLoweringMode::Off) {
                    tensor::TensorIRLoweringOptions tensor_opts;
                    tensor_opts.enable_cache = true;
                    tensor_opts.force_loop_nest =
                        (options.tensor.mode == TensorLoweringMode::On) || options.tensor.force_loop_nest;
                    tensor_opts.log_decisions = options.tensor.log_decisions;
                    tensor_opts.loop.enable_symmetry_lowering = options.tensor.enable_symmetry_lowering;
                    tensor_opts.loop.enable_optimal_contraction_order = options.tensor.enable_optimal_contraction_order;
                    tensor_opts.loop.enable_vectorization_hints = options.vectorize;
                    tensor_opts.loop.preferred_vector_width = preferred_vector_width;
                    tensor_opts.loop.enable_delta_shortcuts = options.tensor.enable_delta_shortcuts;
                    tensor_opts.loop.scalar_expansion_term_threshold = options.tensor.scalar_expansion_term_threshold;
                    tensor_opts.alloc.stack_max_entries = options.tensor.temp_stack_max_entries;
                    tensor_opts.alloc.alignment_bytes = options.tensor.temp_alignment_bytes;
                    tensor_opts.alloc.enable_reuse = options.tensor.temp_enable_reuse;

                    const auto tl = tensor::lowerToTensorIR(term.integrand, tensor_opts);
                    if (tl.ok && tl.used_loop_nest) {
                        term_hash = tl.ir.stableHash64();
                    } else if (tl.ok && tl.fallback_expr.isValid()) {
                        auto lowered = lowerToKernelIR(tl.fallback_expr);
                        lowered.ir.optimize();
                        term_hash = lowered.ir.stableHash64();
                    } else {
                        auto lowered = lowerToKernelIR(term.integrand);
                        lowered.ir.optimize();
                        term_hash = lowered.ir.stableHash64();
                    }
                } else {
                    auto lowered = lowerToKernelIR(term.integrand);
                    lowered.ir.optimize();
                    term_hash = lowered.ir.stableHash64();
                }
                hashMix(combined_hash, term_hash);
                hashMix(combined_hash, static_cast<std::uint64_t>(
                            static_cast<std::int64_t>(term.time_derivative_order)));
            }
            hashMix(combined_hash, hashSpaceSig(ir.testSpace()).h);
            hashMix(combined_hash, hashSpaceSig(ir.trialSpace()).h);
        };

        if (block.tangent_ir) hashIR(*block.tangent_ir);
        hashMix(combined_hash, 0xBB10'CCCC'0000'0000ULL); // separator
        if (block.residual_ir) hashIR(*block.residual_ir);
        hashMix(combined_hash, 0xBB10'DDDD'0000'0000ULL); // block separator
    }

    // Mix compiler config
    std::uint64_t cache_key = kFNVOffset;
    hashMix(cache_key, static_cast<std::uint64_t>(assembly::jit::kCoupledCellKernelABIV1));
    hashMix(cache_key, static_cast<std::uint64_t>(assembly::jit::kKernelArgsABILayoutRevisionV6));
    hashMix(cache_key, combined_hash);
    hashMix(cache_key, static_cast<std::uint64_t>(static_cast<std::int64_t>(options.optimization_level)));
    hashMix(cache_key, static_cast<std::uint64_t>(options.vectorize ? 1u : 0u));
    hashMix(cache_key, static_cast<std::uint64_t>(options.simd_batch ? 1u : 0u));
    hashMix(cache_key, hashTensorOptions(options.tensor));
    hashMix(cache_key, hashSpecializationCodegenOptions(options.specialization));
    hashMix(cache_key, static_cast<std::uint64_t>(options.debug_info ? 1u : 0u));
    hashMix(cache_key, hashString(target_triple));
    hashMix(cache_key, hashString(data_layout));
    hashMix(cache_key, hashString(cpu_name));
    hashMix(cache_key, hashString(cpu_features));
    hashMix(cache_key, hashString(llvm_version));
    // Mixed only when not Strict: strict objects keep the keys they had while
    // Strict was the default, and never share a key with contracted ones.
    if (options.fast_math_mode != JITFastMathMode::Strict) {
        hashMix(cache_key, static_cast<std::uint64_t>(options.fast_math_mode));
    }
    if (const std::string codegen_options = engine->codegenOptionsString(); !codegen_options.empty()) {
        hashMix(cache_key, hashString(codegen_options));
    }

    // Check cache
    const bool enable_cache = options.cache_kernels;
    if (enable_cache) {
        if (auto it = kernel_cache.find(cache_key); it != kernel_cache.end()) {
            kernel_cache_stats.hits += 1u;
            kernel_cache_lru.splice(kernel_cache_lru.begin(), kernel_cache_lru, it->second.lru_it);
            it->second.lru_it = kernel_cache_lru.begin();
            out.kernels.push_back(it->second.kernel);
            out.ok = true;
            return out;
        }
        kernel_cache_stats.misses += 1u;
    }

    std::string symbol = stableSymbolForKernel(cache_key);
    if (!enable_cache) {
        const auto id = unique_symbol_counter.fetch_add(1, std::memory_order_relaxed);
        symbol += "_inst" + std::to_string(id);
    }

    try {
        std::uintptr_t addr = 0;

        if (enable_cache && engine && engine->tryLoadFromObjectCache(symbol)) {
            if (engine->tryLookup(symbol, addr)) {
                // Found in disk cache
            }
        }

        if (addr == 0) {
            // Build LLVMGen block info
            std::vector<LLVMGen::MonolithicBlockInfo> gen_blocks;
            gen_blocks.reserve(blocks.size());
            for (const auto& b : blocks) {
                gen_blocks.push_back(LLVMGen::MonolithicBlockInfo{
                    .tangent_ir = b.tangent_ir,
                    .residual_ir = b.residual_ir,
                    .want_matrix = b.want_matrix,
                    .want_vector = b.want_vector,
                });
            }

            LLVMGen gen(options);
            const auto r = gen.compileAndAddCoupledKernel(*engine, gen_blocks, symbol, addr);
            if (!r.ok) {
                out.message = "JITCompiler(monolithic): " + r.message;
                out.cacheable = false;
                return out;
            }
        }

        JITCompiledKernel k;
        k.domain = IntegralDomain::Cell;
        k.boundary_marker = -1;
        k.interface_marker = -1;
        k.cache_key = cache_key;
        k.cacheable = true;
        k.symbol = symbol;
        k.address = addr;

        out.kernels.push_back(k);

        if (enable_cache) {
            kernel_cache_lru.push_front(cache_key);
            KernelCacheEntry entry;
            entry.kernel = k;
            entry.lru_it = kernel_cache_lru.begin();
            kernel_cache.emplace(cache_key, std::move(entry));
            kernel_cache_stats.stores += 1u;
        }
    } catch (const std::exception& e) {
        out.message = std::string("JITCompiler(monolithic): LLVM compilation failed: ") + e.what();
        out.cacheable = false;
        return out;
    }

    out.ok = true;
    return out;
}
#endif

JITCompileResult JITCompiler::compile(const FormIR& ir, const ValidationOptions& validation)
{
    JITCompileResult out;
    out.ok = false;
    out.cacheable = true;

    if (!impl_) {
        out.message = "JITCompiler: internal error (missing impl)";
        return out;
    }

#if !SVMP_FE_ENABLE_LLVM_JIT
    (void)ir;
    (void)validation;
    out.message = "JITCompiler: FE was built without LLVM JIT support";
	    out.cacheable = false;
	    return out;
#else
	    return impl_->compileFormIR(ir, validation, /*specialization=*/nullptr);
#endif
}

JITCompileResult JITCompiler::compileSpecialized(const FormIR& ir,
                                                 const JITCompileSpecialization& specialization,
                                                 const ValidationOptions& validation)
{
    JITCompileResult out;
    out.ok = false;
    out.cacheable = true;

    if (!impl_) {
        out.message = "JITCompiler: internal error (missing impl)";
        return out;
    }

#if !SVMP_FE_ENABLE_LLVM_JIT
    (void)ir;
    (void)specialization;
    (void)validation;
    out.message = "JITCompiler: FE was built without LLVM JIT support";
    out.cacheable = false;
    return out;
#else
    return impl_->compileFormIR(ir, validation, &specialization);
#endif
}

JITCompileResult JITCompiler::compileMonolithic(
    std::span<const MonolithicBlockSpec> blocks,
    const ValidationOptions& validation)
{
    JITCompileResult out;
    out.ok = false;
    out.cacheable = true;

    if (!impl_) {
        out.message = "JITCompiler: internal error (missing impl)";
        return out;
    }

#if !SVMP_FE_ENABLE_LLVM_JIT
    (void)blocks;
    (void)validation;
    out.message = "JITCompiler: FE was built without LLVM JIT support";
    out.cacheable = false;
    return out;
#else
    return impl_->compileMonolithicFormIR(blocks, validation);
#endif
}

JITCompileResult JITCompiler::compileColocated(
    std::span<const ColocatedKernelSpec> specs,
    std::vector<ColocatedKernelResult>& out_results)
{
    JITCompileResult out;
    out.ok = false;
    out.cacheable = true;
    out_results.clear();

    if (!impl_) {
        out.message = "JITCompiler: internal error (missing impl)";
        return out;
    }

    if (specs.empty()) {
        out.ok = true;
        return out;
    }

#if !SVMP_FE_ENABLE_LLVM_JIT
    (void)specs;
    out.message = "JITCompiler: FE was built without LLVM JIT support";
    out.cacheable = false;
    return out;
#else
    std::lock_guard<std::mutex> lock(impl_->mutex);

    if (!impl_->engine || !impl_->engine->available()) {
        out.message = "JITCompiler(colocated): LLVM JIT engine is not available at runtime";
        out.cacheable = false;
        return out;
    }

    const std::string target_triple = impl_->engine->targetTriple();
    const std::string data_layout = impl_->engine->dataLayoutString();
    const std::string cpu_name = impl_->engine->cpuName();
    const std::string cpu_features = impl_->engine->cpuFeaturesString();
    const std::string codegen_options = impl_->engine->codegenOptionsString();
    const std::string llvm_version = llvmVersionString();

    // Build per-kernel plans to get cache keys and term indices.
    struct KernelPlan {
        CompilationPlan plan{};
        std::uint64_t combined_cache_key{0};
    };
    std::vector<KernelPlan> kernel_plans;
    kernel_plans.reserve(specs.size());

    // Compute combined cache key from all kernel cache keys.
    std::uint64_t combined_cache_key = kFNVOffset;
    hashMix(combined_cache_key, static_cast<std::uint64_t>(specs.size()));

    for (const auto& spec : specs) {
        if (!spec.ir) {
            out.message = "JITCompiler(colocated): null FormIR in spec";
            out.cacheable = false;
            return out;
        }

        KernelPlan kp;
        try {
            kp.plan = buildPlan(*spec.ir, {}, impl_->options,
                                target_triple, data_layout, cpu_name,
                                cpu_features, codegen_options, llvm_version,
                                spec.specialization);
        } catch (const std::exception& e) {
            out.message = std::string("JITCompiler(colocated): plan failed: ") + e.what();
            out.cacheable = false;
            return out;
        }

        if (!kp.plan.ok) {
            out.message = "JITCompiler(colocated): plan failed: " + kp.plan.message;
            out.cacheable = false;
            return out;
        }

        // Hash all group cache keys from this kernel into the combined key.
        for (const auto& group : kp.plan.groups) {
            hashMix(combined_cache_key, group.cache_key);
        }

        kernel_plans.push_back(std::move(kp));
    }

    // Check if the combined colocated module is already in the symbol table.
    const std::string combined_symbol = stableSymbolForKernel(combined_cache_key);

    // Build per-kernel stable symbols.
    std::vector<std::string> kernel_symbols;
    kernel_symbols.reserve(specs.size());
    for (std::size_t i = 0; i < specs.size(); ++i) {
        // Use the first cell-domain group's cache key as the kernel's stable symbol.
        // Each spec typically has exactly one cell-domain group.
        std::uint64_t kernel_key = kFNVOffset;
        hashMix(kernel_key, combined_cache_key);
        hashMix(kernel_key, static_cast<std::uint64_t>(i));
        for (const auto& group : kernel_plans[i].plan.groups) {
            if (group.key.domain == IntegralDomain::Cell) {
                hashMix(kernel_key, group.cache_key);
            }
        }
        kernel_symbols.push_back("svmp_fe_jit_coloc_" + cacheKeyToHex(kernel_key));
    }

    // Try to look up all symbols — if they all resolve, the colocated module
    // was already compiled (from disk cache or a previous run).
    bool all_resolved = true;
    out_results.resize(specs.size());
    for (std::size_t i = 0; i < specs.size(); ++i) {
        // The domain each kernel is generated for (below): its plan's cell
        // group, else its first group.
        const auto& groups = kernel_plans[i].plan.groups;
        const bool has_cell = std::any_of(groups.begin(), groups.end(), [](const auto& group) {
            return group.key.domain == IntegralDomain::Cell;
        });
        const auto domain = (has_cell || groups.empty()) ? IntegralDomain::Cell : groups.front().key.domain;
        out_results[i].abi_version = kernelArgsABIVersion(impl_->options, domain);
    }
    for (std::size_t i = 0; i < specs.size(); ++i) {
        JITEngine::SymbolAddress addr = 0;
        if (impl_->engine->tryLookup(kernel_symbols[i], addr)) {
            out_results[i].symbol = kernel_symbols[i];
            out_results[i].address = addr;
        } else {
            all_resolved = false;
            break;
        }
    }

    if (all_resolved) {
        out.ok = true;
        FE_LOG_INFO("JITCompiler(colocated): all " + std::to_string(specs.size()) +
                    " kernels resolved from existing symbols");
        return out;
    }

    // Try loading from object cache by the combined module identifier.
    {
        std::string combined_module_id = "svmp_fe_colocated";
        for (const auto& sym : kernel_symbols) {
            combined_module_id += "_";
            combined_module_id += sym;
        }
        if (impl_->engine->tryLoadFromObjectCache(combined_module_id, kernel_symbols)) {
            bool cache_resolved = true;
            for (std::size_t i = 0; i < specs.size(); ++i) {
                JITEngine::SymbolAddress addr = 0;
                if (impl_->engine->tryLookup(kernel_symbols[i], addr)) {
                    out_results[i].symbol = kernel_symbols[i];
                    out_results[i].address = addr;
                } else {
                    cache_resolved = false;
                    break;
                }
            }
            if (cache_resolved) {
                out.ok = true;
                FE_LOG_INFO("JITCompiler(colocated): loaded " + std::to_string(specs.size()) +
                            " kernels from object cache");
                return out;
            }
        }
    }

    // Cache miss — compile all kernels into a single module.
    // Build LLVMGen::ColocatedKernelSpec for each kernel.
    std::vector<LLVMGen::ColocatedKernelSpec> gen_specs;
    gen_specs.reserve(specs.size());

    for (std::size_t i = 0; i < specs.size(); ++i) {
        const auto& spec = specs[i];
        const auto& plan = kernel_plans[i].plan;

        // Use the first cell-domain group's term indices.
        std::vector<std::size_t> term_indices;
        IntegralDomain domain = IntegralDomain::Cell;
        int boundary_marker = -1;
        int interface_marker = -1;

        for (const auto& group : plan.groups) {
            if (group.key.domain == IntegralDomain::Cell) {
                term_indices = group.term_indices;
                domain = group.key.domain;
                boundary_marker = group.key.boundary_marker;
                interface_marker = group.key.interface_marker;
                break;
            }
        }

        if (term_indices.empty() && !plan.groups.empty()) {
            // Fallback: use the first group's term indices.
            const auto& group = plan.groups[0];
            term_indices = group.term_indices;
            domain = group.key.domain;
            boundary_marker = group.key.boundary_marker;
            interface_marker = group.key.interface_marker;
        }

        LLVMGen::ColocatedKernelSpec gs;
        gs.ir = spec.ir;
        gs.term_indices = std::move(term_indices);
        gs.domain = domain;
        gs.boundary_marker = boundary_marker;
        gs.interface_marker = interface_marker;
        gs.symbol = kernel_symbols[i];
        gs.specialization = spec.specialization;
        gen_specs.push_back(std::move(gs));
    }

    try {
        LLVMGen gen(impl_->options);
        std::vector<LLVMGen::ColocatedResult> gen_results;
        auto r = gen.compileAndAddColocatedKernels(*impl_->engine, gen_specs, gen_results);
        if (!r.ok) {
            out.message = "JITCompiler(colocated): " + r.message;
            out.cacheable = false;
            return out;
        }

        for (std::size_t i = 0; i < gen_results.size(); ++i) {
            out_results[i].symbol = gen_results[i].symbol;
            out_results[i].address = gen_results[i].address;
        }
    } catch (const std::exception& e) {
        out.message = std::string("JITCompiler(colocated): compilation failed: ") + e.what();
        out.cacheable = false;
        return out;
    }

    out.ok = true;
    return out;
#endif
}

JITCompileResult JITCompiler::compileFunctional(const FormExpr& integrand,
                                                IntegralDomain domain,
                                                std::uint32_t dim_hint,
                                                const ValidationOptions& validation)
{
    JITCompileResult out;
    out.ok = false;
    out.cacheable = true;

    const auto safe_dim = static_cast<int>(
        std::max<std::uint32_t>(1u, std::min<std::uint32_t>(dim_hint, 3u)));

    if (domain != IntegralDomain::Cell && domain != IntegralDomain::Boundary) {
        out.message = "JITCompiler::compileFunctional: only Cell and Boundary domains are supported";
        out.cacheable = false;
        return out;
    }

    if (!integrand.isValid() || integrand.node() == nullptr) {
        out.message = "JITCompiler::compileFunctional: invalid integrand";
        out.cacheable = false;
        return out;
    }

    const auto& root = *integrand.node();

    if (containsTestOrTrial(root)) {
        out.message = "JITCompiler::compileFunctional: integrand contains TestFunction/TrialFunction; functional kernels must use DiscreteField/StateField instead";
        out.cacheable = false;
        return out;
    }

    bool conflict = false;
    auto trial_sig = inferFunctionalReferenceSpaceSignature(root, safe_dim, conflict);
    if (conflict) {
        out.message =
            "JITCompiler::compileFunctional: DiscreteField/StateField operands use incompatible topological dimensions";
        out.cacheable = false;
        return out;
    }

    if (containsPreviousSolutionRef(root) && !trial_sig.has_value()) {
        out.message =
            "JITCompiler::compileFunctional: PreviousSolutionRef requires a DiscreteField/StateField operand (to infer scalar vs vector shape)";
        out.cacheable = false;
        return out;
    }

    if (!trial_sig.has_value()) {
        FormExprNode::SpaceSignature dim_only{};
        dim_only.field_type = FieldType::Scalar;
        dim_only.continuity = Continuity::C0;
        dim_only.value_dimension = 1;
        dim_only.topological_dimension = safe_dim;
        dim_only.polynomial_order = 0;
        dim_only.element_type = ElementType::Unknown;
        trial_sig = dim_only;
    }

    FormIR ir;
    ir.setCompiled(true);
    ir.setKind(FormKind::Linear);
    ir.setRequiredData(assembly::RequiredData::None);
    ir.setFieldRequirements({});
    ir.setTestSpace(std::nullopt);
    ir.setTrialSpace(trial_sig);
    ir.setMaxTimeDerivativeOrder(0);

    IntegralTerm term;
    term.domain = domain;
    term.boundary_marker = -1;
    term.interface_marker = -1;
    term.time_derivative_order = 0;
    term.integrand = integrand;
    term.debug_string = root.toString();
    term.required_data = assembly::RequiredData::None;

    std::vector<IntegralTerm> terms;
    terms.push_back(std::move(term));
    ir.setTerms(std::move(terms));
    ir.setDump("JIT synthetic functional FormIR");

    return compile(ir, validation);
}

JITCompileResult JITCompiler::compileFunctional(const FormExpr& integrand,
                                                IntegralDomain domain,
                                                const ValidationOptions& validation)
{
    // Default to 3D when there is no DiscreteField/StateField signature to infer a spatial dimension.
    // Callers with access to an AssemblyContext should prefer the overload with dim_hint.
    return compileFunctional(integrand, domain, /*dim_hint=*/3u, validation);
}

JITCacheStats JITCompiler::cacheStats() const
{
    if (!impl_) {
        return {};
    }

    std::lock_guard<std::mutex> lock(impl_->mutex);
    JITCacheStats out_stats;
    out_stats.kernel = impl_->kernel_cache_stats;
    out_stats.kernel.size = static_cast<std::uint64_t>(impl_->kernel_cache.size());
    out_stats.object = impl_->engine ? impl_->engine->objectCacheStats() : JITObjectCacheStats{};
    return out_stats;
}

void JITCompiler::resetCacheStats()
{
    if (!impl_) {
        return;
    }

    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->kernel_cache_stats = JITKernelCacheStats{};
    if (impl_->engine) {
        impl_->engine->resetObjectCacheStats();
    }
}

} // namespace jit
} // namespace forms
} // namespace FE
} // namespace svmp
