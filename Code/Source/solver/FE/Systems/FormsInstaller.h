/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_SYSTEMS_FORMSINSTALLER_H
#define SVMP_FE_SYSTEMS_FORMSINSTALLER_H

/**
 * @file FormsInstaller.h
 * @brief Public API for installing weak-form formulations into an FESystem.
 *
 * Physics modules should use installFormulation() as the single entry point.
 * It auto-selects single-field or multi-field (mixed) assembly paths based on
 * the number of TestFunction spaces in the residual expression.
 */

#include "Core/Types.h"

#include "Analysis/ConstitutiveLawMetadata.h"
#include "Analysis/FormAnalysisBridge.h"
#include "Forms/BoundaryConditions.h"
#include "Forms/IntegrationDomain.h"
#include "Forms/MixedFormIR.h"
#include "Systems/MixedKernelPlan.h"
#include "Systems/OperatorRegistry.h"

#include <cstddef>
#include <functional>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {

namespace assembly {
class AssemblyKernel;
}

namespace forms {
class FormExpr;
}

namespace systems {

class FESystem;

/// Require the same count and ordered physical/generated marker pairs as the
/// expected generated-active-subset domains; other domain intents fail.
/// Throws logic_error with mismatch_message before any mutation. Duplicates
/// are preserved, and empty/empty succeeds. This checks route identity only;
/// installFormulation still authenticates anchors and prepares live policies.
void requireGeneratedBoundaryNitscheTraceBindings(
    std::span<const forms::BoundaryDomain> expected_routes,
    std::span<const forms::bc::GeneratedBoundaryNitscheTraceFormBinding> bindings,
    std::string_view mismatch_message);

struct GeneratedBoundaryNitscheTraceInstallRequest {
    forms::bc::GeneratedBoundaryNitscheTraceFormBinding binding;
    int volume_interface_marker{-1};
    /// Required lower bound for the symmetric Nitsche energy ratio on every
    /// accepted generated-boundary state.  The exact trace certificate is
    /// evaluated before assembly and the state is rejected when its outward
    /// risk ratio exceeds the downward-safe cap for this value.  At this
    /// generic FE layer the bound is conditional on the caller installing
    /// the matching bulk viscous energy; the form binding authenticates only
    /// the boundary route.
    Real minimum_symmetric_energy_ratio{0.25};
    std::size_t maximum_reduced_dimension{128u};
};

struct FormInstallOptions {
    forms::ADMode ad_mode{forms::ADMode::Forward};
    forms::SymbolicOptions compiler_options{};

    /// Whether this formulation describes the physical problem seen by the
    /// well-posedness and gauge analyzers. Diagnostic and measurement-only
    /// operators keep their formulation records for provenance, but must set
    /// this false so they cannot introduce constraints into the solved system.
    bool contributes_to_problem_analysis{true};

    /// Additional trial fields that contribute tangent columns but do not own
    /// residual rows in this formulation. This is intended for monolithic
    /// couplings such as ALE fluid residuals differentiated with respect to a
    /// solved mesh-displacement field.
    std::vector<FieldId> extra_trial_fields{};

    /// Constitutive laws used by the residual. Physics modules should publish
    /// material/model choices here so coupling contracts can consume the same
    /// law without duplicating physics-specific options.
    std::vector<analysis::ConstitutiveLawMetadata> constitutive_laws{};

    /// Minimum polynomial exactness required on a whole cell by this residual
    /// and its tangent. Zero preserves the native element rule.
    int minimum_cell_quadrature_order{0};

    /// Optional subterm/source label preserved through cut-volume assembly
    /// diagnostics. Empty means the whole installed operator/component.
    std::string source_component_tag{};

    /// Whether the moving domain of the system (movingDomain()) differentiates
    /// this install's geometry in the mesh displacement, which then joins the
    /// trial fields.  False keeps the geometry constant, as a mesh-motion
    /// equation on the reference mesh does.  Ignored without a moving domain
    /// and when the geometry sensitivity is set explicitly.
    bool moving_domain_geometry{true};

    /**
     * Form-bound generated-interface Nitsche certification requests.
     *
     * Each opaque binding is produced by the canonical FE form helper.
     * installFormulation() accepts it only when its exact immutable route
     * anchor occurs once as an unscaled top-level additive summand in the
     * original residual supplied to the same call.
     */
    std::vector<GeneratedBoundaryNitscheTraceInstallRequest>
        generated_boundary_nitsche_trace_requests{};

    /// Records @p law for the formulation analysis (the formulation states
    /// its laws; the service does not name any).
    FormInstallOptions& recordConstitutiveLaw(analysis::ConstitutiveLawMetadata law)
    {
        constitutive_laws.push_back(std::move(law));
        return *this;
    }
};

using KernelPtr = std::shared_ptr<assembly::AssemblyKernel>;

void installStrongDirichlet(
    FESystem& system,
    std::span<const forms::bc::StrongDirichlet> bcs);

struct CoupledResidualKernels {
    std::vector<KernelPtr> residual;                      // one per test field
    std::vector<std::vector<KernelPtr>> jacobian_blocks;  // [test][trial]
    std::shared_ptr<const MixedKernelPlan> mixed_plan{};
};

struct CoupledResidualMetadata {
    CoupledResidualKernels kernels{};
    analysis::FormContributionAnalysisMetadata analysis{};
};

/**
 * @brief Visits every node of @p expr and of the body of every call of a law written as forms
 *
 * A stateless inlinable law (constitutive::FormLaw, called through
 * forms::law) is a constitutive node whose body setup expands into its tree.
 * The body may read a field it does not take as an argument, a captured
 * pressure for instance; the walk expands each call (with its arguments and
 * the largest topological dimension of the expression's spaces; not without
 * a space to tell the dimension) and visits
 * that body too, with @p law_call the innermost call around the node (null
 * outside every body); the argument subtrees a body holds are visited once,
 * as the call's children, outside the body.  installFormulation walks a
 * residual this way and refuses an unknown that a body reads without taking
 * it as an argument, naming the law and the unknown: installs see the
 * arguments of a call only, so that unknown would have no Jacobian columns.
 */
void forEachNodeThroughLawBodies(
    const forms::FormExpr& expr,
    const std::function<void(const forms::FormExprNode& node, const forms::FormExprNode* law_call)>& visit);

/// The caller's texts of requireFieldNotReadTransitively.  Every refusal
/// starts with @p prefix and the audited subject; the other three complete
/// the two refusals the caller words itself.
struct FieldReadAuditTexts {
    std::string prefix;
    /// After the prefix when the field is read, followed by " through <source>"
    /// for a read inside a dependency and then by @p field_read_reason.
    std::string field_read;
    std::string field_read_reason;
    /// After the prefix when a dependency's reads cannot be established,
    /// followed by the dependency ("auxiliary input 'name'", "auxiliary output
    /// 'instance/name'" or "auxiliary state 'instance/name'").
    std::string independence;
};

/**
 * @brief Refuses @p expression if it reads @p field, directly or through what
 * it depends on in @p system
 *
 * Walks @p expression with forEachNodeThroughLawBodies, so the bodies of
 * inlinable laws are read as well, and follows every dependency the system
 * can resolve: the producer expression of each auxiliary input (once per
 * input; a cycle is refused), the lowered expression of each auxiliary output
 * read by name, and the current fields, inputs and coupled expressions of
 * each auxiliary model output or state.  A scalar producer, lowered output or
 * coupled expression is walked multiplied by @p carrier_test, which gives the
 * spaces a law body needs to be expanded.  The node @p exempt_node (may be
 * null) is not counted as a read.  An unbound field, an unresolved input,
 * output or state slot, a producer that is neither an expression nor direct
 * user data, and a boundary functional, auxiliary output or state reached
 * inside an input's producer (it has no system binding there) are refused as
 * well.  Every refusal is a std::invalid_argument whose text starts with
 * texts.prefix followed by @p subject, which names what the caller audits
 * (one set of texts serves several subjects); rank-local and non-collective.
 */
void requireFieldNotReadTransitively(const FESystem& system,
                                     const forms::FormExpr& expression,
                                     const forms::FormExpr& carrier_test,
                                     FieldId field,
                                     const forms::FormExprNode* exempt_node,
                                     const FieldReadAuditTexts& texts,
                                     std::string_view subject);

/**
 * @brief Unified formulation installer — auto-selects single or multi-field path
 *
 * This is the canonical public residual entry point for physics modules. The
 * caller provides a single residual FormExpr and the field IDs for the
 * unknowns. The function
 * inspects the expression to determine the number of test-function spaces and
 * automatically routes to the appropriate internal path:
 *
 *   - 1 TestFunction space → single-field path
 *   - 2+ TestFunction spaces → mixed multi-field path
 *
 * Unknown fields should be created with the field-bound StateField() helper
 * from Vocabulary.h (or equivalently, FormExpr::stateField()). The function
 * handles lowering StateField nodes to TrialFunction/DiscreteField internally.
 * Expressions with unbound TrialFunction (no StateField nodes) are also
 * supported for single-field formulations.
 *
 * For multi-field formulations, the installer builds an explicit MixedKernelPlan
 * and selects either a semantic monolithic cell kernel or exact per-block
 * kernels for the active domains.
 *
 * @param system   FESystem to install kernels into
 * @param op       Operator tag (e.g., "equations")
 * @param fields   FieldId for each unknown (test = trial, standard Galerkin)
 * @param residual Full residual expression (may reference multiple TestFunctions)
 * @param options  Compiler and JIT options (coupled_residual_* flags are overridden)
 */
CoupledResidualKernels installFormulation(
    FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> fields,
    const forms::FormExpr& residual,
    const FormInstallOptions& options = {});

CoupledResidualKernels installFormulation(
    FESystem& system,
    const OperatorTag& op,
    std::initializer_list<FieldId> fields,
    const forms::FormExpr& residual,
    const FormInstallOptions& options = {});

/**
 * @brief Install a formulation and return public bridge metadata for that install.
 *
 * This wrapper captures the formulation and contribution ranges created by one
 * successful installFormulation() call and adapts them through
 * analysis::buildFormAnalysisMetadata(). Callers should supply a stable
 * contribution name, diagnostic origin, and owning system name in
 * metadata_options when they need setup-time dependency diagnostics.
 */
CoupledResidualMetadata installFormulationWithMetadata(
    FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> fields,
    const forms::FormExpr& residual,
    const FormInstallOptions& options,
    const analysis::FormAnalysisBridgeOptions& metadata_options = {});

CoupledResidualMetadata installFormulationWithMetadata(
    FESystem& system,
    const OperatorTag& op,
    std::initializer_list<FieldId> fields,
    const forms::FormExpr& residual,
    const FormInstallOptions& options = {},
    const analysis::FormAnalysisBridgeOptions& metadata_options = {});

// ============================================================================
// Mixed-form installation (stable lowering contract)
// ============================================================================

/**
 * @brief Install a pre-compiled MixedFormIR into an FESystem
 *
 * Stable lowering from MixedFormIR to the block-based operator registry for
 * expert/lower-level installation flows. Each active block is installed as an
 * independent operator term through the existing registration model
 * (addCellKernel, addBoundaryKernel, addInteriorFaceKernel,
 * addInterfaceFaceKernel).
 *
 * The block layout produced by this function is identical to what would result
 * from manual block decomposition and per-block installation.
 *
 * Public residual authoring should still enter through installFormulation().
 * For linear forms, use installMixedLinear() which maps the synthetic trial
 * column that compileMixed() creates for the 1-column linear layout.
 *
 * @param system       FESystem to install kernels into
 * @param op           Operator tag
 * @param test_fields  FieldId for each test field (size must match mir.numTestFields())
 * @param trial_fields FieldId for each trial field (size must match mir.numTrialFields())
 * @param mir          Pre-compiled mixed form IR
 * @param options      Compiler and JIT options
 * @return NxM kernel matrix (nullptr for zero blocks)
 */
std::vector<std::vector<KernelPtr>>
installMixedFormIR(
    FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> test_fields,
    std::span<const FieldId> trial_fields,
    const forms::MixedFormIR& mir,
    const FormInstallOptions& options = {});

/**
 * @brief Compile and install a mixed bilinear form expression
 *
 * Takes a mixed bilinear FormExpr (multiple test/trial spaces), compiles it
 * via FormCompiler::compileMixed(), and installs via installMixedFormIR().
 *
 * This is the bilinear analog of installFormulation() for mixed expressions.
 * Because the residual is already split, equation-level level-set cut-domain
 * shape sensitivity is not inferred here; pass any differentiated phi blocks
 * explicitly and keep geometry sensitivity constant for this installer.
 *
 * @param system       FESystem to install kernels into
 * @param op           Operator tag
 * @param test_fields  FieldId for each test field
 * @param trial_fields FieldId for each trial field
 * @param bilinear     Mixed bilinear form expression
 * @param options      Compiler and JIT options
 * @return NxM kernel matrix (nullptr for zero blocks)
 */
std::vector<std::vector<KernelPtr>>
installMixedBilinear(
    FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> test_fields,
    std::span<const FieldId> trial_fields,
    const forms::FormExpr& bilinear,
    const FormInstallOptions& options = {});

/**
 * @brief Compile and install a mixed linear form expression
 *
 * Takes a mixed linear FormExpr (multiple test spaces, no trial), compiles it
 * via FormCompiler::compileMixed(), and installs via installMixedFormIR().
 * compileMixed() produces a 1-column MixedFormIR with a synthetic trial
 * column; this function maps it to placeholder trial FieldIds internally.
 *
 * @param system      FESystem to install kernels into
 * @param op          Operator tag
 * @param test_fields FieldId for each test field
 * @param linear      Mixed linear form expression
 * @param options     Compiler and JIT options
 * @return One kernel per test field (nullptr for zero blocks)
 */
std::vector<KernelPtr>
installMixedLinear(
    FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> test_fields,
    const forms::FormExpr& linear,
    const FormInstallOptions& options = {});

} // namespace systems
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_SYSTEMS_FORMSINSTALLER_H
