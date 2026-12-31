/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/FormsInstaller.h"
#include "Core/EnvironmentNames.h"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>

#include "Core/FEException.h"
#include "Core/KernelTrace.h"
#include "Core/Logger.h"

#include "Auxiliary/AuxiliaryInputRegistry.h"

#include "Forms/BlockForm.h"
#include "Forms/FormCompiler.h"
#include "Forms/FormKernels.h"
#include "Forms/ConstitutiveModel.h"
#include "Forms/JIT/InlinableConstitutiveModel.h"
#include "Forms/MixedBlockKernelSet.h"
#include "Forms/MixedFormIR.h"
#include "Forms/MonolithicCellKernel.h"
#include "Forms/SymbolicDifferentiation.h"
#include "Forms/JIT/JITCompiler.h"
#include "Forms/JIT/JITKernelWrapper.h"
#include "Forms/AffineAnalysis.h"

#include "Analysis/FormulationRecord.h"
#include "Analysis/FormExprScanner.h"
#include "Analysis/FormContributionLowerer.h"

#include "Systems/ALEBinding.h"
#include "Systems/FESystem.h"
#include "Systems/GlobalRowKernel.h"
#include "Systems/InterfaceSideSplit.h"
#include "Constraints/StrongDirichletConstraint.h"
#include "Spaces/FunctionSpace.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace svmp {
namespace FE {
namespace systems {

void requireGeneratedBoundaryNitscheTraceBindings(
    std::span<const forms::BoundaryDomain> expected_routes,
    std::span<const forms::bc::GeneratedBoundaryNitscheTraceFormBinding> bindings,
    std::string_view mismatch_message)
{
    if (expected_routes.size() != bindings.size()) {
        throw std::logic_error(std::string(mismatch_message));
    }
    for (std::size_t index = 0; index < expected_routes.size(); ++index) {
        const auto& expected = expected_routes[index];
        const auto& binding = bindings[index];
        if (!expected.isGeneratedActiveSubset() ||
            expected.physicalBoundaryMarker() != binding.physicalBoundaryMarker() ||
            expected.generatedActiveBoundaryMarker() != binding.generatedActiveBoundaryMarker()) {
            throw std::logic_error(std::string(mismatch_message));
        }
    }
}

void forEachNodeThroughLawBodies(
    const forms::FormExpr& expr,
    const std::function<void(const forms::FormExprNode& node, const forms::FormExprNode* law_call)>& visit)
{
    if (!expr.isValid()) {
        return;
    }
    // The dimension a law body is expanded with: the largest topological
    // dimension of the spaces of the expression, as kernel setup infers it.
    int dim = 0;
    const auto measure = [&](const auto& self, const forms::FormExprNode& node) -> void {
        if (const auto* signature = node.spaceSignature()) {
            dim = std::max(dim, signature->topological_dimension);
        }
        for (const auto& child : node.childrenShared()) {
            if (child) {
                self(self, *child);
            }
        }
    };
    measure(measure, *expr.node());

    // @p arguments: the argument nodes of the innermost body being walked,
    // visited already as the children of its call.
    const auto walk = [&](const auto& self, const forms::FormExprNode& node, const forms::FormExprNode* law_call,
                          std::span<const forms::FormExpr> arguments) -> void {
        for (const auto& argument : arguments) {
            if (argument.node() == &node) {
                return;
            }
        }
        visit(node, law_call);
        for (const auto& child : node.childrenShared()) {
            if (child) {
                self(self, *child, law_call, arguments);
            }
        }
        if (node.type() != forms::FormExprType::Constitutive || node.constitutiveModel() == nullptr) {
            return;
        }
        const auto* inlinable = node.constitutiveModel()->inlinable();
        if (inlinable == nullptr || inlinable->stateAccess() != forms::MaterialStateAccess::None || dim == 0) {
            return;
        }
        std::vector<forms::FormExpr> inputs;
        for (const auto& child : node.childrenShared()) {
            inputs.emplace_back(child);
        }
        forms::InlinableConstitutiveContext context;
        context.dim = dim;
        const auto expansion = inlinable->inlineExpand(inputs, context);
        for (const auto& output : expansion.outputs) {
            if (output.isValid()) {
                self(self, *output.node(), &node, std::span<const forms::FormExpr>(inputs));
            }
        }
    };
    walk(walk, *expr.node(), nullptr, std::span<const forms::FormExpr>{});
}

namespace {

/// The walk of requireFieldNotReadTransitively: each auxiliary input is
/// followed once (an input met again while it is being followed is a cycle),
/// each model value and each output symbol once.
class FieldReadAudit {
public:
    using Kind = forms::FormExprType;
    using ModelValue = FESystem::AuxiliaryModelValueKind;

    FieldReadAudit(const FESystem& system, const forms::FormExpr& carrier_test, FieldId field,
                   const forms::FormExprNode* exempt_node, const FieldReadAuditTexts& texts, std::string_view subject)
        : system_(system), inputs_(system.auxiliaryInputRegistryIfPresent()), carrier_test_(carrier_test),
          field_(field), exempt_node_(exempt_node), texts_(texts), prefix_(texts.prefix + std::string(subject)) {}

    void check(const forms::FormExpr& expression, std::string_view source = {}, bool input_producer = false)
    {
        forEachNodeThroughLawBodies(expression, [&](const auto& node, const auto*) {
            const auto slot = node.slotIndex();
            const auto symbol = node.symbolName();
            switch (node.type()) {
            case Kind::AuxiliaryInputSymbol:
            case Kind::AuxiliaryInputRef: {
                const auto name = node.type() == Kind::AuxiliaryInputSymbol ? symbol
                    : (slot && inputs_ ? inputs_->inputNameAtSlot(*slot) : std::nullopt);
                checkInput(name.value_or(""));
                break;
            }
            case Kind::AuxiliaryOutputSymbol:
            case Kind::AuxiliaryOutputRef:
                requireSystemBinding(input_producer, source);
                checkOutput(symbol, slot);
                break;
            case Kind::AuxiliaryStateSymbol:
            case Kind::AuxiliaryStateRef: {
                requireSystemBinding(input_producer, source);
                if (symbol) {
                    checkModel(*symbol, ModelValue::State);
                    break;
                }
                const auto& states = system_.auxiliaryStateReferences();
                if (!slot || *slot >= states.size())
                    throw std::invalid_argument(prefix_ + " has an unresolved auxiliary state slot");
                const auto& state = states[*slot];
                checkModel(state.instance_name + "/" + state.state_name, ModelValue::State);
                break;
            }
            case Kind::BoundaryFunctionalSymbol:
            case Kind::BoundaryIntegralRef:
                requireSystemBinding(input_producer, source);
                break;
            case Kind::StateField:
            case Kind::DiscreteField:
                if (&node != exempt_node_)
                    checkField(node.fieldId().value_or(INVALID_FIELD_ID), source);
                break;
            default:
                break;
            }
        });
    }

private:
    void checkField(FieldId field, std::string_view source) const
    {
        if (!system_.hasField(field))
            throw std::invalid_argument(prefix_ + " requires bound FE field reads");
        if (field == field_) {
            const auto dependency = source.empty() ? std::string{} : " through " + std::string(source);
            throw std::invalid_argument(prefix_ + texts_.field_read + dependency + texts_.field_read_reason);
        }
    }

    void requireSystemBinding(bool input_producer, std::string_view source) const
    {
        if (input_producer)
            throw std::invalid_argument(prefix_ + " has an unresolved producer dependency in " +
                                        std::string(source));
    }

    void checkInput(std::string_view name)
    {
        if (name.empty() || !inputs_ || !inputs_->hasInput(name))
            throw std::invalid_argument(prefix_ + " has an unresolved auxiliary input '" +
                                        std::string(name.empty() ? "<slot>" : name) + "'");
        const auto [entry, added] = input_visits_.try_emplace(std::string(name), Visit::Active);
        if (!added) {
            if (entry->second == Visit::Active)
                throw std::invalid_argument(prefix_ + " has a cyclic auxiliary input '" + std::string(name) +
                                            "'");
            return;
        }
        const auto source = "auxiliary input '" + std::string(name) + "'";
        if (const auto* producer = inputs_->producerExpression(name)) {
            // A scalar law body with no space terminal needs the carrier's dimension.
            check(*producer * carrier_test_, source, true);
        } else if (!inputs_->isDirectUserData(name)) {
            throw std::invalid_argument(prefix_ + texts_.independence + source);
        }
        entry->second = Visit::Checked;
    }

    void checkOutput(std::optional<std::string_view> name, std::optional<std::uint32_t> slot)
    {
        const auto id = name ? system_.auxiliaryOutputIdOf(*name)
                             : slot.value_or(std::numeric_limits<std::uint32_t>::max());
        // A bound reference stores the stable output id, not a position in
        // the runtime output buffer.
        const auto* output = system_.auxiliaryOutputDescriptor(id);
        if (!output)
            throw std::invalid_argument(prefix_ + " has an unresolved auxiliary output '" +
                                        std::string(name.value_or("<slot>")) + "'");
        checkModel(output->instance_name + "/" + output->output_name, ModelValue::Output);
        // Only output symbols are substituted by name in an installed
        // residual; a coefficient can also read the same output by its id.
        if (name && checked_output_symbols_.emplace(*name).second) {
            if (const auto lowered = system_.loweredAuxiliaryOutputExpr(*name))
                check(*lowered * carrier_test_, "auxiliary output '" + std::string(*name) + "'");
        }
    }

    void checkModel(std::string_view qualified_name, ModelValue kind)
    {
        if (!checked_models_.emplace(kind, qualified_name).second)
            return;
        const auto source = (kind == ModelValue::Output ? "auxiliary output '" : "auxiliary state '") +
                            std::string(qualified_name) + "'";
        FESystem::AuxiliaryModelDependencies dependencies;
        try {
            dependencies = system_.auxiliaryModelDependencies(qualified_name, kind);
        } catch (const std::invalid_argument& error) {
            throw std::invalid_argument(prefix_ + texts_.independence + source + " (" + error.what() + ")");
        }
        for (const auto dependency : dependencies.current_fields)
            checkField(dependency, source);
        for (const auto& input : dependencies.inputs)
            checkInput(input);
        for (const auto& expression : dependencies.coupled_expressions)
            check(expression * carrier_test_, source);
    }

    enum class Visit { Active, Checked };
    const FESystem& system_;
    const AuxiliaryInputRegistry* inputs_;
    const forms::FormExpr& carrier_test_;
    FieldId field_;
    const forms::FormExprNode* exempt_node_;
    const FieldReadAuditTexts& texts_;
    /// texts.prefix followed by the subject: the start of every refusal.
    const std::string prefix_;
    std::map<std::string, Visit> input_visits_;
    std::set<std::pair<ModelValue, std::string>> checked_models_;
    std::set<std::string> checked_output_symbols_;
};

} // namespace

void requireFieldNotReadTransitively(const FESystem& system,
                                     const forms::FormExpr& expression,
                                     const forms::FormExpr& carrier_test,
                                     FieldId field,
                                     const forms::FormExprNode* exempt_node,
                                     const FieldReadAuditTexts& texts,
                                     std::string_view subject)
{
    FieldReadAudit(system, carrier_test, field, exempt_node, texts, subject).check(expression);
}

namespace {

forms::FormExprNode::SpaceSignature signatureFromSpace(const spaces::FunctionSpace& space)
{
    forms::FormExprNode::SpaceSignature sig;
    sig.space_type = space.space_type();
    sig.field_type = space.field_type();
    sig.continuity = space.continuity();
    sig.value_dimension = space.value_dimension();
    sig.topological_dimension = space.topological_dimension();
    sig.polynomial_order = space.polynomial_order();
    sig.element_type = space.element_type();
    return sig;
}

bool signaturesMatch(const forms::FormExprNode::SpaceSignature& a,
                     const forms::FormExprNode::SpaceSignature& b) noexcept
{
    return a.space_type == b.space_type &&
           a.field_type == b.field_type &&
           a.continuity == b.continuity &&
           a.value_dimension == b.value_dimension &&
           a.topological_dimension == b.topological_dimension &&
           a.polynomial_order == b.polynomial_order &&
           a.element_type == b.element_type;
}

struct DomainDispatch {
    bool has_cell{false};
    bool has_interior{false};
    bool has_interface{false};
    std::vector<int> boundary_markers{};
    struct InteriorFaceRegion {
        int marker{-1};
        std::optional<forms::CutVolumeSide> side{};
    };
    std::vector<InteriorFaceRegion> interior_regions{};
    std::vector<int> interface_markers{};
    struct CutVolumeRegion {
        int marker{-1};
        forms::CutVolumeSide side{forms::CutVolumeSide::Negative};
    };
    std::vector<CutVolumeRegion> cut_volume_regions{};
};

[[nodiscard]] std::vector<ExteriorBoundaryMeasurePolicy>
makeFormBoundExteriorBoundaryMeasurePolicies(
    const OperatorTag& op,
    const forms::MixedFormIR& mixed_ir);

[[nodiscard]] bool formBlockDiagnosticsEnabled() noexcept
{
    static const bool enabled = [] {
        const char* env = environment::value("SVMP_FE_FORM_BLOCK_DIAGNOSTICS");
        if (env == nullptr) {
            return false;
        }
        std::string value(env);
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return !(value == "0" || value == "false" || value == "off" || value == "no");
    }();
    return enabled;
}

[[nodiscard]] std::string fieldDiagnosticLabel(const FESystem& system, FieldId field)
{
    if (field == INVALID_FIELD_ID) {
        return "invalid";
    }
    const auto& rec = system.fieldRecord(field);
    return std::to_string(field) + ":" + rec.name;
}

[[nodiscard]] std::string fieldSetDiagnosticLabel(
    const FESystem& system,
    const std::unordered_set<FieldId>& fields)
{
    std::vector<FieldId> sorted(fields.begin(), fields.end());
    std::sort(sorted.begin(), sorted.end());
    std::ostringstream oss;
    for (std::size_t i = 0; i < sorted.size(); ++i) {
        if (i > 0u) {
            oss << ",";
        }
        oss << fieldDiagnosticLabel(system, sorted[i]);
    }
    return oss.str();
}

template <typename T>
[[nodiscard]] std::string joinedMarkers(const std::vector<T>& markers)
{
    if (markers.empty()) {
        return "none";
    }
    std::ostringstream oss;
    for (std::size_t i = 0; i < markers.size(); ++i) {
        if (i > 0u) {
            oss << "|";
        }
        oss << markers[i];
    }
    return oss.str();
}

[[nodiscard]] const char* sideLabel(forms::CutVolumeSide side) noexcept
{
    return side == forms::CutVolumeSide::Negative ? "negative" : "positive";
}

[[nodiscard]] std::string interiorRegionLabel(
    const std::vector<DomainDispatch::InteriorFaceRegion>& regions)
{
    if (regions.empty()) {
        return "none";
    }
    std::ostringstream oss;
    for (std::size_t i = 0; i < regions.size(); ++i) {
        if (i > 0u) {
            oss << "|";
        }
        oss << regions[i].marker << ":";
        if (regions[i].side.has_value()) {
            oss << sideLabel(*regions[i].side);
        } else {
            oss << "unspecified";
        }
    }
    return oss.str();
}

[[nodiscard]] std::string cutVolumeRegionLabel(
    const std::vector<DomainDispatch::CutVolumeRegion>& regions)
{
    if (regions.empty()) {
        return "none";
    }
    std::ostringstream oss;
    for (std::size_t i = 0; i < regions.size(); ++i) {
        if (i > 0u) {
            oss << "|";
        }
        oss << regions[i].marker << ":" << sideLabel(regions[i].side);
    }
    return oss.str();
}

[[nodiscard]] const char* outputLabel(forms::NonlinearKernelOutput output) noexcept
{
    switch (output) {
        case forms::NonlinearKernelOutput::Both:
            return "both";
        case forms::NonlinearKernelOutput::MatrixOnly:
            return "matrix_only";
        case forms::NonlinearKernelOutput::VectorOnly:
            return "vector_only";
    }
    return "unknown";
}

void logMixedRowDiagnostic(const OperatorTag& op,
                           const FESystem& system,
                           std::size_t row,
                           FieldId test_field,
                           FieldId active_trial,
                           const std::unordered_set<FieldId>& state_fields)
{
    if (!formBlockDiagnosticsEnabled()) {
        return;
    }
    std::ostringstream oss;
    oss << "FormsInstaller: coupled row diagnostic=form_block_dependencies"
        << " op='" << op << "'"
        << " row=" << row
        << " test_field='" << fieldDiagnosticLabel(system, test_field) << "'"
        << " state_fields='" << fieldSetDiagnosticLabel(system, state_fields) << "'"
        << " active_trial='" << fieldDiagnosticLabel(system, active_trial) << "'";
    FE_LOG_INFO(oss.str());
}

void logMixedBlockDiagnostic(const OperatorTag& op,
                             const FESystem& system,
                             std::size_t row,
                             std::size_t col,
                             FieldId test_field,
                             FieldId trial_field,
                             FieldId active_trial,
                             const DomainDispatch& dispatch,
                             forms::NonlinearKernelOutput output,
                             bool symbolic_primary,
                             bool tangent_kernel_ready,
                             bool tangent_plan_ready,
                             bool monolithic_cell_candidate)
{
    if (!formBlockDiagnosticsEnabled()) {
        return;
    }
    std::ostringstream oss;
    oss << "FormsInstaller: coupled block diagnostic=form_block_install"
        << " op='" << op << "'"
        << " row=" << row
        << " col=" << col
        << " test_field='" << fieldDiagnosticLabel(system, test_field) << "'"
        << " trial_field='" << fieldDiagnosticLabel(system, trial_field) << "'"
        << " active_trial='" << fieldDiagnosticLabel(system, active_trial) << "'"
        << " owns_row_vector=" << (trial_field == active_trial ? 1 : 0)
        << " output=" << outputLabel(output)
        << " cell=" << (dispatch.has_cell ? 1 : 0)
        << " boundary_markers='" << joinedMarkers(dispatch.boundary_markers) << "'"
        << " interior=" << (dispatch.has_interior ? 1 : 0)
        << " interior_regions='" << interiorRegionLabel(dispatch.interior_regions) << "'"
        << " interface=" << (dispatch.has_interface ? 1 : 0)
        << " interface_markers='" << joinedMarkers(dispatch.interface_markers) << "'"
        << " cut_volume_regions='" << cutVolumeRegionLabel(dispatch.cut_volume_regions) << "'"
        << " symbolic_primary=" << (symbolic_primary ? 1 : 0)
        << " tangent_kernel=" << (tangent_kernel_ready ? 1 : 0)
        << " tangent_plan=" << (tangent_plan_ready ? 1 : 0)
        << " monolithic_cell_candidate=" << (monolithic_cell_candidate ? 1 : 0);
    FE_LOG_INFO(oss.str());
}

void logMixedPlanDiagnostic(const OperatorTag& op,
                            const MixedKernelPlan& plan,
                            bool use_mixed_block_cell_kernel,
                            std::size_t monolithic_cell_blocks,
                            std::size_t mixed_block_cell_specs,
                            const std::string& monolithic_disable_reason)
{
    if (!formBlockDiagnosticsEnabled()) {
        return;
    }
    std::ostringstream oss;
    oss << "FormsInstaller: coupled plan diagnostic=form_mixed_plan"
        << " op='" << op << "'"
        << " semantic='" << plan.describe() << "'"
        << " monolithic_enabled=" << (plan.monolithic_cell_enabled ? 1 : 0)
        << " mixed_block_cell=" << (use_mixed_block_cell_kernel ? 1 : 0)
        << " plan_blocks=" << plan.blocks.size()
        << " monolithic_cell_blocks=" << monolithic_cell_blocks
        << " mixed_block_cell_specs=" << mixed_block_cell_specs;
    if (!monolithic_disable_reason.empty()) {
        oss << " disable_reason='" << monolithic_disable_reason << "'";
    }
    FE_LOG_INFO(oss.str());
}

[[nodiscard]] geometry::CutIntegrationSide toGeometrySide(forms::CutVolumeSide side) noexcept
{
    return side == forms::CutVolumeSide::Negative
               ? geometry::CutIntegrationSide::Negative
               : geometry::CutIntegrationSide::Positive;
}

[[nodiscard]] forms::CutVolumeSide toFormsSide(geometry::CutIntegrationSide side) noexcept
{
    return side == geometry::CutIntegrationSide::Positive
               ? forms::CutVolumeSide::Positive
               : forms::CutVolumeSide::Negative;
}

DomainDispatch analyzeDispatch(const forms::FormIR& ir)
{
    DomainDispatch out;
    out.has_cell = ir.hasCellTerms();
    out.has_interior = ir.hasInteriorFaceTerms();
    out.has_interface = ir.hasInterfaceFaceTerms();

    if (!ir.hasBoundaryTerms()) {
        out.boundary_markers.clear();
    } else {
        bool has_all_markers = false;
        std::vector<int> markers;
        for (const auto& term : ir.terms()) {
            if (term.domain != forms::IntegralDomain::Boundary) continue;
            if (term.boundary_marker < 0) {
                has_all_markers = true;
                break;
            }
            markers.push_back(term.boundary_marker);
        }

        if (has_all_markers) {
            out.boundary_markers = {-1};
        } else {
            std::sort(markers.begin(), markers.end());
            markers.erase(std::unique(markers.begin(), markers.end()), markers.end());
            out.boundary_markers = std::move(markers);
        }
    }

    if (!ir.hasInteriorFaceTerms()) {
        out.interior_regions.clear();
    } else {
        std::vector<DomainDispatch::InteriorFaceRegion> regions;
        for (const auto& term : ir.terms()) {
            if (term.domain != forms::IntegralDomain::InteriorFace) continue;
            regions.push_back(DomainDispatch::InteriorFaceRegion{
                term.interface_marker, term.interior_facet_side});
        }
        std::sort(regions.begin(),
                  regions.end(),
                  [](const auto& a, const auto& b) {
                      if (a.marker != b.marker) {
                          return a.marker < b.marker;
                      }
                      return a.side < b.side;
                  });
        regions.erase(
            std::unique(regions.begin(),
                        regions.end(),
                        [](const auto& a, const auto& b) {
                            return a.marker == b.marker && a.side == b.side;
                        }),
            regions.end());
        out.interior_regions = std::move(regions);
    }

    if (!ir.hasInterfaceFaceTerms()) {
        out.interface_markers.clear();
    } else {
        bool has_all_markers = false;
        std::vector<int> markers;
        for (const auto& term : ir.terms()) {
            if (term.domain != forms::IntegralDomain::InterfaceFace) continue;
            if (term.interface_marker < 0) {
                has_all_markers = true;
                break;
            }
            markers.push_back(term.interface_marker);
        }

        if (has_all_markers) {
            out.interface_markers = {-1};
        } else {
            std::sort(markers.begin(), markers.end());
            markers.erase(std::unique(markers.begin(), markers.end()), markers.end());
            out.interface_markers = std::move(markers);
        }
    }

    if (!ir.hasCutVolumeTerms()) {
        out.cut_volume_regions.clear();
    } else {
        std::vector<DomainDispatch::CutVolumeRegion> regions;
        for (const auto& term : ir.terms()) {
            if (term.domain != forms::IntegralDomain::CutVolume) continue;
            regions.push_back(DomainDispatch::CutVolumeRegion{
                term.interface_marker,
                term.cut_volume_side});
        }
        std::sort(regions.begin(),
                  regions.end(),
                  [](const auto& a, const auto& b) {
                      if (a.marker != b.marker) {
                          return a.marker < b.marker;
                      }
                      return static_cast<std::uint8_t>(a.side) <
                             static_cast<std::uint8_t>(b.side);
                  });
        regions.erase(
            std::unique(regions.begin(),
                        regions.end(),
                        [](const auto& a, const auto& b) {
                            return a.marker == b.marker && a.side == b.side;
                        }),
            regions.end());
        out.cut_volume_regions = std::move(regions);
    }

    return out;
}

void registerKernel(
    FESystem& system,
    const OperatorTag& op,
    FieldId test_field,
    FieldId trial_field,
    const DomainDispatch& dispatch,
    const KernelPtr& kernel,
    std::string source_component_tag = {})
{
    if (dispatch.has_cell) {
        system.addCellKernel(op, test_field, trial_field, kernel);
    }
    for (int marker : dispatch.boundary_markers) {
        system.addBoundaryKernel(op, marker, test_field, trial_field, kernel);
    }
    if (dispatch.has_interior && dispatch.interior_regions.empty()) {
        system.addInteriorFaceKernel(op, test_field, trial_field, kernel);
    }
    for (const auto& region : dispatch.interior_regions) {
        if (region.side.has_value()) {
            system.addInteriorFaceKernel(op,
                                         region.marker,
                                         toGeometrySide(*region.side),
                                         test_field,
                                         trial_field,
                                         kernel);
        } else {
            system.addInteriorFaceKernel(
                op, region.marker, test_field, trial_field, kernel);
        }
    }
    for (int marker : dispatch.interface_markers) {
        system.addInterfaceFaceKernel(op, marker, test_field, trial_field, kernel);
    }
    for (const auto& region : dispatch.cut_volume_regions) {
        system.addCutVolumeKernel(
            op,
            region.marker,
            toGeometrySide(region.side),
            test_field,
            trial_field,
            kernel,
            source_component_tag);
    }
}

void registerKernelDomains(
    FESystem& system,
    const OperatorTag& op,
    FieldId test_field,
    FieldId trial_field,
    const DomainDispatch& dispatch,
    const KernelPtr& kernel,
    bool include_cell,
    std::string source_component_tag = {})
{
    if (include_cell && dispatch.has_cell) {
        system.addCellKernel(op, test_field, trial_field, kernel);
    }
    for (int marker : dispatch.boundary_markers) {
        system.addBoundaryKernel(op, marker, test_field, trial_field, kernel);
    }
    if (dispatch.has_interior && dispatch.interior_regions.empty()) {
        system.addInteriorFaceKernel(op, test_field, trial_field, kernel);
    }
    for (const auto& region : dispatch.interior_regions) {
        if (region.side.has_value()) {
            system.addInteriorFaceKernel(op,
                                         region.marker,
                                         toGeometrySide(*region.side),
                                         test_field,
                                         trial_field,
                                         kernel);
        } else {
            system.addInteriorFaceKernel(
                op, region.marker, test_field, trial_field, kernel);
        }
    }
    for (int marker : dispatch.interface_markers) {
        system.addInterfaceFaceKernel(op, marker, test_field, trial_field, kernel);
    }
    for (const auto& region : dispatch.cut_volume_regions) {
        system.addCutVolumeKernel(
            op,
            region.marker,
            toGeometrySide(region.side),
            test_field,
            trial_field,
            kernel,
            source_component_tag);
    }
}

// The degree of the default cell rule of a space's element.
[[nodiscard]] int elementRuleOrder(const spaces::FunctionSpace& space)
{
    const auto rule = space.element().quadrature();
    return rule ? rule->order() : 0;
}

// The space whose element gives the cell rule of a coupled install: that of
// its field with the highest-degree element rule, then the highest
// polynomial order (a global field has no element).  The kernels of its
// other rows take that rule, so that all its blocks are integrated alike,
// whichever path assembles them and whichever field is listed first: the
// coupling blocks of a Taylor-Hood pair are then opposite transposes, and a
// lowest-order H(div) block is not integrated with a piecewise-constant
// field's rule.  Rows with a rule of that degree keep their own rule.
std::shared_ptr<const spaces::FunctionSpace> coupledInstallRuleSpace(
    const FESystem& system,
    std::span<const FieldId> test_fields,
    std::span<const FieldId> trial_fields)
{
    std::shared_ptr<const spaces::FunctionSpace> rule_space;
    const auto consider = [&](FieldId field) {
        const auto& record = system.fieldRecord(field);
        if (record.scope == FieldScope::Global || !record.space) {
            return;
        }
        if (!rule_space) {
            rule_space = record.space;
            return;
        }
        const int order = elementRuleOrder(*record.space);
        const int chosen_order = elementRuleOrder(*rule_space);
        if (order > chosen_order ||
            (order == chosen_order &&
             record.space->polynomial_order() > rule_space->polynomial_order())) {
            rule_space = record.space;
        }
    };
    for (const auto field : test_fields) {
        consider(field);
    }
    for (const auto field : trial_fields) {
        consider(field);
    }
    return rule_space;
}

void applyCoupledInstallRuleSpace(
    const FESystem& system,
    FieldId test_field,
    const KernelPtr& kernel,
    const std::shared_ptr<const spaces::FunctionSpace>& rule_space,
    int minimum_order)
{
    if (!kernel) return;
    kernel->setMinimumCellQuadratureOrder(minimum_order);
    if (!rule_space) {
        return;
    }
    const auto& record = system.fieldRecord(test_field);
    if (record.scope == FieldScope::Global || !record.space ||
        record.space == rule_space ||
        (elementRuleOrder(*record.space) == elementRuleOrder(*rule_space) &&
         record.space->polynomial_order() >= rule_space->polynomial_order())) {
        return;
    }
    kernel->setCellRuleSpace(rule_space);
    if (core::kernelTraceEnabled(core::KernelTraceChannel::Selection)) {
        std::ostringstream oss;
        oss << "coupled install: the cell rule of test field '" << record.name << "' (order "
            << record.space->polynomial_order() << ") is that of order "
            << rule_space->polynomial_order() << ", kernel '" << kernel->name() << "'";
        core::kernelTraceLog(core::KernelTraceChannel::Selection, oss.str());
    }
}

[[nodiscard]] bool dispatchHasAnyTerm(const DomainDispatch& dispatch) noexcept
{
    return dispatch.has_cell || dispatch.has_interior || dispatch.has_interface ||
           !dispatch.boundary_markers.empty() || !dispatch.interior_regions.empty() ||
           !dispatch.interface_markers.empty() ||
           !dispatch.cut_volume_regions.empty();
}

KernelPtr maybeWrapForJIT(KernelPtr kernel, const FormInstallOptions& options)
{
    if (!kernel || !options.compiler_options.jit.enable) {
        return kernel;
    }
    return std::make_shared<forms::jit::JITKernelWrapper>(std::move(kernel), options.compiler_options.jit);
}

[[nodiscard]] const char* geometryTangentPathName(forms::GeometryTangentPath path) noexcept
{
    switch (path) {
        case forms::GeometryTangentPath::Auto:
            return "Auto";
        case forms::GeometryTangentPath::ADReference:
            return "ADReference";
        case forms::GeometryTangentPath::SymbolicRequired:
            return "SymbolicRequired";
        case forms::GeometryTangentPath::SymbolicWithADCheck:
            return "SymbolicWithADCheck";
    }
    return "Unknown";
}

[[nodiscard]] const char* geometrySensitivityModeName(forms::GeometrySensitivityMode mode) noexcept
{
    switch (mode) {
        case forms::GeometrySensitivityMode::GeometryConstant:
            return "GeometryConstant";
        case forms::GeometrySensitivityMode::MeshMotionUnknowns:
            return "MeshMotionUnknowns";
        case forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns:
            return "LevelSetCutDomainUnknowns";
    }
    return "Unknown";
}

[[nodiscard]] std::string dispatchDomainSummary(const DomainDispatch& dispatch)
{
    std::ostringstream oss;
    bool first = true;
    const auto append = [&](std::string_view name) {
        if (!first) {
            oss << ",";
        }
        first = false;
        oss << name;
    };
    if (dispatch.has_cell) {
        append("cell");
    }
    if (!dispatch.boundary_markers.empty()) {
        append("boundary");
    }
    if (dispatch.has_interior) {
        append("interior-face");
    }
    if (dispatch.has_interface || !dispatch.interface_markers.empty()) {
        append("interface-face");
    }
    if (!dispatch.cut_volume_regions.empty()) {
        append("cut-volume");
    }
    if (first) {
        oss << "none";
    }
    return oss.str();
}

void traceTangentSelection(std::string_view installer,
                           FieldId test_field,
                           FieldId trial_field,
                           const DomainDispatch& dispatch,
                           const FormInstallOptions& options,
                           bool symbolic_primary,
                           bool ad_check)
{
    if (!core::kernelTraceEnabled(core::KernelTraceChannel::Selection)) {
        return;
    }
    const auto& compiler = options.compiler_options;
    std::ostringstream oss;
    oss << installer
        << ": moving-mesh tangent path=" << geometryTangentPathName(compiler.geometry_tangent_path)
        << " mode=" << geometrySensitivityModeName(compiler.geometry_sensitivity.mode)
        << " selected=" << (symbolic_primary ? "symbolic" : "ad-reference");
    if (symbolic_primary && compiler.jit.enable) {
        oss << "+llvm-jit";
    }
    if (ad_check) {
        oss << "+ad-check";
    }
    oss << " test_field=" << test_field
        << " trial_field=" << trial_field
        << " domains=" << dispatchDomainSummary(dispatch);
    if (compiler.geometry_sensitivity.mesh_motion_field != INVALID_FIELD_ID) {
        oss << " mesh_motion_field=" << compiler.geometry_sensitivity.mesh_motion_field;
    }
    core::kernelTraceLog(core::KernelTraceChannel::Selection, oss.str());
}

[[nodiscard]] std::vector<assembly::FieldRequirement> mergeFieldRequirements(
    const std::vector<assembly::FieldRequirement>& primary,
    const std::vector<assembly::FieldRequirement>& reference)
{
    std::vector<FieldId> order;
    std::unordered_map<FieldId, assembly::RequiredData> by_field;
    const auto add = [&](const assembly::FieldRequirement& req) {
        if (!by_field.contains(req.field)) {
            order.push_back(req.field);
            by_field.emplace(req.field, req.required);
        } else {
            by_field[req.field] |= req.required;
        }
    };
    for (const auto& req : primary) {
        add(req);
    }
    for (const auto& req : reference) {
        add(req);
    }

    std::vector<assembly::FieldRequirement> out;
    out.reserve(order.size());
    for (const auto field : order) {
        out.push_back(assembly::FieldRequirement{.field = field, .required = by_field[field]});
    }
    return out;
}

class SymbolicADReferenceCheckKernel final : public assembly::AssemblyKernel {
public:
    SymbolicADReferenceCheckKernel(KernelPtr primary,
                                   KernelPtr reference,
                                   std::string label)
        : primary_(std::move(primary))
        , reference_(std::move(reference))
        , label_(std::move(label))
    {
        FE_CHECK_NOT_NULL(primary_.get(), "SymbolicADReferenceCheckKernel: primary kernel");
        FE_CHECK_NOT_NULL(reference_.get(), "SymbolicADReferenceCheckKernel: AD reference kernel");
    }

    [[nodiscard]] assembly::RequiredData getRequiredData() const override
    {
        return primary_->getRequiredData() | reference_->getRequiredData();
    }

    [[nodiscard]] std::vector<assembly::FieldRequirement> fieldRequirements() const override
    {
        return mergeFieldRequirements(primary_->fieldRequirements(), reference_->fieldRequirements());
    }

    [[nodiscard]] assembly::MaterialStateSpec materialStateSpec() const noexcept override
    {
        const auto primary = primary_->materialStateSpec();
        const auto reference = reference_->materialStateSpec();
        if (primary.bytes_per_qpt == 0) {
            return reference;
        }
        return primary;
    }

    [[nodiscard]] std::vector<params::Spec> parameterSpecs() const override
    {
        return primary_->parameterSpecs();
    }

    [[nodiscard]] std::vector<analysis::ContributionDescriptor> analysisContributions() const override
    {
        return primary_->analysisContributions();
    }

    void resolveParameterSlots(
        const std::function<std::optional<std::uint32_t>(std::string_view)>& slot_of_real_param) override
    {
        primary_->resolveParameterSlots(slot_of_real_param);
        reference_->resolveParameterSlots(slot_of_real_param);
    }

    void resolveInlinableConstitutives() override
    {
        primary_->resolveInlinableConstitutives();
        reference_->resolveInlinableConstitutives();
    }

    [[nodiscard]] bool hasCell() const noexcept override { return primary_->hasCell(); }
    [[nodiscard]] bool hasBoundaryFace() const noexcept override { return primary_->hasBoundaryFace(); }
    [[nodiscard]] bool hasInteriorFace() const noexcept override { return primary_->hasInteriorFace(); }
    [[nodiscard]] bool hasInterfaceFace() const noexcept override { return primary_->hasInterfaceFace(); }
    [[nodiscard]] bool requiresTwoSidedInterfaceFace() const noexcept override
    {
        return primary_->requiresTwoSidedInterfaceFace();
    }
    [[nodiscard]] assembly::RequiredData cutDomainRequiredData(int marker, geometry::CutIntegrationSide side) const override
    {
        return primary_->cutDomainRequiredData(marker, side) | reference_->cutDomainRequiredData(marker, side);
    }

    [[nodiscard]] bool differentiatesCutDomain(FieldId field, int marker, geometry::CutIntegrationSide side) const noexcept override
    {
        return primary_->differentiatesCutDomain(field, marker, side);
    }

    [[nodiscard]] bool requiresTwoSidedInterfaceFaceOnMarker(int interface_marker) const noexcept override
    {
        return primary_->requiresTwoSidedInterfaceFaceOnMarker(interface_marker);
    }
    [[nodiscard]] bool hasSingleSidedInterfaceFace() const noexcept override
    {
        return primary_->hasSingleSidedInterfaceFace();
    }
    [[nodiscard]] assembly::InterfaceEvaluationSide interfaceEvaluationSide() const noexcept override
    {
        return primary_->interfaceEvaluationSide();
    }
    [[nodiscard]] bool supportsCellBatch() const noexcept override { return false; }

    void computeCell(const assembly::AssemblyContext& ctx,
                     assembly::KernelOutput& output) override
    {
        primary_->computeCell(ctx, output);
        auto reference = referenceOutputFor(output);
        reference_->computeCell(ctx, reference);
        compareOutput(output, reference, "cell", -1, "local");
    }

    void computeCellBatch(std::span<const assembly::AssemblyContext* const> contexts,
                          std::span<assembly::KernelOutput> outputs) override
    {
        const std::size_t n = std::min(contexts.size(), outputs.size());
        for (std::size_t idx = 0; idx < n; ++idx) {
            if (contexts[idx] == nullptr) {
                continue;
            }
            computeCell(*contexts[idx], outputs[idx]);
        }
    }

    void computeBoundaryFace(const assembly::AssemblyContext& ctx,
                             int boundary_marker,
                             assembly::KernelOutput& output) override
    {
        primary_->computeBoundaryFace(ctx, boundary_marker, output);
        auto reference = referenceOutputFor(output);
        reference_->computeBoundaryFace(ctx, boundary_marker, reference);
        compareOutput(output, reference, "boundary-face", boundary_marker, "local");
    }

    void computeInteriorFace(const assembly::AssemblyContext& ctx_minus,
                             const assembly::AssemblyContext& ctx_plus,
                             assembly::KernelOutput& output_minus,
                             assembly::KernelOutput& output_plus,
                             assembly::KernelOutput& coupling_minus_plus,
                             assembly::KernelOutput& coupling_plus_minus) override
    {
        primary_->computeInteriorFace(ctx_minus,
                                      ctx_plus,
                                      output_minus,
                                      output_plus,
                                      coupling_minus_plus,
                                      coupling_plus_minus);
        auto ref_minus = referenceOutputFor(output_minus);
        auto ref_plus = referenceOutputFor(output_plus);
        auto ref_mp = referenceOutputFor(coupling_minus_plus);
        auto ref_pm = referenceOutputFor(coupling_plus_minus);
        reference_->computeInteriorFace(ctx_minus, ctx_plus, ref_minus, ref_plus, ref_mp, ref_pm);
        compareOutput(output_minus, ref_minus, "interior-face", -1, "minus-minus");
        compareOutput(output_plus, ref_plus, "interior-face", -1, "plus-plus");
        compareOutput(coupling_minus_plus, ref_mp, "interior-face", -1, "minus-plus");
        compareOutput(coupling_plus_minus, ref_pm, "interior-face", -1, "plus-minus");
    }

    void computeInterfaceFace(const assembly::AssemblyContext& ctx_minus,
                              const assembly::AssemblyContext& ctx_plus,
                              int interface_marker,
                              assembly::KernelOutput& output_minus,
                              assembly::KernelOutput& output_plus,
                              assembly::KernelOutput& coupling_minus_plus,
                              assembly::KernelOutput& coupling_plus_minus) override
    {
        primary_->computeInterfaceFace(ctx_minus,
                                       ctx_plus,
                                       interface_marker,
                                       output_minus,
                                       output_plus,
                                       coupling_minus_plus,
                                       coupling_plus_minus);
        auto ref_minus = referenceOutputFor(output_minus);
        auto ref_plus = referenceOutputFor(output_plus);
        auto ref_mp = referenceOutputFor(coupling_minus_plus);
        auto ref_pm = referenceOutputFor(coupling_plus_minus);
        reference_->computeInterfaceFace(ctx_minus,
                                         ctx_plus,
                                         interface_marker,
                                         ref_minus,
                                         ref_plus,
                                         ref_mp,
                                         ref_pm);
        compareOutput(output_minus, ref_minus, "interface-face", interface_marker, "minus-minus");
        compareOutput(output_plus, ref_plus, "interface-face", interface_marker, "plus-plus");
        compareOutput(coupling_minus_plus, ref_mp, "interface-face", interface_marker, "minus-plus");
        compareOutput(coupling_plus_minus, ref_pm, "interface-face", interface_marker, "plus-minus");
    }

    [[nodiscard]] std::string name() const override
    {
        return "Forms::SymbolicADReferenceCheckKernel(" + primary_->name() + ")";
    }

    [[nodiscard]] assembly::SemanticKernelKind semanticKernelKind() const noexcept override
    {
        return primary_->semanticKernelKind();
    }

    [[nodiscard]] int maxTemporalDerivativeOrder() const noexcept override
    {
        return primary_->maxTemporalDerivativeOrder();
    }

    [[nodiscard]] bool hasExplicitTimeDependency() const noexcept override
    {
        return primary_->hasExplicitTimeDependency();
    }

    [[nodiscard]] bool hasStateIndependentMatrix() const noexcept override
    {
        return primary_->hasStateIndependentMatrix();
    }

    [[nodiscard]] bool isSymmetric() const noexcept override { return primary_->isSymmetric(); }
    [[nodiscard]] bool isMatrixOnly() const noexcept override { return primary_->isMatrixOnly(); }
    [[nodiscard]] bool isVectorOnly() const noexcept override { return primary_->isVectorOnly(); }

private:
    [[nodiscard]] static assembly::KernelOutput referenceOutputFor(const assembly::KernelOutput& primary)
    {
        assembly::KernelOutput reference;
        reference.has_matrix = primary.has_matrix;
        reference.has_vector = primary.has_vector;
        return reference;
    }

    [[noreturn]] void throwMismatch(std::string_view domain,
                                    int marker,
                                    std::string_view block,
                                    std::string_view entry_kind,
                                    std::size_t index,
                                    Real primary_value,
                                    Real reference_value) const
    {
        std::ostringstream oss;
        oss << label_ << ": symbolic moving-mesh tangent does not match AD reference"
            << " domain=" << domain;
        if (marker >= 0) {
            oss << " marker=" << marker;
        }
        oss << " block=" << block
            << " entry=" << entry_kind << "[" << index << "]"
            << " symbolic=" << primary_value
            << " ad=" << reference_value
            << " abs_diff=" << std::abs(primary_value - reference_value);
        FE_THROW(InvalidArgumentException, oss.str());
    }

    void throwShapeMismatch(std::string_view domain,
                            int marker,
                            std::string_view block,
                            const assembly::KernelOutput& primary,
                            const assembly::KernelOutput& reference) const
    {
        std::ostringstream oss;
        oss << label_ << ": symbolic moving-mesh tangent output shape does not match AD reference"
            << " domain=" << domain;
        if (marker >= 0) {
            oss << " marker=" << marker;
        }
        oss << " block=" << block
            << " symbolic(has_matrix=" << primary.has_matrix
            << ", has_vector=" << primary.has_vector
            << ", n_test=" << primary.n_test_dofs
            << ", n_trial=" << primary.n_trial_dofs
            << ", matrix_size=" << primary.local_matrix.size()
            << ", vector_size=" << primary.local_vector.size()
            << ") ad(has_matrix=" << reference.has_matrix
            << ", has_vector=" << reference.has_vector
            << ", n_test=" << reference.n_test_dofs
            << ", n_trial=" << reference.n_trial_dofs
            << ", matrix_size=" << reference.local_matrix.size()
            << ", vector_size=" << reference.local_vector.size()
            << ")";
        FE_THROW(InvalidArgumentException, oss.str());
    }

    void compareValue(Real primary,
                      Real reference,
                      std::string_view domain,
                      int marker,
                      std::string_view block,
                      std::string_view entry_kind,
                      std::size_t index) const
    {
        const Real diff = std::abs(primary - reference);
        const Real scale = std::max({Real(1.0), std::abs(primary), std::abs(reference)});
        if (diff > kAbsTolerance && diff > kRelTolerance * scale) {
            throwMismatch(domain, marker, block, entry_kind, index, primary, reference);
        }
    }

    void compareOutput(const assembly::KernelOutput& primary,
                       const assembly::KernelOutput& reference,
                       std::string_view domain,
                       int marker,
                       std::string_view block) const
    {
        if (primary.has_matrix != reference.has_matrix ||
            primary.has_vector != reference.has_vector ||
            primary.n_test_dofs != reference.n_test_dofs ||
            primary.n_trial_dofs != reference.n_trial_dofs ||
            primary.local_matrix.size() != reference.local_matrix.size() ||
            primary.local_vector.size() != reference.local_vector.size()) {
            throwShapeMismatch(domain, marker, block, primary, reference);
        }

        if (primary.has_matrix) {
            for (std::size_t idx = 0; idx < primary.local_matrix.size(); ++idx) {
                compareValue(primary.local_matrix[idx],
                             reference.local_matrix[idx],
                             domain,
                             marker,
                             block,
                             "matrix",
                             idx);
            }
        }
        if (primary.has_vector) {
            for (std::size_t idx = 0; idx < primary.local_vector.size(); ++idx) {
                compareValue(primary.local_vector[idx],
                             reference.local_vector[idx],
                             domain,
                             marker,
                             block,
                             "vector",
                             idx);
            }
        }
    }

    static constexpr Real kAbsTolerance = 1.0e-8;
    static constexpr Real kRelTolerance = 1.0e-8;

    KernelPtr primary_{};
    KernelPtr reference_{};
    std::string label_{};
};

[[nodiscard]] bool wantsSymbolicTangent(const forms::SymbolicOptions& options) noexcept
{
    switch (options.geometry_tangent_path) {
        case forms::GeometryTangentPath::ADReference:
            return false;
        case forms::GeometryTangentPath::SymbolicRequired:
        case forms::GeometryTangentPath::SymbolicWithADCheck:
            return true;
        case forms::GeometryTangentPath::Auto:
            return options.use_symbolic_tangent;
    }
    return options.use_symbolic_tangent;
}

[[nodiscard]] bool wantsADReferenceCheck(const forms::SymbolicOptions& options) noexcept
{
    return options.geometry_tangent_path == forms::GeometryTangentPath::SymbolicWithADCheck;
}

KernelPtr maybeWrapForADReferenceCheck(KernelPtr primary,
                                       const forms::FormIR& residual_ir,
                                       forms::NonlinearKernelOutput output,
                                       const FormInstallOptions& options,
                                       std::string label)
{
    if (!primary || !wantsADReferenceCheck(options.compiler_options)) {
        return primary;
    }
    auto reference =
        std::make_shared<forms::NonlinearFormKernel>(residual_ir.clone(), options.ad_mode, output);
    return std::make_shared<SymbolicADReferenceCheckKernel>(
        std::move(primary), std::move(reference), std::move(label));
}

[[nodiscard]] bool mustUseSymbolicGeometryTangent(const forms::SymbolicOptions& options) noexcept
{
    const bool active_geometry_sensitivity =
        options.geometry_sensitivity.mode == forms::GeometrySensitivityMode::MeshMotionUnknowns ||
        options.geometry_sensitivity.mode == forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
    return active_geometry_sensitivity &&
           (options.geometry_tangent_path == forms::GeometryTangentPath::SymbolicRequired ||
            options.geometry_tangent_path == forms::GeometryTangentPath::SymbolicWithADCheck);
}

[[nodiscard]] bool hasLevelSetCutDomainSensitivity(
    const forms::GeometrySensitivityOptions& options) noexcept
{
    return options.mode == forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns &&
           !options.level_set_cut_domains.empty();
}

void populateLevelSetCutDomainSpaces(forms::GeometrySensitivityOptions& options,
                                     const FESystem& system)
{
    if (!hasLevelSetCutDomainSensitivity(options)) {
        return;
    }
    for (auto& domain : options.level_set_cut_domains) {
        if (domain.level_set_field == INVALID_FIELD_ID) {
            continue;
        }
        const auto& rec = system.fieldRecord(domain.level_set_field);
        FE_CHECK_NOT_NULL(rec.space.get(),
                          "installCoupledResidual: level-set cut-domain field space");
        const auto expected = signatureFromSpace(*rec.space);
        if (domain.level_set_space.has_value()) {
            FE_THROW_IF(
                !signaturesMatch(*domain.level_set_space, expected),
                InvalidArgumentException,
                "installCoupledResidual: level-set cut-domain field '" +
                    rec.name +
                    "' sensitivity space does not match the registered field space");
        } else {
            domain.level_set_space = expected;
        }
    }
}

// The interface part of a level-set shape tangent is registered here, and only
// here, on the markers of its cut domains, merged with the form's own interface
// markers: FESystem::addCellKernel registers only the cell part of a kernel,
// also when the install's cells are restricted to a side of a cut.
void addLevelSetShapeTangentInterfaceDispatch(
    DomainDispatch& dispatch,
    const forms::GeometrySensitivityOptions& options)
{
    if (!hasLevelSetCutDomainSensitivity(options)) {
        return;
    }
    if (std::find(dispatch.interface_markers.begin(),
                  dispatch.interface_markers.end(),
                  -1) != dispatch.interface_markers.end()) {
        return;
    }

    std::vector<int> markers = dispatch.interface_markers;
    for (const auto& domain : options.level_set_cut_domains) {
        if (domain.interface_marker >= 0) {
            markers.push_back(domain.interface_marker);
        }
    }
    if (markers.empty()) {
        return;
    }

    std::sort(markers.begin(), markers.end());
    markers.erase(std::unique(markers.begin(), markers.end()), markers.end());
    dispatch.has_interface = true;
    dispatch.interface_markers = std::move(markers);
}

[[nodiscard]] forms::SymbolicOptions withLevelSetCutDomainSensitivity(
    forms::SymbolicOptions options,
    const FESystem& system)
{
    std::vector<forms::LevelSetCutDomainSensitivity> domains;
    for (const auto& restriction : system.formInstallCellDomainRestrictions()) {
        if (!restriction.enable_level_set_shape_tangent ||
            restriction.level_set_field == INVALID_FIELD_ID ||
            restriction.interface_marker < 0 ||
            restriction.side == geometry::CutIntegrationSide::Interface) {
            continue;
        }
        if (!system.fieldParticipatesInUnknownVector(restriction.level_set_field)) {
            continue;
        }
        domains.push_back(forms::LevelSetCutDomainSensitivity{
            .level_set_field = restriction.level_set_field,
            .interface_marker = restriction.interface_marker,
            .side = toFormsSide(restriction.side)});
    }
    if (domains.empty() && !hasLevelSetCutDomainSensitivity(options.geometry_sensitivity)) {
        return options;
    }

    if (!domains.empty()) {
        FE_THROW_IF(
            options.geometry_sensitivity.mode ==
                forms::GeometrySensitivityMode::MeshMotionUnknowns,
            InvalidArgumentException,
            "installCoupledResidual: cannot combine MeshMotionUnknowns geometry sensitivity "
            "with equation-level level-set cut-domain shape sensitivity in the same form");

        options.geometry_sensitivity.mode =
            forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns;
        auto& target_domains = options.geometry_sensitivity.level_set_cut_domains;
        for (const auto& domain : domains) {
            const auto exists =
                std::any_of(target_domains.begin(),
                            target_domains.end(),
                            [&](const forms::LevelSetCutDomainSensitivity& current) {
                                return current.level_set_field == domain.level_set_field &&
                                       current.interface_marker == domain.interface_marker &&
                                       current.side == domain.side;
                            });
            if (!exists) {
                target_domains.push_back(domain);
            }
        }
    }
    populateLevelSetCutDomainSpaces(options.geometry_sensitivity, system);
    if (options.geometry_tangent_path == forms::GeometryTangentPath::Auto) {
        options.use_symbolic_tangent = true;
    }
    return options;
}

std::unordered_set<FieldId> gatherStateFields(const forms::FormExprNode& node)
{
    std::unordered_set<FieldId> out;
    const auto visit = [&](const auto& self, const forms::FormExprNode& n) -> void {
        if (n.type() == forms::FormExprType::StateField) {
            const auto fid = n.fieldId();
            FE_THROW_IF(!fid || *fid == CURRENT_SOLUTION_FIELD_ID, InvalidArgumentException,
                        "installCoupledResidual: encountered StateField with CURRENT_SOLUTION_FIELD_ID sentinel "
                        "(coupled residuals must use explicit named field IDs)");
            out.insert(*fid);
        }
        for (const auto& child : n.childrenShared()) {
            if (child) self(self, *child);
        }
    };
    visit(visit, node);
    return out;
}

[[nodiscard]] bool completeShapeDerivative(const forms::GeometrySensitivityOptions& options) noexcept
{
    return options.mode == forms::GeometrySensitivityMode::MeshMotionUnknowns &&
           options.shape_derivative == forms::ShapeDerivative::Complete;
}

/// Whether @p node holds an integral with a spatial measure (every integral
/// but the point mass dGlobal), whose integrand moves with a complete shape
/// derivative.
[[nodiscard]] bool containsSpatialIntegral(const forms::FormExprNode& node)
{
    switch (node.type()) {
        case forms::FormExprType::CellIntegral:
        case forms::FormExprType::BoundaryIntegral:
        case forms::FormExprType::InteriorFaceIntegral:
        case forms::FormExprType::InterfaceIntegral:
        case forms::FormExprType::CutVolumeIntegral:
            return true;
        case forms::FormExprType::GlobalIntegral:
            return false;
        default:
            break;
    }
    for (const auto& child : node.childrenShared()) {
        if (child && containsSpatialIntegral(*child)) {
            return true;
        }
    }
    return false;
}

/// Whether the geometry of @p node varies with the mesh displacement under
/// @p options: a frame-explicit terminal, or with a complete shape derivative
/// any spatial integral.
[[nodiscard]] bool variesWithMeshGeometry(const forms::FormExprNode& node,
                                          const forms::GeometrySensitivityOptions& options);

bool containsGeometrySensitivityTerminal(const forms::FormExprNode& node)
{
    switch (node.type()) {
        case forms::FormExprType::CurrentCoordinate:
        case forms::FormExprType::CurrentJacobian:
        case forms::FormExprType::CurrentJacobianDeterminant:
        case forms::FormExprType::CurrentNormal:
        case forms::FormExprType::CurrentMeasure:
        case forms::FormExprType::SurfaceJacobian:
        case forms::FormExprType::MeshVelocity:
        case forms::FormExprType::GeometryTrialVectorVariation:
        case forms::FormExprType::GeometryTrialJacobianVariation:
        case forms::FormExprType::MeshVelocityVariation:
        case forms::FormExprType::CurrentMeasureVariation:
        case forms::FormExprType::CurrentNormalVariation:
        case forms::FormExprType::SurfaceJacobianVariation:
        case forms::FormExprType::CellDiameterVariation:
        case forms::FormExprType::CellVolumeVariation:
        case forms::FormExprType::FacetAreaVariation:
            return true;
        default:
            break;
    }
    for (const auto& child : node.childrenShared()) {
        if (child && containsGeometrySensitivityTerminal(*child)) {
            return true;
        }
    }
    return false;
}

bool variesWithMeshGeometry(const forms::FormExprNode& node,
                            const forms::GeometrySensitivityOptions& options)
{
    return completeShapeDerivative(options) ? containsSpatialIntegral(node)
                                            : containsGeometrySensitivityTerminal(node);
}

/// A complete shape derivative differentiates a smooth mesh deformation; a cut
/// classification that changes with the mesh (cut volumes, generated
/// interfaces and boundaries, cut-restricted cells) is a separate capability.
void refuseCompleteShapeDerivativeOnMovingCutTopology(std::string_view installer,
                                                      const FESystem& system,
                                                      const forms::FormExprNode& residual,
                                                      const forms::GeometrySensitivityOptions& options)
{
    if (!completeShapeDerivative(options)) {
        return;
    }
    const auto refuse = [&](const std::string& what) {
        throw InvalidArgumentException(
            std::string(installer) +
            ": complete shape derivatives across a moving cut topology are a separate capability; " + what +
            " (ShapeDerivative::Complete differentiates fitted moving domains only)");
    };
    if (!system.formInstallCellDomainRestrictions().empty()) {
        refuse("the install's cells are restricted to a side of a cut");
    }
    const auto visit = [&](const auto& self, const forms::FormExprNode& n) -> void {
        switch (n.type()) {
            case forms::FormExprType::CutVolumeIntegral:
                refuse("the residual integrates over a cut volume");
                break;
            case forms::FormExprType::BoundaryNormal:
                refuse("the residual reads the normal of a generated boundary rule");
                break;
            case forms::FormExprType::InteriorFaceIntegral:
                if (n.cutVolumeSide().has_value()) {
                    refuse("the residual integrates over cut-adjacent facets");
                }
                break;
            case forms::FormExprType::BoundaryIntegral:
            case forms::FormExprType::InterfaceIntegral: {
                const auto* exterior = n.exteriorBoundaryMeasure();
                if (exterior != nullptr && exterior->isGeneratedActiveSubset()) {
                    refuse("the residual integrates over a generated boundary subset");
                }
                if (n.type() == forms::FormExprType::InterfaceIntegral) {
                    const int marker = n.interfaceMarker().value_or(-1);
                    if (marker >= 0 && system.isGeneratedEmbeddedInterfaceMarkerRegistered(marker)) {
                        refuse("the residual integrates over the generated interface " + std::to_string(marker));
                    }
                }
                break;
            }
            default:
                break;
        }
        for (const auto& child : n.childrenShared()) {
            if (child) self(self, *child);
        }
    };
    visit(visit, residual);
}

/// A complete shape derivative is a symbolic tangent; the AD reference path
/// seeds only the frame-explicit terminals.  Its rules take x = X + d at
/// every point, which holds when the mesh displacement is no richer than the
/// geometry: the coordinate update moves the geometry nodes only.
void refuseUnsupportedCompleteShapeDerivative(std::string_view installer,
                                           const FESystem& system,
                                           const forms::SymbolicOptions& options)
{
    if (!completeShapeDerivative(options.geometry_sensitivity)) {
        return;
    }
    if (options.geometry_tangent_path == forms::GeometryTangentPath::ADReference ||
        options.geometry_tangent_path == forms::GeometryTangentPath::SymbolicWithADCheck) {
        throw InvalidArgumentException(
            std::string(installer) +
            ": the complete shape derivative is a symbolic tangent; the AD reference path (ADReference, "
            "SymbolicWithADCheck) differentiates the frame-explicit terminals only");
    }
    const auto mesh_field = options.geometry_sensitivity.mesh_motion_field;
    if (mesh_field == INVALID_FIELD_ID || !system.hasMeshAccess()) {
        return;
    }
    const auto& space = system.fieldRecord(mesh_field).space;
    const auto& mesh = system.meshAccess();
    int geometry_order = 1;
    for (GlobalIndex cell = 0; cell < mesh.numCells(); ++cell) {
        geometry_order = std::max(geometry_order, mesh.getCellGeometryOrder(cell));
    }
    if (space != nullptr && space->polynomial_order() > geometry_order) {
        throw InvalidArgumentException(
            std::string(installer) +
            ": the complete shape derivative needs a mesh displacement no richer than the geometry (order " +
            std::to_string(space->polynomial_order()) + " on a geometry of order " + std::to_string(geometry_order) +
            "); the coordinate update moves the geometry nodes only");
    }
}

void validateGeometrySensitivityField(const FESystem& system,
                                      const forms::GeometrySensitivityOptions& options)
{
    if (options.mode == forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns) {
        FE_THROW_IF(options.level_set_cut_domains.empty(), InvalidArgumentException,
                    "installCoupledResidual: LevelSetCutDomainUnknowns geometry sensitivity requires "
                    "at least one cut-domain record");
        for (const auto& domain : options.level_set_cut_domains) {
            FE_THROW_IF(domain.level_set_field == INVALID_FIELD_ID,
                        InvalidArgumentException,
                        "installCoupledResidual: level-set cut-domain geometry sensitivity requires "
                        "a level-set field");
            const auto& rec = system.fieldRecord(domain.level_set_field);
            FE_CHECK_NOT_NULL(rec.space.get(),
                              "installCoupledResidual: level-set cut-domain field space");
            FE_THROW_IF(rec.components != 1 || rec.space->value_dimension() != 1,
                        InvalidArgumentException,
                        "installCoupledResidual: level-set cut-domain field '" +
                            rec.name + "' must be scalar-valued");
            FE_THROW_IF(!system.fieldParticipatesInUnknownVector(domain.level_set_field),
                        InvalidArgumentException,
                        "installCoupledResidual: level-set cut-domain field '" +
                            rec.name + "' must be an unknown field for geometry sensitivity");
            FE_THROW_IF(domain.interface_marker < 0, InvalidArgumentException,
                        "installCoupledResidual: level-set cut-domain geometry sensitivity "
                        "requires a resolved interface marker");
            if (domain.level_set_space.has_value()) {
                const auto expected = signatureFromSpace(*rec.space);
                FE_THROW_IF(!signaturesMatch(*domain.level_set_space, expected),
                            InvalidArgumentException,
                            "installCoupledResidual: level-set cut-domain field '" +
                                rec.name +
                                "' sensitivity space does not match the registered field space");
            }
        }
        return;
    }
    if (options.mode != forms::GeometrySensitivityMode::MeshMotionUnknowns) {
        return;
    }
    FE_THROW_IF(options.mesh_motion_field == INVALID_FIELD_ID, InvalidArgumentException,
                "installCoupledResidual: MeshMotionUnknowns geometry sensitivity requires "
                "GeometrySensitivityOptions::mesh_motion_field");
    const auto& rec = system.fieldRecord(options.mesh_motion_field);
    FE_CHECK_NOT_NULL(rec.space.get(),
                      "installCoupledResidual: geometry-sensitivity mesh-motion field space");
    FE_THROW_IF(rec.space->field_type() != FieldType::Vector, InvalidArgumentException,
                "installCoupledResidual: geometry-sensitivity mesh-motion field '" +
                    rec.name + "' must be vector-valued");
    const auto bound = system.meshMotionField(MeshMotionFieldRole::Displacement);
    FE_THROW_IF(!bound.has_value() || *bound != options.mesh_motion_field,
                InvalidArgumentException,
                "installCoupledResidual: geometry sensitivity requested for field '" +
                    rec.name +
                    "' but that field is not bound as the system mesh-displacement unknown");
}

void validateLevelSetCutDomainTrialFields(std::string_view installer,
                                          std::span<const FieldId> trial_fields,
                                          const forms::GeometrySensitivityOptions& options)
{
    if (!hasLevelSetCutDomainSensitivity(options)) {
        return;
    }

    for (const auto& domain : options.level_set_cut_domains) {
        const FieldId phi_field = domain.level_set_field;
        if (phi_field == INVALID_FIELD_ID) {
            continue;
        }
        if (std::find(trial_fields.begin(), trial_fields.end(), phi_field) !=
            trial_fields.end()) {
            continue;
        }
        throw InvalidArgumentException(
            std::string(installer) +
            ": level-set cut-domain geometry sensitivity requires level-set field " +
            std::to_string(phi_field) +
            " to be present in the trial field list");
    }
}

void validateMovingGeometryTangentPath(std::string_view installer,
                                       std::span<const FieldId> trial_fields,
                                       const forms::FormExprNode* root,
                                       const forms::SymbolicOptions& options)
{
    const auto& geometry_sensitivity = options.geometry_sensitivity;
    if (geometry_sensitivity.mode != forms::GeometrySensitivityMode::MeshMotionUnknowns ||
        root == nullptr ||
        !variesWithMeshGeometry(*root, geometry_sensitivity)) {
        return;
    }

    const FieldId mesh_field = geometry_sensitivity.mesh_motion_field;
    if (mesh_field == INVALID_FIELD_ID) {
        return;
    }

    if (std::find(trial_fields.begin(), trial_fields.end(), mesh_field) !=
        trial_fields.end()) {
        return;
    }

    throw InvalidArgumentException(
        std::string(installer) +
        ": moving-geometry tangent path is incomplete for MeshMotionUnknowns; "
        "the residual uses current-geometry terminals but mesh-motion field " +
        std::to_string(mesh_field) +
        " is not an active or extra trial field. Include the mesh-displacement "
        "field in the formulation field list or FormInstallOptions::extra_trial_fields.");
}

[[nodiscard]] std::unordered_set<FieldId> gatherResidualDependencies(
    const forms::FormExprNode& node,
    const forms::GeometrySensitivityOptions& geometry_sensitivity)
{
    auto out = gatherStateFields(node);
    if (geometry_sensitivity.mode == forms::GeometrySensitivityMode::MeshMotionUnknowns &&
        variesWithMeshGeometry(node, geometry_sensitivity)) {
        FE_THROW_IF(geometry_sensitivity.mesh_motion_field == INVALID_FIELD_ID,
                    InvalidArgumentException,
                    "installCoupledResidual: monolithic geometry sensitivity requested "
                    "without a mesh-motion field");
        out.insert(geometry_sensitivity.mesh_motion_field);
    }
    if (hasLevelSetCutDomainSensitivity(geometry_sensitivity)) {
        for (const auto& domain : geometry_sensitivity.level_set_cut_domains) {
            FE_THROW_IF(domain.level_set_field == INVALID_FIELD_ID,
                        InvalidArgumentException,
                        "installCoupledResidual: level-set cut-domain geometry sensitivity requested "
                        "without a level-set field");
            out.insert(domain.level_set_field);
        }
    }
    return out;
}

[[nodiscard]] forms::SymbolicOptions compilerOptionsForTrial(
    forms::SymbolicOptions options,
    FieldId trial_field)
{
    if (mustUseSymbolicGeometryTangent(options)) {
        options.use_symbolic_tangent = true;
    }
    if (options.geometry_tangent_path == forms::GeometryTangentPath::ADReference) {
        options.use_symbolic_tangent = false;
    }

    const auto mesh_field = options.geometry_sensitivity.mesh_motion_field;
    if (options.geometry_sensitivity.mode == forms::GeometrySensitivityMode::MeshMotionUnknowns &&
        mesh_field != INVALID_FIELD_ID &&
        trial_field != mesh_field) {
        options.geometry_sensitivity.mode = forms::GeometrySensitivityMode::GeometryConstant;
        options.geometry_sensitivity.shape_derivative = forms::ShapeDerivative::FrameExplicit;
    }
    if (completeShapeDerivative(options.geometry_sensitivity)) {
        // The complete shape derivative is a symbolic tangent.
        options.use_symbolic_tangent = true;
    }
    if (options.geometry_sensitivity.mode ==
        forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns) {
        auto& domains = options.geometry_sensitivity.level_set_cut_domains;
        domains.erase(
            std::remove_if(domains.begin(),
                           domains.end(),
                           [&](const forms::LevelSetCutDomainSensitivity& domain) {
                               return domain.level_set_field != trial_field;
                           }),
            domains.end());
        if (domains.empty()) {
            options.geometry_sensitivity.mode =
                forms::GeometrySensitivityMode::GeometryConstant;
        } else {
            options.use_symbolic_tangent = true;
        }
    }
    return options;
}

[[nodiscard]] forms::FormExpr testProbeMatchingExpr(const forms::FormExpr& expr,
                                                    const FieldRecord& rec)
{
    FE_CHECK_NOT_NULL(rec.space.get(), "installCoupledResidual: test field space");
    FE_THROW_IF(!expr.isValid() || expr.node() == nullptr, InvalidArgumentException,
                "installCoupledResidual: cannot synthesize geometry-sensitivity probe "
                "without a residual expression");

    std::optional<std::string> test_name;
    std::optional<FieldId> bound_field;
    const auto find_test = [&](const auto& self, const forms::FormExprNode& n) -> void {
        if (test_name.has_value()) {
            return;
        }
        if (n.type() == forms::FormExprType::TestFunction) {
            test_name = n.toString();
            bound_field = n.fieldId();
            return;
        }
        for (const auto& child : n.childrenShared()) {
            if (child) {
                self(self, *child);
                if (test_name.has_value()) {
                    return;
                }
            }
        }
    };
    find_test(find_test, *expr.node());

    FE_THROW_IF(!test_name.has_value(), InvalidArgumentException,
                "installCoupledResidual: cannot synthesize geometry-sensitivity probe "
                "for an expression without a TestFunction");

    forms::FormExpr test;
    if (bound_field.has_value()) {
        test = forms::FormExpr::testFunction(*bound_field, *rec.space, *test_name);
    } else {
        test = forms::FormExpr::testFunction(*rec.space, *test_name);
    }
    if (rec.space->field_type() == FieldType::Vector) {
        return forms::inner(test, test);
    }
    return test;
}

[[nodiscard]] forms::FormExpr trialProbeForField(const FieldRecord& rec)
{
    FE_CHECK_NOT_NULL(rec.space.get(), "installCoupledResidual: trial field space");
    auto trial = forms::FormExpr::trialFunction(*rec.space, rec.name);
    if (rec.space->field_type() == FieldType::Vector) {
        return forms::inner(trial, trial);
    }
    return trial;
}

[[nodiscard]] forms::FormExpr ensureGeometrySensitivityTrialDependency(
    const forms::FormExpr& expr,
    const FESystem& system,
    FieldId test_field,
    FieldId trial_field,
    const forms::SymbolicOptions& compiler_options)
{
    if (expr.hasTrial() ||
        (compiler_options.geometry_sensitivity.mode !=
             forms::GeometrySensitivityMode::MeshMotionUnknowns &&
         compiler_options.geometry_sensitivity.mode !=
             forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns)) {
        return expr;
    }
    if (!expr.isValid() || expr.node() == nullptr) {
        return expr;
    }
    const bool needs_mesh_probe =
        compiler_options.geometry_sensitivity.mode ==
            forms::GeometrySensitivityMode::MeshMotionUnknowns &&
        variesWithMeshGeometry(*expr.node(), compiler_options.geometry_sensitivity);
    const bool needs_level_set_probe =
        compiler_options.geometry_sensitivity.mode ==
            forms::GeometrySensitivityMode::LevelSetCutDomainUnknowns &&
        std::any_of(
            compiler_options.geometry_sensitivity.level_set_cut_domains.begin(),
            compiler_options.geometry_sensitivity.level_set_cut_domains.end(),
            [&](const forms::LevelSetCutDomainSensitivity& domain) {
                return domain.level_set_field == trial_field;
            });
    if (!needs_mesh_probe && !needs_level_set_probe) {
        return expr;
    }

    const auto& test_rec = system.fieldRecord(test_field);
    const auto& trial_rec = system.fieldRecord(trial_field);
    const auto zero_probe =
        (forms::FormExpr::constant(0.0) *
         trialProbeForField(trial_rec) *
         testProbeMatchingExpr(expr, test_rec)).dx();
    return expr + zero_probe;
}

bool containsCoupledTerminals(const forms::FormExprNode& node)
{
    switch (node.type()) {
        case forms::FormExprType::BoundaryFunctionalSymbol:
        case forms::FormExprType::BoundaryIntegralSymbol:
        case forms::FormExprType::BoundaryIntegralRef:
        case forms::FormExprType::AuxiliaryStateSymbol:
        case forms::FormExprType::AuxiliaryStateRef:
            return true;
        default:
            break;
    }

    for (const auto& child : node.childrenShared()) {
        if (child && containsCoupledTerminals(*child)) {
            return true;
        }
    }
    return false;
}

void collectAuxiliaryOutputConsumerDomains(
    const forms::FormExprNode& node,
    std::unordered_map<std::string, std::vector<analysis::DomainKind>>& domains_by_output,
    std::optional<analysis::DomainKind> active_domain = std::nullopt)
{
    using FT = forms::FormExprType;

    auto record_domain = [&](std::string_view name, analysis::DomainKind domain) {
        auto& domains = domains_by_output[std::string(name)];
        if (std::find(domains.begin(), domains.end(), domain) == domains.end()) {
            domains.push_back(domain);
        }
    };

    std::optional<analysis::DomainKind> child_domain = active_domain;
    switch (node.type()) {
        case FT::CellIntegral:
            child_domain = analysis::DomainKind::Cell;
            break;
        case FT::BoundaryIntegral:
            child_domain = analysis::DomainKind::Boundary;
            break;
        case FT::InteriorFaceIntegral:
            child_domain = analysis::DomainKind::InteriorFace;
            break;
        case FT::InterfaceIntegral:
            if (const auto* measure =
                    node.exteriorBoundaryMeasure();
                measure != nullptr &&
                measure->isGeneratedActiveSubset()) {
                child_domain = analysis::DomainKind::Boundary;
            } else {
                child_domain =
                    analysis::DomainKind::InterfaceFace;
            }
            break;
        case FT::AuxiliaryOutputSymbol: {
            auto sym = node.symbolName();
            if (sym) {
                record_domain(*sym, child_domain.value_or(analysis::DomainKind::Cell));
            }
            break;
        }
        default:
            break;
    }

    for (const auto& child : node.childrenShared()) {
        if (child) {
            collectAuxiliaryOutputConsumerDomains(*child, domains_by_output, child_domain);
        }
    }
}

forms::FormExpr lowerStateFields(
    const forms::FormExpr& expr,
    FieldId active_trial_field,
    const FESystem& system)
{
    return expr.transformNodes([&](const forms::FormExprNode& n) -> std::optional<forms::FormExpr> {
        if (n.type() != forms::FormExprType::StateField) {
            return std::nullopt;
        }

        const auto fid = n.fieldId();
        FE_THROW_IF(!fid || *fid == CURRENT_SOLUTION_FIELD_ID, InvalidArgumentException,
                    "installCoupledResidual: StateField node has CURRENT_SOLUTION_FIELD_ID sentinel "
                    "(coupled residuals must use explicit named field IDs)");

        const auto& rec = system.fieldRecord(*fid);
        FE_CHECK_NOT_NULL(rec.space.get(), "installCoupledResidual: field space");

        const std::string sym = n.toString();
        if (*fid == active_trial_field) {
            return forms::FormExpr::trialFunction(*rec.space, sym);
        }
        return forms::FormExpr::discreteField(*fid, *rec.space, sym);
    });
}

[[nodiscard]] std::shared_ptr<MixedKernelPlan> makeMixedKernelPlan(const FormInstallOptions& options)
{
    auto plan = std::make_shared<MixedKernelPlan>();
    plan->jit_requested = options.compiler_options.jit.enable;
    plan->monolithic_cell_requested = options.compiler_options.jit.enable;
    return plan;
}

[[nodiscard]] bool containsGlobalIntegral(const forms::FormExprNode& node)
{
    if (node.type() == forms::FormExprType::GlobalIntegral) {
        return true;
    }
    for (const auto& child : node.childrenShared()) {
        if (child && containsGlobalIntegral(*child)) {
            return true;
        }
    }
    return false;
}

/// The terms of a global test function's row, split by measure.
struct GlobalRowTerms {
    forms::FormExpr measured{};        ///< terms with a spatial measure, or invalid
    forms::FormExpr point_integrand{}; ///< signed sum of the dGlobal integrands, or invalid
};

[[nodiscard]] GlobalRowTerms splitGlobalRowTerms(const forms::FormExpr& row,
                                                 const std::string& field_name)
{
    GlobalRowTerms out;
    const auto append = [](forms::FormExpr& sum, forms::FormExpr term, bool negated) {
        if (!sum.isValid()) {
            sum = negated ? -term : std::move(term);
        } else {
            sum = negated ? sum - term : sum + term;
        }
    };
    const auto visit = [&](const auto& self, const std::shared_ptr<forms::FormExprNode>& node,
                           bool negated) -> void {
        FE_CHECK_NOT_NULL(node.get(), "installFormulation: global row term");
        const auto kids = node->childrenShared();
        switch (node->type()) {
        case forms::FormExprType::Add:
        case forms::FormExprType::Subtract:
            if (kids.size() == 2u && kids[0] && kids[1]) {
                self(self, kids[0], negated);
                self(self, kids[1],
                     node->type() == forms::FormExprType::Subtract ? !negated : negated);
                return;
            }
            break;
        case forms::FormExprType::Negate:
            if (kids.size() == 1u && kids[0]) {
                self(self, kids[0], !negated);
                return;
            }
            break;
        case forms::FormExprType::GlobalIntegral:
            FE_THROW_IF(kids.size() != 1u || !kids[0], InvalidArgumentException,
                        "installFormulation: a dGlobal() term of the row of '" + field_name +
                            "' has no integrand");
            append(out.point_integrand, forms::FormExpr(kids[0]), negated);
            return;
        default:
            break;
        }
        FE_THROW_IF(containsGlobalIntegral(*node), InvalidArgumentException,
                    "installFormulation: a dGlobal() measure of the row of '" + field_name +
                        "' must be a term of the residual's sum, not inside '" + node->toString() + "'");
        append(out.measured, forms::FormExpr(node), negated);
    };
    visit(visit, row.nodeShared(), /*negated=*/false);
    return out;
}

void requireNoGlobalTestRow(const FESystem& system, FieldId test_field, std::string_view api)
{
    const auto& rec = system.fieldRecord(test_field);
    FE_THROW_IF(rec.scope == FieldScope::Global, NotImplementedException,
                std::string(api) + ": the row of the global field '" + rec.name +
                    "' is installed by installFormulation with the fields it constrains "
                    "(for example {u, lambda}), which adds its residual entry exactly");
}

void traceMixedKernelPlan(const char* prefix, const MixedKernelPlan& plan)
{
    if (!core::kernelTraceEnabled(core::KernelTraceChannel::Selection)) {
        return;
    }
    core::kernelTraceLog(
        core::KernelTraceChannel::Selection,
        std::string(prefix) + ": " + plan.describe());
}

/// The terms of @p expr's sum: its summands through +, - and unary minus.
[[nodiscard]] std::vector<std::shared_ptr<forms::FormExprNode>> additiveTerms(const forms::FormExpr& expr)
{
    std::vector<std::shared_ptr<forms::FormExprNode>> terms;
    const auto visit = [&](const auto& self, const std::shared_ptr<forms::FormExprNode>& node) -> void {
        if (!node) {
            return;
        }
        const auto type = node->type();
        if (type == forms::FormExprType::Add || type == forms::FormExprType::Subtract ||
            type == forms::FormExprType::Negate) {
            for (const auto& kid : node->childrenShared()) {
                self(self, kid);
            }
            return;
        }
        terms.push_back(node);
    };
    visit(visit, expr.nodeShared());
    return terms;
}

/**
 * @brief Refuses a residual that holds an unknown outside its trial fields
 *
 * A StateField is the unknown itself: its Jacobian columns are assembled
 * when its field is a trial field of the install (a field of the list, an
 * extra trial field or a geometry-sensitivity field).  Otherwise the
 * installer would evaluate it as data and drop those columns without a
 * word; the error names the first term that holds it.  A value
 * deliberately held fixed during the solve is data (frozen(),
 * FormExpr::discreteField), and StateFields of prescribed fields are data.
 * Checked for the installs that contribute to the problem analysis; a
 * measurement operator (a residual-work channel, a diagnostic) is assembled
 * for its vector, which drops no column.
 */
void requireUnknownsAreTrialFields(const FESystem& system,
                                   std::span<const FieldId> trial_fields,
                                   const forms::FormExpr& residual)
{
    for (const auto& term : additiveTerms(residual)) {
        forEachNodeThroughLawBodies(
            forms::FormExpr(term), [&](const forms::FormExprNode& n, const forms::FormExprNode* law_call) {
                if (n.type() != forms::FormExprType::StateField) {
                    return;
                }
                const auto fid = n.fieldId();
                if (!fid || *fid == CURRENT_SOLUTION_FIELD_ID || !system.fieldParticipatesInUnknownVector(*fid)) {
                    return;
                }
                if (law_call != nullptr) {
                    // An unknown read in a law body, not taken as an argument:
                    // installs see the call's arguments only, so the unknown
                    // would have no Jacobian columns and no value binding.
                    const auto* inlinable = law_call->constitutiveModel()->inlinable();
                    throw InvalidArgumentException(
                        "installFormulation: the law '" + std::string(inlinable->lawName()) + "' in the term '" +
                        term->toString() + "' reads the unknown '" + system.fieldRecord(*fid).name +
                        "' (StateField '" + n.toString() +
                        "') in its body; pass it to the law as an argument, or hold its value fixed as data "
                        "with frozen()");
                }
                if (std::find(trial_fields.begin(), trial_fields.end(), *fid) != trial_fields.end()) {
                    return;
                }
                const std::string remedy =
                    "which is not a trial field of the install, so its Jacobian columns would be "
                    "dropped; add the field to the field list or to "
                    "FormInstallOptions::extra_trial_fields, or hold its value fixed as data with "
                    "frozen()";
                throw InvalidArgumentException(
                    "installFormulation: the term '" + term->toString() + "' holds the unknown '" +
                    system.fieldRecord(*fid).name + "' (StateField '" + n.toString() + "'), " + remedy);
            });
    }
}

[[nodiscard]] bool readsTrialHistory(const forms::FormExprNode& node)
{
    switch (node.type()) {
    case forms::FormExprType::PreviousSolutionRef:
    case forms::FormExprType::HistoryWeightedSum:
    case forms::FormExprType::HistoryConvolution:
        return true;
    default:
        break;
    }
    for (const auto& child : node.childrenShared()) {
        if (child && readsTrialHistory(*child)) {
            return true;
        }
    }
    return false;
}

/**
 * @brief Refuses previousSolution(k) in a row that depends on another field
 *
 * previousSolution(k), historyWeightedSum and historyConvolution read the
 * history of the trial field of the block being assembled, so in a
 * multi-field install they are one field's history only in a row that
 * depends on no unknown but its own field.
 */
void requireOneFieldHistory(const FESystem& system,
                            FieldId test_field,
                            const forms::FormExpr& row,
                            const forms::GeometrySensitivityOptions& geometry_sensitivity)
{
    if (!row.isValid() || !readsTrialHistory(*row.node())) {
        return;
    }
    for (const auto& term : additiveTerms(row)) {
        if (!readsTrialHistory(*term)) {
            continue;
        }
        for (const auto field : gatherResidualDependencies(*row.node(), geometry_sensitivity)) {
            if (field == test_field) {
                continue;
            }
            throw InvalidArgumentException(
                "installFormulation: the term '" + term->toString() + "' of the row of '" +
                system.fieldRecord(test_field).name +
                "' reads previousSolution(k) (or a history sum), the history of the trial field of the "
                "block being assembled, but the row also depends on '" + system.fieldRecord(field).name +
                "', so it would read that field's history in its block; read one field's history in a row "
                "that depends on that field alone");
        }
    }
}

/// The rows of the test functions a subtree holds, ascending.
using TestRowsOf = std::function<std::vector<std::size_t>(const forms::FormExprNode&)>;

/**
 * @brief The part of @p term that holds the test function of @p row
 *
 * A residual is linear in its test functions, so a term that holds the test
 * functions of several rows, such as (A(v) + B(q)).dx() or a Nitsche coupling
 * inner(avg(sigma(u) n), jump(V)) over two fields, is the sum of its parts
 * with the other rows' test functions set to zero.  A subtree that holds only
 * the test function of @p row is kept as it is; a subtree that holds only
 * other rows' test functions is zero and drops out of the sums, products and
 * linear operators (derivatives, restrictions, jump, avg, components, tensor
 * parts, measures) above it.  A product, quotient or other function of the
 * test functions of two rows is not linear in them and is refused, naming the
 * term.  Returns an invalid FormExpr when the part is zero.
 */
[[nodiscard]] forms::FormExpr testRowPart(const std::shared_ptr<forms::FormExprNode>& node,
                                          std::size_t row,
                                          const TestRowsOf& rows_of,
                                          const forms::FormExpr& term)
{
    using FT = forms::FormExprType;
    const auto rows = rows_of(*node);
    if (rows.size() == 1u && rows.front() == row) {
        return forms::FormExpr(node);
    }
    if (std::find(rows.begin(), rows.end(), row) == rows.end()) {
        return {};
    }
    const auto refuse = [&](std::string_view why) {
        throw InvalidArgumentException(
            "installFormulation: cannot split the term '" + term.toString() +
            "' by test field: " + std::string(why) + " in '" + node->toString() +
            "' (a residual is linear in its test functions)");
    };
    const auto kids = node->childrenShared();
    const auto holds_test = [&](const std::shared_ptr<forms::FormExprNode>& kid) {
        return kid && !rows_of(*kid).empty();
    };
    // node with its children replaced (a zero child is the caller's case).
    const auto rebuilt = [&](const std::vector<std::pair<const forms::FormExprNode*, forms::FormExpr>>& parts) {
        return forms::FormExpr(node).transformNodes(
            [&](const forms::FormExprNode& n) -> std::optional<forms::FormExpr> {
                for (const auto& [kid, part] : parts) {
                    if (&n == kid) {
                        return part;
                    }
                }
                return std::nullopt;
            });
    };

    switch (node->type()) {
    case FT::Add:
    case FT::Subtract: {
        if (!holds_test(kids[0]) || !holds_test(kids[1])) {
            refuse("a summand holds no test function");
        }
        auto lhs = testRowPart(kids[0], row, rows_of, term);
        auto rhs = testRowPart(kids[1], row, rows_of, term);
        if (!rhs.isValid()) {
            return lhs;
        }
        if (!lhs.isValid()) {
            return node->type() == FT::Add ? rhs : -rhs;
        }
        return node->type() == FT::Add ? lhs + rhs : lhs - rhs;
    }
    case FT::Negate: {
        auto part = testRowPart(kids[0], row, rows_of, term);
        return part.isValid() ? -part : part;
    }
    case FT::Multiply:
    case FT::Divide:
    case FT::InnerProduct:
    case FT::DoubleContraction:
    case FT::OuterProduct:
    case FT::CrossProduct: {
        if (holds_test(kids[0]) && holds_test(kids[1])) {
            refuse("both factors of a product hold test functions");
        }
        if (node->type() == FT::Divide && holds_test(kids[1])) {
            refuse("a denominator holds a test function");
        }
        const auto& kid = holds_test(kids[0]) ? kids[0] : kids[1];
        auto part = testRowPart(kid, row, rows_of, term);
        return part.isValid() ? rebuilt({{kid.get(), part}}) : part;
    }
    case FT::Gradient:
    case FT::Divergence:
    case FT::Curl:
    case FT::Hessian:
    case FT::RestrictMinus:
    case FT::RestrictPlus:
    case FT::Jump:
    case FT::Average:
    case FT::Component:
    case FT::IndexedAccess:
    case FT::Transpose:
    case FT::Trace:
    case FT::Deviator:
    case FT::SymmetricPart:
    case FT::SkewPart:
    case FT::Pullback:
    case FT::Pushforward:
    case FT::CellIntegral:
    case FT::BoundaryIntegral:
    case FT::InteriorFaceIntegral:
    case FT::InterfaceIntegral:
    case FT::CutVolumeIntegral:
    case FT::GlobalIntegral: {
        auto part = testRowPart(kids[0], row, rows_of, term);
        return part.isValid() ? rebuilt({{kids[0].get(), part}}) : part;
    }
    case FT::AsVector:
    case FT::AsTensor: {
        std::vector<std::pair<const forms::FormExprNode*, forms::FormExpr>> parts;
        for (const auto& kid : kids) {
            if (holds_test(kid)) {
                auto part = testRowPart(kid, row, rows_of, term);
                parts.emplace_back(kid.get(), part.isValid() ? part : forms::FormExpr::constant(0.0));
            }
        }
        return rebuilt(parts);
    }
    default:
        refuse(node->type() == FT::Conditional ? "a conditional holds test functions"
                                               : "a nonlinear function of test functions");
    }
    return {};
}


} // namespace

KernelPtr installResidualForm(
    FESystem& system,
    const OperatorTag& op,
    FieldId test_field,
    FieldId trial_field,
    const forms::FormExpr& residual_form,
    const FormInstallOptions& options)
{
    requireNoGlobalTestRow(system, test_field, "installResidualForm");
    const auto& test_rec = system.fieldRecord(test_field);
    const auto& trial_rec = system.fieldRecord(trial_field);
    FE_CHECK_NOT_NULL(test_rec.space.get(), "installResidualForm: test field space");
    FE_CHECK_NOT_NULL(trial_rec.space.get(), "installResidualForm: trial field space");

    auto install_options = options;
    install_options.compiler_options =
        withLevelSetCutDomainSensitivity(options.compiler_options, system);

    validateGeometrySensitivityField(system, install_options.compiler_options.geometry_sensitivity);
    const FieldId single_trial_field[] = {trial_field};
    validateLevelSetCutDomainTrialFields(
        "installResidualForm",
        std::span<const FieldId>(single_trial_field, 1u),
        install_options.compiler_options.geometry_sensitivity);
    validateMovingGeometryTangentPath("installResidualForm",
                                      std::span<const FieldId>(single_trial_field, 1u),
                                      residual_form.node(),
                                      install_options.compiler_options);
    refuseUnsupportedCompleteShapeDerivative("installResidualForm", system, install_options.compiler_options);
    if (residual_form.node() != nullptr) {
        refuseCompleteShapeDerivativeOnMovingCutTopology("installResidualForm", system, *residual_form.node(),
                                                         install_options.compiler_options.geometry_sensitivity);
    }
    auto block_options = install_options;
    block_options.compiler_options =
        compilerOptionsForTrial(install_options.compiler_options, trial_field);
    const auto lowered = ensureGeometrySensitivityTrialDependency(residual_form,
                                                                  system,
                                                                  test_field,
                                                                  trial_field,
                                                                  block_options.compiler_options);

    forms::FormCompiler compiler(block_options.compiler_options);
    auto ir = compiler.compileResidual(lowered);

    FE_THROW_IF(!ir.testSpace().has_value(), InvalidArgumentException,
                "installResidualForm: compiled residual missing TestFunction space");
    FE_THROW_IF(!ir.trialSpace().has_value(), InvalidArgumentException,
                "installResidualForm: compiled residual missing TrialFunction space");

    const auto expected_test = signatureFromSpace(*test_rec.space);
    const auto expected_trial = signatureFromSpace(*trial_rec.space);
    FE_THROW_IF(!signaturesMatch(*ir.testSpace(), expected_test), InvalidArgumentException,
                "installResidualForm: TestFunction space does not match registered test_field space");
    FE_THROW_IF(!signaturesMatch(*ir.trialSpace(), expected_trial), InvalidArgumentException,
                "installResidualForm: TrialFunction space does not match registered trial_field space");

    auto dispatch = analyzeDispatch(ir);
    addLevelSetShapeTangentInterfaceDispatch(
        dispatch,
        block_options.compiler_options.geometry_sensitivity);
    FE_THROW_IF(!dispatchHasAnyTerm(dispatch),
                InvalidArgumentException,
                "installResidualForm: compiled residual has no integral terms");

    // Attempt an affine split R(u;v) = a(u,v) + L(v). If successful, install a LinearFormKernel
    // that assembles the Jacobian from `a` and the residual vector from `K*u + L`.
    std::string reason;
    const bool has_coupled_terminals =
        lowered.isValid() && lowered.node() != nullptr && containsCoupledTerminals(*lowered.node());
    const bool has_geometry_sensitivity = ir.geometrySensitivityActive();
    auto split = (has_coupled_terminals || has_geometry_sensitivity)
                     ? std::nullopt
                     : forms::trySplitAffineResidual(
                           lowered,
                           forms::AffineResidualOptions{.allow_time_derivatives = false, .allow_interior_face_terms = false},
                           &reason);

    KernelPtr kernel{};
    if (split.has_value()) {
        auto bilinear_ir = compiler.compileBilinear(split->bilinear);
        std::optional<forms::FormIR> linear_ir;
        if (split->linear.isValid()) {
            linear_ir = compiler.compileLinear(split->linear);
        }
        kernel = std::make_shared<forms::LinearFormKernel>(
            std::move(bilinear_ir),
            std::move(linear_ir),
            forms::LinearKernelOutput::Both);
    } else {
        (void)reason; // reserved for future diagnostics/telemetry
        constexpr auto output = forms::NonlinearKernelOutput::Both;
        const bool symbolic_primary = wantsSymbolicTangent(block_options.compiler_options);
        const bool ad_check = wantsADReferenceCheck(block_options.compiler_options);
        std::optional<forms::FormIR> ad_check_ir;
        if (symbolic_primary && ad_check) {
            ad_check_ir = ir.clone();
        }
        traceTangentSelection("installResidualForm",
                              test_field,
                              trial_field,
                              dispatch,
                              block_options,
                              symbolic_primary,
                              ad_check);
        if (symbolic_primary) {
            kernel = std::make_shared<forms::SymbolicNonlinearFormKernel>(std::move(ir), output);
        } else {
            kernel = std::make_shared<forms::NonlinearFormKernel>(std::move(ir), install_options.ad_mode);
        }
        kernel = maybeWrapForJIT(std::move(kernel), block_options);
        if (ad_check_ir.has_value()) {
            kernel = maybeWrapForADReferenceCheck(std::move(kernel),
                                                  *ad_check_ir,
                                                  output,
                                                  block_options,
                                                  "installResidualForm");
        }
    }

    if (split.has_value()) {
        kernel = maybeWrapForJIT(std::move(kernel), block_options);
    }
    kernel->setMinimumCellQuadratureOrder(block_options.minimum_cell_quadrature_order);
    registerKernel(
        system,
        op,
        test_field,
        trial_field,
        dispatch,
        kernel,
        block_options.source_component_tag);
    return kernel;
}

void installStrongDirichlet(FESystem& system, std::span<const forms::bc::StrongDirichlet> bcs)
{
    for (const auto& bc : bcs) {
        FE_THROW_IF(!bc.isValid(), InvalidArgumentException,
                    "installStrongDirichlet: invalid StrongDirichlet declaration");
        FE_THROW_IF(bc.value.hasTest() || bc.value.hasTrial(), InvalidArgumentException,
                    "installStrongDirichlet: StrongDirichlet value must not contain test/trial functions");
        // The declarations of the field with a higher precedence on other
        // markers (on a shared component) hold the degrees of freedom they share.
        std::vector<constraints::StrongDirichletConstraint::Yield> yields;
        for (const auto& other : bcs) {
            if (other.field == bc.field && other.precedence > bc.precedence &&
                other.boundary_marker != bc.boundary_marker &&
                (other.component == bc.component || other.component < 0 || bc.component < 0)) {
                yields.push_back({other.boundary_marker, other.component, other.active_boundary_marker});
            }
        }
        system.addSystemConstraint(std::make_unique<constraints::StrongDirichletConstraint>(
            bc.field, bc.boundary_marker, bc.value, bc.component, std::move(yields), bc.active_boundary_marker));
    }
}

KernelPtr installResidualForm(
    FESystem& system,
    const OperatorTag& op,
    FieldId test_field,
    FieldId trial_field,
    const forms::FormExpr& residual_form,
    std::span<const forms::bc::StrongDirichlet> bcs,
    const FormInstallOptions& options)
{
    auto kernel = installResidualForm(system, op, test_field, trial_field, residual_form, options);
    installStrongDirichlet(system, bcs);
    return kernel;
}

std::vector<std::vector<KernelPtr>> installResidualBlocks(
    FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> test_fields,
    std::span<const FieldId> trial_fields,
    const forms::BlockBilinearForm& blocks,
    const FormInstallOptions& options)
{
    FE_THROW_IF(test_fields.size() != blocks.numTestFields(), InvalidArgumentException,
                "installResidualBlocks: test_fields size does not match blocks.numTestFields()");
    FE_THROW_IF(trial_fields.size() != blocks.numTrialFields(), InvalidArgumentException,
                "installResidualBlocks: trial_fields size does not match blocks.numTrialFields()");

    auto install_options = options;
    install_options.compiler_options =
        withLevelSetCutDomainSensitivity(options.compiler_options, system);

    validateGeometrySensitivityField(system, install_options.compiler_options.geometry_sensitivity);
    validateLevelSetCutDomainTrialFields(
        "installResidualBlocks",
        trial_fields,
        install_options.compiler_options.geometry_sensitivity);

    std::vector<std::vector<KernelPtr>> kernels;
    kernels.resize(blocks.numTestFields());
    for (auto& row : kernels) {
        row.resize(blocks.numTrialFields());
    }

    for (std::size_t i = 0; i < blocks.numTestFields(); ++i) {
        for (std::size_t j = 0; j < blocks.numTrialFields(); ++j) {
            if (!blocks.hasBlock(i, j)) {
                continue;
            }

            auto block_options = install_options;
            block_options.compiler_options =
                compilerOptionsForTrial(install_options.compiler_options,
                                        trial_fields[j]);
            refuseUnsupportedCompleteShapeDerivative("installResidualBlocks", system, block_options.compiler_options);
            const auto lowered = ensureGeometrySensitivityTrialDependency(
                blocks.block(i, j),
                system,
                test_fields[i],
                trial_fields[j],
                block_options.compiler_options);

            forms::FormCompiler compiler(block_options.compiler_options);
            auto ir = compiler.compileResidual(lowered);
            auto dispatch = analyzeDispatch(ir);
            addLevelSetShapeTangentInterfaceDispatch(
                dispatch,
                block_options.compiler_options.geometry_sensitivity);
            FE_THROW_IF(!dispatchHasAnyTerm(dispatch),
                        InvalidArgumentException,
                        "installResidualBlocks: compiled residual block has no integral terms");

            KernelPtr kernel{};
            constexpr auto output = forms::NonlinearKernelOutput::Both;
            const bool symbolic_primary = wantsSymbolicTangent(block_options.compiler_options);
            const bool ad_check = wantsADReferenceCheck(block_options.compiler_options);
            std::optional<forms::FormIR> ad_check_ir;
            if (symbolic_primary && ad_check) {
                ad_check_ir = ir.clone();
            }
            traceTangentSelection("installResidualBlocks",
                                  test_fields[i],
                                  trial_fields[j],
                                  dispatch,
                                  block_options,
                                  symbolic_primary,
                                  ad_check);
            if (symbolic_primary) {
                kernel = maybeWrapForJIT(std::make_shared<forms::SymbolicNonlinearFormKernel>(
                                         std::move(ir), output),
                                         block_options);
            } else {
                kernel = maybeWrapForJIT(
                    std::make_shared<forms::NonlinearFormKernel>(
                        std::move(ir), block_options.ad_mode),
                    block_options);
            }
            if (ad_check_ir.has_value()) {
                kernel = maybeWrapForADReferenceCheck(std::move(kernel),
                                                      *ad_check_ir,
                                                      output,
                                                      block_options,
                                                      "installResidualBlocks");
            }
            kernel->setMinimumCellQuadratureOrder(block_options.minimum_cell_quadrature_order);
            registerKernel(
                system,
                op,
                test_fields[i],
                trial_fields[j],
                dispatch,
                kernel,
                block_options.source_component_tag);
            kernels[i][j] = kernel;
        }
    }

    return kernels;
}

std::vector<std::vector<KernelPtr>> installResidualBlocks(
    FESystem& system,
    const OperatorTag& op,
    std::initializer_list<FieldId> test_fields,
    std::initializer_list<FieldId> trial_fields,
    const forms::BlockBilinearForm& blocks,
    const FormInstallOptions& options)
{
    const std::span<const FieldId> test_span(test_fields.begin(), test_fields.size());
    const std::span<const FieldId> trial_span(trial_fields.begin(), trial_fields.size());
    return installResidualBlocks(system, op, test_span, trial_span, blocks, options);
}

CoupledResidualKernels installCoupledResidual(
    FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> test_fields,
    std::span<const FieldId> trial_fields,
    const forms::BlockLinearForm& residual_blocks,
    const FormInstallOptions& options)
{
    FE_THROW_IF(test_fields.size() != residual_blocks.numTestFields(), InvalidArgumentException,
                "installCoupledResidual: test_fields size does not match residual_blocks.numTestFields()");
    FE_THROW_IF(test_fields.empty(), InvalidArgumentException,
                "installCoupledResidual: empty test field list");
    FE_THROW_IF(trial_fields.empty(), InvalidArgumentException,
                "installCoupledResidual: empty trial field list");
    for (const auto field : test_fields) {
        requireNoGlobalTestRow(system, field, "installCoupledResidual");
    }

    auto install_options = options;
    install_options.compiler_options =
        withLevelSetCutDomainSensitivity(options.compiler_options, system);

    validateGeometrySensitivityField(system, install_options.compiler_options.geometry_sensitivity);
    validateLevelSetCutDomainTrialFields(
        "installCoupledResidual",
        trial_fields,
        install_options.compiler_options.geometry_sensitivity);

    struct PendingKernelInstall {
        FieldId test_field{INVALID_FIELD_ID};
        FieldId trial_field{INVALID_FIELD_ID};
        DomainDispatch dispatch{};
        KernelPtr kernel{};
        bool cell_semantics_owned_by_monolithic{false};
    };

    CoupledResidualKernels out;
    out.residual.resize(residual_blocks.numTestFields());
    out.jacobian_blocks.resize(residual_blocks.numTestFields());
    for (auto& row : out.jacobian_blocks) {
        row.resize(trial_fields.size());
    }

    auto plan = makeMixedKernelPlan(install_options);
    std::vector<PendingKernelInstall> pending_installs;
    std::vector<forms::MixedBlockKernelSet::BlockSpec> mixed_block_cell_specs;
    std::vector<forms::MonolithicCellKernel::BlockSpec> monolithic_cell_blocks;
    bool monolithic_cell_feasible = plan->monolithic_cell_requested;
    bool mixed_block_cell_feasible = true;
    std::string monolithic_disable_reason{};
    std::string mixed_block_disable_reason{};

    for (std::size_t i = 0; i < residual_blocks.numTestFields(); ++i) {
        if (!residual_blocks.hasBlock(i)) {
            continue;
        }

        const auto& base_expr = residual_blocks.block(i);
        FE_THROW_IF(!base_expr.hasTest(), InvalidArgumentException,
                    "installCoupledResidual: residual block has no test function");

        const auto* root = base_expr.node();
        FE_CHECK_NOT_NULL(root, "installCoupledResidual: residual block root");
        validateMovingGeometryTangentPath("installCoupledResidual",
                                          trial_fields,
                                          root,
                                          install_options.compiler_options);
        refuseUnsupportedCompleteShapeDerivative("installCoupledResidual", system, install_options.compiler_options);
        refuseCompleteShapeDerivativeOnMovingCutTopology("installCoupledResidual", system, *root,
                                                         install_options.compiler_options.geometry_sensitivity);
        const auto state_fields =
            gatherResidualDependencies(*root, install_options.compiler_options.geometry_sensitivity);

        FieldId active_trial = INVALID_FIELD_ID;
        if (i < trial_fields.size() && state_fields.contains(trial_fields[i])) {
            active_trial = trial_fields[i];
        } else {
            for (FieldId fid : trial_fields) {
                if (state_fields.contains(fid)) {
                    active_trial = fid;
                    break;
                }
            }
        }

        if (active_trial == INVALID_FIELD_ID) {
            logMixedRowDiagnostic(op, system, i, test_fields[i], active_trial, state_fields);
            forms::FormCompiler compiler(install_options.compiler_options);
            auto linear_ir = compiler.compileLinear(base_expr);
            const auto dispatch = analyzeDispatch(linear_ir);
            if (!dispatchHasAnyTerm(dispatch)) {
                continue;
            }

            auto linear_ir_for_plan = linear_ir.clone();
            KernelPtr kernel = maybeWrapForJIT(
                std::make_shared<forms::FormKernel>(std::move(linear_ir)),
                install_options);

            out.residual[i] = kernel;
            pending_installs.push_back(PendingKernelInstall{
                .test_field = test_fields[i],
                .trial_field = test_fields[i],
                .dispatch = dispatch,
                .kernel = kernel,
                .cell_semantics_owned_by_monolithic = dispatch.has_cell,
            });

            plan->blocks.push_back(MixedKernelPlanBlock{
                .test_field = test_fields[i],
                .trial_field = test_fields[i],
                .residual_owner_field = test_fields[i],
                .has_cell = dispatch.has_cell,
                .has_boundary = !dispatch.boundary_markers.empty(),
                .has_interior = dispatch.has_interior,
                .has_interface = dispatch.has_interface,
                .want_matrix = false,
                .want_vector = true,
            });

            if (dispatch.has_cell) {
                mixed_block_cell_specs.push_back(forms::MixedBlockKernelSet::BlockSpec{
                    .test_field = test_fields[i],
                    .trial_field = test_fields[i],
                    .want_matrix = false,
                    .want_vector = true,
                    .fallback_kernel = kernel,
                });
                monolithic_cell_blocks.push_back(forms::MonolithicCellKernel::BlockSpec{
                    .test_field = test_fields[i],
                    .trial_field = test_fields[i],
                    .want_matrix = false,
                    .want_vector = true,
                    .fallback_kernel = kernel,
                    .tangent_ir = std::nullopt,
                    .residual_ir = std::optional<forms::FormIR>{std::in_place, std::move(linear_ir_for_plan)},
                });
            }
            continue;
        }

        logMixedRowDiagnostic(op, system, i, test_fields[i], active_trial, state_fields);

        for (std::size_t j = 0; j < trial_fields.size(); ++j) {
            const FieldId trial = trial_fields[j];
            if (!state_fields.contains(trial)) {
                continue;
            }

            auto block_options = install_options;
            block_options.compiler_options =
                compilerOptionsForTrial(install_options.compiler_options, trial);
            // A complete shape derivative's mesh block: its tangent is the
            // kernel's own (the integrand's derivative with its measure
            // variation), which the monolithic cell kernel reads from it.
            const bool complete_shape_block =
                completeShapeDerivative(block_options.compiler_options.geometry_sensitivity);
            const auto lowered_base = lowerStateFields(base_expr, trial, system);
            const auto lowered = ensureGeometrySensitivityTrialDependency(lowered_base,
                                                                          system,
                                                                          test_fields[i],
                                                                          trial,
                                                                          block_options.compiler_options);
            forms::FormCompiler block_compiler(block_options.compiler_options);
            auto residual_ir = block_compiler.compileResidual(lowered);
            auto dispatch = analyzeDispatch(residual_ir);
            addLevelSetShapeTangentInterfaceDispatch(
                dispatch,
                block_options.compiler_options.geometry_sensitivity);
            FE_THROW_IF(!dispatchHasAnyTerm(dispatch), InvalidArgumentException,
                        "installCoupledResidual: compiled Jacobian block has no integral terms");

            const bool owns_row_vector = (trial == active_trial);
            const auto output = owns_row_vector
                ? forms::NonlinearKernelOutput::Both
                : forms::NonlinearKernelOutput::MatrixOnly;

            std::optional<forms::FormIR> tangent_ir_for_plan;
            std::optional<forms::FormIR> tangent_ir_for_kernel;
            const bool block_geometry_sensitivity = residual_ir.geometrySensitivityActive();
            const bool block_level_set_cut_sensitivity =
                hasLevelSetCutDomainSensitivity(
                    block_options.compiler_options.geometry_sensitivity);
            const bool symbolic_primary =
                wantsSymbolicTangent(block_options.compiler_options);
            const bool need_symbolic_tangent_kernel =
                !owns_row_vector && !symbolic_primary;
            if (block_level_set_cut_sensitivity && dispatch.has_cell &&
                monolithic_cell_feasible) {
                monolithic_cell_feasible = false;
                monolithic_disable_reason =
                    "installCoupledResidual: monolithic cell fusion disabled for "
                    "level-set cut-domain shape-tangent interface terms";
            }
            if (block_level_set_cut_sensitivity && dispatch.has_cell &&
                mixed_block_cell_feasible) {
                mixed_block_cell_feasible = false;
                mixed_block_disable_reason =
                    "installCoupledResidual: mixed-block cell fusion disabled for "
                    "level-set cut-domain shape-tangent interface terms";
            }
            if (need_symbolic_tangent_kernel ||
                (dispatch.has_cell && monolithic_cell_feasible && !complete_shape_block)) {
                try {
                    auto tangent_expr = block_geometry_sensitivity
                        ? forms::differentiateResidual(
                              lowered,
                              trial,
                              trial,
                              block_options.compiler_options.geometry_sensitivity)
                        : forms::differentiateResidual(lowered);
                    auto tangent_ir = block_compiler.compileBilinear(tangent_expr);
                    if (need_symbolic_tangent_kernel) {
                        tangent_ir_for_kernel = tangent_ir.clone();
                    }
                    if (dispatch.has_cell && monolithic_cell_feasible) {
                        tangent_ir_for_plan = std::move(tangent_ir);
                    }
                } catch (const std::exception& e) {
                    if (dispatch.has_cell && monolithic_cell_feasible) {
                        monolithic_cell_feasible = false;
                        monolithic_disable_reason =
                            "installCoupledResidual: symbolic tangent generation failed for (" +
                            std::to_string(test_fields[i]) + "," + std::to_string(trial) + "): " + e.what();
                    }
                }
            }

            auto residual_ir_for_plan = residual_ir.clone();
            const bool ad_check = wantsADReferenceCheck(block_options.compiler_options);
            std::optional<forms::FormIR> ad_check_ir;
            if (symbolic_primary && ad_check) {
                ad_check_ir = residual_ir.clone();
            }
            traceTangentSelection("installCoupledResidual",
                                  test_fields[i],
                                  trial,
                                  dispatch,
                                  block_options,
                                  symbolic_primary,
                                  ad_check);
            KernelPtr kernel{};
            if (symbolic_primary) {
                kernel = maybeWrapForJIT(
                    std::make_shared<forms::SymbolicNonlinearFormKernel>(std::move(residual_ir), output),
                    block_options);
            } else if (tangent_ir_for_kernel.has_value()) {
                kernel = maybeWrapForJIT(
                    std::make_shared<forms::FormKernel>(std::move(*tangent_ir_for_kernel)),
                    block_options);
            } else {
                kernel = maybeWrapForJIT(
                    std::make_shared<forms::NonlinearFormKernel>(std::move(residual_ir), install_options.ad_mode, output),
                    block_options);
            }
            if (ad_check_ir.has_value()) {
                kernel = maybeWrapForADReferenceCheck(std::move(kernel),
                                                      *ad_check_ir,
                                                      output,
                                                      block_options,
                                                      "installCoupledResidual");
            }

            out.jacobian_blocks[i][j] = kernel;
            if (owns_row_vector) {
                out.residual[i] = kernel;
            }

            pending_installs.push_back(PendingKernelInstall{
                .test_field = test_fields[i],
                .trial_field = trial,
                .dispatch = dispatch,
                .kernel = kernel,
                .cell_semantics_owned_by_monolithic = dispatch.has_cell,
            });

            plan->blocks.push_back(MixedKernelPlanBlock{
                .test_field = test_fields[i],
                .trial_field = trial,
                .residual_owner_field = active_trial,
                .has_cell = dispatch.has_cell,
                .has_boundary = !dispatch.boundary_markers.empty(),
                .has_interior = dispatch.has_interior,
                .has_interface = dispatch.has_interface,
                .want_matrix = true,
                .want_vector = owns_row_vector,
            });

            if (dispatch.has_cell && (tangent_ir_for_plan.has_value() || complete_shape_block)) {
                monolithic_cell_blocks.push_back(forms::MonolithicCellKernel::BlockSpec{
                    .test_field = test_fields[i],
                    .trial_field = trial,
                    .want_matrix = true,
                    .want_vector = owns_row_vector,
                    .fallback_kernel = kernel,
                    .tangent_ir = std::move(tangent_ir_for_plan),
                    .residual_ir = owns_row_vector ? std::optional<forms::FormIR>{std::in_place, std::move(residual_ir_for_plan)}
                                                  : std::nullopt,
                });
            }
            if (dispatch.has_cell) {
                mixed_block_cell_specs.push_back(forms::MixedBlockKernelSet::BlockSpec{
                    .test_field = test_fields[i],
                    .trial_field = trial,
                    .want_matrix = true,
                    .want_vector = owns_row_vector,
                    .fallback_kernel = kernel,
                });
            }
        }
    }

    plan->semantic_type = MixedKernelSemanticType::MixedBlockSet;
    plan->monolithic_cell_enabled =
        monolithic_cell_feasible && plan->monolithic_cell_requested &&
        monolithic_cell_blocks.size() >= 2u;
    if (plan->monolithic_cell_enabled) {
        plan->semantic_type = MixedKernelSemanticType::MonolithicCell;
    }
    const bool use_mixed_block_cell_kernel =
        mixed_block_cell_feasible && !plan->monolithic_cell_enabled &&
        mixed_block_cell_specs.size() >= 2u;

    traceMixedKernelPlan("installCoupledResidual", *plan);
    if (!monolithic_disable_reason.empty() &&
        core::kernelTraceEnabled(core::KernelTraceChannel::Selection)) {
        core::kernelTraceLog(core::KernelTraceChannel::Selection, monolithic_disable_reason);
    }
    if (!mixed_block_disable_reason.empty() &&
        core::kernelTraceEnabled(core::KernelTraceChannel::Selection)) {
        core::kernelTraceLog(core::KernelTraceChannel::Selection, mixed_block_disable_reason);
    }

    const auto rule_space = coupledInstallRuleSpace(system, test_fields, trial_fields);
    for (const auto& pending : pending_installs) {
        applyCoupledInstallRuleSpace(system, pending.test_field, pending.kernel, rule_space, install_options.minimum_cell_quadrature_order);
        registerKernelDomains(
            system,
            op,
            pending.test_field,
            pending.trial_field,
            pending.dispatch,
            pending.kernel,
            (!plan->monolithic_cell_enabled && !use_mixed_block_cell_kernel) ||
                !pending.cell_semantics_owned_by_monolithic,
            install_options.source_component_tag);
    }

    if (plan->monolithic_cell_enabled) {
        auto jit_compiler = forms::jit::JITCompiler::getOrCreate(install_options.compiler_options.jit);
        auto monolithic_kernel = std::make_shared<forms::MonolithicCellKernel>(
            std::move(monolithic_cell_blocks), std::move(jit_compiler), install_options.compiler_options.jit);
        applyCoupledInstallRuleSpace(system, test_fields[0], monolithic_kernel, rule_space, install_options.minimum_cell_quadrature_order);
        system.addCellKernel(op, test_fields[0], trial_fields[0], monolithic_kernel);
    } else if (use_mixed_block_cell_kernel) {
        std::shared_ptr<forms::jit::JITCompiler> jit_compiler{};
        if (install_options.compiler_options.jit.enable) {
            jit_compiler = forms::jit::JITCompiler::getOrCreate(install_options.compiler_options.jit);
        }
        auto mixed_block_kernel = std::make_shared<forms::MixedBlockKernelSet>(
            std::move(mixed_block_cell_specs), std::move(jit_compiler), install_options.compiler_options.jit);
        applyCoupledInstallRuleSpace(system, test_fields[0], mixed_block_kernel, rule_space, install_options.minimum_cell_quadrature_order);
        system.addCellKernel(op, test_fields[0], trial_fields[0], mixed_block_kernel);
    }

    out.mixed_plan = std::move(plan);
    return out;
}

CoupledResidualKernels installCoupledResidualMixed(
    FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> test_fields,
    std::span<const FieldId> trial_fields,
    const forms::FormExpr& mixed_residual,
    const FormInstallOptions& options)
{
    FE_THROW_IF(test_fields.empty(), InvalidArgumentException,
                "installCoupledResidualMixed: empty test field list");
    FE_THROW_IF(trial_fields.empty(), InvalidArgumentException,
                "installCoupledResidualMixed: empty trial field list");
    FE_THROW_IF(!mixed_residual.isValid(), InvalidArgumentException,
                "installCoupledResidualMixed: invalid form expression");
    FE_THROW_IF(!mixed_residual.hasTest(), InvalidArgumentException,
                "installCoupledResidualMixed: form has no test function");

    // =========================================================================
    // Phase 1: Decompose the mixed expression into per-test-function sub-expressions.
    //
    // The mixed FormExpr is a sum of integrals, each containing exactly one
    // TestFunction space. We recursively traverse the top-level Add/Subtract/Negate
    // structure, find individual integral terms (CellIntegral, BoundaryIntegral, etc.),
    // split their integrands into additive terms, and classify each term by which
    // TestFunction it contains.
    //
    // This is critical: we decompose by TEST function only. We do NOT filter by
    // TrialFunction here. For Residual-kind forms, terms that depend on only the
    // test function (not the trial) still contribute to the residual vector — they
    // are "constant" w.r.t. the trial and must be included.
    // =========================================================================

    // Find unique test function rows in the expression. Deduplication uses
    // the field binding (FieldId) when present, otherwise (signature, name).
    // This allows same-name test functions with different field bindings
    // (e.g., TestField(T_f, V, "v") and TestField(C_f, V, "v")) to be treated
    // as distinct rows.
    struct TestInfo {
        forms::FormExprNode::SpaceSignature signature{};
        std::string name{};
        std::optional<FieldId> bound_field{};
    };
    std::vector<TestInfo> test_infos;
    {
        const auto find_tests = [&](const auto& self, const forms::FormExprNode& n) -> void {
            if (n.type() == forms::FormExprType::TestFunction) {
                const auto* sig = n.spaceSignature();
                if (sig) {
                    std::string nm = n.toString();
                    auto fid = n.fieldId();
                    bool found = false;
                    for (const auto& info : test_infos) {
                        if (fid.has_value() && info.bound_field.has_value()) {
                            if (*fid == *info.bound_field) {
                                // Same FieldId: verify consistent space and name
                                FE_THROW_IF(!signaturesMatch(info.signature, *sig) || info.name != nm,
                                    InvalidArgumentException,
                                    "installCoupledResidualMixed: conflicting test "
                                    "functions bound to FieldId " + std::to_string(*fid) +
                                    " — same field must use consistent space and name");
                                found = true;
                                break;
                            }
                        } else if (!fid.has_value() && !info.bound_field.has_value()) {
                            // Neither has field bindings: deduplicate by (signature, name)
                            if (signaturesMatch(info.signature, *sig) && info.name == nm) {
                                found = true; break;
                            }
                        }
                        // One bound, one not: always distinct
                    }
                    if (!found) {
                        test_infos.push_back({*sig, nm, fid});
                    }
                }
            }
            for (const auto& child : n.childrenShared()) {
                if (child) self(self, *child);
            }
        };
        find_tests(find_tests, *mixed_residual.node());
    }

    // Reject duplicate unbound test function names across different spaces.
    for (std::size_t i = 0; i < test_infos.size(); ++i) {
        if (test_infos[i].bound_field.has_value()) continue;
        for (std::size_t j = i + 1; j < test_infos.size(); ++j) {
            if (test_infos[j].bound_field.has_value()) continue;
            FE_THROW_IF(
                test_infos[i].name == test_infos[j].name &&
                !signaturesMatch(test_infos[i].signature, test_infos[j].signature),
                InvalidArgumentException,
                "installCoupledResidualMixed: duplicate TestFunction name '" +
                test_infos[i].name + "' used with different spaces — use distinct names");
        }
    }

    // A global field needs its row: the multiplier's constraint.
    for (const auto field : test_fields) {
        const auto& rec = system.fieldRecord(field);
        if (rec.scope != FieldScope::Global) {
            continue;
        }
        const auto has_row = std::any_of(test_infos.begin(), test_infos.end(), [&](const TestInfo& info) {
            return info.bound_field.has_value()
                       ? *info.bound_field == field
                       : (rec.space && signaturesMatch(info.signature, signatureFromSpace(*rec.space)));
        });
        FE_THROW_IF(!has_row, InvalidArgumentException,
                    "installCoupledResidualMixed: the global field '" + rec.name +
                        "' has no row; a multiplier needs its constraint, a term with its test function "
                        "(TestField(" + rec.name + ", ...))");
    }
    if (test_infos.size() != test_fields.size()) {
        std::string tests;
        for (const auto& info : test_infos) {
            tests += (tests.empty() ? "'" : ", '") + info.name + "'";
        }
        std::string names;
        for (const auto field : test_fields) {
            names += (names.empty() ? "'" : ", '") + system.fieldRecord(field).name + "'";
        }
        throw InvalidArgumentException(
            "installFormulation: the residual holds " + std::to_string(test_infos.size()) +
            " test functions (" + tests + ") but the field list has " + std::to_string(test_fields.size()) +
            " fields (" + names + "); every field of the list has its row, a term with its test function");
    }

    // Map test_infos ordering to caller's test_fields.
    // Strategy: prefer explicit field bindings (from TestField(field_id, ...)),
    // then fall back to space-signature matching. Reject ambiguous same-space
    // mapping when no bindings are present.
    std::vector<std::size_t> test_map(test_infos.size(), ~std::size_t{0});
    std::vector<bool> field_used(test_fields.size(), false);

    // Pass 1: map by explicit field binding, with space validation
    for (std::size_t mi = 0; mi < test_infos.size(); ++mi) {
        if (!test_infos[mi].bound_field) continue;
        const FieldId bound = *test_infos[mi].bound_field;
        for (std::size_t ci = 0; ci < test_fields.size(); ++ci) {
            if (test_fields[ci] == bound && !field_used[ci]) {
                // Validate that the test function's space matches the field's space
                const auto& rec = system.fieldRecord(test_fields[ci]);
                FE_THROW_IF(rec.space && !signaturesMatch(test_infos[mi].signature,
                                                           signatureFromSpace(*rec.space)),
                            InvalidArgumentException,
                            "installCoupledResidualMixed: test function '" +
                            test_infos[mi].name + "' is bound to FieldId " +
                            std::to_string(bound) + " but its space does not match the "
                            "registered field space");
                test_map[mi] = ci;
                field_used[ci] = true;
                break;
            }
        }
        FE_THROW_IF(test_map[mi] == ~std::size_t{0}, InvalidArgumentException,
                    "installFormulation: test function '" + test_infos[mi].name + "' is bound to field " +
                        (system.hasField(bound) ? "'" + system.fieldRecord(bound).name + "'"
                                                : std::to_string(bound)) +
                        ", which is not in the field list");
    }

    // Pass 2: map remaining by space signature (only succeeds if unambiguous)
    for (std::size_t mi = 0; mi < test_infos.size(); ++mi) {
        if (test_map[mi] != ~std::size_t{0}) continue;  // already mapped

        std::size_t match_count = 0;
        std::size_t last_match = ~std::size_t{0};
        for (std::size_t ci = 0; ci < test_fields.size(); ++ci) {
            if (field_used[ci]) continue;
            const auto& rec = system.fieldRecord(test_fields[ci]);
            if (rec.space && signaturesMatch(test_infos[mi].signature, signatureFromSpace(*rec.space))) {
                ++match_count;
                last_match = ci;
            }
        }

        FE_THROW_IF(match_count == 0, InvalidArgumentException,
                    "installCoupledResidualMixed: could not match test function '" +
                    test_infos[mi].name + "' to any provided test FieldId");

        FE_THROW_IF(match_count > 1, InvalidArgumentException,
                    "installCoupledResidualMixed: test function '" +
                    test_infos[mi].name + "' matches " + std::to_string(match_count) +
                    " fields with the same space — use TestField(field_id, space, name) "
                    "to resolve the ambiguity");

        test_map[mi] = last_match;
        field_used[last_match] = true;
    }

    // Helper: check if an expression subtree contains a TestFunction matching
    // a given TestInfo. Bound infos match only bound nodes (by FieldId); unbound
    // infos match only unbound nodes (by name). This prevents cross-matching
    // between bound and unbound test functions that share a name.
    const auto containsTestMatching = [](const auto& self, const forms::FormExprNode& n,
                                         const TestInfo& info) -> bool {
        if (n.type() == forms::FormExprType::TestFunction) {
            auto node_fid = n.fieldId();
            if (info.bound_field.has_value()) {
                // Bound info: only matches bound nodes with the same FieldId
                if (node_fid.has_value() && *node_fid == *info.bound_field) return true;
            } else {
                // Unbound info: only matches unbound nodes with the same name
                if (!node_fid.has_value() && n.toString() == info.name) return true;
            }
        }
        for (const auto& child : n.childrenShared()) {
            if (child && self(self, *child, info)) return true;
        }
        return false;
    };

    // Decompose the mixed expression into per-test sub-expressions.
    std::vector<forms::FormExpr> test_block_exprs(test_infos.size());

    // Find which test function(s) appear in a sub-expression.
    const auto findTestIndices = [&](const forms::FormExprNode& node) -> std::vector<std::size_t> {
        std::vector<std::size_t> indices;
        for (std::size_t ti = 0; ti < test_infos.size(); ++ti) {
            if (containsTestMatching(containsTestMatching, node, test_infos[ti])) {
                indices.push_back(ti);
            }
        }
        return indices;
    };

    const auto assignToBlock = [&](std::size_t ti, forms::FormExpr expr, int sign) {
        if (sign < 0) {
            expr = -expr;
        }
        if (!test_block_exprs[ti].isValid()) {
            test_block_exprs[ti] = std::move(expr);
        } else {
            test_block_exprs[ti] = test_block_exprs[ti] + std::move(expr);
        }
    };

    const auto decompose = [&](const auto& self, const forms::FormExpr& expr, int sign) -> void {
        if (!expr.isValid()) return;
        const auto& n = *expr.node();
        const auto kids = n.childrenShared();

        // For Add/Subtract/Negate: check if children go to different test blocks.
        if ((n.type() == forms::FormExprType::Add || n.type() == forms::FormExprType::Subtract)
            && kids.size() == 2 && kids[0] && kids[1])
        {
            const auto left_tests = findTestIndices(*kids[0]);
            const auto right_tests = findTestIndices(*kids[1]);

            // If both sides reference the same single test function, keep the node intact.
            if (left_tests.size() == 1 && right_tests.size() == 1 && left_tests[0] == right_tests[0]) {
                assignToBlock(left_tests[0], expr, sign);
                return;
            }

            // Different test functions or multiple: recurse to split.
            const int right_sign = (n.type() == forms::FormExprType::Subtract) ? -sign : sign;
            self(self, forms::FormExpr(kids[0]), sign);
            self(self, forms::FormExpr(kids[1]), right_sign);
            return;
        }
        if (n.type() == forms::FormExprType::Negate && kids.size() == 1 && kids[0]) {
            self(self, forms::FormExpr(kids[0]), -sign);
            return;
        }

        // Leaf integral or non-Add node: assign to the matching test block.
        const auto tests = findTestIndices(n);
        FE_THROW_IF(tests.empty(), InvalidArgumentException,
                    "installFormulation: the term '" + expr.toString() +
                        "' holds no test function; every term of a residual is tested");
        if (tests.size() > 1u) {
            // One term with the test functions of several rows, such as one
            // integral of a coupling: its part in each row.
            for (const auto ti : tests) {
                auto part = testRowPart(expr.nodeShared(), ti, findTestIndices, expr);
                if (part.isValid()) {
                    assignToBlock(ti, std::move(part), sign);
                }
            }
            return;
        }
        assignToBlock(tests[0], expr, sign);
    };

    decompose(decompose, mixed_residual, +1);

    forms::BlockLinearForm residual_blocks(test_fields.size());
    for (std::size_t mi = 0; mi < test_infos.size(); ++mi) {
        const auto caller_ti = test_map[mi];
        FE_THROW_IF(!test_block_exprs[mi].isValid(), InvalidArgumentException,
                    "installFormulation: the row of test function '" + test_infos[mi].name +
                        "' is empty: every term holding it is zero in that row");
        residual_blocks.setBlock(caller_ti, std::move(test_block_exprs[mi]));
    }

    struct PendingKernelInstall {
        FieldId test_field{INVALID_FIELD_ID};
        FieldId trial_field{INVALID_FIELD_ID};
        DomainDispatch dispatch{};
        KernelPtr kernel{};
        bool cell_semantics_owned_by_monolithic{false};
    };

    CoupledResidualKernels out;
    out.residual.resize(test_fields.size());
    out.jacobian_blocks.resize(test_fields.size());
    for (auto& row : out.jacobian_blocks) {
        row.resize(trial_fields.size());
    }

    auto install_options = options;
    install_options.compiler_options =
        withLevelSetCutDomainSensitivity(options.compiler_options, system);

    auto plan = makeMixedKernelPlan(install_options);
    std::vector<PendingKernelInstall> pending_installs;
    std::vector<forms::MixedBlockKernelSet::BlockSpec> mixed_block_cell_specs;
    std::vector<forms::MonolithicCellKernel::BlockSpec> monolithic_cell_blocks;
    bool monolithic_cell_feasible = plan->monolithic_cell_requested;
    bool mixed_block_cell_feasible = true;
    std::string monolithic_disable_reason{};
    std::string mixed_block_disable_reason{};
    {
        // A global field is not nodal: the fused cell kernels combine the
        // blocks' outputs on the nodes of the cell, so its rows and columns
        // take one element kernel per block instead.
        const auto is_global = [&](FieldId field) {
            return system.fieldRecord(field).scope == FieldScope::Global;
        };
        if (std::any_of(test_fields.begin(), test_fields.end(), is_global) ||
            std::any_of(trial_fields.begin(), trial_fields.end(), is_global)) {
            monolithic_cell_feasible = false;
            mixed_block_cell_feasible = false;
            monolithic_disable_reason =
                "installCoupledResidualMixed: monolithic cell fusion disabled for a global field";
            mixed_block_disable_reason =
                "installCoupledResidualMixed: mixed-block cell fusion disabled for a global field";
        }
    }

    validateGeometrySensitivityField(system, install_options.compiler_options.geometry_sensitivity);
    validateLevelSetCutDomainTrialFields(
        "installCoupledResidualMixed",
        trial_fields,
        install_options.compiler_options.geometry_sensitivity);
    for (std::size_t i = 0; i < residual_blocks.numTestFields(); ++i) {
        if (residual_blocks.hasBlock(i)) {
            requireOneFieldHistory(system, test_fields[i], residual_blocks.block(i),
                                   install_options.compiler_options.geometry_sensitivity);
        }
    }

    std::vector<std::shared_ptr<GlobalRowKernel>> pending_global_rows;
    std::unordered_set<FieldId> fields_in_rows;
    // Interface-owned fields (D54 T2): the dI terms that hold one are
    // installed one side at a time (Systems/InterfaceSideSplit.h).
    const bool has_interface_owned_fields = hasInterfaceOwnedFields(system);
    std::vector<std::pair<std::size_t, InterfaceSidePart>> pending_side_parts;
    for (std::size_t i = 0; i < residual_blocks.numTestFields(); ++i) {
        if (!residual_blocks.hasBlock(i)) {
            continue;
        }

        forms::FormExpr base_expr = residual_blocks.block(i);
        FE_THROW_IF(!base_expr.isValid(), InvalidArgumentException,
                    "installCoupledResidualMixed: invalid residual block");

        // The row of a global test function: its element kernels give the
        // Jacobian only, and a GlobalRowKernel adds its residual entry as an
        // exact measured 0-form plus its dGlobal terms.
        const auto& test_record = system.fieldRecord(test_fields[i]);
        const bool global_row = test_record.scope == FieldScope::Global;
        if (global_row || containsGlobalIntegral(*base_expr.node())) {
            FE_THROW_IF(!global_row, InvalidArgumentException,
                        "installCoupledResidualMixed: dGlobal() terms belong to the row of a global "
                        "test function, but a dGlobal() term tests field '" + test_record.name + "'");
            if (has_interface_owned_fields) {
                // The global row's terms are evaluated by cell and by face, where
                // an interface-owned field has no value.
                const auto held = interfaceOwnedFieldIn(system, base_expr);
                FE_THROW_IF(!held.empty(), InvalidArgumentException,
                            "installCoupledResidualMixed: the row of the global field '" + test_record.name +
                                "' holds the interface-owned field '" + held +
                                "'; a global row does not integrate an interface-owned field yet");
            }
            auto row_terms = splitGlobalRowTerms(base_expr, test_record.name);
            FE_THROW_IF(row_terms.measured.isValid() && row_terms.measured.hasTrial(),
                        InvalidArgumentException,
                        "installCoupledResidualMixed: state the unknowns of the global row of '" +
                            test_record.name + "' as StateField, not TrialFunction");
            pending_global_rows.push_back(std::make_shared<GlobalRowKernel>(
                test_fields[i], test_record.name, row_terms.measured, row_terms.point_integrand));
            for (const auto field : pending_global_rows.back()->pointTermFields()) {
                fields_in_rows.insert(field);
            }
            if (!row_terms.measured.isValid()) {
                continue;
            }
            base_expr = row_terms.measured;
        }

        if (has_interface_owned_fields && !global_row) {
            auto split = splitInterfaceSides(system, base_expr, test_record.name);
            FE_THROW_IF(test_record.scope == FieldScope::InterfaceFace && split.rest.isValid(),
                        InvalidArgumentException,
                        "installCoupledResidualMixed: the row of the interface-owned field '" +
                            test_record.name + "' holds terms off its interface; it takes dI() terms only");
            if (!split.parts.empty()) {
                for (auto& part : split.parts) {
                    pending_side_parts.emplace_back(i, std::move(part));
                }
                if (!split.rest.isValid()) {
                    continue;
                }
                base_expr = split.rest;
            }
        }

        const auto* root = base_expr.node();
        FE_CHECK_NOT_NULL(root, "installCoupledResidualMixed: residual block root");
        validateMovingGeometryTangentPath("installCoupledResidualMixed",
                                          trial_fields,
                                          root,
                                          install_options.compiler_options);
        refuseUnsupportedCompleteShapeDerivative("installCoupledResidualMixed", system, install_options.compiler_options);
        refuseCompleteShapeDerivativeOnMovingCutTopology("installCoupledResidualMixed", system, *root,
                                                         install_options.compiler_options.geometry_sensitivity);
        const auto state_fields =
            gatherResidualDependencies(*root, install_options.compiler_options.geometry_sensitivity);
        for (const auto field : state_fields) {
            fields_in_rows.insert(field);
        }

        FieldId active_trial = INVALID_FIELD_ID;
        if (i < trial_fields.size() && state_fields.contains(trial_fields[i])) {
            active_trial = trial_fields[i];
        } else {
            for (FieldId fid : trial_fields) {
                if (state_fields.contains(fid)) {
                    active_trial = fid;
                    break;
                }
            }
        }

        if (active_trial == INVALID_FIELD_ID) {
            logMixedRowDiagnostic(op, system, i, test_fields[i], active_trial, state_fields);
            if (global_row) {
                // A source-only global row: its entry is the GlobalRowKernel's.
                continue;
            }
            forms::FormCompiler compiler(install_options.compiler_options);
            auto linear_ir = compiler.compileLinear(base_expr);
            const auto dispatch = analyzeDispatch(linear_ir);
            if (!dispatchHasAnyTerm(dispatch)) {
                continue;
            }

            auto linear_ir_for_plan = linear_ir.clone();
            KernelPtr kernel = maybeWrapForJIT(
                std::make_shared<forms::FormKernel>(std::move(linear_ir)),
                install_options);

            out.residual[i] = kernel;
            pending_installs.push_back(PendingKernelInstall{
                .test_field = test_fields[i],
                .trial_field = test_fields[i],
                .dispatch = dispatch,
                .kernel = kernel,
                .cell_semantics_owned_by_monolithic = dispatch.has_cell,
            });

            plan->blocks.push_back(MixedKernelPlanBlock{
                .test_field = test_fields[i],
                .trial_field = test_fields[i],
                .residual_owner_field = test_fields[i],
                .has_cell = dispatch.has_cell,
                .has_boundary = !dispatch.boundary_markers.empty(),
                .has_interior = dispatch.has_interior,
                .has_interface = dispatch.has_interface,
                .want_matrix = false,
                .want_vector = true,
            });

            if (dispatch.has_cell) {
                mixed_block_cell_specs.push_back(forms::MixedBlockKernelSet::BlockSpec{
                    .test_field = test_fields[i],
                    .trial_field = test_fields[i],
                    .want_matrix = false,
                    .want_vector = true,
                    .fallback_kernel = kernel,
                });
                monolithic_cell_blocks.push_back(forms::MonolithicCellKernel::BlockSpec{
                    .test_field = test_fields[i],
                    .trial_field = test_fields[i],
                    .want_matrix = false,
                    .want_vector = true,
                    .fallback_kernel = kernel,
                    .tangent_ir = std::nullopt,
                    .residual_ir = std::optional<forms::FormIR>{std::in_place, std::move(linear_ir_for_plan)},
                });
            }
            continue;
        }

        logMixedRowDiagnostic(op, system, i, test_fields[i], active_trial, state_fields);

        for (std::size_t j = 0; j < trial_fields.size(); ++j) {
            const FieldId trial = trial_fields[j];
            if (!state_fields.contains(trial)) {
                continue;
            }

            auto block_options = install_options;
            block_options.compiler_options =
                compilerOptionsForTrial(install_options.compiler_options, trial);
            // A complete shape derivative's mesh block: its tangent is the
            // kernel's own (the integrand's derivative with its measure
            // variation), which the monolithic cell kernel reads from it.
            const bool complete_shape_block =
                completeShapeDerivative(block_options.compiler_options.geometry_sensitivity);
            const auto lowered_base = lowerStateFields(base_expr, trial, system);
            const auto lowered = ensureGeometrySensitivityTrialDependency(lowered_base,
                                                                          system,
                                                                          test_fields[i],
                                                                          trial,
                                                                          block_options.compiler_options);
            forms::FormCompiler block_compiler(block_options.compiler_options);
            auto residual_ir = block_compiler.compileResidual(lowered);
            auto dispatch = analyzeDispatch(residual_ir);
            addLevelSetShapeTangentInterfaceDispatch(
                dispatch,
                block_options.compiler_options.geometry_sensitivity);
            FE_THROW_IF(!dispatchHasAnyTerm(dispatch), InvalidArgumentException,
                        "installFormulation: the block of the row of '" + system.fieldRecord(test_fields[i]).name +
                            "' in the unknown '" + system.fieldRecord(trial).name +
                            "' has no integral term: '" + base_expr.toString() + "'");

            const bool owns_row_vector = (trial == active_trial) && !global_row;
            const auto output = owns_row_vector
                ? forms::NonlinearKernelOutput::Both
                : forms::NonlinearKernelOutput::MatrixOnly;

            std::optional<forms::FormIR> tangent_ir_for_plan;
            std::optional<forms::FormIR> tangent_ir_for_kernel;
            const bool block_geometry_sensitivity = residual_ir.geometrySensitivityActive();
            const bool block_level_set_cut_sensitivity =
                hasLevelSetCutDomainSensitivity(
                    block_options.compiler_options.geometry_sensitivity);
            const bool symbolic_primary =
                wantsSymbolicTangent(block_options.compiler_options);
            const bool need_symbolic_tangent_kernel =
                !owns_row_vector && !symbolic_primary;
            if (block_level_set_cut_sensitivity && dispatch.has_cell &&
                monolithic_cell_feasible) {
                monolithic_cell_feasible = false;
                monolithic_disable_reason =
                    "installCoupledResidualMixed: monolithic cell fusion disabled for "
                    "level-set cut-domain shape-tangent interface terms";
            }
            if (block_level_set_cut_sensitivity && dispatch.has_cell &&
                mixed_block_cell_feasible) {
                mixed_block_cell_feasible = false;
                mixed_block_disable_reason =
                    "installCoupledResidualMixed: mixed-block cell fusion disabled for "
                    "level-set cut-domain shape-tangent interface terms";
            }
            if (need_symbolic_tangent_kernel ||
                (dispatch.has_cell && monolithic_cell_feasible && !complete_shape_block)) {
                try {
                    auto tangent_expr = block_geometry_sensitivity
                        ? forms::differentiateResidual(
                              lowered,
                              trial,
                              trial,
                              block_options.compiler_options.geometry_sensitivity)
                        : forms::differentiateResidual(lowered);
                    auto tangent_ir = block_compiler.compileBilinear(tangent_expr);
                    if (need_symbolic_tangent_kernel) {
                        tangent_ir_for_kernel = tangent_ir.clone();
                    }
                    if (dispatch.has_cell && monolithic_cell_feasible) {
                        tangent_ir_for_plan = std::move(tangent_ir);
                    }
                } catch (const std::exception& e) {
                    if (dispatch.has_cell && monolithic_cell_feasible) {
                        monolithic_cell_feasible = false;
                        monolithic_disable_reason =
                            "installCoupledResidualMixed: symbolic tangent generation failed for (" +
                            std::to_string(test_fields[i]) + "," + std::to_string(trial) + "): " + e.what();
                    }
                }
            }

            auto residual_ir_for_plan = residual_ir.clone();
            const bool ad_check = wantsADReferenceCheck(block_options.compiler_options);
            std::optional<forms::FormIR> ad_check_ir;
            if (symbolic_primary && ad_check) {
                ad_check_ir = residual_ir.clone();
            }
            traceTangentSelection("installCoupledResidualMixed",
                                  test_fields[i],
                                  trial,
                                  dispatch,
                                  block_options,
                                  symbolic_primary,
                                  ad_check);
            KernelPtr kernel{};
            if (symbolic_primary) {
                kernel = maybeWrapForJIT(
                    std::make_shared<forms::SymbolicNonlinearFormKernel>(std::move(residual_ir), output),
                    block_options);
            } else if (tangent_ir_for_kernel.has_value()) {
                kernel = maybeWrapForJIT(
                    std::make_shared<forms::FormKernel>(std::move(*tangent_ir_for_kernel)),
                    block_options);
            } else {
                kernel = maybeWrapForJIT(
                    std::make_shared<forms::NonlinearFormKernel>(std::move(residual_ir), install_options.ad_mode, output),
                    block_options);
            }
            if (ad_check_ir.has_value()) {
                kernel = maybeWrapForADReferenceCheck(std::move(kernel),
                                                      *ad_check_ir,
                                                      output,
                                                      block_options,
                                                      "installCoupledResidualMixed");
            }

            logMixedBlockDiagnostic(op,
                                    system,
                                    i,
                                    j,
                                    test_fields[i],
                                    trial,
                                    active_trial,
                                    dispatch,
                                    output,
                                    symbolic_primary,
                                    tangent_ir_for_kernel.has_value(),
                                    tangent_ir_for_plan.has_value(),
                                    dispatch.has_cell && monolithic_cell_feasible);

            out.jacobian_blocks[i][j] = kernel;
            if (owns_row_vector) {
                out.residual[i] = kernel;
            }

            pending_installs.push_back(PendingKernelInstall{
                .test_field = test_fields[i],
                .trial_field = trial,
                .dispatch = dispatch,
                .kernel = kernel,
                .cell_semantics_owned_by_monolithic = dispatch.has_cell,
            });

            plan->blocks.push_back(MixedKernelPlanBlock{
                .test_field = test_fields[i],
                .trial_field = trial,
                .residual_owner_field = active_trial,
                .has_cell = dispatch.has_cell,
                .has_boundary = !dispatch.boundary_markers.empty(),
                .has_interior = dispatch.has_interior,
                .has_interface = dispatch.has_interface,
                .want_matrix = true,
                .want_vector = owns_row_vector,
            });

            if (dispatch.has_cell && (tangent_ir_for_plan.has_value() || complete_shape_block)) {
                monolithic_cell_blocks.push_back(forms::MonolithicCellKernel::BlockSpec{
                    .test_field = test_fields[i],
                    .trial_field = trial,
                    .want_matrix = true,
                    .want_vector = owns_row_vector,
                    .fallback_kernel = kernel,
                    .tangent_ir = std::move(tangent_ir_for_plan),
                    .residual_ir = owns_row_vector ? std::optional<forms::FormIR>{std::in_place, std::move(residual_ir_for_plan)}
                                                  : std::nullopt,
                });
            }
            if (dispatch.has_cell) {
                mixed_block_cell_specs.push_back(forms::MixedBlockKernelSet::BlockSpec{
                    .test_field = test_fields[i],
                    .trial_field = trial,
                    .want_matrix = true,
                    .want_vector = owns_row_vector,
                    .fallback_kernel = kernel,
                });
            }
        }
    }

    // The single-sided interface kernels: per row and side, one kernel per
    // unknown of the side's terms; the kernel of the interface-owned unknown
    // (or of the first unknown) adds the row's vector.  They are interpreted
    // AD kernels whatever the JIT and tangent options (D54 LM4, C4): JIT
    // kernels of these forms are not bitwise the interpreted ones.  (Tried
    // on I1 and I2: the JIT lowering and the symbolic tangents refuse a form
    // over spaces of two topological dimensions (inferAutoIndexExtent); with
    // that lifted, the symbolic residual kernels' JIT results differ from the
    // interpreted ones in a few entries by up to 6e-17, and the boundary-face
    // JIT does not run the AD kernels at all.)
    struct PendingSideInstall {
        FieldId test_field{INVALID_FIELD_ID};
        FieldId trial_field{INVALID_FIELD_ID};
        int marker{-1};
        KernelPtr kernel{};
    };
    std::vector<PendingSideInstall> pending_side_installs;
    for (const auto& [row, part] : pending_side_parts) {
        const auto all = part.integral();
        if (!all.isValid()) {
            continue;
        }
        const auto& row_name = system.fieldRecord(test_fields[row]).name;
        auto side_options = install_options;
        side_options.compiler_options.jit.enable = false;
        const auto state_fields =
            gatherResidualDependencies(*all.node(), install_options.compiler_options.geometry_sensitivity);
        for (const auto field : state_fields) {
            fields_in_rows.insert(field);
        }
        if (state_fields.empty()) {
            forms::FormCompiler compiler(side_options.compiler_options);
            auto kernel = std::make_shared<SingleSidedInterfaceKernel>(
                std::make_shared<forms::FormKernel>(compiler.compileLinear(all)), part.side);
            pending_side_installs.push_back({test_fields[row], test_fields[row], part.marker, kernel});
            if (!out.residual[row]) {
                out.residual[row] = kernel;
            }
            continue;
        }
        FieldId owner = INVALID_FIELD_ID;
        std::size_t interface_unknowns = 0;
        for (const auto field : trial_fields) {
            if (state_fields.contains(field) && system.fieldRecord(field).scope == FieldScope::InterfaceFace) {
                ++interface_unknowns;
                if (owner == INVALID_FIELD_ID) {
                    owner = field;
                }
            }
        }
        FE_THROW_IF(interface_unknowns > 1u, InvalidArgumentException,
                    "installCoupledResidualMixed: the interface terms of the row of '" + row_name +
                        "' hold two interface-owned unknowns on one side; a single-sided context holds one");
        if (owner == INVALID_FIELD_ID) {
            for (const auto field : trial_fields) {
                if (state_fields.contains(field)) {
                    owner = field;
                    break;
                }
            }
        }
        FE_THROW_IF(owner == INVALID_FIELD_ID, InvalidArgumentException,
                    "installCoupledResidualMixed: the interface terms of the row of '" + row_name +
                        "' hold no unknown of the field list");
        for (std::size_t j = 0; j < trial_fields.size(); ++j) {
            const FieldId trial = trial_fields[j];
            if (!state_fields.contains(trial)) {
                continue;
            }
            const bool owns_row_vector = trial == owner;
            const auto expr = owns_row_vector ? all : part.integral(trial);
            FE_THROW_IF(completeShapeDerivative(compilerOptionsForTrial(side_options.compiler_options, trial)
                                                    .geometry_sensitivity),
                        InvalidArgumentException,
                        "installCoupledResidualMixed: the complete shape derivative of single-sided interface "
                        "terms (an AD kernel) is a separate capability");
            forms::FormCompiler compiler(compilerOptionsForTrial(side_options.compiler_options, trial));
            auto residual_ir = compiler.compileResidual(lowerStateFields(expr, trial, system));
            auto kernel = std::make_shared<SingleSidedInterfaceKernel>(
                std::make_shared<forms::NonlinearFormKernel>(
                    std::move(residual_ir),
                    install_options.ad_mode,
                    owns_row_vector ? forms::NonlinearKernelOutput::Both : forms::NonlinearKernelOutput::MatrixOnly),
                part.side);
            pending_side_installs.push_back({test_fields[row], trial, part.marker, kernel});
            if (!out.jacobian_blocks[row][j]) {
                out.jacobian_blocks[row][j] = kernel;
            }
            if (owns_row_vector && !out.residual[row]) {
                out.residual[row] = kernel;
            }
        }
    }

    // A global field needs its column: the multiplier must enter a row of
    // this call, its own row included.
    for (const auto field : trial_fields) {
        const auto& rec = system.fieldRecord(field);
        FE_THROW_IF(rec.scope == FieldScope::Global && !fields_in_rows.contains(field),
                    InvalidArgumentException,
                    "installCoupledResidualMixed: the global field '" + rec.name +
                        "' enters no row, so its column is empty; a multiplier acts on the equations it "
                        "constrains (for example (" + rec.name + " * v).dx())");
    }

    plan->semantic_type = MixedKernelSemanticType::MixedBlockSet;
    plan->monolithic_cell_enabled =
        monolithic_cell_feasible && plan->monolithic_cell_requested &&
        monolithic_cell_blocks.size() >= 2u;
    if (plan->monolithic_cell_enabled) {
        plan->semantic_type = MixedKernelSemanticType::MonolithicCell;
    }
    const bool use_mixed_block_cell_kernel =
        mixed_block_cell_feasible && !plan->monolithic_cell_enabled &&
        mixed_block_cell_specs.size() >= 2u;

    traceMixedKernelPlan("installCoupledResidualMixed", *plan);
    logMixedPlanDiagnostic(op,
                           *plan,
                           use_mixed_block_cell_kernel,
                           monolithic_cell_blocks.size(),
                           mixed_block_cell_specs.size(),
                           monolithic_disable_reason);
    if (!monolithic_disable_reason.empty() &&
        core::kernelTraceEnabled(core::KernelTraceChannel::Selection)) {
        core::kernelTraceLog(core::KernelTraceChannel::Selection, monolithic_disable_reason);
    }
    if (!mixed_block_disable_reason.empty() &&
        core::kernelTraceEnabled(core::KernelTraceChannel::Selection)) {
        core::kernelTraceLog(core::KernelTraceChannel::Selection, mixed_block_disable_reason);
    }

    const auto rule_space = coupledInstallRuleSpace(system, test_fields, trial_fields);
    for (const auto& pending : pending_installs) {
        applyCoupledInstallRuleSpace(system, pending.test_field, pending.kernel, rule_space, install_options.minimum_cell_quadrature_order);
        registerKernelDomains(
            system,
            op,
            pending.test_field,
            pending.trial_field,
            pending.dispatch,
            pending.kernel,
            (!plan->monolithic_cell_enabled && !use_mixed_block_cell_kernel) ||
                !pending.cell_semantics_owned_by_monolithic,
            install_options.source_component_tag);
    }
    for (auto& row_kernel : pending_global_rows) {
        system.addGlobalKernel(op, std::move(row_kernel));
    }
    for (const auto& pending : pending_side_installs) {
        system.addInterfaceFaceKernel(op, pending.marker, pending.test_field, pending.trial_field, pending.kernel);
    }

    if (plan->monolithic_cell_enabled) {
        auto jit_compiler = forms::jit::JITCompiler::getOrCreate(install_options.compiler_options.jit);
        auto monolithic_kernel = std::make_shared<forms::MonolithicCellKernel>(
            std::move(monolithic_cell_blocks), std::move(jit_compiler), install_options.compiler_options.jit);
        applyCoupledInstallRuleSpace(system, test_fields[0], monolithic_kernel, rule_space, install_options.minimum_cell_quadrature_order);
        system.addCellKernel(op, test_fields[0], trial_fields[0], monolithic_kernel);
    } else if (use_mixed_block_cell_kernel) {
        std::shared_ptr<forms::jit::JITCompiler> jit_compiler{};
        if (install_options.compiler_options.jit.enable) {
            jit_compiler = forms::jit::JITCompiler::getOrCreate(install_options.compiler_options.jit);
        }
        auto mixed_block_kernel = std::make_shared<forms::MixedBlockKernelSet>(
            std::move(mixed_block_cell_specs), std::move(jit_compiler), install_options.compiler_options.jit);
        applyCoupledInstallRuleSpace(system, test_fields[0], mixed_block_kernel, rule_space, install_options.minimum_cell_quadrature_order);
        system.addCellKernel(op, test_fields[0], trial_fields[0], mixed_block_kernel);
    }

    out.mixed_plan = std::move(plan);
    return out;
}

std::vector<std::vector<KernelPtr>>
installMixedFormIR(
    FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> test_fields,
    std::span<const FieldId> trial_fields,
    const forms::MixedFormIR& mir,
    const FormInstallOptions& options)
{
    FE_THROW_IF(test_fields.size() != mir.numTestFields(), InvalidArgumentException,
                "installMixedFormIR: test_fields size does not match mir.numTestFields()");
    FE_THROW_IF(trial_fields.size() != mir.numTrialFields(), InvalidArgumentException,
                "installMixedFormIR: trial_fields size does not match mir.numTrialFields()");
    for (const auto field : test_fields) {
        requireNoGlobalTestRow(system, field, "installMixedFormIR");
    }

    auto operator_snapshot =
        system.operator_registry_.snapshot();
    auto field_registry_snapshot =
        system.field_registry_;
    auto generated_interface_marker_snapshot =
        system.generated_embedded_interface_markers_;
    try {
    auto form_bound_exterior_boundary_measure_policies =
        makeFormBoundExteriorBoundaryMeasurePolicies(op, mir);
    system.prepareFormBoundExteriorBoundaryMeasurePolicies(
        form_bound_exterior_boundary_measure_policies);

    const auto n_test = mir.numTestFields();
    const auto n_trial = mir.numTrialFields();

    std::vector<std::vector<KernelPtr>> result(n_test);
    for (auto& row : result) row.resize(n_trial);

    struct PendingKernelInstall {
        FieldId test_field{INVALID_FIELD_ID};
        FieldId trial_field{INVALID_FIELD_ID};
        DomainDispatch dispatch{};
        KernelPtr kernel{};
        bool cell_semantics_owned_by_monolithic{false};
    };

    auto plan = makeMixedKernelPlan(options);
    std::vector<PendingKernelInstall> pending_installs;
    std::vector<forms::MixedBlockKernelSet::BlockSpec> mixed_block_cell_specs;
    std::vector<forms::MonolithicCellKernel::BlockSpec> monolithic_cell_blocks;
    bool monolithic_cell_feasible = plan->monolithic_cell_requested;
    std::string monolithic_disable_reason{};

    for (std::size_t i = 0; i < n_test; ++i) {
        for (std::size_t j = 0; j < n_trial; ++j) {
            if (!mir.hasBlock(i, j)) {
                continue;
            }

            auto block_ir = mir.block(i, j).clone();
            const auto dispatch = analyzeDispatch(block_ir);
            FE_THROW_IF(!dispatchHasAnyTerm(dispatch), InvalidArgumentException,
                        "installMixedFormIR: compiled block has no integral terms");

            const auto kind = block_ir.kind();
            auto block_ir_for_plan = block_ir.clone();
            std::optional<forms::FormIR> tangent_ir_for_plan;
            std::optional<forms::FormIR> residual_ir_for_plan;
            std::optional<forms::FormIR> ad_check_ir;
            bool want_matrix = false;
            bool want_vector = false;

            KernelPtr kernel{};
            switch (kind) {
                case forms::FormKind::Bilinear:
                    want_matrix = true;
                    tangent_ir_for_plan = std::move(block_ir_for_plan);
                    kernel = std::make_shared<forms::FormKernel>(std::move(block_ir));
                    break;
                case forms::FormKind::Linear:
                    want_vector = true;
                    residual_ir_for_plan = std::move(block_ir_for_plan);
                    kernel = std::make_shared<forms::FormKernel>(std::move(block_ir));
                    break;
                case forms::FormKind::Residual:
                    want_matrix = true;
                    want_vector = true;
                    residual_ir_for_plan = std::move(block_ir_for_plan);
                    traceTangentSelection("installMixedFormIR",
                                          test_fields[i],
                                          trial_fields[j],
                                          dispatch,
                                          options,
                                          wantsSymbolicTangent(options.compiler_options),
                                          wantsADReferenceCheck(options.compiler_options));
                    if (wantsSymbolicTangent(options.compiler_options)) {
                        if (wantsADReferenceCheck(options.compiler_options)) {
                            ad_check_ir = block_ir.clone();
                        }
                        kernel = std::make_shared<forms::SymbolicNonlinearFormKernel>(
                            std::move(block_ir), forms::NonlinearKernelOutput::Both);
                    } else {
                        monolithic_cell_feasible = false;
                        if (monolithic_disable_reason.empty()) {
                            monolithic_disable_reason =
                                "installMixedFormIR: residual MixedFormIR blocks require symbolic tangents "
                                "for MonolithicCellKernel JIT";
                        }
                        kernel = std::make_shared<forms::NonlinearFormKernel>(
                            std::move(block_ir), options.ad_mode);
                    }
                    break;
            }

            kernel = maybeWrapForJIT(std::move(kernel), options);
            if (ad_check_ir.has_value()) {
                kernel = maybeWrapForADReferenceCheck(std::move(kernel),
                                                      *ad_check_ir,
                                                      forms::NonlinearKernelOutput::Both,
                                                      options,
                                                      "installMixedFormIR");
            }
            result[i][j] = kernel;
            pending_installs.push_back(PendingKernelInstall{
                .test_field = test_fields[i],
                .trial_field = trial_fields[j],
                .dispatch = dispatch,
                .kernel = kernel,
                .cell_semantics_owned_by_monolithic = dispatch.has_cell,
            });

            plan->blocks.push_back(MixedKernelPlanBlock{
                .test_field = test_fields[i],
                .trial_field = trial_fields[j],
                .residual_owner_field = test_fields[i],
                .has_cell = dispatch.has_cell,
                .has_boundary = !dispatch.boundary_markers.empty(),
                .has_interior = dispatch.has_interior,
                .has_interface = dispatch.has_interface,
                .want_matrix = want_matrix,
                .want_vector = want_vector,
            });

            if (dispatch.has_cell && monolithic_cell_feasible) {
                monolithic_cell_blocks.push_back(forms::MonolithicCellKernel::BlockSpec{
                    .test_field = test_fields[i],
                    .trial_field = trial_fields[j],
                    .want_matrix = want_matrix,
                    .want_vector = want_vector,
                    .fallback_kernel = kernel,
                    .tangent_ir = std::move(tangent_ir_for_plan),
                    .residual_ir = std::move(residual_ir_for_plan),
                });
            }
            if (dispatch.has_cell) {
                mixed_block_cell_specs.push_back(forms::MixedBlockKernelSet::BlockSpec{
                    .test_field = test_fields[i],
                    .trial_field = trial_fields[j],
                    .want_matrix = want_matrix,
                    .want_vector = want_vector,
                    .fallback_kernel = kernel,
                });
            }
        }
    }

    plan->semantic_type = MixedKernelSemanticType::MixedBlockSet;
    plan->monolithic_cell_enabled =
        monolithic_cell_feasible && plan->monolithic_cell_requested && monolithic_cell_blocks.size() >= 2u;
    if (plan->monolithic_cell_enabled) {
        plan->semantic_type = MixedKernelSemanticType::MonolithicCell;
    }
    const bool use_mixed_block_cell_kernel =
        !plan->monolithic_cell_enabled && mixed_block_cell_specs.size() >= 2u;

    traceMixedKernelPlan("installMixedFormIR", *plan);
    if (!monolithic_disable_reason.empty() &&
        core::kernelTraceEnabled(core::KernelTraceChannel::Selection)) {
        core::kernelTraceLog(core::KernelTraceChannel::Selection, monolithic_disable_reason);
    }

    const auto rule_space = coupledInstallRuleSpace(system, test_fields, trial_fields);
    for (const auto& pending : pending_installs) {
        applyCoupledInstallRuleSpace(system, pending.test_field, pending.kernel, rule_space, options.minimum_cell_quadrature_order);
        registerKernelDomains(
            system,
            op,
            pending.test_field,
            pending.trial_field,
            pending.dispatch,
            pending.kernel,
            (!plan->monolithic_cell_enabled && !use_mixed_block_cell_kernel) ||
                !pending.cell_semantics_owned_by_monolithic,
            options.source_component_tag);
    }

    if (plan->monolithic_cell_enabled) {
        auto jit_compiler = forms::jit::JITCompiler::getOrCreate(options.compiler_options.jit);
        auto monolithic_kernel = std::make_shared<forms::MonolithicCellKernel>(
            std::move(monolithic_cell_blocks), std::move(jit_compiler), options.compiler_options.jit);
        applyCoupledInstallRuleSpace(system, test_fields[0], monolithic_kernel, rule_space, options.minimum_cell_quadrature_order);
        system.addCellKernel(op, test_fields[0], trial_fields[0], monolithic_kernel);
    } else if (use_mixed_block_cell_kernel) {
        std::shared_ptr<forms::jit::JITCompiler> jit_compiler{};
        if (options.compiler_options.jit.enable) {
            jit_compiler = forms::jit::JITCompiler::getOrCreate(options.compiler_options.jit);
        }
        auto mixed_block_kernel = std::make_shared<forms::MixedBlockKernelSet>(
            std::move(mixed_block_cell_specs), std::move(jit_compiler), options.compiler_options.jit);
        applyCoupledInstallRuleSpace(system, test_fields[0], mixed_block_kernel, rule_space, options.minimum_cell_quadrature_order);
        system.addCellKernel(op, test_fields[0], trial_fields[0], mixed_block_kernel);
    }

    system.commitPreparedFormBoundExteriorBoundaryMeasurePolicies(
        std::move(
            form_bound_exterior_boundary_measure_policies));
    return result;
    } catch (...) {
        system.operator_registry_.rollback(
            operator_snapshot);
        system.field_registry_ =
            std::move(field_registry_snapshot);
        system.generated_embedded_interface_markers_ =
            std::move(
                generated_interface_marker_snapshot);
        throw;
    }
}

// ============================================================================
// installFormulation — unified entry point
// ============================================================================

namespace {

std::size_t countUniqueTestSpaces(const forms::FormExprNode& root)
{
    struct SpaceInfo {
        forms::FormExprNode::SpaceSignature sig;
        std::string name;
        std::optional<FieldId> bound_field;
    };
    std::vector<SpaceInfo> found;

    const auto visit = [&](const auto& self, const forms::FormExprNode& n) -> void {
        if (n.type() == forms::FormExprType::TestFunction) {
            const auto* sig = n.spaceSignature();
            if (sig) {
                const std::string nm = n.toString();
                auto fid = n.fieldId();
                bool exists = false;
                for (const auto& info : found) {
                    if (fid.has_value() && info.bound_field.has_value()) {
                        if (*fid == *info.bound_field) {
                            FE_THROW_IF(!signaturesMatch(info.sig, *sig) || info.name != nm,
                                InvalidArgumentException,
                                "installFormulation: conflicting test functions bound "
                                "to FieldId " + std::to_string(*fid) +
                                " — same field must use consistent space and name");
                            exists = true;
                            break;
                        }
                    } else if (!fid.has_value() && !info.bound_field.has_value()) {
                        if (info.name == nm && signaturesMatch(info.sig, *sig)) {
                            exists = true; break;
                        }
                    }
                }
                if (!exists) {
                    found.push_back({*sig, nm, fid});
                }
            }
        }
        for (const auto& child : n.childrenShared()) {
            if (child) self(self, *child);
        }
    };
    visit(visit, root);
    return found.size();
}

struct ExactRouteAnchorOccurrences {
    std::size_t total{0u};
    std::size_t canonical_additive{0u};
};

void countExactRouteAnchorOccurrences(
    const forms::FormExprNode& root,
    const forms::FormExprNode* target,
    bool canonical_additive_path,
    ExactRouteAnchorOccurrences& occurrences)
{
    if (target == nullptr) {
        return;
    }
    if (&root == target) {
        ++occurrences.total;
        if (canonical_additive_path) {
            ++occurrences.canonical_additive;
        }
        return;
    }
    const bool child_has_canonical_additive_path =
        canonical_additive_path &&
        root.type() == forms::FormExprType::Add;
    for (const auto& child : root.childrenShared()) {
        if (child) {
            countExactRouteAnchorOccurrences(
                *child,
                target,
                child_has_canonical_additive_path,
                occurrences);
        }
    }
}

[[nodiscard]] std::vector<GeneratedBoundaryNitscheTracePolicy>
makeFormBoundGeneratedBoundaryNitscheTracePolicies(
    const FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> fields,
    const forms::FormExpr& residual,
    const FormInstallOptions& options)
{
    std::vector<GeneratedBoundaryNitscheTracePolicy> result;
    result.reserve(
        options.generated_boundary_nitsche_trace_requests.size());
    const auto source_formulation_record_index =
        system.formulationRecords().size();
    const auto same_route = [](const auto& lhs,
                               const auto& rhs) noexcept {
        return lhs.op == rhs.op &&
               lhs.trace_field == rhs.trace_field &&
               lhs.volume_interface_marker ==
                   rhs.volume_interface_marker &&
               lhs.generated_active_boundary_marker ==
                   rhs.generated_active_boundary_marker;
    };

    for (const auto& request :
         options.generated_boundary_nitsche_trace_requests) {
        const auto& binding = request.binding;
        const auto& anchor = binding.routeAnchor();
        ExactRouteAnchorOccurrences anchor_occurrences;
        if (anchor.isValid() && anchor.node() != nullptr &&
            residual.node() != nullptr) {
            countExactRouteAnchorOccurrences(
                *residual.node(),
                anchor.node(),
                true,
                anchor_occurrences);
        }
        FE_THROW_IF(
            !anchor.isValid() || anchor.node() == nullptr ||
                residual.node() == nullptr ||
                anchor_occurrences.total != 1u ||
                anchor_occurrences.canonical_additive != 1u,
            InvalidArgumentException,
            "installFormulation: generated-boundary Nitsche "
            "binding route anchor must occur exactly once as an "
            "unscaled top-level additive summand in the original "
            "residual");
        FE_THROW_IF(
            std::find(
                fields.begin(),
                fields.end(),
                binding.traceField()) == fields.end(),
            InvalidArgumentException,
            "installFormulation: generated-boundary Nitsche "
            "binding velocity field is not installed by this "
            "formulation");
        FE_THROW_IF(
            request.volume_interface_marker < 0 ||
                (binding.symmetric() &&
                 (!(request.minimum_symmetric_energy_ratio >
                    Real{0.0}) ||
                  !(request.minimum_symmetric_energy_ratio <
                    Real{1.0}) ||
                  !std::isfinite(
                      request.minimum_symmetric_energy_ratio))) ||
                request.maximum_reduced_dimension == 0u ||
                request.maximum_reduced_dimension > 128u ||
                binding.metadataDigest() == 0u ||
                binding.penaltyPolynomialOrder() < 1 ||
                !(binding.effectivePenaltyMultiplier() >
                  Real{0.0}) ||
                !std::isfinite(
                    binding.effectivePenaltyMultiplier()),
            InvalidArgumentException,
            "installFormulation: generated-boundary Nitsche "
            "binding request is invalid");

        GeneratedBoundaryNitscheTracePolicy policy{
            .op = op,
            .trace_field = binding.traceField(),
            .trace_space_signature =
                binding.traceSpaceSignature(),
            .physical_boundary_marker =
                binding.physicalBoundaryMarker(),
            .volume_interface_marker =
                request.volume_interface_marker,
            .generated_active_boundary_marker =
                binding.generatedActiveBoundaryMarker(),
            .bilinear_form = binding.bilinearForm(),
            .form_coefficient = binding.formCoefficient(),
            .penalty_gamma = binding.penaltyGamma(),
            .scale_with_polynomial_order =
                binding.scaleWithPolynomialOrder(),
            .penalty_polynomial_order =
                binding.penaltyPolynomialOrder(),
            .effective_penalty_multiplier =
                binding.effectivePenaltyMultiplier(),
            .symmetric = binding.symmetric(),
            .minimum_symmetric_energy_ratio =
                binding.symmetric()
                    ? request.minimum_symmetric_energy_ratio
                    : Real{0.0},
            .maximum_reduced_dimension =
                request.maximum_reduced_dimension,
            .source_formulation_record_index =
                source_formulation_record_index,
            .form_binding_digest =
                binding.metadataDigest(),
        };
        FE_THROW_IF(
            std::any_of(
                system
                    .generatedBoundaryNitscheTracePolicies()
                    .begin(),
                system
                    .generatedBoundaryNitscheTracePolicies()
                    .end(),
                [&](const auto& existing) {
                    return same_route(existing, policy);
                }) ||
                std::any_of(
                    result.begin(),
                    result.end(),
                    [&](const auto& existing) {
                        return same_route(existing, policy);
                    }),
            InvalidArgumentException,
            "installFormulation: duplicate form-bound "
            "generated-boundary Nitsche route");
        result.push_back(std::move(policy));
    }
    return result;
}

[[nodiscard]] std::vector<ExteriorBoundaryMeasurePolicy>
makeFormBoundExteriorBoundaryMeasurePolicies(
    const FESystem& system,
    const OperatorTag& op,
    const forms::FormExpr& residual)
{
    std::vector<ExteriorBoundaryMeasurePolicy> result;
    const auto source_formulation_record_index =
        system.formulationRecords().size();

    const auto append =
        [&](ExteriorBoundaryMeasurePolicy policy) {
            const auto duplicate =
                std::find_if(
                    result.begin(),
                    result.end(),
                    [&](const auto& existing) {
                        return existing.intent ==
                                   policy.intent &&
                               existing
                                       .physical_boundary_marker ==
                                   policy
                                       .physical_boundary_marker &&
                               existing
                                       .generated_active_boundary_marker ==
                                   policy
                                       .generated_active_boundary_marker;
                    });
            if (duplicate == result.end()) {
                result.push_back(std::move(policy));
            }
        };

    const auto visit =
        [&](const auto& self,
            const forms::FormExprNode& node) -> void {
            if (node.type() ==
                forms::FormExprType::BoundaryIntegral) {
                const auto* measure =
                    node.exteriorBoundaryMeasure();
                if (measure != nullptr) {
                    FE_THROW_IF(
                        !measure->isFullPhysical() ||
                            node.boundaryMarker().value_or(-1) !=
                                measure
                                    ->physicalBoundaryMarker(),
                        InvalidArgumentException,
                        "installFormulation: explicit full-physical exterior-boundary selection is inconsistent with its boundary integral");
                    append(ExteriorBoundaryMeasurePolicy{
                        .op = op,
                        .intent =
                            ExteriorBoundaryMeasureIntent::
                                FullPhysical,
                        .physical_boundary_marker =
                            measure->physicalBoundaryMarker(),
                        .generated_active_boundary_marker = -1,
                        .source_formulation_record_index =
                            source_formulation_record_index,
                    });
                } else {
                    append(ExteriorBoundaryMeasurePolicy{
                        .op = op,
                        .intent =
                            ExteriorBoundaryMeasureIntent::
                                LegacyBoundary,
                        .physical_boundary_marker =
                            node.boundaryMarker().value_or(-1),
                        .generated_active_boundary_marker = -1,
                        .source_formulation_record_index =
                            source_formulation_record_index,
                    });
                }
            } else if (
                node.type() ==
                forms::FormExprType::InterfaceIntegral) {
                const auto* measure =
                    node.exteriorBoundaryMeasure();
                if (measure != nullptr) {
                    FE_THROW_IF(
                        !measure
                             ->isGeneratedActiveSubset() ||
                            node.interfaceMarker().value_or(-1) !=
                                measure
                                    ->generatedActiveBoundaryMarker(),
                        InvalidArgumentException,
                        "installFormulation: explicit generated-active exterior-boundary selection is inconsistent with its interface integral");
                    append(ExteriorBoundaryMeasurePolicy{
                        .op = op,
                        .intent =
                            ExteriorBoundaryMeasureIntent::
                                GeneratedActiveSubset,
                        .physical_boundary_marker =
                            measure->physicalBoundaryMarker(),
                        .generated_active_boundary_marker =
                            measure
                                ->generatedActiveBoundaryMarker(),
                        .source_formulation_record_index =
                            source_formulation_record_index,
                    });
                } else {
                    append(ExteriorBoundaryMeasurePolicy{
                        .op = op,
                        .intent =
                            ExteriorBoundaryMeasureIntent::
                                LegacyInterface,
                        .physical_boundary_marker = -1,
                        .generated_active_boundary_marker =
                            node.interfaceMarker().value_or(-1),
                        .source_formulation_record_index =
                            source_formulation_record_index,
                    });
                }
            }
            for (const auto& child :
                 node.childrenShared()) {
                if (child) {
                    self(self, *child);
                }
            }
        };
    visit(visit, *residual.node());
    return result;
}

[[nodiscard]] std::vector<ExteriorBoundaryMeasurePolicy>
makeFormBoundExteriorBoundaryMeasurePolicies(
    const OperatorTag& op,
    const forms::MixedFormIR& mixed_ir)
{
    std::vector<ExteriorBoundaryMeasurePolicy> result;
    const auto append =
        [&](ExteriorBoundaryMeasurePolicy policy) {
            const auto duplicate =
                std::find_if(
                    result.begin(),
                    result.end(),
                    [&](const auto& existing) {
                        return existing.intent ==
                                   policy.intent &&
                               existing
                                       .physical_boundary_marker ==
                                   policy
                                       .physical_boundary_marker &&
                               existing
                                       .generated_active_boundary_marker ==
                                   policy
                                       .generated_active_boundary_marker;
                    });
            if (duplicate == result.end()) {
                result.push_back(std::move(policy));
            }
        };

    for (const auto [test_index, trial_index] :
         mixed_ir.activeBlocks()) {
        const auto& block =
            mixed_ir.block(test_index, trial_index);
        for (const auto& term : block.terms()) {
            if (term.domain ==
                forms::IntegralDomain::Boundary) {
                if (term.exterior_boundary_measure.has_value()) {
                    const auto& measure =
                        *term.exterior_boundary_measure;
                    FE_THROW_IF(
                        !measure.isFullPhysical() ||
                            measure.physicalBoundaryMarker() !=
                                term.boundary_marker ||
                            term.interface_marker != -1,
                        InvalidArgumentException,
                        "installMixedFormIR: explicit full-physical exterior-boundary selection is inconsistent with its compiled boundary term");
                    append(ExteriorBoundaryMeasurePolicy{
                        .op = op,
                        .intent =
                            ExteriorBoundaryMeasureIntent::
                                FullPhysical,
                        .physical_boundary_marker =
                            measure.physicalBoundaryMarker(),
                        .generated_active_boundary_marker = -1,
                        .source_formulation_record_index =
                            NO_EXTERIOR_BOUNDARY_MEASURE_FORMULATION_RECORD,
                    });
                } else {
                    append(ExteriorBoundaryMeasurePolicy{
                        .op = op,
                        .intent =
                            ExteriorBoundaryMeasureIntent::
                                LegacyBoundary,
                        .physical_boundary_marker =
                            term.boundary_marker,
                        .generated_active_boundary_marker = -1,
                        .source_formulation_record_index =
                            NO_EXTERIOR_BOUNDARY_MEASURE_FORMULATION_RECORD,
                    });
                }
            } else if (
                term.domain ==
                forms::IntegralDomain::InterfaceFace) {
                if (term.exterior_boundary_measure.has_value()) {
                    const auto& measure =
                        *term.exterior_boundary_measure;
                    FE_THROW_IF(
                        !measure.isGeneratedActiveSubset() ||
                            measure
                                    .generatedActiveBoundaryMarker() !=
                                term.interface_marker ||
                            term.boundary_marker != -1,
                        InvalidArgumentException,
                        "installMixedFormIR: explicit generated-active exterior-boundary selection is inconsistent with its compiled interface term");
                    append(ExteriorBoundaryMeasurePolicy{
                        .op = op,
                        .intent =
                            ExteriorBoundaryMeasureIntent::
                                GeneratedActiveSubset,
                        .physical_boundary_marker =
                            measure.physicalBoundaryMarker(),
                        .generated_active_boundary_marker =
                            measure
                                .generatedActiveBoundaryMarker(),
                        .source_formulation_record_index =
                            NO_EXTERIOR_BOUNDARY_MEASURE_FORMULATION_RECORD,
                    });
                } else {
                    append(ExteriorBoundaryMeasurePolicy{
                        .op = op,
                        .intent =
                            ExteriorBoundaryMeasureIntent::
                                LegacyInterface,
                        .physical_boundary_marker = -1,
                        .generated_active_boundary_marker =
                            term.interface_marker,
                        .source_formulation_record_index =
                            NO_EXTERIOR_BOUNDARY_MEASURE_FORMULATION_RECORD,
                    });
                }
            } else {
                FE_THROW_IF(
                    term.exterior_boundary_measure.has_value(),
                    InvalidArgumentException,
                    "installMixedFormIR: exterior-boundary selection is attached to a non-boundary compiled term");
            }
        }
    }
    return result;
}

bool hasStateFieldNodes(const forms::FormExprNode& root)
{
    if (root.type() == forms::FormExprType::StateField) return true;
    for (const auto& child : root.childrenShared()) {
        if (child && hasStateFieldNodes(*child)) return true;
    }
    return false;
}

/**
 * @brief Split a multi-test-function residual into per-test-function sub-expressions.
 *
 * Returns one FormExpr per field of @p fields, the terms of that field's test
 * function: a field-bound test function goes to its field, an unbound one to
 * the one field of its space, as installCoupledResidualMixed maps them.  Returns
 * empty if the expression has only one test function (no splitting needed) or
 * if splitting or the mapping fails.
 *
 * This is a lightweight version of the decomposition in installCoupledResidualMixed
 * that only does the symbolic tree splitting without any compilation.
 */
std::vector<forms::FormExpr> splitByTestFunction(const forms::FormExpr& mixed_residual,
                                                 const FESystem& system,
                                                 std::span<const FieldId> fields)
{
    if (!mixed_residual.isValid() || !mixed_residual.node()) return {};

    // Find unique test function rows (field-binding-aware).
    struct TestInfo {
        forms::FormExprNode::SpaceSignature sig;
        std::string name;
        std::optional<FieldId> bound_field;
    };
    std::vector<TestInfo> test_infos;
    bool conflict = false;
    {
        const auto find_tests = [&](const auto& self, const forms::FormExprNode& n) -> void {
            if (conflict) return;
            if (n.type() == forms::FormExprType::TestFunction) {
                const auto* sig = n.spaceSignature();
                if (sig) {
                    std::string nm = n.toString();
                    auto fid = n.fieldId();
                    bool found = false;
                    for (const auto& info : test_infos) {
                        if (fid.has_value() && info.bound_field.has_value()) {
                            if (*fid == *info.bound_field) {
                                if (!signaturesMatch(info.sig, *sig) || info.name != nm)
                                    conflict = true;
                                found = true; break;
                            }
                        } else if (!fid.has_value() && !info.bound_field.has_value()) {
                            if (signaturesMatch(info.sig, *sig) && info.name == nm) {
                                found = true; break;
                            }
                        }
                    }
                    if (!found) {
                        test_infos.push_back({*sig, nm, fid});
                    }
                }
            }
            for (const auto& child : n.childrenShared()) {
                if (child) self(self, *child);
            }
        };
        find_tests(find_tests, *mixed_residual.node());
    }

    if (conflict) return {};  // same-FieldId with inconsistent space or name
    if (test_infos.size() <= 1) return {};

    // Reject duplicate unbound test function names across different spaces.
    for (std::size_t i = 0; i < test_infos.size(); ++i) {
        if (test_infos[i].bound_field.has_value()) continue;
        for (std::size_t j = i + 1; j < test_infos.size(); ++j) {
            if (test_infos[j].bound_field.has_value()) continue;
            if (test_infos[i].name == test_infos[j].name &&
                !signaturesMatch(test_infos[i].sig, test_infos[j].sig)) {
                return {};
            }
        }
    }

    // Check if a subtree contains a test function matching a given TestInfo.
    const auto containsTestMatching = [](const auto& self, const forms::FormExprNode& n,
                                         const TestInfo& info) -> bool {
        if (n.type() == forms::FormExprType::TestFunction) {
            auto node_fid = n.fieldId();
            if (info.bound_field.has_value()) {
                if (node_fid.has_value() && *node_fid == *info.bound_field) return true;
            } else {
                if (!node_fid.has_value() && n.toString() == info.name) return true;
            }
        }
        for (const auto& child : n.childrenShared()) {
            if (child && self(self, *child, info)) return true;
        }
        return false;
    };

    const auto findTestIndices = [&](const forms::FormExprNode& node) -> std::vector<std::size_t> {
        std::vector<std::size_t> indices;
        for (std::size_t ti = 0; ti < test_infos.size(); ++ti) {
            if (containsTestMatching(containsTestMatching, node, test_infos[ti])) {
                indices.push_back(ti);
            }
        }
        return indices;
    };

    std::vector<forms::FormExpr> blocks(test_infos.size());

    const auto assignToBlock = [&](std::size_t ti, forms::FormExpr expr, int sign) {
        if (sign < 0) expr = -expr;
        if (!blocks[ti].isValid()) {
            blocks[ti] = std::move(expr);
        } else {
            blocks[ti] = blocks[ti] + std::move(expr);
        }
    };

    const auto decompose = [&](const auto& self, const forms::FormExpr& expr, int sign) -> bool {
        if (!expr.isValid()) return true;
        const auto& n = *expr.node();
        const auto kids = n.childrenShared();

        if ((n.type() == forms::FormExprType::Add || n.type() == forms::FormExprType::Subtract)
            && kids.size() == 2 && kids[0] && kids[1]) {
            const auto left_tests = findTestIndices(*kids[0]);
            const auto right_tests = findTestIndices(*kids[1]);
            if (left_tests.size() == 1 && right_tests.size() == 1 && left_tests[0] == right_tests[0]) {
                assignToBlock(left_tests[0], expr, sign);
                return true;
            }
            const int right_sign = (n.type() == forms::FormExprType::Subtract) ? -sign : sign;
            return self(self, forms::FormExpr(kids[0]), sign)
                && self(self, forms::FormExpr(kids[1]), right_sign);
        }
        if (n.type() == forms::FormExprType::Negate && kids.size() == 1 && kids[0]) {
            return self(self, forms::FormExpr(kids[0]), -sign);
        }

        const auto tests = findTestIndices(n);
        if (tests.empty()) return false; // Can't split cleanly
        if (tests.size() > 1u) {
            // installCoupledResidualMixed refuses a term it cannot split.
            try {
                for (const auto ti : tests) {
                    auto part = testRowPart(expr.nodeShared(), ti, findTestIndices, expr);
                    if (part.isValid()) {
                        assignToBlock(ti, std::move(part), sign);
                    }
                }
            } catch (const std::exception&) {
                return false;
            }
            return true;
        }
        assignToBlock(tests[0], expr, sign);
        return true;
    };

    if (!decompose(decompose, mixed_residual, +1)) return {};

    // The blocks in the order of the field list: by binding first, then by
    // the space of an unbound test function when one free field has it.
    if (test_infos.size() != fields.size()) return {};
    std::vector<forms::FormExpr> by_field(fields.size());
    std::vector<bool> used(fields.size(), false);
    std::vector<bool> placed(test_infos.size(), false);
    for (std::size_t ti = 0; ti < test_infos.size(); ++ti) {
        if (!test_infos[ti].bound_field) continue;
        const auto it = std::find(fields.begin(), fields.end(), *test_infos[ti].bound_field);
        if (it == fields.end()) return {};
        const auto ci = static_cast<std::size_t>(it - fields.begin());
        if (used[ci]) return {};
        by_field[ci] = blocks[ti];
        used[ci] = true;
        placed[ti] = true;
    }
    for (std::size_t ti = 0; ti < test_infos.size(); ++ti) {
        if (placed[ti]) continue;
        std::size_t match = fields.size();
        std::size_t matches = 0;
        for (std::size_t ci = 0; ci < fields.size(); ++ci) {
            const auto& rec = system.fieldRecord(fields[ci]);
            if (!used[ci] && rec.space && signaturesMatch(test_infos[ti].sig, signatureFromSpace(*rec.space))) {
                match = ci;
                ++matches;
            }
        }
        if (matches != 1u) return {};
        by_field[match] = blocks[ti];
        used[match] = true;
    }
    return by_field;
}

} // namespace

CoupledResidualKernels installFormulation(
    FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> fields,
    const forms::FormExpr& residual,
    const FormInstallOptions& options)
{
    FE_CHECK_ARG(options.minimum_cell_quadrature_order >= 0, "Cell quadrature degree must be nonnegative");
    FE_THROW_IF(fields.empty(), InvalidArgumentException,
                "installFormulation: empty field list");
    FE_THROW_IF(!residual.isValid(), InvalidArgumentException,
                "installFormulation: invalid residual expression");
    FE_THROW_IF(options.ad_mode == forms::ADMode::Reverse || options.ad_mode == forms::ADMode::Taylor,
                InvalidArgumentException,
                "installFormulation: ADMode::Reverse and ADMode::Taylor are not implemented; the Jacobian is "
                "assembled with forward-mode dual numbers (ADMode::Forward) or the symbolic tangent");

    // A declared moving domain: the geometry of the install varies with the
    // mesh displacement, which is a trial field (movingDomain()).
    if (const auto* domain = findMovingDomain(system);
        domain != nullptr &&
        (options.moving_domain_geometry || domain->shape_derivative == forms::ShapeDerivative::Complete) &&
        options.compiler_options.geometry_sensitivity.mode == forms::GeometrySensitivityMode::GeometryConstant) {
        auto moving = options;
        domain->binding().configureInstallOptions(moving);
        return installFormulation(system, op, fields, residual, moving);
    }

    auto form_bound_exterior_boundary_measure_policies =
        makeFormBoundExteriorBoundaryMeasurePolicies(
            system, op, residual);
    system.prepareFormBoundExteriorBoundaryMeasurePolicies(
        form_bound_exterior_boundary_measure_policies);

    auto form_bound_generated_boundary_nitsche_policies =
        makeFormBoundGeneratedBoundaryNitscheTracePolicies(
            system, op, fields, residual, options);
    system.prepareFormBoundGeneratedBoundaryNitscheTracePolicies(
        form_bound_generated_boundary_nitsche_policies);

    auto install_options = options;
    install_options.compiler_options =
        withLevelSetCutDomainSensitivity(options.compiler_options, system);

    std::vector<FieldId> trial_fields;
    trial_fields.reserve(
        fields.size() +
        options.extra_trial_fields.size() +
        install_options.compiler_options.geometry_sensitivity.level_set_cut_domains.size());
    trial_fields.assign(fields.begin(), fields.end());
    for (const auto fid : options.extra_trial_fields) {
        FE_THROW_IF(fid == INVALID_FIELD_ID, InvalidArgumentException,
                    "installFormulation: extra trial field is invalid");
        if (std::find(trial_fields.begin(), trial_fields.end(), fid) == trial_fields.end()) {
            trial_fields.push_back(fid);
        }
    }
    for (const auto& domain :
         install_options.compiler_options.geometry_sensitivity.level_set_cut_domains) {
        const auto fid = domain.level_set_field;
        FE_THROW_IF(fid == INVALID_FIELD_ID, InvalidArgumentException,
                    "installFormulation: level-set cut-domain trial field is invalid");
        if (std::find(trial_fields.begin(), trial_fields.end(), fid) == trial_fields.end()) {
            trial_fields.push_back(fid);
        }
    }

    validateGeometrySensitivityField(system, install_options.compiler_options.geometry_sensitivity);
    validateLevelSetCutDomainTrialFields(
        "installFormulation",
        std::span<const FieldId>(trial_fields),
        install_options.compiler_options.geometry_sensitivity);
    validateMovingGeometryTangentPath("installFormulation",
                                      std::span<const FieldId>(trial_fields),
                                      residual.node(),
                                      install_options.compiler_options);
    refuseUnsupportedCompleteShapeDerivative("installFormulation", system, install_options.compiler_options);
    refuseCompleteShapeDerivativeOnMovingCutTopology("installFormulation", system, *residual.node(),
                                                     install_options.compiler_options.geometry_sensitivity);

    // Early validation: reject duplicate test function names across different
    // spaces before creating any side effects (FormulationRecord, contributions).
    if (fields.size() > 1 && residual.node()) {
        struct TFInfo {
            forms::FormExprNode::SpaceSignature sig;
            std::string name;
        };
        std::vector<TFInfo> tf_infos;
        const auto collect_tf = [&](const auto& self, const forms::FormExprNode& n) -> void {
            if (n.type() == forms::FormExprType::TestFunction) {
                const auto* sig = n.spaceSignature();
                if (sig) {
                    const std::string nm = n.toString();
                    bool exists = false;
                    for (const auto& info : tf_infos) {
                        if (signaturesMatch(info.sig, *sig) && info.name == nm) {
                            exists = true;
                            break;
                        }
                    }
                    if (!exists) tf_infos.push_back({*sig, nm});
                }
            }
            for (const auto& child : n.childrenShared()) {
                if (child) self(self, *child);
            }
        };
        collect_tf(collect_tf, *residual.node());

        for (std::size_t i = 0; i < tf_infos.size(); ++i) {
            for (std::size_t j = i + 1; j < tf_infos.size(); ++j) {
                FE_THROW_IF(
                    tf_infos[i].name == tf_infos[j].name &&
                    !signaturesMatch(tf_infos[i].sig, tf_infos[j].sig),
                    InvalidArgumentException,
                    "installFormulation: duplicate TestFunction name '" +
                    tf_infos[i].name + "' used with different spaces — use distinct names");
            }
        }
    }

    // Mutable copies for auxiliary symbol resolution.
    // `resolved` is compiled for assembly. `metadata_resolved` preserves the
    // original AuxiliaryOutputRef view so the monolithic direct-coupling path
    // can still extract dR/d(output) even when the assembled kernel was
    // lowered to direct algebraic input expressions.
    forms::FormExpr resolved = residual;
    forms::FormExpr metadata_resolved = residual;

    // Build the FormulationRecord but do NOT commit it yet. It will be added
    // to the system after installation succeeds, so failures don't leave
    // partial analysis state behind.
    analysis::FormulationRecord rec;
    std::vector<analysis::ContributionDescriptor> pending_contributions;
    {
        rec.operator_tag = op;
        rec.minimum_cell_quadrature_order = options.minimum_cell_quadrature_order;
        rec.contributes_to_problem_analysis =
            options.contributes_to_problem_analysis;
        rec.active_fields.assign(trial_fields.begin(), trial_fields.end());
        rec.residual_expr = residual.nodeShared();
        rec.is_mixed = (fields.size() > 1 || trial_fields.size() > 1);
        rec.constitutive_laws = options.constitutive_laws;
        rec.jit_options = options.compiler_options.jit;

        // Scan the DAG for structural properties.
        auto scan = analysis::scanFormExpr(*residual.node());
        rec.has_time_derivative = scan.has_time_derivative;
        rec.has_stabilization_terms = scan.has_stabilization();
        rec.has_interior_face_terms = scan.has_interior_face_terms();
        rec.active_domains = scan.activeDomains();
        rec.parameter_usages = scan.parameter_usages;
        rec.coefficient_usages = scan.coefficient_usages;
        rec.scale_usages = scan.scale_usages;
        rec.expression_domain_constraints =
            std::move(scan.expression_domain_constraints);
        rec.invariant_domain_descriptors =
            std::move(scan.invariant_domain_descriptors);
        for (auto& law : scan.constitutive_laws) {
            analysis::addConstitutiveLawIfAbsent(rec.constitutive_laws,
                                                 std::move(law));
        }
        for (auto& law : rec.constitutive_laws) {
            if (law.source_operator_tag.empty()) {
                law.source_operator_tag = op;
            }
        }

        // Extract field names from the expression for mixed-form diagnostics.
        // Map FieldId → field name using FESystem's field registry, and collect
        // test/trial function names from the expression tree.
        for (auto fid : trial_fields) {
            const auto& frec = system.fieldRecord(fid);
            rec.field_names.emplace_back(fid, frec.name);
        }

        // Collect test/trial function names from the expression DAG.
        {
            const auto collect_names = [&](const auto& self, const forms::FormExprNode& n) -> void {
                if (n.type() == forms::FormExprType::TestFunction) {
                    const std::string nm = n.toString();
                    if (std::find(rec.test_function_names.begin(), rec.test_function_names.end(), nm)
                        == rec.test_function_names.end()) {
                        rec.test_function_names.push_back(nm);
                    }
                } else if (n.type() == forms::FormExprType::TrialFunction ||
                           n.type() == forms::FormExprType::StateField) {
                    const std::string nm = n.toString();
                    if (std::find(rec.trial_function_names.begin(), rec.trial_function_names.end(), nm)
                        == rec.trial_function_names.end()) {
                        rec.trial_function_names.push_back(nm);
                    }
                }
                for (const auto& child : n.childrenShared()) {
                    if (child) self(self, *child);
                }
            };
            collect_names(collect_names, *residual.node());
        }

        // Build active_variables from FE fields + coupled symbols.
        for (auto fid : trial_fields) {
            rec.active_variables.push_back(analysis::VariableKey::field(fid));
        }
        for (const auto& name : scan.boundary_functional_names) {
            auto vk = analysis::VariableKey::named(
                analysis::VariableKind::BoundaryFunctional, name);
            rec.active_variables.push_back(vk);
            rec.boundary_functional_dependencies.push_back(vk);
        }
        for (const auto& name : scan.auxiliary_state_names) {
            auto vk = analysis::VariableKey::named(
                analysis::VariableKind::AuxiliaryState, name);
            rec.active_variables.push_back(vk);
            rec.auxiliary_state_dependencies.push_back(vk);
        }

        // Generalized auxiliary input dependencies.
        for (const auto& name : scan.auxiliary_input_names) {
            auto vk = analysis::VariableKey::named(
                analysis::VariableKind::AuxiliaryInput, name);
            rec.active_variables.push_back(vk);
            rec.auxiliary_input_dependencies.push_back(vk);
        }

        // Auxiliary output dependencies.
        for (const auto& name : scan.auxiliary_output_names) {
            auto vk = analysis::VariableKey::named(
                analysis::VariableKind::AuxiliaryOutput, name);
            rec.active_variables.push_back(vk);
            rec.auxiliary_output_dependencies.push_back(vk);
        }

        // Auto-resolve AuxiliaryInputSymbol and AuxiliaryOutputSymbol.
        if (!scan.auxiliary_input_names.empty() || !scan.auxiliary_output_names.empty()) {
            // Build input name→slot map from the registry.
            std::unordered_map<std::string, std::size_t> input_slots;
            if (auto* reg = system.auxiliaryInputRegistryIfPresent()) {
                for (const auto& name : scan.auxiliary_input_names) {
                    if (reg->hasInput(name)) {
                        input_slots[name] = reg->slotOf(name);
                    }
                }
            }

            // Build output name→stable-id map from deployed models.
            std::unordered_map<std::string, std::size_t> output_ids;
            for (const auto& name : scan.auxiliary_output_names) {
                std::size_t output_id;
                auto slash = name.find('/');
                if (slash != std::string::npos) {
                    auto inst = name.substr(0, slash);
                    auto oname = name.substr(slash + 1);
                    output_id = system.auxiliaryOutputIdOf(inst, oname);
                } else {
                    output_id = system.auxiliaryOutputIdOf(name);
                }
                if (output_id != static_cast<std::size_t>(-1)) {
                    output_ids[name] = output_id;
                }
            }

            const auto default_field =
                fields.empty() ? INVALID_FIELD_ID : fields.front();
            std::unordered_map<std::string, std::vector<analysis::DomainKind>>
                consumer_domains_by_output;
            collectAuxiliaryOutputConsumerDomains(
                *residual.node(), consumer_domains_by_output);
            for (const auto& [qualified_name, output_id] : output_ids) {
                auto domains_it = consumer_domains_by_output.find(qualified_name);
                const auto& consumer_domains =
                    (domains_it != consumer_domains_by_output.end() &&
                     !domains_it->second.empty())
                    ? domains_it->second
                    : rec.active_domains;
                for (const auto domain : consumer_domains) {
                    analysis::AuxiliaryOutputConsumerRecord consumer;
                    consumer.output_id = static_cast<std::uint32_t>(output_id);
                    consumer.qualified_output_name = qualified_name;
                    consumer.operator_tag = op;
                    consumer.minimum_cell_quadrature_order = options.minimum_cell_quadrature_order;
                    consumer.domain_kind = domain;
                    consumer.reference_field = default_field;
                    consumer.test_field = default_field;
                    consumer.trial_field = default_field;
                    rec.auxiliary_output_consumers.push_back(std::move(consumer));
                }
            }

            // An inlined output names the states it keeps with their
            // instance; bind each to the system slot that reads that
            // instance's storage.
            auto bind_output_states = [&](const forms::FormExpr& lowered_output) {
                return lowered_output.transformNodes(
                    [&](const forms::FormExprNode& n) -> std::optional<forms::FormExpr> {
                        if (n.type() != forms::FormExprType::AuxiliaryStateSymbol) {
                            return std::nullopt;
                        }
                        const auto state_name = n.symbolName();
                        FE_THROW_IF(!state_name, InvalidStateException,
                                    "installFormulation: unnamed auxiliary state in an inlined output");
                        return forms::FormExpr::auxiliaryStateRef(
                            system.bindAuxiliaryStateReference(*state_name));
                    });
            };
            auto resolve_aux_metadata = [&](const forms::FormExprNode& node)
                -> std::optional<forms::FormExpr> {
                auto sym = node.symbolName();
                if (!sym) return std::nullopt;
                const std::string nm{*sym};
                if (node.type() == forms::FormExprType::AuxiliaryInputSymbol) {
                    auto it = input_slots.find(nm);
                    if (it != input_slots.end())
                        return forms::FormExpr::auxiliaryInputRef(
                            static_cast<std::uint32_t>(it->second));
                }
                if (node.type() == forms::FormExprType::AuxiliaryOutputSymbol) {
                    auto it = output_ids.find(nm);
                    if (it != output_ids.end()) {
                        return forms::FormExpr::auxiliaryOutputRef(
                            static_cast<std::uint32_t>(it->second));
                    }
                    if (auto lowered_output = system.loweredAuxiliaryOutputExpr(nm)) {
                        return bind_output_states(*lowered_output);
                    }
                }
                return std::nullopt;
            };
            auto resolve_aux_assembly = [&](const forms::FormExprNode& node)
                -> std::optional<forms::FormExpr> {
                auto sym = node.symbolName();
                if (!sym) return std::nullopt;
                const std::string nm{*sym};
                if (node.type() == forms::FormExprType::AuxiliaryInputSymbol) {
                    auto it = input_slots.find(nm);
                    if (it != input_slots.end())
                        return forms::FormExpr::auxiliaryInputRef(
                            static_cast<std::uint32_t>(it->second));
                }
                if (node.type() == forms::FormExprType::AuxiliaryOutputSymbol) {
                    if (auto lowered_output = system.loweredAuxiliaryOutputExpr(nm)) {
                        return bind_output_states(*lowered_output);
                    }
                    auto it = output_ids.find(nm);
                    if (it != output_ids.end())
                        return forms::FormExpr::auxiliaryOutputRef(
                            static_cast<std::uint32_t>(it->second));
                }
                return std::nullopt;
            };
            metadata_resolved = metadata_resolved.transformNodes(resolve_aux_metadata);
            resolved = resolved.transformNodes(resolve_aux_assembly);

            // Preserve AuxiliaryOutputRef in metadata_resolved whenever an
            // output id exists. The assembly expression may still be lowered
            // to a direct form, but the stored metadata expression needs the
            // stable output reference so monolithic dR/d(output) coupling can
            // be recovered exactly during operator assembly.
            rec.residual_expr = metadata_resolved.nodeShared();
        }

        // Block couplings: discover actual active blocks from the per-test
        // decomposition. For each test block, check which StateField/TrialFunction
        // symbols appear to determine the actual (test, trial) couplings.
        // This avoids false dense NxN coupling for zero blocks.
        if (fields.size() > 1) {
            auto test_blocks = splitByTestFunction(resolved, system, fields);
            if (test_blocks.size() == fields.size()) {
                for (std::size_t ti = 0; ti < fields.size(); ++ti) {
                    if (!test_blocks[ti].isValid()) continue;
                    // Check which fields this test block references
                    const auto state_fields =
                        gatherResidualDependencies(
                            *test_blocks[ti].node(),
                            install_options.compiler_options.geometry_sensitivity);
                    for (std::size_t tj = 0; tj < trial_fields.size(); ++tj) {
                        if (state_fields.contains(trial_fields[tj])) {
                            rec.block_couplings.emplace_back(fields[ti], trial_fields[tj]);
                        }
                    }
                    // Pure source rows (no StateField dependencies) produce no
                    // block_couplings entries. This is correct: block_couplings
                    // documents Jacobian block structure, and a pure forcing
                    // term has zero Jacobian contribution.
                }
            } else {
                // splitByTestFunction could not decompose the expression.
                // Fall back to conservative dense coupling.
                for (auto test_f : fields) {
                    for (auto trial_f : trial_fields) {
                        rec.block_couplings.emplace_back(test_f, trial_f);
                    }
                }
            }
            // Note: if splitting succeeds but all rows are pure-source (no
            // StateField dependencies), block_couplings stays empty. This is
            // correct: it means the Jacobian has no block structure.
        } else if (fields.size() == 1) {
            // Only record a self-coupling if the resolved has trial dependency
            // (TrialFunction or StateField). Source-only residuals (f*v) have
            // no Jacobian block.
            const bool has_trial_dep = resolved.hasTrial() ||
                (resolved.node() && hasStateFieldNodes(*resolved.node())) ||
                (resolved.node() &&
                 hasLevelSetCutDomainSensitivity(
                     install_options.compiler_options.geometry_sensitivity));
            if (has_trial_dep) {
                if (resolved.node()) {
                    const auto state_fields =
                        gatherResidualDependencies(*resolved.node(),
                                                   install_options.compiler_options.geometry_sensitivity);
                    for (auto trial_f : trial_fields) {
                        if (state_fields.empty() || state_fields.contains(trial_f)) {
                            rec.block_couplings.emplace_back(fields[0], trial_f);
                        }
                    }
                } else {
                    rec.block_couplings.emplace_back(fields[0], fields[0]);
                }
            }
        }
        if (install_options.compiler_options.geometry_sensitivity.mode ==
                forms::GeometrySensitivityMode::MeshMotionUnknowns &&
            install_options.compiler_options.geometry_sensitivity.mesh_motion_field !=
                INVALID_FIELD_ID &&
            resolved.node() != nullptr &&
            variesWithMeshGeometry(*resolved.node(), install_options.compiler_options.geometry_sensitivity)) {
            const FieldId mesh_trial =
                install_options.compiler_options.geometry_sensitivity.mesh_motion_field;
            if (std::find(trial_fields.begin(), trial_fields.end(), mesh_trial) !=
                trial_fields.end()) {
                for (auto test_f : fields) {
                    const auto already_present =
                        std::find(rec.block_couplings.begin(),
                                  rec.block_couplings.end(),
                                  std::make_pair(test_f, mesh_trial)) !=
                        rec.block_couplings.end();
                    if (!already_present) {
                        rec.block_couplings.emplace_back(test_f, mesh_trial);
                    }
                }
            }
        }

        // Variable couplings: FE fields coupled to each other, plus FE↔boundary/aux links.
        for (const auto& bf : rec.boundary_functional_dependencies) {
            for (auto fid : trial_fields) {
                rec.variable_couplings.emplace_back(
                    analysis::VariableKey::field(fid), bf);
            }
        }
        for (const auto& aux : rec.auxiliary_state_dependencies) {
            for (auto fid : trial_fields) {
                rec.variable_couplings.emplace_back(
                    analysis::VariableKey::field(fid), aux);
            }
        }

        // Determine affine_split_succeeded by attempting the split on the resolved.
        // This is a lightweight structural walk of the DAG — no compilation involved.
        {
            forms::AffineResidualOptions affine_opts;
            affine_opts.allow_time_derivatives = false;
            affine_opts.allow_interior_face_terms = false;
            auto split = forms::trySplitAffineResidual(resolved, affine_opts);
            rec.affine_split_succeeded = split.has_value();
        }

        // Per-block resolved handles.
        if (fields.size() == 1) {
            // Single-field: the whole resolved is the single block.
            rec.block_residual_exprs.push_back(
                {{fields[0], fields[0]}, metadata_resolved.nodeShared()});
        } else {
            // Multi-field: split by test function to get per-test sub-expressions.
            // Each sub-expression F_i(u1,...,uN; v_i) contains terms for one test field.
            // We store them keyed by (test_field, test_field) — the trial splitting
            // is done by the form compiler during Jacobian block compilation.
            auto test_blocks = splitByTestFunction(metadata_resolved, system, fields);
            if (test_blocks.size() == fields.size()) {
                for (std::size_t i = 0; i < fields.size(); ++i) {
                    if (test_blocks[i].isValid()) {
                        rec.block_residual_exprs.push_back(
                            {{fields[i], fields[i]}, test_blocks[i].nodeShared()});
                    }
                }
            }
        }

        // Lower only physical formulations into normalized
        // ContributionDescriptors. Measurement-only operators retain their
        // FormulationRecord for provenance without altering gauge resolution
        // or any other physical problem analysis.
        if (rec.contributes_to_problem_analysis) {
            pending_contributions = analysis::lowerFormulation(rec);
        }
    }

    if (options.contributes_to_problem_analysis) {
        requireUnknownsAreTrialFields(system, std::span<const FieldId>(trial_fields), resolved);
    }

    const auto num_test = countUniqueTestSpaces(*resolved.node());
    FE_THROW_IF(num_test == 0, InvalidArgumentException,
                "installFormulation: resolved contains no TestFunction");

    // Analysis metadata is committed only after installation succeeds.
    const auto commitRecord = [&]() {
        for (auto& c : pending_contributions) {
            system.addContribution(std::move(c));
        }
        system.addFormulationRecord(std::move(rec));
        system
            .commitPreparedFormBoundExteriorBoundaryMeasurePolicies(
                std::move(
                    form_bound_exterior_boundary_measure_policies));
        system
            .commitPreparedFormBoundGeneratedBoundaryNitscheTracePolicies(
                std::move(
                    form_bound_generated_boundary_nitsche_policies));
    };

    // Transactional installation: snapshot operator state, rollback on failure.
    return system.executeWithOperatorRollback_([&]() -> CoupledResidualKernels {

    if (num_test == 1 && trial_fields.size() == 1) {
        // Single-field path.
        FE_THROW_IF(system.fieldRecord(fields[0]).scope == FieldScope::Global ||
                        containsGlobalIntegral(*resolved.node()),
                    NotImplementedException,
                    "installFormulation: a global multiplier is installed with the fields it "
                    "constrains (for example {u, lambda}); a one-field formulation cannot hold a "
                    "global row or a dGlobal() term");
        FE_THROW_IF(fields.size() != 1, InvalidArgumentException,
                    "installFormulation: expression has 1 TestFunction space but " +
                    std::to_string(fields.size()) + " fields provided");

        // If the expression uses StateField nodes, lower them to TrialFunction.
        forms::FormExpr lowered = resolved;
        const bool has_state = resolved.node() && hasStateFieldNodes(*resolved.node());
        if (has_state) {
            lowered = lowerStateFields(resolved, fields[0], system);
        }

        KernelPtr kernel;
        const bool is_source_only = !lowered.hasTrial();
        if (!is_source_only) {
            // Normal resolved with trial dependency → full resolved install
            kernel = installResidualForm(system, op, fields[0], fields[0], lowered, install_options);
        } else {
            // Source-only resolved (e.g., f*v) → install as linear vector-only kernel
            forms::FormCompiler compiler(install_options.compiler_options);
            auto ir = compiler.compileLinear(lowered);
            const auto dispatch = analyzeDispatch(ir);
            kernel = std::make_shared<forms::FormKernel>(std::move(ir));
            kernel = maybeWrapForJIT(std::move(kernel), install_options);
            kernel->setMinimumCellQuadratureOrder(install_options.minimum_cell_quadrature_order);
            registerKernel(
                system,
                op,
                fields[0],
                fields[0],
                dispatch,
                kernel,
                install_options.source_component_tag);
        }

        CoupledResidualKernels out;
        out.residual = {kernel};
        if (!is_source_only) {
            out.jacobian_blocks = {{kernel}};
        } else {
            out.jacobian_blocks = {{nullptr}};
        }
        commitRecord();
        return out;
    }

    // Multi-field path: build an explicit mixed-kernel plan with either a
    // MixedBlockKernelSet or MonolithicCellKernel for cell-domain work.
    auto result = installCoupledResidualMixed(
        system, op, fields, trial_fields, resolved, install_options);

    commitRecord();

    return result;

    }); // executeWithOperatorRollback_
}

CoupledResidualKernels installFormulation(
    FESystem& system,
    const OperatorTag& op,
    std::initializer_list<FieldId> fields,
    const forms::FormExpr& residual,
    const FormInstallOptions& options)
{
    const std::span<const FieldId> span(fields.begin(), fields.size());
    return installFormulation(system, op, span, residual, options);
}

CoupledResidualMetadata installFormulationWithMetadata(
    FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> fields,
    const forms::FormExpr& residual,
    const FormInstallOptions& options,
    const analysis::FormAnalysisBridgeOptions& metadata_options)
{
    const auto formulation_begin = system.formulationRecords().size();
    const auto contribution_begin = system.contributionDescriptors().size();

    auto kernels = installFormulation(system, op, fields, residual, options);

    const auto& formulations = system.formulationRecords();
    FE_THROW_IF(formulations.size() != formulation_begin + 1u,
                InvalidArgumentException,
                "installFormulationWithMetadata: expected exactly one formulation record from installFormulation");

    const auto& all_contributions = system.contributionDescriptors();
    std::vector<analysis::ContributionDescriptor> installed_contributions;
    installed_contributions.reserve(all_contributions.size() - contribution_begin);
    for (auto it = all_contributions.begin() +
                   static_cast<std::ptrdiff_t>(contribution_begin);
         it != all_contributions.end();
         ++it) {
        installed_contributions.push_back(*it);
    }

    auto bridge_options = metadata_options;
    const auto effective_compiler_options =
        withLevelSetCutDomainSensitivity(options.compiler_options, system);
    bridge_options.geometry_sensitivity =
        effective_compiler_options.geometry_sensitivity;

    CoupledResidualMetadata result;
    result.kernels = std::move(kernels);
    result.analysis = analysis::buildFormAnalysisMetadata(
        formulations.back(), installed_contributions, bridge_options);
    return result;
}

CoupledResidualMetadata installFormulationWithMetadata(
    FESystem& system,
    const OperatorTag& op,
    std::initializer_list<FieldId> fields,
    const forms::FormExpr& residual,
    const FormInstallOptions& options,
    const analysis::FormAnalysisBridgeOptions& metadata_options)
{
    const std::span<const FieldId> span(fields.begin(), fields.size());
    return installFormulationWithMetadata(
        system, op, span, residual, options, metadata_options);
}

// ============================================================================
// installMixedBilinear
// ============================================================================

std::vector<std::vector<KernelPtr>>
installMixedBilinear(
    FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> test_fields,
    std::span<const FieldId> trial_fields,
    const forms::FormExpr& bilinear,
    const FormInstallOptions& options)
{
    FE_THROW_IF(test_fields.empty(), InvalidArgumentException,
                "installMixedBilinear: empty test field list");
    FE_THROW_IF(trial_fields.empty(), InvalidArgumentException,
                "installMixedBilinear: empty trial field list");
    FE_THROW_IF(!bilinear.isValid(), InvalidArgumentException,
                "installMixedBilinear: invalid form expression");

    auto install_options = options;
    // Pre-split bilinear forms cannot infer residual-level cut-domain shape
    // terms.  Keep equation-level cell restrictions as geometry-constant
    // cut-volume routing; callers that need a phi block must install that
    // block explicitly.
    populateLevelSetCutDomainSpaces(
        install_options.compiler_options.geometry_sensitivity, system);
    validateGeometrySensitivityField(system, install_options.compiler_options.geometry_sensitivity);
    FE_THROW_IF(
        hasLevelSetCutDomainSensitivity(
            install_options.compiler_options.geometry_sensitivity),
        InvalidArgumentException,
        "installMixedBilinear: level-set cut-domain geometry sensitivity is a "
        "residual-level tangent and cannot be inferred from a pre-split "
        "bilinear form; use installCoupledResidual()/installFormulation() or "
        "install explicit differentiated bilinear forms with GeometryConstant "
        "sensitivity");

    forms::FormCompiler compiler(install_options.compiler_options);
    auto mir = compiler.compileMixed(bilinear, forms::FormKind::Bilinear);

    FE_THROW_IF(test_fields.size() != mir.numTestFields(), InvalidArgumentException,
                "installMixedBilinear: expression has " + std::to_string(mir.numTestFields()) +
                " test spaces but " + std::to_string(test_fields.size()) + " test fields provided");
    FE_THROW_IF(trial_fields.size() != mir.numTrialFields(), InvalidArgumentException,
                "installMixedBilinear: expression has " + std::to_string(mir.numTrialFields()) +
                " trial spaces but " + std::to_string(trial_fields.size()) + " trial fields provided");

    return system.executeWithOperatorRollback_([&]() {
        return installMixedFormIR(system, op, test_fields, trial_fields, mir, install_options);
    });
}

// ============================================================================
// installMixedLinear
// ============================================================================

std::vector<KernelPtr>
installMixedLinear(
    FESystem& system,
    const OperatorTag& op,
    std::span<const FieldId> test_fields,
    const forms::FormExpr& linear,
    const FormInstallOptions& options)
{
    FE_THROW_IF(test_fields.empty(), InvalidArgumentException,
                "installMixedLinear: empty test field list");
    FE_THROW_IF(!linear.isValid(), InvalidArgumentException,
                "installMixedLinear: invalid form expression");

    forms::FormCompiler compiler(options.compiler_options);
    auto mir = compiler.compileMixed(linear, forms::FormKind::Linear);

    FE_THROW_IF(test_fields.size() != mir.numTestFields(), InvalidArgumentException,
                "installMixedLinear: expression has " + std::to_string(mir.numTestFields()) +
                " test spaces but " + std::to_string(test_fields.size()) + " test fields provided");

    // compileMixed() produces a 1-column layout for linear forms (synthetic
    // trial column). Map it to placeholder trial FieldIds for installation.
    const auto n_trial = mir.numTrialFields();
    std::vector<FieldId> trial_fields_vec;
    if (n_trial <= test_fields.size()) {
        trial_fields_vec.assign(test_fields.begin(), test_fields.begin() + static_cast<std::ptrdiff_t>(n_trial));
    } else {
        trial_fields_vec.resize(n_trial, test_fields[0]);
    }

    return system.executeWithOperatorRollback_([&]() {
        std::vector<KernelPtr> result(test_fields.size());
        auto block_kernels = installMixedFormIR(system, op, test_fields,
                                                 std::span<const FieldId>(trial_fields_vec), mir, options);

        for (std::size_t i = 0; i < test_fields.size() && i < block_kernels.size(); ++i) {
            if (!block_kernels[i].empty()) {
                result[i] = block_kernels[i][0];
            }
        }
        return result;
    });
}

} // namespace systems
} // namespace FE
} // namespace svmp
