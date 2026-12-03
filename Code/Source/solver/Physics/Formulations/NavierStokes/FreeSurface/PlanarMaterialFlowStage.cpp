/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "PlanarMaterialFlowStage.h"
#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Constraints/GaugeRegistry.h"
#include "FE/Constraints/NormalComponentConstraint.h"
#include "FE/Interfaces/PlanarMaterialCut.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/FormsInstaller.h"
#include "FE/Systems/PlanarMaterialP1Field.h"

#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <string_view>
#include <tuple>

namespace svmp::Physics::formulations::navier_stokes::free_surface {
namespace {
using FE::GlobalIndex;
using FE::Real;
namespace fs = FE::systems;
using Coefficient = FE::constraints::BoundaryNormalFluxMoment;

struct WetCellPressureWork {
    std::array<GlobalIndex, 3> support;
    std::array<std::array<Real, 2>, 3> work;
};

std::array<std::array<Real, 2>, 3> pressureWorkOnTriangle(
    const FE::assembly::IMeshAccess& mesh, GlobalIndex cell, Real measure)
{
    std::vector<std::array<Real, 3>> x;
    mesh.getCellCoordinates(cell, x);
    if (mesh.getCellType(cell) != FE::ElementType::Triangle3 || x.size() != 3)
        throw std::invalid_argument("carried pressure work requires an affine Triangle3");
    const Real ax = x[1][0] - x[0][0], ay = x[1][1] - x[0][1];
    const Real bx = x[2][0] - x[0][0], by = x[2][1] - x[0][1];
    const Real scale = -measure / (ax * by - ay * bx);
    // Constant pressure multiplies -div(v). Triangle3 test gradients are
    // constant, so integrating with the assembly rule gives these six entries.
    return {{{scale * (ay - by), scale * (bx - ax)},
             {scale * by, -scale * bx}, {-scale * ay, scale * ax}}};
}

bool significant(Real work, Real scale)
{
    return std::abs(work) > 64 * std::numeric_limits<Real>::epsilon() * scale;
}

class PlanarMaterialPressureWork final : public fs::GlobalKernel {
public:
    PlanarMaterialPressureWork(const PlanarMaterialFlowDomain& fluid,
                              std::vector<FE::forms::ExteriorBoundaryMeasure> weak_walls)
        : u_(fluid.velocity), p_(fluid.pressure), marker_(fluid.marker), weak_walls_(std::move(weak_walls))
    {}

    std::string name() const override { return "PlanarMaterialPressureWork:" + std::to_string(marker_); }

    void invalidateCertificate() noexcept { certified_stage_.reset(); }

    void addSparsityCouplings(const fs::FESystem& system, FE::sparsity::SparsityPattern&) const override
    {
        validate(system, false);
    }

    FE::assembly::AssemblyResult assemble(const fs::FESystem& system, const fs::AssemblyRequest&,
        const fs::SystemStateView&, FE::assembly::GlobalSystemView*, FE::assembly::GlobalSystemView*) override
    {
        validate(system, true);
        return {};
    }

private:
    [[noreturn]] void unavailable(GlobalIndex root, std::string_view reason) const
    {
        throw std::runtime_error("carried wet component at pressure support row " + std::to_string(root) +
            " (interface marker " + std::to_string(marker_) + "): " + std::string(reason));
    }

    void validate(const fs::FESystem& system, bool assembly) const
    {
#if FE_HAS_MPI
        const fs::CollectiveCommunicator comm(system.dofHandler().mpiComm());
#else
        const fs::CollectiveCommunicator comm;
#endif
        const auto* context = system.cutIntegrationContext();
        if (!context || !context->materialTrajectoryBinding(marker_)) {
            // The initial setup is also used to allocate the level-set seed.
            if (assembly)
                throw std::runtime_error("carried pressure solve requires a frozen material stage");
            return;
        }
        const auto layout = system.feLayoutRevisionState();
        const auto stage = std::tuple{context->contentRevision(), layout.dof_layout,
                                     layout.constraint_layout, system.meshAccess().geometryRevision()};
        if (assembly && !fs::collectiveAnyTrue(certified_stage_ != stage, comm))
            return;
        certify(system, *context, comm);
        certified_stage_ = stage;
    }

    void certify(const fs::FESystem& system, const FE::assembly::CutIntegrationContext& context,
                 const fs::CollectiveCommunicator& comm) const
    {
        const auto& mesh = system.meshAccess();
        const auto& pressure = system.fieldDofHandler(p_).getDofMap();
        const auto& velocity = system.fieldDofHandler(u_).getDofMap();
        const auto np = pressure.getNumDofs();
        const auto u0 = system.fieldDofOffset(u_), p0 = system.fieldDofOffset(p_);
        const auto& affine = system.constraints();
        std::vector<WetCellPressureWork> cells;
        std::vector<std::uint64_t> local_incidence;
        std::exception_ptr failure;
        try {
            const auto* maps = context.fieldDofMaps().get();
            if (!maps || !maps->contains(&pressure) || !maps->contains(&velocity) ||
                velocity.getNumDofs() != 2 * np)
                throw std::runtime_error("carried pressure solve requires matching P1 wet field maps");
            constexpr auto side = FE::geometry::CutIntegrationSide::Negative;
            for (const auto index : context.generatedVolumeRuleIndexSpanForMarkerAndSide(marker_, side)) {
                const auto& rule = context.volumeRules().at(index);
                const auto cell = rule.provenance.parent_entity;
                if (!mesh.isOwnedCell(cell)) continue;
                const auto* trajectory = context.materialTrajectory(index);
                if (!trajectory)
                    throw std::runtime_error("missing trajectory quadrature for carried pressure work");
                const auto measure = context.physicalVolumeRuleMeasure(mesh, trajectory->rule);
                if (!(measure > 0) || !std::isfinite(measure))
                    throw std::runtime_error("invalid positive-area rule for carried pressure work");
                const auto source = rule.provenance.source_stable_id;
                const auto p = maps->select(&pressure, source)->getCellDofs(cell);
                const auto u = maps->select(&velocity, source)->getCellDofs(cell);
                if (p.size() != 3 || u.size() != 6)
                    throw std::runtime_error("carried pressure work requires P1 basis rows on each wet region");
                auto& entry = cells.emplace_back();
                entry.work = pressureWorkOnTriangle(mesh, cell, measure);
                for (std::size_t i = 0; i < p.size(); ++i) {
                    if (u[i] != 2 * p[i] || u[3 + i] != 2 * p[i] + 1)
                        throw std::runtime_error("carried pressure and velocity use different scalar supports");
                    entry.support[i] = p[i];
                    local_incidence.push_back(static_cast<std::uint64_t>(p[i]));
                }
            }
        } catch (...) {
            failure = std::current_exception();
        }
        fs::requireCollectivePhasePreparation(failure, comm, "carried pressure support");

        const auto incidence = fs::collectiveGatherWords(local_incidence, comm, "carried pressure supports");
        if (incidence.empty())
            throw std::runtime_error("carried pressure solve has no positive-area wet component");
        std::vector<GlobalIndex> parents(static_cast<std::size_t>(np));
        std::iota(parents.begin(), parents.end(), GlobalIndex{0});
        auto root = [&](GlobalIndex row) {
            auto i = static_cast<std::size_t>(row);
            while (parents[i] != static_cast<GlobalIndex>(i)) {
                parents[i] = parents[static_cast<std::size_t>(parents[i])];
                i = static_cast<std::size_t>(parents[i]);
            }
            return static_cast<GlobalIndex>(i);
        };
        // Every positive-area region joins all three test supports. Shared
        // rows then join its neighbors, including across distinct owners.
        for (std::size_t i = 0; i < incidence.size(); i += 3) {
            for (std::size_t j = 1; j < 3; ++j) {
                const auto a = root(static_cast<GlobalIndex>(incidence[i]));
                const auto b = root(static_cast<GlobalIndex>(incidence[i + j]));
                parents[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
            }
        }
        std::set<GlobalIndex> components;
        for (GlobalIndex i = 0; i < np; ++i) components.insert(root(i));

        // Apply the transpose of the closed homogeneous prolongation to the
        // pressure column, then sum contributions from every owning cell.
        struct Moment { Real value{}, scale{}; };
        std::map<std::pair<GlobalIndex, GlobalIndex>, Moment> moments;
        std::vector<std::uint64_t> words;
        std::vector<std::size_t> prescribed;
        failure = {};
        try {
            const auto add = [&](const Coefficient& entry) {
                const auto component = root((entry.row - u0) / 2);
                const auto add_master = [&](GlobalIndex master, Real weight) {
                    if (master < u0 || master >= u0 + 2 * np || root((master - u0) / 2) != component)
                        unavailable(component, "a velocity constraint couples different wet supports");
                    auto& out = moments[{component, master}];
                    out.value += weight * entry.value;
                    out.scale += std::abs(weight) * entry.scale;
                };
                if (const auto line = affine.getConstraint(entry.row)) {
                    for (const auto& master : line->entries) add_master(master.master_dof, master.weight);
                } else {
                    add_master(entry.row, 1.);
                }
            };
            for (const auto& cell : cells) {
                for (std::size_t i = 0; i < cell.support.size(); ++i) {
                    const auto row = u0 + 2 * cell.support[i];
                    const auto& [x, y] = cell.work[i];
                    const auto scale = std::hypot(x, y);
                    if (!std::isfinite(scale))
                        unavailable(root(cell.support[i]), "nonfinite volume pressure work");
                    add({row, x, scale});
                    add({row + 1, y, scale});
                }
            }
            // PSPG and the ghost penalty differentiate pressure and vanish
            // on this shift. The prescribed tractions are independent of p.
            // Velocity Nitsche adds +p(v dot n) on its actual wetted walls.
            if (!weak_walls_.empty()) {
                for (const auto& moment : FE::constraints::boundaryNormalFluxMoments(system, u_, weak_walls_))
                    add(moment);
            }
            for (const auto& [key, value] : moments) {
                words.insert(words.end(), {static_cast<std::uint64_t>(key.first),
                    static_cast<std::uint64_t>(key.second), std::bit_cast<std::uint64_t>(value.value),
                    std::bit_cast<std::uint64_t>(value.scale)});
            }
            const auto& owned = system.dofHandler().getPartition().locallyOwned();
            affine.forEach([&](const auto& line) {
                const auto row = line.slave_dof;
                if (row < p0 || row >= p0 + np || !owned.contains(row)) return;
                const auto component = root(row - p0);
                Real change = 1., scale = 1.;
                for (const auto& entry : line.entries) {
                    const auto master = entry.master_dof;
                    if (master < p0 || master >= p0 + np || root(master - p0) != component)
                        unavailable(component, "a pressure constraint couples different wet supports");
                    change -= entry.weight;
                    scale += std::abs(entry.weight);
                }
                // A pressure value (or other physical affine datum) can
                // exclude the shift directly, without adding any gauge row.
                if (significant(change, scale)) prescribed.push_back(static_cast<std::size_t>(component));
            });
        } catch (...) {
            failure = std::current_exception();
        }
        fs::requireCollectivePhasePreparation(failure, comm, "carried pressure work");
        const auto fixed = fs::collectiveIndexUnion(std::move(prescribed), np, comm, "carried pressure data");
        for (const auto region : fixed) components.erase(static_cast<GlobalIndex>(region));
        const auto all = fs::collectiveGatherWords(words, comm, "carried reduced pressure work");
        moments.clear();
        for (std::size_t i = 0; i < all.size(); i += 4) {
            auto& m = moments[{static_cast<GlobalIndex>(all[i]), static_cast<GlobalIndex>(all[i + 1])}];
            m.value += std::bit_cast<Real>(all[i + 2]);
            m.scale += std::bit_cast<Real>(all[i + 3]);
        }
        for (const auto& [key, m] : moments) {
            if (!std::isfinite(m.value) || !std::isfinite(m.scale))
                unavailable(key.first, "nonfinite reduced pressure work");
            if (significant(m.value, m.scale)) components.erase(key.first);
        }
        if (!components.empty())
            unavailable(*components.begin(), "constant pressure has zero work on all admissible test directions");
    }

    FE::FieldId u_, p_;
    int marker_;
    std::vector<FE::forms::ExteriorBoundaryMeasure> weak_walls_;
    using StageRevisions = std::tuple<std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t>;
    mutable std::optional<StageRevisions> certified_stage_;
};
class CarriedPressureDependencies {
public:
    using FormExpr = FE::forms::FormExpr;
    using Kind = FE::forms::FormExprType;
    using ModelValue = fs::FESystem::AuxiliaryModelValueKind;

    CarriedPressureDependencies(const fs::FESystem& system, const FormExpr& pressure_test,
        FE::FieldId pressure, std::string_view subject, const FE::forms::FormExprNode* intrinsic_pressure)
        : system_(system), inputs_(system.auxiliaryInputRegistryIfPresent()), pressure_test_(pressure_test),
          pressure_(pressure), prefix_("IncompressibleNavierStokesVMSModule: carried " + std::string(subject)),
          intrinsic_pressure_(intrinsic_pressure) {}

    void check(const FormExpr& expression, std::string_view source = {}, bool input_producer = false)
    {
        fs::forEachNodeThroughLawBodies(expression, [&](const auto& node, const auto*) {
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
                if (&node != intrinsic_pressure_)
                    checkField(node.fieldId().value_or(FE::INVALID_FIELD_ID), source);
                break;
            default:
                break;
            }
        });
    }

private:
    void checkField(FE::FieldId field, std::string_view source) const
    {
        if (!system_.hasField(field))
            throw std::invalid_argument(prefix_ + " requires bound FE field reads");
        // A frozen read still uses current coefficients in the physical residual.
        if (field == pressure_) {
            const auto dependency = source.empty() ? std::string{} : " through " + std::string(source);
            throw std::invalid_argument(prefix_ + " reads the current liquid pressure" + dependency +
                                        "; absolute pressure certification requires independent coefficients");
        }
    }

    void requireSystemBinding(bool input_producer, std::string_view source) const
    {
        if (input_producer)
            throw std::invalid_argument(prefix_ + " has an unresolved producer dependency in " + std::string(source));
    }

    void checkInput(std::string_view name)
    {
        if (name.empty() || !inputs_ || !inputs_->hasInput(name))
            throw std::invalid_argument(prefix_ + " has an unresolved auxiliary input '" +
                                        std::string(name.empty() ? "<slot>" : name) + "'");
        const auto [entry, added] = input_visits_.try_emplace(std::string(name), Visit::Active);
        if (!added) {
            if (entry->second == Visit::Active)
                throw std::invalid_argument(prefix_ + " has a cyclic auxiliary input '" + std::string(name) + "'");
            return;
        }
        const auto source = "auxiliary input '" + std::string(name) + "'";
        if (const auto* producer = inputs_->producerExpression(name)) {
            // Scalar law bodies without space terminals need the carried dimension.
            check(*producer * pressure_test_, source, true);
        } else if (!inputs_->isDirectUserData(name)) {
            throw std::invalid_argument(prefix_ + " cannot establish pressure independence of " + source);
        }
        entry->second = Visit::Checked;
    }

    void checkOutput(std::optional<std::string_view> name, std::optional<std::uint32_t> slot)
    {
        const auto id = name ? system_.auxiliaryOutputIdOf(*name)
                             : slot.value_or(std::numeric_limits<std::uint32_t>::max());
        // A bound reference stores the stable output ID, rather than a
        // position in the runtime output buffer.
        const auto* output = system_.auxiliaryOutputDescriptor(id);
        if (!output)
            throw std::invalid_argument(prefix_ + " has an unresolved auxiliary output '" +
                                        std::string(name.value_or("<slot>")) + "'");
        checkModel(output->instance_name + "/" + output->output_name, ModelValue::Output);
        // Only output symbols are substituted by name in the installed residual.
        // A coefficient can also read the same deployed output by stable ID.
        if (name && checked_output_symbols_.emplace(*name).second) {
            if (const auto lowered = system_.loweredAuxiliaryOutputExpr(*name))
                check(*lowered * pressure_test_, "auxiliary output '" + std::string(*name) + "'");
        }
    }

    void checkModel(std::string_view qualified_name, ModelValue kind)
    {
        if (!checked_models_.emplace(kind, qualified_name).second)
            return;
        const auto source = (kind == ModelValue::Output ? "auxiliary output '" : "auxiliary state '") +
                            std::string(qualified_name) + "'";
        fs::FESystem::AuxiliaryModelDependencies dependencies;
        try {
            dependencies = system_.auxiliaryModelDependencies(qualified_name, kind);
        } catch (const std::invalid_argument& error) {
            throw std::invalid_argument(prefix_ + " cannot establish pressure independence of " + source +
                                        " (" + error.what() + ")");
        }
        for (const auto field : dependencies.current_fields)
            checkField(field, source);
        for (const auto& input : dependencies.inputs)
            checkInput(input);
        for (const auto& expression : dependencies.coupled_expressions)
            check(expression * pressure_test_, source);
    }

    enum class Visit { Active, Checked };
    const fs::FESystem& system_;
    const fs::AuxiliaryInputRegistry* inputs_;
    const FormExpr& pressure_test_;
    FE::FieldId pressure_;
    const std::string prefix_;
    const FE::forms::FormExprNode* intrinsic_pressure_;
    std::map<std::string, Visit> input_visits_;
    std::set<std::pair<ModelValue, std::string>> checked_models_;
    std::set<std::string> checked_output_symbols_;
};
} // namespace

void requireCarriedPressureIndependent(const fs::FESystem& system, const FE::forms::FormExpr& expression,
    const FE::forms::FormExpr& pressure_test, FE::FieldId pressure, std::string_view subject,
    const FE::forms::FormExprNode* intrinsic_pressure)
{
    CarriedPressureDependencies(system, pressure_test, pressure, subject, intrinsic_pressure).check(expression);
}

void requirePlanarMaterialPressureWork(fs::FESystem& system, const std::string& operator_tag,
    const PlanarMaterialFlowDomain& fluid, std::vector<FE::forms::ExteriorBoundaryMeasure> weak_walls)
{
    system.gaugeRegistry().delegateScalarConstants(fluid.pressure);
    const auto work = std::make_shared<PlanarMaterialPressureWork>(fluid, std::move(weak_walls));
    system.addGlobalKernel(operator_tag, work);
    // Rollback restores the old constraint revisions. A retry can reach the
    // same numbers with different affine rows, even with the same context.
    system.addCutIntegrationContextUpdateCallback({
        .name = work->name(),
        .callback = [work](const FE::assembly::CutIntegrationContext*) { work->invalidateCertificate(); }
    });
}

PlanarMaterialFlowStage preparePlanarMaterialFlowStage(const FE::systems::FESystem& system,
    const FE::interfaces::PlanarMaterialCut& cut, FE::Real map_elapsed, FE::Real assembly_elapsed)
{
#if FE_HAS_MPI
    const FE::systems::CollectiveCommunicator comm(system.activeMpiCommunicator());
#else
    const FE::systems::CollectiveCommunicator comm;
#endif
    const auto* fluid = system.findAttachment<PlanarMaterialFlowDomain>();
    const auto* frozen = system.cutIntegrationContext();
    const auto& mesh = system.meshAccess();
    PlanarMaterialFlowStage stage;
    std::exception_ptr failure;
    try {
        if (!fluid || !frozen || fluid->marker != cut.domain.marker() ||
            fluid->domain_id != cut.domain.request().generated_domain_id)
            throw std::invalid_argument("material flow stage requires its registered liquid and frozen cut");
    } catch (...) {
        failure = std::current_exception();
    }
    FE::systems::requireCollectivePhasePreparation(failure, comm, "material flow domain");
    auto layout = FE::dofs::buildPlanarMaterialP1Layout(cut, mesh, comm);
    try {
        stage.layout = std::make_shared<FE::dofs::PlanarMaterialP1Layout>(std::move(layout));
    } catch (...) {
        failure = std::current_exception();
    }
    FE::systems::requireCollectivePhasePreparation(failure, comm, "material flow layout");
    const auto u = FE::systems::buildPlanarMaterialP1Field(stage.layout, cut, mesh, 2, comm);
    const auto p = FE::systems::buildPlanarMaterialP1Field(stage.layout, cut, mesh, 1, comm);
    try {
        auto fields = frozen->fieldDofMaps()
            ? std::make_shared<FE::assembly::CutFieldDofMaps>(*frozen->fieldDofMaps())
            : std::make_shared<FE::assembly::CutFieldDofMaps>();
        fields->removeBinding(fluid->velocity);
        fields->removeBinding(fluid->pressure);
        u.registerMaps(*fields, fluid->velocity);
        p.registerMaps(*fields, fluid->pressure);
        stage.context = frozen->withPlanarMaterialTrajectory(cut, map_elapsed, assembly_elapsed, std::move(fields));
    } catch (...) {
        failure = std::current_exception();
    }
    FE::systems::requireCollectivePhasePreparation(failure, comm, "material flow stage");
    return stage;
}
} // namespace svmp::Physics::formulations::navier_stokes::free_surface
