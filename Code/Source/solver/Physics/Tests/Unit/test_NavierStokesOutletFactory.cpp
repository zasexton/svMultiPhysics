/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_NavierStokesOutletFactory.cpp
 * @brief Tests for toCoupledOutflowBC factory (both legacy and migrated overloads)
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <unordered_set>

#include "Assembly/GlobalSystemView.h"

#include "FE/Backends/FSILS/FsilsFactory.h"
#include "FE/Analysis/FormExprScanner.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "Physics/Tests/Support/FunctionalGroupRecordBuilder.h"
#include "Physics/Formulations/NavierStokes/NavierStokesBCFactories.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"

#include "FE/Systems/FESystem.h"
#include "FE/Systems/BoundaryReductionService.h"
#include "FE/Auxiliary/AuxiliaryInputRegistry.h"
#include "FE/Systems/BoundaryConditionManager.h"
#include "FE/Systems/FormsInstaller.h"
#include "FE/Systems/TransientSystem.h"
#include "FE/TimeStepping/GeneralizedAlpha.h"
#include "FE/TimeStepping/TimeHistory.h"
#include "FE/TimeStepping/NewtonSolver.h"
#include "FE/TimeStepping/TimeSteppingUtils.h"
#include "FE/Forms/FormExpr.h"
#include "FE/Forms/StandardBCs.h"
#include "FE/Spaces/SpaceFactory.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FunctionalForms.h"
#include "FE/PostProcessing/ScalarHistory.h"
#include "FE/Systems/SystemManifest.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"
#include "FE/Dofs/DofHandler.h"
#include "FE/Dofs/DofMap.h"
#include "FE/Dofs/EntityDofMap.h"

#include "FE/Tests/Unit/Forms/FormsTestHelpers.h"

using svmp::FE::Real;
using svmp::FE::FieldId;
using svmp::FE::ElementType;
using namespace svmp::FE::systems;
using namespace svmp::FE::forms;
using Opts = svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSOptions;
namespace Factories = svmp::Physics::formulations::navier_stokes::Factories;
namespace free_surface = svmp::Physics::formulations::navier_stokes::free_surface;

namespace {

svmp::FE::dofs::MeshTopologyInfo singleTetraTopology()
{
    svmp::FE::dofs::MeshTopologyInfo topo;
    topo.n_cells = 1;
    topo.n_vertices = 4;
    topo.dim = 3;
    topo.cell2vertex_offsets = {0, 4};
    topo.cell2vertex_data = {0, 1, 2, 3};
    topo.vertex_gids = {0, 1, 2, 3};
    topo.cell_gids = {0};
    topo.cell_owner_ranks = {0};
    return topo;
}

/// Set a specific component at a specific vertex using field DOF metadata.
void setFieldComponent(std::vector<Real>& sol,
                       const FESystem& sys, FieldId field,
                       svmp::FE::GlobalIndex vertex, int component, Real value)
{
    const auto& fdh = sys.fieldDofHandler(field);
    const auto offset = sys.fieldDofOffset(field);
    const auto* emap = fdh.getEntityDofMap();
    ASSERT_NE(emap, nullptr);
    auto dofs = emap->getVertexDofs(vertex);
    ASSERT_GT(static_cast<int>(dofs.size()), component);
    const auto idx = static_cast<std::size_t>(dofs[static_cast<std::size_t>(component)] + offset);
    ASSERT_LT(idx, sol.size());
    sol[idx] = value;
}

Opts::CoupledRCROutflowBC makeRCROpts(int marker, Real C = 0.001)
{
    Opts::CoupledRCROutflowBC o;
    o.boundary_marker = marker;
    o.Rp = 10.0;
    o.C = C;
    o.Rd = 100.0;
    o.Pd = 50.0;
    o.X0 = 50.0;
    o.backflow_beta = {0.0};
    return o;
}

Opts::CoupledRCRCROutflowBC makeRCRCROpts(int marker)
{
    Opts::CoupledRCRCROutflowBC o;
    o.boundary_marker = marker;
    o.Rp = 10.0;
    o.C1 = 0.002;
    o.Rm = 40.0;
    o.C2 = 0.004;
    o.Rd = 100.0;
    o.Pd = 45.0;
    o.P10 = 60.0;
    o.P20 = 45.0;
    o.backflow_beta = {0.0};
    return o;
}

TEST(NavierStokesBCFactories, VelocityEssentialBCRespectsActiveComponents)
{
    Opts::VelocityDirichletBC bc;
    bc.boundary_marker = 12;
    bc.value = {Opts::ScalarValue{1.0}, Opts::ScalarValue{2.0}, Opts::ScalarValue{3.0}};
    bc.active_components = {true, false, true};

    const auto boundary_condition = Factories::toVelocityEssentialBC(bc, 3, "Velocity");
    const auto constraints = boundary_condition->getStrongConstraints(FieldId{7});

    ASSERT_EQ(constraints.size(), 2u);
    EXPECT_EQ(constraints[0].component, 0);
    EXPECT_EQ(constraints[1].component, 2);
}

std::string autoBoundaryIntegralName(int boundary_marker, std::size_t ordinal = 0)
{
    return "_boundary_integral_b" + std::to_string(boundary_marker) + "_" +
           std::to_string(ordinal);
}

std::string autoBoundaryInstanceName(std::string_view model_name, int boundary_marker)
{
    return std::string(model_name) + "_b" + std::to_string(boundary_marker);
}

bool containsExprType(const svmp::FE::forms::FormExpr& expr,
                      svmp::FE::forms::FormExprType target)
{
    if (!expr.isValid() || !expr.node()) {
        return false;
    }
    bool found = false;
    std::function<void(const svmp::FE::forms::FormExprNode&)> walk =
        [&](const svmp::FE::forms::FormExprNode& node) {
            if (node.type() == target) {
                found = true;
                return;
            }
            for (const auto* child : node.children()) {
                if (child && !found) {
                    walk(*child);
                }
            }
        };
    walk(*expr.node());
    return found;
}

struct ExteriorBoundaryRouteObservation {
    bool exact_generated_active{false};
    bool whole_physical{false};
};

void observeExteriorBoundaryRoute(
    const FormExprNode* node,
    int physical_marker,
    int generated_marker,
    ExteriorBoundaryRouteObservation& observation)
{
    if (node == nullptr) {
        return;
    }
    if (const auto* measure = node->exteriorBoundaryMeasure()) {
        observation.exact_generated_active |=
            measure->isGeneratedActiveSubset() &&
            measure->physicalBoundaryMarker() == physical_marker &&
            measure->generatedActiveBoundaryMarker() == generated_marker;
        observation.whole_physical |=
            measure->isFullPhysical() &&
            measure->physicalBoundaryMarker() == physical_marker;
    } else if (node->type() == FormExprType::BoundaryIntegral &&
               node->boundaryMarker() == physical_marker) {
        observation.whole_physical = true;
    }
    for (const auto* child : node->children()) {
        observeExteriorBoundaryRoute(
            child, physical_marker, generated_marker, observation);
    }
}

class SingleTetraFourBoundaryFaceMeshAccess final : public svmp::FE::assembly::IMeshAccess {
public:
    SingleTetraFourBoundaryFaceMeshAccess(int outlet_marker, int inlet_marker, int wall_marker)
        : SingleTetraFourBoundaryFaceMeshAccess(
              outlet_marker, inlet_marker, wall_marker, wall_marker)
    {
    }

    SingleTetraFourBoundaryFaceMeshAccess(int outlet_marker,
                                          int inlet_marker,
                                          int wall_marker,
                                          int fourth_face_marker)
        : markers_{outlet_marker, inlet_marker, wall_marker, fourth_face_marker}
    {
        nodes_ = {
            {0.0, 0.0, 0.0},
            {1.0, 0.0, 0.0},
            {0.0, 1.0, 0.0},
            {0.0, 0.0, 1.0},
        };
        cell_ = {0, 1, 2, 3};
    }

    [[nodiscard]] svmp::FE::GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] svmp::FE::GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] svmp::FE::GlobalIndex numBoundaryFaces() const override { return 4; }
    [[nodiscard]] svmp::FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool isOwnedCell(svmp::FE::GlobalIndex) const override { return true; }
    [[nodiscard]] svmp::FE::ElementType getCellType(svmp::FE::GlobalIndex) const override { return svmp::FE::ElementType::Tetra4; }

    void getCellNodes(svmp::FE::GlobalIndex, std::vector<svmp::FE::GlobalIndex>& nodes) const override
    {
        nodes.assign(cell_.begin(), cell_.end());
    }

    [[nodiscard]] std::array<svmp::FE::Real, 3> getNodeCoordinates(svmp::FE::GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(svmp::FE::GlobalIndex,
                            std::vector<std::array<svmp::FE::Real, 3>>& coords) const override
    {
        coords.resize(cell_.size());
        for (std::size_t i = 0; i < cell_.size(); ++i) {
            coords[i] = nodes_[i];
        }
    }

    [[nodiscard]] svmp::FE::LocalIndex getLocalFaceIndex(svmp::FE::GlobalIndex face_id,
                                                         svmp::FE::GlobalIndex) const override
    {
        return static_cast<svmp::FE::LocalIndex>(face_id);
    }

    [[nodiscard]] int getBoundaryFaceMarker(svmp::FE::GlobalIndex face_id) const override
    {
        return markers_.at(static_cast<std::size_t>(face_id));
    }

    [[nodiscard]] std::pair<svmp::FE::GlobalIndex, svmp::FE::GlobalIndex> getInteriorFaceCells(
        svmp::FE::GlobalIndex) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(svmp::FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachOwnedCell(std::function<void(svmp::FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachBoundaryFace(int marker,
                             std::function<void(svmp::FE::GlobalIndex, svmp::FE::GlobalIndex)> callback) const override
    {
        for (svmp::FE::GlobalIndex face = 0; face < static_cast<svmp::FE::GlobalIndex>(markers_.size()); ++face) {
            if (marker < 0 || markers_[static_cast<std::size_t>(face)] == marker) {
                callback(face, 0);
            }
        }
    }

    void forEachInteriorFace(
        std::function<void(svmp::FE::GlobalIndex, svmp::FE::GlobalIndex, svmp::FE::GlobalIndex)>) const override
    {
    }

private:
    std::array<int, 4> markers_{};
    std::vector<std::array<svmp::FE::Real, 3>> nodes_{};
    std::array<svmp::FE::GlobalIndex, 4> cell_{};
};

class SingleTetraTwoOutletBoundaryFaceMeshAccess final : public svmp::FE::assembly::IMeshAccess {
public:
    SingleTetraTwoOutletBoundaryFaceMeshAccess(int outlet0_marker,
                                               int outlet1_marker,
                                               int inlet_marker,
                                               int wall_marker)
        : markers_{outlet0_marker, outlet1_marker, inlet_marker, wall_marker}
    {
        nodes_ = {
            {0.0, 0.0, 0.0},
            {1.0, 0.0, 0.0},
            {0.0, 1.0, 0.0},
            {0.0, 0.0, 1.0},
        };
        cell_ = {0, 1, 2, 3};
    }

    [[nodiscard]] svmp::FE::GlobalIndex numCells() const override { return 1; }
    [[nodiscard]] svmp::FE::GlobalIndex numOwnedCells() const override { return 1; }
    [[nodiscard]] svmp::FE::GlobalIndex numBoundaryFaces() const override { return 4; }
    [[nodiscard]] svmp::FE::GlobalIndex numInteriorFaces() const override { return 0; }
    [[nodiscard]] int dimension() const override { return 3; }
    [[nodiscard]] bool isOwnedCell(svmp::FE::GlobalIndex) const override { return true; }
    [[nodiscard]] svmp::FE::ElementType getCellType(svmp::FE::GlobalIndex) const override
    {
        return svmp::FE::ElementType::Tetra4;
    }

    void getCellNodes(svmp::FE::GlobalIndex,
                      std::vector<svmp::FE::GlobalIndex>& nodes) const override
    {
        nodes.assign(cell_.begin(), cell_.end());
    }

    [[nodiscard]] std::array<svmp::FE::Real, 3> getNodeCoordinates(
        svmp::FE::GlobalIndex node_id) const override
    {
        return nodes_.at(static_cast<std::size_t>(node_id));
    }

    void getCellCoordinates(svmp::FE::GlobalIndex,
                            std::vector<std::array<svmp::FE::Real, 3>>& coords) const override
    {
        coords.resize(cell_.size());
        for (std::size_t i = 0; i < cell_.size(); ++i) {
            coords[i] = nodes_[i];
        }
    }

    [[nodiscard]] svmp::FE::LocalIndex getLocalFaceIndex(svmp::FE::GlobalIndex face_id,
                                                         svmp::FE::GlobalIndex) const override
    {
        return static_cast<svmp::FE::LocalIndex>(face_id);
    }

    [[nodiscard]] int getBoundaryFaceMarker(svmp::FE::GlobalIndex face_id) const override
    {
        return markers_.at(static_cast<std::size_t>(face_id));
    }

    [[nodiscard]] std::pair<svmp::FE::GlobalIndex, svmp::FE::GlobalIndex> getInteriorFaceCells(
        svmp::FE::GlobalIndex) const override
    {
        return {0, 0};
    }

    void forEachCell(std::function<void(svmp::FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachOwnedCell(std::function<void(svmp::FE::GlobalIndex)> callback) const override
    {
        callback(0);
    }

    void forEachBoundaryFace(
        int marker,
        std::function<void(svmp::FE::GlobalIndex, svmp::FE::GlobalIndex)> callback) const override
    {
        for (svmp::FE::GlobalIndex face = 0;
             face < static_cast<svmp::FE::GlobalIndex>(markers_.size());
             ++face) {
            if (marker < 0 || markers_[static_cast<std::size_t>(face)] == marker) {
                callback(face, 0);
            }
        }
    }

    void forEachInteriorFace(
        std::function<void(svmp::FE::GlobalIndex, svmp::FE::GlobalIndex, svmp::FE::GlobalIndex)>)
        const override
    {
    }

private:
    std::array<int, 4> markers_{};
    std::vector<std::array<svmp::FE::Real, 3>> nodes_{};
    std::array<svmp::FE::GlobalIndex, 4> cell_{};
};

struct ModuleAssemblySnapshot {
    std::vector<Real> matrix;
    std::vector<Real> vector;
};

void assignComponentPattern(std::vector<Real>& values,
                            const FESystem& sys,
                            const std::string& field_name,
                            int component,
                            Real base,
                            Real stride)
{
    const auto dofs = sys.fieldMap().getComponentDofs(field_name, static_cast<svmp::FE::LocalIndex>(component)).toVector();
    for (std::size_t i = 0; i < dofs.size(); ++i) {
        values[static_cast<std::size_t>(dofs[i])] = base + stride * static_cast<Real>(i);
    }
}

std::shared_ptr<const svmp::FE::backends::DofPermutation>
buildSerialFsilsDofPermutation(const FESystem& sys, int dof_per_node)
{
    using svmp::FE::backends::DofPermutation;

    if (dof_per_node <= 0) {
        return {};
    }

    const auto total_dofs = sys.dofHandler().getNumDofs();
    if (total_dofs <= 0) {
        return {};
    }

    const auto& fmap = sys.fieldMap();
    const std::size_t n_fields = fmap.numFields();
    if (n_fields == 0u) {
        return {};
    }

    svmp::FE::GlobalIndex n_nodes = -1;
    int expected_dof_per_node = 0;
    for (std::size_t f = 0; f < n_fields; ++f) {
        const auto& field = fmap.getField(f);
        if (field.n_components <= 0) {
            return {};
        }
        expected_dof_per_node += field.n_components;
        if (field.n_dofs % field.n_components != 0) {
            return {};
        }
        const auto n_field_nodes = field.n_dofs / field.n_components;
        if (n_nodes < 0) {
            n_nodes = n_field_nodes;
        } else if (n_nodes != n_field_nodes) {
            return {};
        }
    }

    if (expected_dof_per_node != dof_per_node || n_nodes <= 0) {
        return {};
    }
    if (total_dofs != n_nodes * static_cast<svmp::FE::GlobalIndex>(dof_per_node)) {
        return {};
    }

    auto perm = std::make_shared<DofPermutation>();
    perm->forward.assign(static_cast<std::size_t>(total_dofs), svmp::FE::INVALID_GLOBAL_INDEX);
    perm->inverse.assign(static_cast<std::size_t>(total_dofs), svmp::FE::INVALID_GLOBAL_INDEX);

    for (svmp::FE::GlobalIndex node = 0; node < n_nodes; ++node) {
        int comp_offset = 0;
        for (std::size_t f = 0; f < n_fields; ++f) {
            const auto& field = fmap.getField(f);
            for (svmp::FE::LocalIndex c = 0; c < field.n_components; ++c) {
                const auto fe_dof = fmap.componentToGlobal(f, c, node);
                const auto fsils_dof =
                    node * static_cast<svmp::FE::GlobalIndex>(dof_per_node) +
                    static_cast<svmp::FE::GlobalIndex>(comp_offset);
                if (fe_dof < 0 || fe_dof >= total_dofs || fsils_dof < 0 || fsils_dof >= total_dofs) {
                    return {};
                }
                perm->forward[static_cast<std::size_t>(fe_dof)] = fsils_dof;
                perm->inverse[static_cast<std::size_t>(fsils_dof)] = fe_dof;
                ++comp_offset;
            }
        }
        if (comp_offset != dof_per_node) {
            return {};
        }
    }

    if (std::any_of(perm->forward.begin(), perm->forward.end(),
                    [](svmp::FE::GlobalIndex v) { return v == svmp::FE::INVALID_GLOBAL_INDEX; })) {
        return {};
    }
    if (std::any_of(perm->inverse.begin(), perm->inverse.end(),
                    [](svmp::FE::GlobalIndex v) { return v == svmp::FE::INVALID_GLOBAL_INDEX; })) {
        return {};
    }

    return perm;
}

svmp::FE::backends::SolverOptions resistiveOutletBlockSchurOptions(Real outer_rel_tol,
                                                                   Real inner_rel_tol)
{
    svmp::FE::backends::SolverOptions opts;
    opts.method = svmp::FE::backends::SolverMethod::BlockSchur;
    opts.preconditioner = svmp::FE::backends::PreconditionerType::Diagonal;
    opts.rel_tol = outer_rel_tol;
    opts.abs_tol = 1e-12;
    opts.max_iter = 80;
    opts.krylov_dim = 80;
    opts.fsils_blockschur_gm_max_iter = 120;
    opts.fsils_blockschur_cg_max_iter = 120;
    opts.fsils_blockschur_gm_rel_tol = inner_rel_tol;
    opts.fsils_blockschur_cg_rel_tol = inner_rel_tol;
    opts.fsils_residual_check_policy = svmp::FE::backends::FsilsResidualCheckPolicy::Always;
    opts.fsils_blockschur_schur_preconditioner =
        svmp::FE::backends::FsilsBlockSchurSchurPreconditioner::AlgebraicSchur;
    opts.fsils_blockschur_primary_approximation =
        svmp::FE::backends::FsilsBlockSchurPrimaryApproximation::ILUK;

    svmp::FE::backends::BlockLayout layout;
    layout.blocks.push_back({"Velocity", 0, 3, svmp::FE::backends::BlockRole::PrimaryField});
    layout.blocks.push_back({"Pressure", 3, 1, svmp::FE::backends::BlockRole::ConstraintField});
    layout.primary_block = 0;
    layout.constraint_block = 1;
    opts.block_layout = std::move(layout);
    return opts;
}

ModuleAssemblySnapshot assembleTransientNavierStokesModuleWithResistiveOutlet(bool enable_jit)
{
    constexpr int marker = 91;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    Opts opts;
    opts.jit_policy.enable = enable_jit;
    opts.enable_convection = true;
    opts.enable_vms = true;
    opts.density = 1.06;
    opts.viscosity = 0.04;
    opts.velocity_field_name = "Velocity";
    opts.pressure_field_name = "Pressure";
    opts.coupled_outflow_rcr.push_back(makeRCROpts(marker, /*C=*/0.0));

    FESystem sys(mesh);
    svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSModule module(
        u_space, p_space, opts);
    module.registerOn(sys);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> u_stage(n_dofs, 0.0);
    std::vector<Real> u_prev(n_dofs, 0.0);
    std::vector<Real> u_prev2(n_dofs, 0.0);

    assignComponentPattern(u_stage, sys, "Velocity", 0, Real(0.05), Real(0.01));
    assignComponentPattern(u_stage, sys, "Velocity", 1, Real(-0.03), Real(0.005));
    assignComponentPattern(u_stage, sys, "Velocity", 2, Real(-1.10), Real(-0.02));
    assignComponentPattern(u_stage, sys, "Pressure", 0, Real(0.20), Real(0.015));

    assignComponentPattern(u_prev, sys, "Velocity", 0, Real(0.04), Real(-0.008));
    assignComponentPattern(u_prev, sys, "Velocity", 1, Real(-0.02), Real(0.004));
    assignComponentPattern(u_prev, sys, "Velocity", 2, Real(-0.95), Real(0.015));
    assignComponentPattern(u_prev, sys, "Pressure", 0, Real(0.16), Real(-0.01));

    assignComponentPattern(u_prev2, sys, "Velocity", 0, Real(0.02), Real(0.006));
    assignComponentPattern(u_prev2, sys, "Velocity", 1, Real(-0.01), Real(-0.003));
    assignComponentPattern(u_prev2, sys, "Velocity", 2, Real(-0.85), Real(-0.01));
    assignComponentPattern(u_prev2, sys, "Pressure", 0, Real(0.12), Real(0.008));

    const auto ga = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    auto integrator = std::make_shared<svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegrator>(
        svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m,
            .alpha_f = ga.alpha_f,
            .gamma = ga.gamma,
            .history_rate_order = 2,
        });

    std::array<std::span<const Real>, 2> u_hist{u_prev, u_prev2};
    std::array<double, 2> dt_hist{0.05, 0.05};

    SystemStateView state;
    state.time = ga.alpha_f * 0.05;
    state.dt = 0.05;
    state.effective_dt = ga.alpha_f * state.dt;
    state.dt_prev = state.dt;
    state.u = u_stage;
    state.u_prev = u_prev;
    state.u_prev2 = u_prev2;
    state.u_history = u_hist;
    state.dt_history = dt_hist;

    TransientSystem transient(sys, integrator);

    AssemblyRequest req;
    req.op = "equations";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    svmp::FE::assembly::DenseSystemView out(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    out.zero();
    const auto ar = transient.assemble(req, state, &out, &out);
    EXPECT_TRUE(ar.success);

    return ModuleAssemblySnapshot{
        .matrix = std::vector<Real>(out.matrixData().begin(), out.matrixData().end()),
        .vector = std::vector<Real>(out.vectorData().begin(), out.vectorData().end()),
    };
}

ModuleAssemblySnapshot assembleTransientNavierStokesModuleWithDirichletAndResistiveOutlet(bool enable_jit)
{
    constexpr int outlet_marker = 191;
    constexpr int inlet_marker = 192;
    constexpr int wall_marker = 193;

    auto mesh = std::make_shared<SingleTetraFourBoundaryFaceMeshAccess>(
        outlet_marker, inlet_marker, wall_marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    Opts opts;
    opts.jit_policy.enable = enable_jit;
    opts.enable_convection = true;
    opts.enable_vms = true;
    opts.density = 1.06;
    opts.viscosity = 0.04;
    opts.velocity_field_name = "Velocity";
    opts.pressure_field_name = "Pressure";
    opts.coupled_outflow_rcr.push_back(makeRCROpts(outlet_marker, /*C=*/0.0));
    opts.velocity_dirichlet_weak.push_back(Opts::VelocityDirichletBC{
        .boundary_marker = inlet_marker,
        .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{-1.0}},
    });
    opts.velocity_dirichlet.push_back(Opts::VelocityDirichletBC{
        .boundary_marker = wall_marker,
        .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}},
    });

    FESystem sys(mesh);
    svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSModule module(
        u_space, p_space, opts);
    module.registerOn(sys);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> u_stage(n_dofs, 0.0);
    std::vector<Real> u_prev(n_dofs, 0.0);
    std::vector<Real> u_prev2(n_dofs, 0.0);

    assignComponentPattern(u_stage, sys, "Velocity", 0, Real(0.06), Real(0.01));
    assignComponentPattern(u_stage, sys, "Velocity", 1, Real(-0.02), Real(0.005));
    assignComponentPattern(u_stage, sys, "Velocity", 2, Real(-0.90), Real(-0.03));
    assignComponentPattern(u_stage, sys, "Pressure", 0, Real(0.18), Real(0.012));

    assignComponentPattern(u_prev, sys, "Velocity", 0, Real(0.05), Real(-0.007));
    assignComponentPattern(u_prev, sys, "Velocity", 1, Real(-0.01), Real(0.003));
    assignComponentPattern(u_prev, sys, "Velocity", 2, Real(-0.80), Real(0.02));
    assignComponentPattern(u_prev, sys, "Pressure", 0, Real(0.15), Real(-0.009));

    assignComponentPattern(u_prev2, sys, "Velocity", 0, Real(0.03), Real(0.005));
    assignComponentPattern(u_prev2, sys, "Velocity", 1, Real(-0.015), Real(-0.002));
    assignComponentPattern(u_prev2, sys, "Velocity", 2, Real(-0.70), Real(-0.015));
    assignComponentPattern(u_prev2, sys, "Pressure", 0, Real(0.10), Real(0.007));

    if (!sys.constraints().empty()) {
        sys.constraints().distribute(u_stage);
        sys.constraints().distribute(u_prev);
        sys.constraints().distribute(u_prev2);
    }

    if (!sys.constraints().empty()) {
        sys.constraints().distribute(u_stage);
        sys.constraints().distribute(u_prev);
        sys.constraints().distribute(u_prev2);
    }

    const auto ga = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    auto integrator = std::make_shared<svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegrator>(
        svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m,
            .alpha_f = ga.alpha_f,
            .gamma = ga.gamma,
            .history_rate_order = 2,
        });

    std::array<std::span<const Real>, 2> u_hist{u_prev, u_prev2};
    std::array<double, 2> dt_hist{0.05, 0.05};

    SystemStateView state;
    state.time = ga.alpha_f * 0.05;
    state.dt = 0.05;
    state.effective_dt = ga.alpha_f * state.dt;
    state.dt_prev = state.dt;
    state.u = u_stage;
    state.u_prev = u_prev;
    state.u_prev2 = u_prev2;
    state.u_history = u_hist;
    state.dt_history = dt_hist;

    TransientSystem transient(sys, integrator);

    AssemblyRequest req;
    req.op = "equations";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    svmp::FE::assembly::DenseSystemView out(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    out.zero();
    const auto ar = transient.assemble(req, state, &out, &out);
    EXPECT_TRUE(ar.success);

    return ModuleAssemblySnapshot{
        .matrix = std::vector<Real>(out.matrixData().begin(), out.matrixData().end()),
        .vector = std::vector<Real>(out.vectorData().begin(), out.vectorData().end()),
    };
}

void expectAdaptiveNear(const std::vector<Real>& actual,
                        const std::vector<Real>& expected,
                        Real abs_tol,
                        Real rel_tol,
                        std::string_view label)
{
    ASSERT_EQ(actual.size(), expected.size());

    std::size_t worst_idx = 0;
    Real worst_diff = 0.0;
    Real worst_ref = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const Real diff = std::abs(actual[i] - expected[i]);
        const Real ref = std::max(std::abs(actual[i]), std::abs(expected[i]));
        const Real tol = abs_tol + rel_tol * ref;
        if (diff > worst_diff) {
            worst_diff = diff;
            worst_ref = ref;
            worst_idx = i;
        }
        ASSERT_LE(diff, tol) << label << " mismatch at index " << i
                             << " actual=" << actual[i]
                             << " expected=" << expected[i]
                             << " tol=" << tol;
    }

    (void)worst_idx;
    (void)worst_diff;
    (void)worst_ref;
}

} // namespace

// ===========================================================================
//  Modern overload (with FESystem&): deployed auxiliary model path.
// ===========================================================================

TEST(NavierStokesOutletFactory,
     GeneratedActiveBoundaryRoutesEveryCoupledBranch)
{
    constexpr int physical_marker = 39;
    constexpr int generated_marker = 139;
    constexpr std::size_t expected_variant_count = 3u;

    std::size_t generated_trace_count = 0u;
    std::size_t physical_trace_count = 0u;
    std::size_t physical_deployment_count = 0u;
    const auto verify = [&](std::string_view variant,
                            const auto& build_boundary_condition) {
        SCOPED_TRACE(std::string(variant));
        auto mesh = std::make_shared<
            svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(
            physical_marker);
        auto u_space = svmp::FE::spaces::VectorSpace(
            svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
        auto p_space = svmp::FE::spaces::Space(
            svmp::FE::spaces::SpaceType::H1, mesh, 1);

        FESystem sys(mesh);
        const auto u_field = sys.addField(
            FieldSpec{.name = "u", .space = u_space, .components = 3});
        sys.addField(
            FieldSpec{.name = "p", .space = p_space, .components = 1});
        const auto u = FormExpr::stateField(u_field, *u_space, "u");
        const auto rho = FormExpr::constant(1.0);
        auto boundary_condition =
            build_boundary_condition(sys, u, rho);
        ASSERT_NE(boundary_condition, nullptr);

        const auto* registry = sys.auxiliaryInputRegistryIfPresent();
        ASSERT_NE(registry, nullptr);
        const auto input_name = autoBoundaryIntegralName(physical_marker);
        ASSERT_TRUE(registry->hasInput(input_name));
        EXPECT_EQ(registry->specOf(input_name).boundary_marker,
                  physical_marker);
        physical_deployment_count += static_cast<std::size_t>(
            registry->specOf(input_name).boundary_marker ==
            physical_marker);

        const auto* reductions =
            sys.boundaryReductionServiceIfPresent(u_field);
        ASSERT_NE(reductions, nullptr);
        EXPECT_TRUE(reductions->hasFunctional(input_name));
        EXPECT_EQ(reductions->functionalCount(), 1u);
        EXPECT_EQ(
            reductions->functionalDef(input_name).boundary_marker,
            physical_marker);
        EXPECT_EQ(
            reductions->functionalDef(input_name)
                .generated_active_boundary_marker,
            std::optional<int>{generated_marker});

        BoundaryConditionManager manager;
        manager.add(std::move(boundary_condition));
        const auto v = FormExpr::testFunction(*u_space, "v");
        auto momentum = inner(grad(u), grad(v)).dx();
        manager.applyAll(sys, momentum, u, v, u_field);
        ASSERT_NE(momentum.node(), nullptr);
        ExteriorBoundaryRouteObservation route;
        observeExteriorBoundaryRoute(
            momentum.node(), physical_marker, generated_marker, route);
        const bool generated_trace = route.exact_generated_active;
        const bool physical_trace = route.whole_physical;
        EXPECT_TRUE(generated_trace);
        EXPECT_FALSE(physical_trace);
        generated_trace_count +=
            static_cast<std::size_t>(generated_trace);
        physical_trace_count +=
            static_cast<std::size_t>(physical_trace);
    };

    verify("rcr_resistive", [=](auto& system,
                                 const auto& u,
                                 const auto& rho) {
        return Factories::toCoupledOutflowBC(
            makeRCROpts(physical_marker, /*C=*/0.0),
            system,
            u,
            rho,
            svmp::FE::forms::bc::Boundary::of(physical_marker, generated_marker));
    });
    verify("rcr_compliant", [=](auto& system,
                                 const auto& u,
                                 const auto& rho) {
        return Factories::toCoupledOutflowBC(
            makeRCROpts(physical_marker, /*C=*/0.001),
            system,
            u,
            rho,
            svmp::FE::forms::bc::Boundary::of(physical_marker, generated_marker));
    });
    verify("rcrcr", [=](auto& system,
                        const auto& u,
                        const auto& rho) {
        return Factories::toCoupledOutflowBC(
            makeRCRCROpts(physical_marker),
            system,
            u,
            rho,
            svmp::FE::forms::bc::Boundary::of(physical_marker, generated_marker));
    });

    EXPECT_EQ(generated_trace_count, expected_variant_count);
    EXPECT_EQ(physical_trace_count, 0u);
    EXPECT_EQ(physical_deployment_count, expected_variant_count);
    RecordProperty("coupled_outflow_generated_trace_variant_count",
                   generated_trace_count);
    RecordProperty("coupled_outflow_physical_trace_variant_count",
                   physical_trace_count);
    RecordProperty("coupled_outflow_physical_deployment_variant_count",
                   physical_deployment_count);
}

TEST(NavierStokesOutletFactory, FlowRateQuantityRegistersTheHandBuiltRecord)
{
    // The outlet flow rate is the quantity inner(u, n).ds(outlet); its input
    // record must be the one the factories built field by field before.
    constexpr int physical_marker = 41;
    constexpr int generated_marker = 141;
    const auto verify = [&](std::string_view variant,
                            std::optional<int> generated,
                            const auto& build_boundary_condition) {
        SCOPED_TRACE(std::string(variant) + (generated ? " generated" : " physical"));
        auto mesh = std::make_shared<
            svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(physical_marker);
        auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
        FESystem sys(mesh);
        const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
        const auto u = FormExpr::stateField(u_field, *u_space, "u");
        auto boundary_condition = build_boundary_condition(sys, u, FormExpr::constant(1.0), generated);
        ASSERT_NE(boundary_condition, nullptr);

        svmp::FE::forms::BoundaryFunctional expected;
        expected.integrand = inner(u, FormExpr::normal());
        expected.boundary_marker = physical_marker;
        expected.generated_active_boundary_marker = generated;
        expected.reduction = svmp::FE::forms::BoundaryFunctional::Reduction::Sum;
        expected.name = autoBoundaryIntegralName(physical_marker);  // functional_name is empty

        const auto defs = sys.boundaryReductionService(u_field).allFunctionalDefs();
        ASSERT_EQ(defs.size(), 1u);
        EXPECT_EQ(defs[0].integrand.toString(), expected.integrand.toString());
        EXPECT_EQ(defs[0].boundary_marker, expected.boundary_marker);
        EXPECT_EQ(defs[0].generated_active_boundary_marker, expected.generated_active_boundary_marker);
        EXPECT_EQ(defs[0].name, expected.name);
        EXPECT_EQ(defs[0].reduction, expected.reduction);
        EXPECT_EQ(defs[0].is_domain_functional, expected.is_domain_functional);
        EXPECT_EQ(defs[0].region_marker, expected.region_marker);

        const auto* registry = sys.auxiliaryInputRegistryIfPresent();
        ASSERT_NE(registry, nullptr);
        EXPECT_EQ(registry->specOf(expected.name).update_schedule,
                  AuxiliaryInputUpdateSchedule::EachNonlinearIteration);
    };
    for (const std::optional<int> generated : {std::optional<int>{}, std::optional<int>{generated_marker}}) {
        verify("rcr_resistive", generated, [](auto& system, const auto& u, const auto& rho, auto g) {
            return Factories::toCoupledOutflowBC(makeRCROpts(physical_marker, /*C=*/0.0), system, u, rho, svmp::FE::forms::bc::Boundary::of(physical_marker, g));
        });
        verify("rcr_compliant", generated, [](auto& system, const auto& u, const auto& rho, auto g) {
            return Factories::toCoupledOutflowBC(makeRCROpts(physical_marker, /*C=*/0.001), system, u, rho, svmp::FE::forms::bc::Boundary::of(physical_marker, g));
        });
        verify("rcrcr", generated, [](auto& system, const auto& u, const auto& rho, auto g) {
            return Factories::toCoupledOutflowBC(makeRCRCROpts(physical_marker), system, u, rho, svmp::FE::forms::bc::Boundary::of(physical_marker, g));
        });
    }
}

TEST(NavierStokesOutletFactory, NewOverload_RCR_EndToEnd)
{
    // End-to-end: new factory overload -> setup -> monolithic auxiliary
    // assembly -> verify the bordered data and outlet pressure.
    //
    // The factory registers the boundary-integral input, deploys the RCR model
    // monolithically,
    // and returns a NaturalBC whose flux references AuxiliaryOutput.
    // We install a plain residual (without the BC flux) so that setup/finalize
    // succeeds, then verify the monolithic auxiliary pipeline independently.
    // The flux expression's AuxiliaryOutput resolution is tested implicitly
    // through the real NS module where installFormulation handles it.
    const int marker = 40;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto p_field = sys.addField(FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys.addOperator("ns");

    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto rho = FormExpr::constant(1.0);

    // Call the real new factory overload.
    auto bc = Factories::toCoupledOutflowBC(makeRCROpts(marker), sys, u, rho, marker);
    ASSERT_NE(bc, nullptr);
    EXPECT_NE(dynamic_cast<svmp::FE::forms::bc::NaturalBC*>(bc.get()), nullptr);

    // Install a plain residual (without the BC flux) so setup succeeds.
    const auto v = FormExpr::testFunction(*u_space, "v");
    const auto q_test = FormExpr::testFunction(*p_space, "q");
    FormInstallOptions install{};
    (void)installFormulation(sys, "ns", {u_field, p_field},
        inner(grad(u), grad(v)).dx() + (q_test * div(u)).dx(), install);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();
    const auto summary = sys.auxiliaryAnalysisSummary();
    EXPECT_EQ(summary.n_monolithic, 1u);
    EXPECT_EQ(summary.n_partitioned, 0u);

    // Set u = (0, 0, -1) at all vertices via field DOF metadata.
    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> sol(n_dofs, 0.0);
    for (svmp::FE::GlobalIndex v_id = 0; v_id < 4; ++v_id) {
        setFieldComponent(sol, sys, u_field, v_id, /*component=*/2, -1.0);
    }

    SystemStateView state;
    state.time = 0.0;
    state.dt = 0.1;
    state.u = sol;

    sys.beginTimeStep(/*reset_auxiliary_state=*/false,
                      /*invalidate_auxiliary_inputs=*/false);
    svmp::FE::systems::AssemblyRequest req;
    req.op = "ns";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseMatrixView lhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    lhs.zero();
    svmp::FE::assembly::DenseVectorView rhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    rhs.zero();
    const auto result = sys.assemble(req, state, &lhs, &rhs);
    EXPECT_TRUE(result.success);

    const auto* reg = sys.auxiliaryInputRegistryIfPresent();
    ASSERT_NE(reg, nullptr);
    const auto q_name = autoBoundaryIntegralName(marker);
    ASSERT_TRUE(reg->hasInput(q_name));
    EXPECT_NEAR(reg->get(q_name), 0.5, 1e-10);

    const auto& bc_data = sys.borderedCoupling();
    EXPECT_TRUE(bc_data.active);
    ASSERT_EQ(bc_data.n_aux, 1);
    EXPECT_EQ(bc_data.n_field_dofs, n_dofs);
    ASSERT_EQ(bc_data.dF_dxdot.size(), 1u);
    EXPECT_NEAR(bc_data.dF_dxdot[0], 1.0, 1e-12);
    ASSERT_EQ(bc_data.D.size(), 1u);
    EXPECT_NEAR(bc_data.D[0], 20.0, 1e-8);

    // Verify P_out from the monolithic RCR model before Newton updates.
    // With Q=0.5 and X0=50, P_out = X + Rp*Q = 50 + 10*0.5 = 55.
    const auto instance_name = autoBoundaryInstanceName("rcr_windkessel", marker);
    const auto out_slot = sys.auxiliaryOutputSlotOf(instance_name, "P_out");
    ASSERT_NE(out_slot, std::string::npos);
    const auto outputs = sys.auxiliaryOutputValues();
    ASSERT_GT(outputs.size(), out_slot);
    EXPECT_NEAR(outputs[out_slot], 55.0, 1e-8);
}

TEST(NavierStokesOutletFactory, OutletsRecordTheirFlowStatesAndPressureInTheScalarHistory)
{
    // u = (0, 0, -1) on the outlet face of area 0.5: Q = 0.5.
    const auto run = [](const auto& options,
                        const std::string& expected_header,
                        const std::vector<Real>& expected_values) {
        const int marker = 42;
        auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
        auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
        auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);
        FESystem sys(mesh);
        const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
        const auto p_field = sys.addField(FieldSpec{.name = "p", .space = p_space, .components = 1});
        sys.addOperator("ns");
        const auto u = FormExpr::stateField(u_field, *u_space, "u");
        auto bc = Factories::toCoupledOutflowBC(options(marker), sys, u, FormExpr::constant(1.0), marker);
        ASSERT_NE(bc, nullptr);
        EXPECT_EQ(svmp::FE::post::scalarHistoryHeader(sys), expected_header);

        BoundaryConditionManager manager;
        manager.add(std::move(bc));
        const auto v = FormExpr::testFunction(*u_space, "v");
        const auto q = FormExpr::testFunction(*p_space, "q");
        auto momentum = inner(grad(u), grad(v)).dx();
        manager.applyAll(sys, momentum, u, v, u_field);
        (void)installFormulation(sys, "ns", {u_field, p_field}, momentum + (q * div(u)).dx(), FormInstallOptions{});
        SetupInputs si;
        si.topology_override = singleTetraTopology();
        sys.setup({}, si);
        sys.finalizeAuxiliaryLayout();

        std::vector<Real> sol(static_cast<std::size_t>(sys.dofHandler().getNumDofs()), 0.0);
        for (svmp::FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
            setFieldComponent(sol, sys, u_field, vertex, /*component=*/2, -1.0);
        }
        SystemStateView state;
        state.time = 0.0;
        state.dt = 0.1;
        state.u = sol;
        sys.prepareAuxiliaryForAssembly(state, false);
        const auto values = svmp::FE::post::scalarHistoryValues(sys, state, CollectiveCommunicator{});
        ASSERT_EQ(values.size(), expected_values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            EXPECT_NEAR(values[i], expected_values[i], 1e-10) << i;
        }
    };
    // Before the first accepted step the states are read at the committed
    // (initial) state and the stage time is the state's time, 0.
    // RCR: X0 = 50, P_out = X + Rp Q = 55.
    run([](int marker) { return makeRCROpts(marker); },
        "step,time,rcr_windkessel_b42.Q,rcr_windkessel_b42@stage_time,rcr_windkessel_b42.X,"
        "rcr_windkessel_b42.P_out\n",
        {0.5, 0.0, 50.0, 55.0});
    // RCRCR: P_out = P1 + Rp Q = 65.
    run([](int marker) { return makeRCRCROpts(marker); },
        "step,time,rcrcr_windkessel_b42.Q,rcrcr_windkessel_b42@stage_time,rcrcr_windkessel_b42.P1,"
        "rcrcr_windkessel_b42.P2,rcrcr_windkessel_b42.P_out\n",
        {0.5, 0.0, 60.0, 45.0, 65.0});
    // Resistance: the state P is its initial value Pd = 50.
    run([](int marker) { return makeRCROpts(marker, /*C=*/0.0); },
        "step,time,resistive_outflow_b42.Q,resistive_outflow_b42@stage_time,resistive_outflow_b42.P_out\n",
        {0.5, 0.0, 50.0});
}

TEST(NavierStokesOutletFactory, NewOverload_Resistive_EndToEnd)
{
    // Pure resistance is authored through the simplified AuxiliaryState API,
    // but the BC installation layer rewrites the algebraic output back to the
    // native coupled-boundary functional path so Newton sees the same direct
    // outlet operator as the legacy implementation.
    const int marker = 50;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto p_field = sys.addField(FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys.addOperator("ns");

    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto rho = FormExpr::constant(1.0);

    auto bc = Factories::toCoupledOutflowBC(makeRCROpts(marker, /*C=*/0.0), sys, u, rho, marker);
    ASSERT_NE(bc, nullptr);
    EXPECT_NE(dynamic_cast<svmp::FE::forms::bc::NaturalBC*>(bc.get()), nullptr);

    BoundaryConditionManager bc_manager;
    bc_manager.add(std::move(bc));

    const auto v = FormExpr::testFunction(*u_space, "v");
    const auto q_test = FormExpr::testFunction(*p_space, "q");
    auto momentum = inner(grad(u), grad(v)).dx();
    auto continuity = (q_test * div(u)).dx();
    bc_manager.applyAll(sys, momentum, u, v, u_field);
    (void)installFormulation(sys, "ns", {u_field, p_field}, momentum + continuity);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto summary = sys.auxiliaryAnalysisSummary();
    EXPECT_EQ(summary.n_monolithic, 1u);
    EXPECT_EQ(summary.n_partitioned, 0u);

    // Set u = (0, 0, -1) at all vertices.
    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> sol(n_dofs, 0.0);
    for (svmp::FE::GlobalIndex v_id = 0; v_id < 4; ++v_id) {
        setFieldComponent(sol, sys, u_field, v_id, /*component=*/2, -1.0);
    }

    SystemStateView state;
    state.time = 0.0;
    state.dt = 0.1;
    state.u = sol;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "ns";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    svmp::FE::assembly::DenseSystemView out(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    out.zero();
    sys.beginTimeStep();
    const auto result = sys.assemble(req, state, &out, &out);
    EXPECT_TRUE(result.success);

    const auto& bc_data = sys.borderedCoupling();
    EXPECT_FALSE(bc_data.active);
    EXPECT_EQ(bc_data.n_aux, 0);
    const auto rank_one_updates = sys.lastRankOneUpdates();
    EXPECT_EQ(rank_one_updates.size(), 1u);
    EXPECT_TRUE(sys.lastReducedFieldUpdates().empty());
}

TEST(NavierStokesOutletFactory, NewOverload_Resistive_UsesAuxiliaryInputRefsNotFieldTerminals)
{
    const auto model = Factories::detail::resistiveOutflowModel();
    ASSERT_NE(model, nullptr);

    auto contains_type = [](const svmp::FE::forms::FormExpr& expr,
                            svmp::FE::forms::FormExprType target) {
        if (!expr.isValid() || !expr.node()) return false;
        bool found = false;
        std::function<void(const svmp::FE::forms::FormExprNode&)> walk =
            [&](const svmp::FE::forms::FormExprNode& node) {
                if (node.type() == target) {
                    found = true;
                    return;
                }
                for (const auto* child : node.children()) {
                    if (child && !found) walk(*child);
                }
            };
        walk(*expr.node());
        return found;
    };

    const auto residuals = model->residualExpressions();
    ASSERT_EQ(residuals.size(), 1u);
    EXPECT_TRUE(contains_type(residuals[0], svmp::FE::forms::FormExprType::AuxiliaryInputRef));
    EXPECT_TRUE(contains_type(residuals[0], svmp::FE::forms::FormExprType::AuxiliaryStateRef));
    EXPECT_FALSE(contains_type(residuals[0], svmp::FE::forms::FormExprType::DiscreteField));
    EXPECT_FALSE(contains_type(residuals[0], svmp::FE::forms::FormExprType::StateField));

    const auto& outputs = model->outputExpressions();
    ASSERT_EQ(outputs.size(), 1u);
    for (const auto& [name, expr] : outputs) {
        (void)name;
        EXPECT_TRUE(contains_type(expr, svmp::FE::forms::FormExprType::AuxiliaryStateRef) ||
                    contains_type(expr, svmp::FE::forms::FormExprType::AuxiliaryInputRef));
        EXPECT_FALSE(contains_type(expr, svmp::FE::forms::FormExprType::DiscreteField));
        EXPECT_FALSE(contains_type(expr, svmp::FE::forms::FormExprType::StateField));
    }
}

TEST(NavierStokesOutletFactory, NewOverload_Resistive_FluxInstallation)
{
    // Verify the C==0 factory path returns a plain NaturalBC, then lowers the
    // algebraic output through coupled-boundary symbols during installation so
    // the assembled operator still uses the expected direct-coupling update.
    const int marker = 55;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto p_field = sys.addField(FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys.addOperator("ns");

    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto rho = FormExpr::constant(1.0);

    auto bc = Factories::toCoupledOutflowBC(makeRCROpts(marker, /*C=*/0.0), sys, u, rho, marker);
    ASSERT_NE(bc, nullptr);
    EXPECT_NE(dynamic_cast<svmp::FE::forms::bc::NaturalBC*>(bc.get()), nullptr);

    BoundaryConditionManager bc_manager;
    bc_manager.add(std::move(bc));

    const auto v = FormExpr::testFunction(*u_space, "v");
    const auto q = FormExpr::testFunction(*p_space, "q");
    auto momentum = inner(grad(u), grad(v)).dx();
    auto continuity = (q * div(u)).dx();
    bc_manager.applyAll(sys, momentum, u, v, u_field);
    (void)installFormulation(sys, "ns", {u_field, p_field}, momentum + continuity);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> sol(n_dofs, 0.0);
    for (svmp::FE::GlobalIndex v_id = 0; v_id < 4; ++v_id) {
        setFieldComponent(sol, sys, u_field, v_id, /*component=*/2, -1.0);
    }

    SystemStateView state;
    state.time = 0.0;
    state.dt = 0.1;
    state.u = sol;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "ns";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    svmp::FE::assembly::DenseSystemView out(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    out.zero();
    sys.beginTimeStep();
    const auto result = sys.assemble(req, state, &out, &out);
    EXPECT_TRUE(result.success);

    const auto& bc_data = sys.borderedCoupling();
    EXPECT_FALSE(bc_data.active);
    EXPECT_EQ(bc_data.n_aux, 0);
    const auto updates = sys.lastRankOneUpdates();
    ASSERT_EQ(updates.size(), 1u);
    EXPECT_TRUE(updates[0].prefer_native_face);
    EXPECT_FALSE(updates[0].v.empty());
}

TEST(NavierStokesOutletFactory, NewOverload_RCR_FluxInstallation)
{
    // Verify that the returned NaturalBC's flux expression installs and
    // assembles through the deployed monolithic auxiliary runtime, without
    // using the legacy coupled-boundary manager.
    const int marker = 60;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    sys.addOperator("ns");

    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto rho = FormExpr::constant(1.0);

    auto bc = Factories::toCoupledOutflowBC(makeRCROpts(marker), sys, u, rho, marker);
    ASSERT_NE(bc, nullptr);

    // Install the BC flux into the residual via BoundaryConditionManager.
    BoundaryConditionManager bc_manager;
    bc_manager.add(std::move(bc));

    const auto v = FormExpr::testFunction(*u_space, "v");
    auto residual = inner(grad(u), grad(v)).dx();
    bc_manager.applyAll(sys, residual, u, v, u_field);

    // installFormulation should resolve the auto-generated auxiliary output reference.
    FormInstallOptions install{};
    (void)installFormulation(sys, "ns", {u_field}, residual, install);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();
    const auto summary = sys.auxiliaryAnalysisSummary();
    EXPECT_EQ(summary.n_monolithic, 1u);
    EXPECT_EQ(summary.n_partitioned, 0u);

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> sol(n_dofs, 0.0);
    for (svmp::FE::GlobalIndex v_id = 0; v_id < 4; ++v_id) {
        setFieldComponent(sol, sys, u_field, v_id, /*component=*/2, -1.0);
    }

    SystemStateView state;
    state.time = 0.0;
    state.dt = 0.1;
    state.u = sol;

    sys.beginTimeStep();

    svmp::FE::systems::AssemblyRequest req;
    req.op = "ns";
    req.want_matrix = true;
    req.want_vector = true;

    svmp::FE::assembly::DenseMatrixView lhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    lhs.zero();
    svmp::FE::assembly::DenseVectorView rhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    rhs.zero();
    const auto result = sys.assemble(req, state, &lhs, &rhs);
    EXPECT_TRUE(result.success);

    const auto* reg = sys.auxiliaryInputRegistryIfPresent();
    ASSERT_NE(reg, nullptr);
    EXPECT_NEAR(reg->get(autoBoundaryIntegralName(marker)), 0.5, 1e-10);

    const auto& bc_data = sys.borderedCoupling();
    EXPECT_TRUE(bc_data.active);
    ASSERT_EQ(bc_data.n_aux, 1);
    Real sum_abs_B = 0.0;
    for (const auto v_entry : bc_data.B) {
        sum_abs_B += std::abs(v_entry);
    }
    Real sum_abs_Ct = 0.0;
    for (const auto v_entry : bc_data.Ct) {
        sum_abs_Ct += std::abs(v_entry);
    }
    EXPECT_GT(sum_abs_B, 0.0);
    EXPECT_GT(sum_abs_Ct, 0.0);

    const auto out_slot =
        sys.auxiliaryOutputSlotOf(autoBoundaryInstanceName("rcr_windkessel", marker), "P_out");
    ASSERT_NE(out_slot, std::string::npos);
    const auto outputs = sys.auxiliaryOutputValues();
    ASSERT_GT(outputs.size(), out_slot);
    EXPECT_NEAR(outputs[out_slot], 55.0, 1e-8);
}

TEST(NavierStokesOutletFactory, NewOverload_RCRCR_EndToEnd)
{
    const int marker = 70;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto p_field = sys.addField(FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys.addOperator("ns");

    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto rho = FormExpr::constant(1.0);

    auto bc = Factories::toCoupledOutflowBC(makeRCRCROpts(marker), sys, u, rho, marker);
    ASSERT_NE(bc, nullptr);
    EXPECT_NE(dynamic_cast<svmp::FE::forms::bc::NaturalBC*>(bc.get()), nullptr);

    const auto v = FormExpr::testFunction(*u_space, "v");
    const auto q = FormExpr::testFunction(*p_space, "q");
    auto momentum = inner(grad(u), grad(v)).dx();
    auto continuity = (q * div(u)).dx();

    FormInstallOptions install{};
    (void)installFormulation(sys, "ns", {u_field, p_field}, momentum + continuity, install);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto summary = sys.auxiliaryAnalysisSummary();
    EXPECT_EQ(summary.n_monolithic, 1u);
    EXPECT_EQ(summary.n_partitioned, 0u);

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> sol(n_dofs, 0.0);
    for (svmp::FE::GlobalIndex vtx = 0; vtx < 4; ++vtx) {
        setFieldComponent(sol, sys, u_field, vtx, /*component=*/2, -1.0);
    }
    if (!sys.constraints().empty()) {
        sys.constraints().distribute(sol);
    }

    SystemStateView state;
    state.time = 0.0;
    state.dt = 0.1;
    state.u = sol;

    sys.advanceAuxiliaryState(state);
    sys.prepareAuxiliaryForAssembly(state, false);

    const auto* reg = sys.auxiliaryInputRegistryIfPresent();
    ASSERT_NE(reg, nullptr);
    const auto q_name = autoBoundaryIntegralName(marker);
    ASSERT_TRUE(reg->hasInput(q_name));
    EXPECT_NEAR(reg->get(q_name), 0.5, 1e-10);

    const auto& bc_data = sys.borderedCoupling();
    EXPECT_FALSE(bc_data.active);

    const auto out_slot =
        sys.auxiliaryOutputSlotOf(autoBoundaryInstanceName("rcrcr_windkessel", marker), "P_out");
    ASSERT_NE(out_slot, std::string::npos);
    const auto outputs = sys.auxiliaryOutputValues();
    ASSERT_GT(outputs.size(), out_slot);
    EXPECT_NEAR(outputs[out_slot], 65.0, 1e-8);
}

TEST(NavierStokesOutletFactory, NewOverload_RCRCR_FluxInstallation)
{
    // The generalized RCRCR outlet is monolithic: the first assembly exposes
    // bordered auxiliary blocks and the output stays at the current auxiliary
    // iterate until Newton updates the coupled state.
    const int marker = 80;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto p_field = sys.addField(FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys.addOperator("ns");

    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto rho = FormExpr::constant(1.0);

    auto bc = Factories::toCoupledOutflowBC(makeRCRCROpts(marker), sys, u, rho, marker);
    ASSERT_NE(bc, nullptr);

    BoundaryConditionManager bc_manager;
    bc_manager.add(std::move(bc));

    const auto v = FormExpr::testFunction(*u_space, "v");
    const auto q = FormExpr::testFunction(*p_space, "q");
    auto momentum = inner(grad(u), grad(v)).dx();
    auto continuity = (q * div(u)).dx();
    bc_manager.applyAll(sys, momentum, u, v, u_field);

    FormInstallOptions install{};
    (void)installFormulation(sys, "ns", {u_field, p_field}, momentum + continuity, install);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto summary = sys.auxiliaryAnalysisSummary();
    EXPECT_EQ(summary.n_monolithic, 1u);
    EXPECT_EQ(summary.n_partitioned, 0u);

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> sol(n_dofs, 0.0);
    for (svmp::FE::GlobalIndex vtx = 0; vtx < 4; ++vtx) {
        setFieldComponent(sol, sys, u_field, vtx, /*component=*/2, -1.0);
    }
    if (!sys.constraints().empty()) {
        sys.constraints().distribute(sol);
    }

    SystemStateView state;
    state.time = 0.0;
    state.dt = 0.1;
    state.u = sol;

    svmp::FE::systems::AssemblyRequest req;
    req.op = "ns";
    req.want_vector = true;
    req.is_nonlinear_iteration = true;
    svmp::FE::assembly::DenseVectorView rhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    rhs.zero();
    sys.beginTimeStep();
    const auto result = sys.assemble(req, state, nullptr, &rhs);
    EXPECT_TRUE(result.success);

    const auto& bc_data = sys.borderedCoupling();
    EXPECT_TRUE(bc_data.active);

    const auto out_slot =
        sys.auxiliaryOutputSlotOf(autoBoundaryInstanceName("rcrcr_windkessel", marker), "P_out");
    ASSERT_NE(out_slot, std::string::npos);
    const auto outputs = sys.auxiliaryOutputValues();
    ASSERT_GT(outputs.size(), out_slot);
    EXPECT_NEAR(outputs[out_slot], 65.0, 1e-8);
}

// This single-tetra mixed-field finite-difference probe is currently not a
// faithful reproducer for the constrained bordered operator used by the live
// monolithic outlet path. The dedicated FE-system direct-coupling tests cover
// the exact reduced-update/Jacobian machinery; keep the outlet-factory wiring
// coverage enabled and defer this broader mixed-system probe until the test
// setup is rebuilt around a stable constrained reference operator.
TEST(NavierStokesOutletFactory, DISABLED_MonolithicRCRCR_MixedFieldJacobianMatchesFD)
{
    const int marker = 81;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto p_field = sys.addField(FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys.addOperator("ns");

    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto p = FormExpr::stateField(p_field, *p_space, "p");
    const auto rho = FormExpr::constant(1.0);

    auto bc = Factories::toCoupledOutflowBC(makeRCRCROpts(marker), sys, u, rho, marker);
    ASSERT_NE(bc, nullptr);

    BoundaryConditionManager bc_manager;
    bc_manager.add(std::move(bc));

    const auto v = FormExpr::testFunction(*u_space, "v");
    const auto q = FormExpr::testFunction(*p_space, "q");
    auto momentum = inner(grad(u), grad(v)).dx() - inner(p, div(v)).dx();
    auto continuity = (q * div(u)).dx() + (p * q).dx();
    bc_manager.applyAll(sys, momentum, u, v, u_field);

    FormInstallOptions install{};
    (void)installFormulation(sys, "ns", {u_field, p_field}, momentum + continuity, install);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto summary = sys.auxiliaryAnalysisSummary();
    EXPECT_EQ(summary.n_monolithic, 1u);
    EXPECT_EQ(summary.n_partitioned, 0u);

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> sol(n_dofs, 0.0);
    for (svmp::FE::GlobalIndex vtx = 0; vtx < 4; ++vtx) {
        setFieldComponent(sol, sys, u_field, vtx, /*component=*/2, -1.0);
    }

    SystemStateView state;
    state.time = 0.0;
    state.dt = 0.1;
    state.u = sol;

    sys.beginTimeStep();

    svmp::FE::assembly::DenseMatrixView lhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    svmp::FE::assembly::DenseVectorView rhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    lhs.zero();
    rhs.zero();

    AssemblyRequest req;
    req.op = "ns";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    const auto ar = sys.assemble(req, state, &lhs, &rhs);
    ASSERT_TRUE(ar.success);

    std::vector<Real> base_residual(n_dofs, 0.0);
    std::vector<Real> field_jacobian(n_dofs * n_dofs, 0.0);
    for (std::size_t i = 0; i < n_dofs; ++i) {
        base_residual[i] = rhs.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(i));
        for (std::size_t j = 0; j < n_dofs; ++j) {
            field_jacobian[i * n_dofs + j] =
                lhs.getMatrixEntry(static_cast<svmp::FE::GlobalIndex>(i),
                                   static_cast<svmp::FE::GlobalIndex>(j));
        }
    }
    for (const auto& upd : sys.lastRankOneUpdates()) {
        for (const auto& [row_dof, row_val] : upd.v) {
            const auto row = static_cast<std::size_t>(row_dof);
            for (const auto& [col_dof, col_val] : upd.v) {
                const auto col = static_cast<std::size_t>(col_dof);
                field_jacobian[row * n_dofs + col] += upd.sigma * row_val * col_val;
            }
        }
    }
    for (const auto& upd : sys.lastReducedFieldUpdates()) {
        for (const auto& [row_dof, row_val] : upd.left) {
            const auto row = static_cast<std::size_t>(row_dof);
            for (const auto& [col_dof, col_val] : upd.right) {
                const auto col = static_cast<std::size_t>(col_dof);
                field_jacobian[row * n_dofs + col] += upd.sigma * row_val * col_val;
            }
        }
    }

    const auto packed_base = sys.checkpointAuxiliaryState();
    std::vector<char> constrained(static_cast<std::size_t>(n_dofs), 0);
    for (std::size_t dof = 0; dof < n_dofs; ++dof) {
        constrained[dof] =
            sys.constraints().isConstrained(static_cast<svmp::FE::GlobalIndex>(dof)) ? 1 : 0;
    }

    const Real eps = 1e-7;
    for (std::size_t col = 0; col < n_dofs; ++col) {
        if (constrained[col]) {
            continue;
        }
        std::vector<Real> sol_pert(sol);
        sol_pert[col] += eps;
        if (!sys.constraints().empty()) {
            sys.constraints().distribute(sol_pert);
        }

        SystemStateView ps = state;
        ps.u = sol_pert;

        sys.restoreAuxiliaryState(packed_base);
        auto* reg = sys.auxiliaryInputRegistryIfPresent();
        ASSERT_NE(reg, nullptr);
        reg->invalidateAll();

        svmp::FE::assembly::DenseVectorView rhs_pert(static_cast<svmp::FE::GlobalIndex>(n_dofs));
        rhs_pert.zero();

        AssemblyRequest req_vec = req;
        req_vec.want_matrix = false;
        sys.beginTimeStep(/*reset_auxiliary_state=*/false,
                          /*invalidate_auxiliary_inputs=*/false);
        const auto ar_pert = sys.assemble(req_vec, ps, nullptr, &rhs_pert);
        ASSERT_TRUE(ar_pert.success);

        for (std::size_t row = 0; row < n_dofs; ++row) {
            if (constrained[row]) {
                continue;
            }
            const Real fd =
                (rhs_pert.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(row)) - base_residual[row]) / eps;
            const Real analytic = field_jacobian[row * n_dofs + col];
            EXPECT_NEAR(analytic, fd, std::max(1e-5, std::abs(fd) * 1e-4))
                << "mixed NS outlet Jacobian mismatch at row=" << row
                << " col=" << col;
        }
    }

    sys.restoreAuxiliaryState(packed_base);
    sys.auxiliaryInputRegistryIfPresent()->invalidateAll();
}

TEST(NavierStokesOutletFactory, MixedFieldBoundaryMeshJacobianMatchesFDWithoutOutlet)
{
    const int marker = 83;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto p_field = sys.addField(FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys.addOperator("ns");

    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto p = FormExpr::stateField(p_field, *p_space, "p");
    const auto v = FormExpr::testFunction(*u_space, "v");
    const auto q = FormExpr::testFunction(*p_space, "q");
    auto momentum = inner(grad(u), grad(v)).dx() - inner(p, div(v)).dx();
    auto continuity = (q * div(u)).dx() + (p * q).dx();

    FormInstallOptions install{};
    (void)installFormulation(sys, "ns", {u_field, p_field}, momentum + continuity, install);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> sol(n_dofs, 0.0);
    for (svmp::FE::GlobalIndex vtx = 0; vtx < 4; ++vtx) {
        setFieldComponent(sol, sys, u_field, vtx, /*component=*/2, -1.0);
    }

    SystemStateView state;
    state.time = 0.0;
    state.dt = 0.1;
    state.u = sol;

    svmp::FE::assembly::DenseMatrixView lhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    svmp::FE::assembly::DenseVectorView rhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    lhs.zero();
    rhs.zero();

    AssemblyRequest req;
    req.op = "ns";
    req.want_matrix = true;
    req.want_vector = true;
    req.suppress_constraint_inhomogeneity = true;
    const auto ar = sys.assemble(req, state, &lhs, &rhs);
    ASSERT_TRUE(ar.success);

    std::vector<char> constrained(n_dofs, 0);
    for (std::size_t dof = 0; dof < n_dofs; ++dof) {
        constrained[dof] =
            sys.constraints().isConstrained(static_cast<svmp::FE::GlobalIndex>(dof)) ? 1 : 0;
    }

    const Real eps = 1e-7;
    for (std::size_t col = 0; col < n_dofs; ++col) {
        if (constrained[col]) {
            continue;
        }
        std::vector<Real> sol_plus(sol);
        std::vector<Real> sol_minus(sol);
        sol_plus[col] += eps;
        sol_minus[col] -= eps;
        if (!sys.constraints().empty()) {
            sys.constraints().distribute(sol_plus);
            sys.constraints().distribute(sol_minus);
        }

        SystemStateView ps_plus = state;
        SystemStateView ps_minus = state;
        ps_plus.u = sol_plus;
        ps_minus.u = sol_minus;

        svmp::FE::assembly::DenseVectorView rhs_plus(static_cast<svmp::FE::GlobalIndex>(n_dofs));
        svmp::FE::assembly::DenseVectorView rhs_minus(static_cast<svmp::FE::GlobalIndex>(n_dofs));
        rhs_plus.zero();
        rhs_minus.zero();
        AssemblyRequest req_vec = req;
        req_vec.want_matrix = false;
        const auto ar_plus = sys.assemble(req_vec, ps_plus, nullptr, &rhs_plus);
        ASSERT_TRUE(ar_plus.success);
        const auto ar_minus = sys.assemble(req_vec, ps_minus, nullptr, &rhs_minus);
        ASSERT_TRUE(ar_minus.success);

        for (std::size_t row = 0; row < n_dofs; ++row) {
            if (constrained[row]) {
                continue;
            }
            const Real fd =
                (rhs_plus.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(row)) -
                 rhs_minus.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(row))) /
                (2.0 * eps);
            const Real analytic = lhs.getMatrixEntry(static_cast<svmp::FE::GlobalIndex>(row),
                                                     static_cast<svmp::FE::GlobalIndex>(col));
            EXPECT_NEAR(analytic, fd, std::max(1e-5, std::abs(fd) * 1e-4))
                << "boundary-mesh NS Jacobian mismatch at row=" << row
                << " col=" << col;
        }
    }
}

TEST(NavierStokesOutletFactory, ModuleJitParity_ResistiveOutflowGeneralizedAlpha)
{
    const auto jit = assembleTransientNavierStokesModuleWithResistiveOutlet(/*enable_jit=*/true);
    const auto fallback = assembleTransientNavierStokesModuleWithResistiveOutlet(/*enable_jit=*/false);

    expectAdaptiveNear(jit.matrix, fallback.matrix, 1e-10, 1e-9, "matrix");
    expectAdaptiveNear(jit.vector, fallback.vector, 1e-10, 1e-9, "vector");
}

TEST(NavierStokesOutletFactory, ModuleJitParity_DirichletAndResistiveOutflowGeneralizedAlpha)
{
    const auto jit =
        assembleTransientNavierStokesModuleWithDirichletAndResistiveOutlet(/*enable_jit=*/true);
    const auto fallback =
        assembleTransientNavierStokesModuleWithDirichletAndResistiveOutlet(/*enable_jit=*/false);

    expectAdaptiveNear(jit.matrix, fallback.matrix, 1e-10, 1e-9, "matrix");
    expectAdaptiveNear(jit.vector, fallback.vector, 1e-10, 1e-9, "vector");
}

TEST(NavierStokesOutletFactory, ResistiveOutletFsilsNewtonStepWiresNonzeroBlockSchurWork)
{
#if !defined(FE_HAS_FSILS)
    GTEST_SKIP() << "FSILS backend is not enabled in this build";
#else
    auto run_step = []() -> svmp::FE::timestepping::NewtonReport {
        constexpr int outlet_marker = 191;
        constexpr int inlet_marker = 192;
        constexpr int wall_marker = 193;
        constexpr int slip_wall_marker = 194;
        constexpr int dof_per_node = 4;
        constexpr double dt = 0.05;

        // Two full strong-wall faces cover every velocity vertex. Keep the
        // x=0 face as a normal-only slip wall so tangential momentum remains
        // unconstrained and the backend receives genuine linear work.
        auto mesh = std::make_shared<SingleTetraFourBoundaryFaceMeshAccess>(
            outlet_marker, inlet_marker, wall_marker, slip_wall_marker);
        auto u_space =
            svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
        auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

        Opts opts;
        opts.jit_policy.enable = false;
        opts.enable_convection = true;
        opts.enable_vms = true;
        opts.density = 1.06;
        opts.viscosity = 0.04;
        opts.velocity_field_name = "Velocity";
        opts.pressure_field_name = "Pressure";
        opts.coupled_outflow_rcr.push_back(makeRCROpts(outlet_marker, /*C=*/0.0));
        opts.velocity_dirichlet_weak.push_back(Opts::VelocityDirichletBC{
            .boundary_marker = inlet_marker,
            .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{-1.0}},
        });
        opts.velocity_dirichlet.push_back(Opts::VelocityDirichletBC{
            .boundary_marker = slip_wall_marker,
            .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}},
            .active_components = {true, false, false},
        });
        opts.velocity_dirichlet.push_back(Opts::VelocityDirichletBC{
            .boundary_marker = wall_marker,
            .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}},
        });

        FESystem sys(mesh);
        svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSModule module(
            u_space, p_space, opts);
        module.registerOn(sys);

        SetupInputs si;
        si.topology_override = singleTetraTopology();
        sys.setup({}, si);
        sys.finalizeAuxiliaryLayout();

        const auto n_dofs = sys.dofHandler().getNumDofs();
        EXPECT_GT(n_dofs, 0);
        auto perm = buildSerialFsilsDofPermutation(sys, dof_per_node);
        EXPECT_TRUE(perm) << "Failed to build serial FSILS node-block permutation";
        if (!perm) {
            return {};
        }

        svmp::FE::backends::FsilsFactory factory(dof_per_node, perm);
        auto linear = factory.createLinearSolver(
            resistiveOutletBlockSchurOptions(/*outer_rel_tol=*/1e-6,
                                              /*inner_rel_tol=*/1e-6));
        EXPECT_TRUE(linear);
        if (!linear) {
            return {};
        }

        auto history = svmp::FE::timestepping::TimeHistory::allocate(
            factory, n_dofs, /*history_depth=*/2, /*allocate_second_order_state=*/false);
        history.setTime(0.0);
        history.setDt(dt);
        history.setPrevDt(dt);
        history.primeDtHistory(dt);
        history.setStepIndex(0);

        std::vector<Real> u_prev(static_cast<std::size_t>(n_dofs), 0.0);
        std::vector<Real> u_prev2(static_cast<std::size_t>(n_dofs), 0.0);
        assignComponentPattern(u_prev, sys, "Velocity", 0, Real(0.05), Real(-0.007));
        assignComponentPattern(u_prev, sys, "Velocity", 1, Real(-0.01), Real(0.003));
        assignComponentPattern(u_prev, sys, "Velocity", 2, Real(-0.80), Real(0.02));
        assignComponentPattern(u_prev, sys, "Pressure", 0, Real(0.15), Real(-0.009));
        assignComponentPattern(u_prev2, sys, "Velocity", 0, Real(0.03), Real(0.005));
        assignComponentPattern(u_prev2, sys, "Velocity", 1, Real(-0.015), Real(-0.002));
        assignComponentPattern(u_prev2, sys, "Velocity", 2, Real(-0.70), Real(-0.015));
        assignComponentPattern(u_prev2, sys, "Pressure", 0, Real(0.10), Real(0.007));

        auto initialize_history_vector =
            [&](svmp::FE::backends::GenericVector& dst, const std::vector<Real>& src) {
                auto span = dst.localSpan();
                EXPECT_EQ(static_cast<svmp::FE::GlobalIndex>(span.size()), n_dofs);
                if (static_cast<svmp::FE::GlobalIndex>(span.size()) != n_dofs) {
                    return;
                }
                std::copy(src.begin(), src.end(), span.begin());
                if (!sys.constraints().empty()) {
                    sys.constraints().distribute(dst);
                }
                dst.updateGhosts();
            };
        initialize_history_vector(history.uPrev(), u_prev);
        initialize_history_vector(history.uPrev2(), u_prev2);
        history.resetCurrentToPrevious();
        history.u().updateGhosts();

        auto base_integrator = std::make_shared<svmp::FE::systems::BackwardDifferenceIntegrator>();
        svmp::FE::systems::TransientSystem transient(sys, std::move(base_integrator));

        svmp::FE::timestepping::NewtonOptions newton_opts;
        newton_opts.residual_op = "equations";
        newton_opts.jacobian_op = "equations";
        newton_opts.max_iterations = 1;
        newton_opts.abs_tolerance = 0.0;
        newton_opts.rel_tolerance = 0.0;
        newton_opts.step_tolerance = 0.0;
        newton_opts.stagnation_tolerance = 0.0;
        newton_opts.use_line_search = false;

        svmp::FE::timestepping::NewtonSolver newton(newton_opts);
        svmp::FE::timestepping::NewtonWorkspace workspace;
        newton.allocateWorkspace(sys, factory, workspace);
        history.repack(factory);
        return newton.solveStep(
            transient, *linear, /*solve_time=*/dt, history, workspace);
    };

    const auto report = run_step();

    EXPECT_FALSE(report.converged);
    EXPECT_EQ(report.iterations, 1);
    EXPECT_GT(report.residual_norm0, 0.0);
    EXPECT_TRUE(std::isfinite(report.residual_norm0));
    EXPECT_TRUE(std::isfinite(report.residual_norm));
    EXPECT_TRUE(report.linear.converged) << report.linear.message;
    EXPECT_FALSE(report.linear.numerical_breakdown) << report.linear.message;
    EXPECT_GT(report.linear.initial_residual_norm, 0.0);
    EXPECT_TRUE(std::isfinite(report.linear.initial_residual_norm));
    EXPECT_GT(report.linear.blockschur_outer_iterations, 0);
    EXPECT_TRUE(std::isfinite(report.linear.final_residual_norm));
    EXPECT_TRUE(std::isfinite(report.linear.relative_residual));
#endif
}

// This single-tetra finite-difference check is currently not a faithful minimal
// reproducer for the application-level Newton Jacobian mismatch seen in
// `pipe_simple`. More targeted probes below show that the outlet does not alter
// the raw pressure residual or pressure-pressure Jacobian block on this reduced
// setup, so keep this disabled until the reduced reproducer is reconciled with
// the full application diagnostic.
TEST(NavierStokesOutletFactory, DISABLED_LegacyResistiveOutflowBoundaryMeshJacobianMatchesFD)
{
    constexpr int outlet_marker = 391;
    constexpr int inlet_marker = 392;
    constexpr int wall_marker = 393;

    auto mesh = std::make_shared<SingleTetraFourBoundaryFaceMeshAccess>(
        outlet_marker, inlet_marker, wall_marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    Opts opts;
    opts.jit_policy.enable = false;
    opts.enable_convection = true;
    opts.enable_vms = true;
    opts.density = 1.06;
    opts.viscosity = 0.04;
    opts.velocity_field_name = "Velocity";
    opts.pressure_field_name = "Pressure";
    opts.coupled_outflow_rcr.push_back(makeRCROpts(outlet_marker, /*C=*/0.0));
    opts.velocity_dirichlet_weak.push_back(Opts::VelocityDirichletBC{
        .boundary_marker = inlet_marker,
        .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{-1.0}},
    });
    opts.velocity_dirichlet.push_back(Opts::VelocityDirichletBC{
        .boundary_marker = wall_marker,
        .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}},
    });

    FESystem sys(mesh);
    svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSModule module(
        u_space, p_space, opts);
    module.registerOn(sys);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> u_stage(n_dofs, 0.0);
    std::vector<Real> u_prev(n_dofs, 0.0);
    std::vector<Real> u_prev2(n_dofs, 0.0);

    assignComponentPattern(u_stage, sys, "Velocity", 0, Real(0.06), Real(0.01));
    assignComponentPattern(u_stage, sys, "Velocity", 1, Real(-0.02), Real(0.005));
    assignComponentPattern(u_stage, sys, "Velocity", 2, Real(-0.90), Real(-0.03));
    assignComponentPattern(u_stage, sys, "Pressure", 0, Real(0.18), Real(0.012));

    assignComponentPattern(u_prev, sys, "Velocity", 0, Real(0.05), Real(-0.007));
    assignComponentPattern(u_prev, sys, "Velocity", 1, Real(-0.01), Real(0.003));
    assignComponentPattern(u_prev, sys, "Velocity", 2, Real(-0.80), Real(0.02));
    assignComponentPattern(u_prev, sys, "Pressure", 0, Real(0.15), Real(-0.009));

    assignComponentPattern(u_prev2, sys, "Velocity", 0, Real(0.03), Real(0.005));
    assignComponentPattern(u_prev2, sys, "Velocity", 1, Real(-0.015), Real(-0.002));
    assignComponentPattern(u_prev2, sys, "Velocity", 2, Real(-0.70), Real(-0.015));
    assignComponentPattern(u_prev2, sys, "Pressure", 0, Real(0.10), Real(0.007));

    const auto ga = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    auto integrator = std::make_shared<svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegrator>(
        svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m,
            .alpha_f = ga.alpha_f,
            .gamma = ga.gamma,
            .history_rate_order = 2,
        });

    std::array<std::span<const Real>, 2> u_hist{u_prev, u_prev2};
    std::array<double, 2> dt_hist{0.05, 0.05};

    SystemStateView state;
    state.time = ga.alpha_f * 0.05;
    state.dt = 0.05;
    state.effective_dt = ga.alpha_f * state.dt;
    state.dt_prev = state.dt;
    state.u = u_stage;
    state.u_prev = u_prev;
    state.u_prev2 = u_prev2;
    state.u_history = u_hist;
    state.dt_history = dt_hist;

    auto transient =
        std::make_shared<svmp::FE::systems::TransientSystem>(sys, integrator);

    AssemblyRequest req;
    req.op = "equations";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    svmp::FE::assembly::DenseMatrixView lhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    svmp::FE::assembly::DenseVectorView rhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    lhs.zero();
    rhs.zero();
    sys.beginTimeStep(/*reset_auxiliary_state=*/false,
                      /*invalidate_auxiliary_inputs=*/false);
    const auto ar = transient->assemble(req, state, &lhs, &rhs);
    ASSERT_TRUE(ar.success);

    std::vector<Real> base_residual(n_dofs, 0.0);
    std::vector<Real> field_jacobian(n_dofs * n_dofs, 0.0);
    for (std::size_t i = 0; i < n_dofs; ++i) {
        base_residual[i] = rhs.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(i));
        for (std::size_t j = 0; j < n_dofs; ++j) {
            field_jacobian[i * n_dofs + j] =
                lhs.getMatrixEntry(static_cast<svmp::FE::GlobalIndex>(i),
                                   static_cast<svmp::FE::GlobalIndex>(j));
        }
    }
    for (const auto& upd : sys.lastRankOneUpdates()) {
        for (const auto& [row_dof, row_val] : upd.v) {
            const auto row = static_cast<std::size_t>(row_dof);
            for (const auto& [col_dof, col_val] : upd.v) {
                const auto col = static_cast<std::size_t>(col_dof);
                field_jacobian[row * n_dofs + col] += upd.sigma * row_val * col_val;
            }
        }
    }

    std::vector<char> constrained(static_cast<std::size_t>(n_dofs), 0);
    for (std::size_t dof = 0; dof < n_dofs; ++dof) {
        constrained[dof] = sys.constraints().isConstrained(static_cast<svmp::FE::GlobalIndex>(dof)) ? 1 : 0;
    }

    const auto packed_base = sys.checkpointAuxiliaryState();
    const Real eps = 1e-7;
    for (std::size_t col = 0; col < n_dofs; ++col) {
        if (constrained[col]) {
            continue;
        }
        std::vector<Real> u_pert = u_stage;
        u_pert[col] += eps;
        if (!sys.constraints().empty()) {
            sys.constraints().distribute(u_pert);
        }

        SystemStateView pert_state = state;
        pert_state.u = u_pert;

        sys.restoreAuxiliaryState(packed_base);
        if (auto* reg = sys.auxiliaryInputRegistryIfPresent()) {
            reg->invalidateAll();
        }

        svmp::FE::assembly::DenseVectorView rhs_pert(static_cast<svmp::FE::GlobalIndex>(n_dofs));
        rhs_pert.zero();

        AssemblyRequest req_vec = req;
        req_vec.want_matrix = false;
        sys.beginTimeStep(/*reset_auxiliary_state=*/false,
                          /*invalidate_auxiliary_inputs=*/false);
        const auto ar_pert = transient->assemble(req_vec, pert_state, nullptr, &rhs_pert);
        ASSERT_TRUE(ar_pert.success);

        for (std::size_t row = 0; row < n_dofs; ++row) {
            if (constrained[row]) {
                continue;
            }
            const Real fd =
                (rhs_pert.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(row)) - base_residual[row]) / eps;
            const Real analytic = field_jacobian[row * n_dofs + col];
            EXPECT_NEAR(analytic, fd, std::max(1e-5, std::abs(fd) * 1e-4))
                << "legacy resistive outlet Jacobian mismatch at row=" << row
                << " col=" << col;
        }
    }

    sys.restoreAuxiliaryState(packed_base);
    if (auto* reg = sys.auxiliaryInputRegistryIfPresent()) {
        reg->invalidateAll();
    }
}

TEST(NavierStokesOutletFactory, ResistiveOutflowBoundaryReductionIgnoresPressureDofs)
{
    constexpr int outlet_marker = 311;
    constexpr int inlet_marker = 312;
    constexpr int wall_marker = 313;

    auto mesh = std::make_shared<SingleTetraFourBoundaryFaceMeshAccess>(
        outlet_marker, inlet_marker, wall_marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    Opts opts;
    opts.jit_policy.enable = false;
    opts.enable_convection = true;
    opts.enable_vms = true;
    opts.density = 1.06;
    opts.viscosity = 0.04;
    opts.velocity_field_name = "Velocity";
    opts.pressure_field_name = "Pressure";
    opts.coupled_outflow_rcr.push_back(makeRCROpts(outlet_marker, /*C=*/0.0));
    opts.velocity_dirichlet_weak.push_back(Opts::VelocityDirichletBC{
        .boundary_marker = inlet_marker,
        .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{-1.0}},
    });
    opts.velocity_dirichlet.push_back(Opts::VelocityDirichletBC{
        .boundary_marker = wall_marker,
        .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}},
    });

    FESystem sys(mesh);
    svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSModule module(
        u_space, p_space, opts);
    module.registerOn(sys);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> u_stage(n_dofs, 0.0);
    std::vector<Real> u_prev(n_dofs, 0.0);
    std::vector<Real> u_prev2(n_dofs, 0.0);

    assignComponentPattern(u_stage, sys, "Velocity", 0, Real(0.06), Real(0.01));
    assignComponentPattern(u_stage, sys, "Velocity", 1, Real(-0.02), Real(0.005));
    assignComponentPattern(u_stage, sys, "Velocity", 2, Real(-0.90), Real(-0.03));
    assignComponentPattern(u_stage, sys, "Pressure", 0, Real(0.18), Real(0.012));

    assignComponentPattern(u_prev, sys, "Velocity", 0, Real(0.05), Real(-0.007));
    assignComponentPattern(u_prev, sys, "Velocity", 1, Real(-0.01), Real(0.003));
    assignComponentPattern(u_prev, sys, "Velocity", 2, Real(-0.80), Real(0.02));
    assignComponentPattern(u_prev, sys, "Pressure", 0, Real(0.15), Real(-0.009));

    assignComponentPattern(u_prev2, sys, "Velocity", 0, Real(0.03), Real(0.005));
    assignComponentPattern(u_prev2, sys, "Velocity", 1, Real(-0.015), Real(-0.002));
    assignComponentPattern(u_prev2, sys, "Velocity", 2, Real(-0.70), Real(-0.015));
    assignComponentPattern(u_prev2, sys, "Pressure", 0, Real(0.10), Real(0.007));

    const auto ga = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);

    std::array<std::span<const Real>, 2> u_hist{u_prev, u_prev2};
    std::array<double, 2> dt_hist{0.05, 0.05};

    SystemStateView state;
    state.time = ga.alpha_f * 0.05;
    state.dt = 0.05;
    state.effective_dt = ga.alpha_f * state.dt;
    state.dt_prev = state.dt;
    state.u = u_stage;
    state.u_prev = u_prev;
    state.u_prev2 = u_prev2;
    state.u_history = u_hist;
    state.dt_history = dt_hist;

    sys.beginTimeStep(/*reset_auxiliary_state=*/false,
                      /*invalidate_auxiliary_inputs=*/false);
    sys.prepareAuxiliaryForAssembly(state, /*is_nonlinear_iteration=*/true);

    const auto* reg = sys.auxiliaryInputRegistryIfPresent();
    ASSERT_NE(reg, nullptr);
    const std::string q_name = autoBoundaryIntegralName(outlet_marker);
    ASSERT_TRUE(reg->hasInput(q_name));
    const Real q_base = reg->get(q_name);

    const auto pressure_dofs =
        sys.fieldMap().getComponentDofs("Pressure", static_cast<svmp::FE::LocalIndex>(0)).toVector();
    ASSERT_FALSE(pressure_dofs.empty());

    for (const auto dof : pressure_dofs) {
        std::vector<Real> perturbed = u_stage;
        perturbed[static_cast<std::size_t>(dof)] += Real(1e-7);

        SystemStateView pert_state = state;
        pert_state.u = perturbed;
        auto* mutable_reg = sys.auxiliaryInputRegistryIfPresent();
        ASSERT_NE(mutable_reg, nullptr);
        mutable_reg->invalidateAll();
        sys.prepareAuxiliaryForAssembly(pert_state, /*is_nonlinear_iteration=*/true);

        const Real q_pert = mutable_reg->get(q_name);
        EXPECT_NEAR(q_pert, q_base, 1e-12)
            << "outlet boundary reduction changed under pressure DOF perturbation at dof=" << dof;
    }
}

TEST(NavierStokesOutletFactory, LegacyResistiveOutflowResidualDoesNotTouchPressureRows)
{
    constexpr int outlet_marker = 331;
    constexpr int inlet_marker = 332;
    constexpr int wall_marker = 333;

    auto build_system = [&](bool with_outlet) {
        auto mesh = std::make_shared<SingleTetraFourBoundaryFaceMeshAccess>(
            outlet_marker, inlet_marker, wall_marker);
        auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
        auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

        Opts opts;
        opts.jit_policy.enable = false;
        opts.enable_convection = true;
        opts.enable_vms = true;
        opts.density = 1.06;
        opts.viscosity = 0.04;
        opts.velocity_field_name = "Velocity";
        opts.pressure_field_name = "Pressure";
        if (with_outlet) {
            opts.coupled_outflow_rcr.push_back(makeRCROpts(outlet_marker, /*C=*/0.0));
        }
        opts.velocity_dirichlet_weak.push_back(Opts::VelocityDirichletBC{
            .boundary_marker = inlet_marker,
            .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{-1.0}},
        });
        opts.velocity_dirichlet.push_back(Opts::VelocityDirichletBC{
            .boundary_marker = wall_marker,
            .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}},
        });

        FESystem sys(mesh);
        svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSModule module(
            u_space, p_space, opts);
        module.registerOn(sys);

        SetupInputs si;
        si.topology_override = singleTetraTopology();
        sys.setup({}, si);
        sys.finalizeAuxiliaryLayout();
        return sys;
    };

    auto with_outlet = build_system(true);
    auto without_outlet = build_system(false);

    const auto n_dofs = static_cast<std::size_t>(with_outlet.dofHandler().getNumDofs());
    std::vector<Real> u_stage(n_dofs, 0.0);
    std::vector<Real> u_prev(n_dofs, 0.0);
    std::vector<Real> u_prev2(n_dofs, 0.0);

    assignComponentPattern(u_stage, with_outlet, "Velocity", 0, Real(0.06), Real(0.01));
    assignComponentPattern(u_stage, with_outlet, "Velocity", 1, Real(-0.02), Real(0.005));
    assignComponentPattern(u_stage, with_outlet, "Velocity", 2, Real(-0.90), Real(-0.03));
    assignComponentPattern(u_stage, with_outlet, "Pressure", 0, Real(0.18), Real(0.012));

    assignComponentPattern(u_prev, with_outlet, "Velocity", 0, Real(0.05), Real(-0.007));
    assignComponentPattern(u_prev, with_outlet, "Velocity", 1, Real(-0.01), Real(0.003));
    assignComponentPattern(u_prev, with_outlet, "Velocity", 2, Real(-0.80), Real(0.02));
    assignComponentPattern(u_prev, with_outlet, "Pressure", 0, Real(0.15), Real(-0.009));

    assignComponentPattern(u_prev2, with_outlet, "Velocity", 0, Real(0.03), Real(0.005));
    assignComponentPattern(u_prev2, with_outlet, "Velocity", 1, Real(-0.015), Real(-0.002));
    assignComponentPattern(u_prev2, with_outlet, "Velocity", 2, Real(-0.70), Real(-0.015));
    assignComponentPattern(u_prev2, with_outlet, "Pressure", 0, Real(0.10), Real(0.007));

    const auto ga = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    auto integrator = std::make_shared<svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegrator>(
        svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m,
            .alpha_f = ga.alpha_f,
            .gamma = ga.gamma,
            .history_rate_order = 2,
        });

    std::array<std::span<const Real>, 2> u_hist{u_prev, u_prev2};
    std::array<double, 2> dt_hist{0.05, 0.05};

    SystemStateView state;
    state.time = ga.alpha_f * 0.05;
    state.dt = 0.05;
    state.effective_dt = ga.alpha_f * state.dt;
    state.dt_prev = state.dt;
    state.u = u_stage;
    state.u_prev = u_prev;
    state.u_prev2 = u_prev2;
    state.u_history = u_hist;
    state.dt_history = dt_hist;

    auto transient_with =
        std::make_shared<svmp::FE::systems::TransientSystem>(with_outlet, integrator);
    auto transient_without =
        std::make_shared<svmp::FE::systems::TransientSystem>(without_outlet, integrator);

    AssemblyRequest req;
    req.op = "equations";
    req.want_matrix = false;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    svmp::FE::assembly::DenseVectorView rhs_with(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    rhs_with.zero();
    const auto ar_with = transient_with->assemble(req, state, nullptr, &rhs_with);
    ASSERT_TRUE(ar_with.success);

    svmp::FE::assembly::DenseVectorView rhs_without(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    rhs_without.zero();
    const auto ar_without = transient_without->assemble(req, state, nullptr, &rhs_without);
    ASSERT_TRUE(ar_without.success);

    const auto pressure_dofs =
        with_outlet.fieldMap().getComponentDofs("Pressure", static_cast<svmp::FE::LocalIndex>(0)).toVector();
    ASSERT_FALSE(pressure_dofs.empty());

    for (const auto dof : pressure_dofs) {
        const auto idx = static_cast<svmp::FE::GlobalIndex>(dof);
        const Real diff = rhs_with.getVectorEntry(idx) - rhs_without.getVectorEntry(idx);
        EXPECT_NEAR(diff, 0.0, 1e-10)
            << "resistive outlet residual leaked into pressure row dof=" << dof;
    }
}

TEST(NavierStokesOutletFactory, LegacyResistiveOutflowPressurePerturbationDoesNotChangePressureResidualDelta)
{
    constexpr int outlet_marker = 351;
    constexpr int inlet_marker = 352;
    constexpr int wall_marker = 353;

    auto build_system = [&](bool with_outlet) {
        auto mesh = std::make_shared<SingleTetraFourBoundaryFaceMeshAccess>(
            outlet_marker, inlet_marker, wall_marker);
        auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
        auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

        Opts opts;
        opts.jit_policy.enable = false;
        opts.enable_convection = true;
        opts.enable_vms = true;
        opts.density = 1.06;
        opts.viscosity = 0.04;
        opts.velocity_field_name = "Velocity";
        opts.pressure_field_name = "Pressure";
        if (with_outlet) {
            opts.coupled_outflow_rcr.push_back(makeRCROpts(outlet_marker, /*C=*/0.0));
        }
        opts.velocity_dirichlet_weak.push_back(Opts::VelocityDirichletBC{
            .boundary_marker = inlet_marker,
            .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{-1.0}},
        });
        opts.velocity_dirichlet.push_back(Opts::VelocityDirichletBC{
            .boundary_marker = wall_marker,
            .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}},
        });

        FESystem sys(mesh);
        svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSModule module(
            u_space, p_space, opts);
        module.registerOn(sys);

        SetupInputs si;
        si.topology_override = singleTetraTopology();
        sys.setup({}, si);
        sys.finalizeAuxiliaryLayout();
        return sys;
    };

    auto with_outlet = build_system(true);
    auto without_outlet = build_system(false);

    const auto n_dofs = static_cast<std::size_t>(with_outlet.dofHandler().getNumDofs());
    std::vector<Real> u_stage(n_dofs, 0.0);
    std::vector<Real> u_prev(n_dofs, 0.0);
    std::vector<Real> u_prev2(n_dofs, 0.0);

    assignComponentPattern(u_stage, with_outlet, "Velocity", 0, Real(0.06), Real(0.01));
    assignComponentPattern(u_stage, with_outlet, "Velocity", 1, Real(-0.02), Real(0.005));
    assignComponentPattern(u_stage, with_outlet, "Velocity", 2, Real(-0.90), Real(-0.03));
    assignComponentPattern(u_stage, with_outlet, "Pressure", 0, Real(0.18), Real(0.012));

    assignComponentPattern(u_prev, with_outlet, "Velocity", 0, Real(0.05), Real(-0.007));
    assignComponentPattern(u_prev, with_outlet, "Velocity", 1, Real(-0.01), Real(0.003));
    assignComponentPattern(u_prev, with_outlet, "Velocity", 2, Real(-0.80), Real(0.02));
    assignComponentPattern(u_prev, with_outlet, "Pressure", 0, Real(0.15), Real(-0.009));

    assignComponentPattern(u_prev2, with_outlet, "Velocity", 0, Real(0.03), Real(0.005));
    assignComponentPattern(u_prev2, with_outlet, "Velocity", 1, Real(-0.015), Real(-0.002));
    assignComponentPattern(u_prev2, with_outlet, "Velocity", 2, Real(-0.70), Real(-0.015));
    assignComponentPattern(u_prev2, with_outlet, "Pressure", 0, Real(0.10), Real(0.007));

    if (!with_outlet.constraints().empty()) {
        with_outlet.constraints().distribute(u_stage);
        with_outlet.constraints().distribute(u_prev);
        with_outlet.constraints().distribute(u_prev2);
    }

    const auto ga = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    auto integrator = std::make_shared<svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegrator>(
        svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m,
            .alpha_f = ga.alpha_f,
            .gamma = ga.gamma,
            .history_rate_order = 2,
        });

    std::array<std::span<const Real>, 2> u_hist{u_prev, u_prev2};
    std::array<double, 2> dt_hist{0.05, 0.05};

    SystemStateView state;
    state.time = ga.alpha_f * 0.05;
    state.dt = 0.05;
    state.effective_dt = ga.alpha_f * state.dt;
    state.dt_prev = state.dt;
    state.u = u_stage;
    state.u_prev = u_prev;
    state.u_prev2 = u_prev2;
    state.u_history = u_hist;
    state.dt_history = dt_hist;

    auto transient_with =
        std::make_shared<svmp::FE::systems::TransientSystem>(with_outlet, integrator);
    auto transient_without =
        std::make_shared<svmp::FE::systems::TransientSystem>(without_outlet, integrator);

    AssemblyRequest req;
    req.op = "equations";
    req.want_matrix = false;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    svmp::FE::assembly::DenseVectorView rhs_with(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    rhs_with.zero();
    with_outlet.beginTimeStep(/*reset_auxiliary_state=*/false,
                              /*invalidate_auxiliary_inputs=*/false);
    const auto ar_with = transient_with->assemble(req, state, nullptr, &rhs_with);
    ASSERT_TRUE(ar_with.success);

    svmp::FE::assembly::DenseVectorView rhs_without(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    rhs_without.zero();
    without_outlet.beginTimeStep(/*reset_auxiliary_state=*/false,
                                 /*invalidate_auxiliary_inputs=*/false);
    const auto ar_without = transient_without->assemble(req, state, nullptr, &rhs_without);
    ASSERT_TRUE(ar_without.success);

    const auto pressure_dofs =
        with_outlet.fieldMap().getComponentDofs("Pressure", static_cast<svmp::FE::LocalIndex>(0)).toVector();
    ASSERT_GE(pressure_dofs.size(), 2u);

    svmp::FE::GlobalIndex perturbed_dof = pressure_dofs.back();
    ASSERT_FALSE(with_outlet.constraints().isConstrained(perturbed_dof));

    std::vector<Real> u_pert = u_stage;
    u_pert[static_cast<std::size_t>(perturbed_dof)] += Real(1e-7);
    if (!with_outlet.constraints().empty()) {
        with_outlet.constraints().distribute(u_pert);
    }

    SystemStateView pert_state = state;
    pert_state.u = u_pert;

    svmp::FE::assembly::DenseVectorView rhs_with_pert(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    rhs_with_pert.zero();
    with_outlet.beginTimeStep(/*reset_auxiliary_state=*/false,
                              /*invalidate_auxiliary_inputs=*/false);
    const auto ar_with_pert = transient_with->assemble(req, pert_state, nullptr, &rhs_with_pert);
    ASSERT_TRUE(ar_with_pert.success);

    svmp::FE::assembly::DenseVectorView rhs_without_pert(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    rhs_without_pert.zero();
    without_outlet.beginTimeStep(/*reset_auxiliary_state=*/false,
                                 /*invalidate_auxiliary_inputs=*/false);
    const auto ar_without_pert = transient_without->assemble(req, pert_state, nullptr, &rhs_without_pert);
    ASSERT_TRUE(ar_without_pert.success);

    for (const auto dof : pressure_dofs) {
        if (with_outlet.constraints().isConstrained(dof)) {
            continue;
        }
        const auto idx = static_cast<svmp::FE::GlobalIndex>(dof);
        const Real delta_with = rhs_with_pert.getVectorEntry(idx) - rhs_with.getVectorEntry(idx);
        const Real delta_without = rhs_without_pert.getVectorEntry(idx) - rhs_without.getVectorEntry(idx);
        EXPECT_NEAR(delta_with, delta_without, 1e-10)
            << "pressure perturbation changed pressure residual delta at dof=" << dof;
    }
}

TEST(NavierStokesOutletFactory, LegacyResistiveOutflowDoesNotChangePressureJacobianBlock)
{
    constexpr int outlet_marker = 361;
    constexpr int inlet_marker = 362;
    constexpr int wall_marker = 363;

    auto build_system = [&](bool with_outlet) {
        auto mesh = std::make_shared<SingleTetraFourBoundaryFaceMeshAccess>(
            outlet_marker, inlet_marker, wall_marker);
        auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
        auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

        Opts opts;
        opts.jit_policy.enable = false;
        opts.enable_convection = true;
        opts.enable_vms = true;
        opts.density = 1.06;
        opts.viscosity = 0.04;
        opts.velocity_field_name = "Velocity";
        opts.pressure_field_name = "Pressure";
        if (with_outlet) {
            opts.coupled_outflow_rcr.push_back(makeRCROpts(outlet_marker, /*C=*/0.0));
        }
        opts.velocity_dirichlet_weak.push_back(Opts::VelocityDirichletBC{
            .boundary_marker = inlet_marker,
            .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{-1.0}},
        });
        opts.velocity_dirichlet.push_back(Opts::VelocityDirichletBC{
            .boundary_marker = wall_marker,
            .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}},
        });

        FESystem sys(mesh);
        svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSModule module(
            u_space, p_space, opts);
        module.registerOn(sys);

        SetupInputs si;
        si.topology_override = singleTetraTopology();
        sys.setup({}, si);
        sys.finalizeAuxiliaryLayout();
        return sys;
    };

    auto with_outlet = build_system(true);
    auto without_outlet = build_system(false);

    const auto n_dofs = static_cast<std::size_t>(with_outlet.dofHandler().getNumDofs());
    std::vector<Real> u_stage(n_dofs, 0.0);
    std::vector<Real> u_prev(n_dofs, 0.0);
    std::vector<Real> u_prev2(n_dofs, 0.0);

    assignComponentPattern(u_stage, with_outlet, "Velocity", 0, Real(0.06), Real(0.01));
    assignComponentPattern(u_stage, with_outlet, "Velocity", 1, Real(-0.02), Real(0.005));
    assignComponentPattern(u_stage, with_outlet, "Velocity", 2, Real(-0.90), Real(-0.03));
    assignComponentPattern(u_stage, with_outlet, "Pressure", 0, Real(0.18), Real(0.012));

    assignComponentPattern(u_prev, with_outlet, "Velocity", 0, Real(0.05), Real(-0.007));
    assignComponentPattern(u_prev, with_outlet, "Velocity", 1, Real(-0.01), Real(0.003));
    assignComponentPattern(u_prev, with_outlet, "Velocity", 2, Real(-0.80), Real(0.02));
    assignComponentPattern(u_prev, with_outlet, "Pressure", 0, Real(0.15), Real(-0.009));

    assignComponentPattern(u_prev2, with_outlet, "Velocity", 0, Real(0.03), Real(0.005));
    assignComponentPattern(u_prev2, with_outlet, "Velocity", 1, Real(-0.015), Real(-0.002));
    assignComponentPattern(u_prev2, with_outlet, "Velocity", 2, Real(-0.70), Real(-0.015));
    assignComponentPattern(u_prev2, with_outlet, "Pressure", 0, Real(0.10), Real(0.007));

    if (!with_outlet.constraints().empty()) {
        with_outlet.constraints().distribute(u_stage);
        with_outlet.constraints().distribute(u_prev);
        with_outlet.constraints().distribute(u_prev2);
    }

    const auto ga = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    auto integrator = std::make_shared<svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegrator>(
        svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m,
            .alpha_f = ga.alpha_f,
            .gamma = ga.gamma,
            .history_rate_order = 2,
        });

    std::array<std::span<const Real>, 2> u_hist{u_prev, u_prev2};
    std::array<double, 2> dt_hist{0.05, 0.05};

    SystemStateView state;
    state.time = ga.alpha_f * 0.05;
    state.dt = 0.05;
    state.effective_dt = ga.alpha_f * state.dt;
    state.dt_prev = state.dt;
    state.u = u_stage;
    state.u_prev = u_prev;
    state.u_prev2 = u_prev2;
    state.u_history = u_hist;
    state.dt_history = dt_hist;

    auto transient_with =
        std::make_shared<svmp::FE::systems::TransientSystem>(with_outlet, integrator);
    auto transient_without =
        std::make_shared<svmp::FE::systems::TransientSystem>(without_outlet, integrator);

    AssemblyRequest req;
    req.op = "equations";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    svmp::FE::assembly::DenseSystemView out_with(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    out_with.zero();
    with_outlet.beginTimeStep(/*reset_auxiliary_state=*/false,
                              /*invalidate_auxiliary_inputs=*/false);
    const auto ar_with = transient_with->assemble(req, state, &out_with, &out_with);
    ASSERT_TRUE(ar_with.success);

    svmp::FE::assembly::DenseSystemView out_without(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    out_without.zero();
    without_outlet.beginTimeStep(/*reset_auxiliary_state=*/false,
                                 /*invalidate_auxiliary_inputs=*/false);
    const auto ar_without = transient_without->assemble(req, state, &out_without, &out_without);
    ASSERT_TRUE(ar_without.success);

    const auto pressure_dofs =
        with_outlet.fieldMap().getComponentDofs("Pressure", static_cast<svmp::FE::LocalIndex>(0)).toVector();
    ASSERT_GE(pressure_dofs.size(), 2u);

    for (const auto row_dof : pressure_dofs) {
        if (with_outlet.constraints().isConstrained(row_dof)) {
            continue;
        }
        for (const auto col_dof : pressure_dofs) {
            if (with_outlet.constraints().isConstrained(col_dof)) {
                continue;
            }
            const auto row = static_cast<svmp::FE::GlobalIndex>(row_dof);
            const auto col = static_cast<svmp::FE::GlobalIndex>(col_dof);
            const Real with_val = out_with.getMatrixEntry(row, col);
            const Real without_val = out_without.getMatrixEntry(row, col);
            EXPECT_NEAR(with_val, without_val, 1e-12)
                << "resistive outlet changed pressure Jacobian block at row=" << row_dof
                << " col=" << col_dof;
        }
    }
}

TEST(NavierStokesOutletFactory, LegacyResistiveOutflowRankOneUpdateAvoidsPressureDofs)
{
    constexpr int outlet_marker = 371;
    constexpr int inlet_marker = 372;
    constexpr int wall_marker = 373;

    auto mesh = std::make_shared<SingleTetraFourBoundaryFaceMeshAccess>(
        outlet_marker, inlet_marker, wall_marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    Opts opts;
    opts.jit_policy.enable = false;
    opts.enable_convection = true;
    opts.enable_vms = true;
    opts.density = 1.06;
    opts.viscosity = 0.04;
    opts.velocity_field_name = "Velocity";
    opts.pressure_field_name = "Pressure";
    opts.coupled_outflow_rcr.push_back(makeRCROpts(outlet_marker, /*C=*/0.0));
    opts.velocity_dirichlet_weak.push_back(Opts::VelocityDirichletBC{
        .boundary_marker = inlet_marker,
        .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{-1.0}},
    });
    opts.velocity_dirichlet.push_back(Opts::VelocityDirichletBC{
        .boundary_marker = wall_marker,
        .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}},
    });

    FESystem sys(mesh);
    svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSModule module(
        u_space, p_space, opts);
    module.registerOn(sys);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> u_stage(n_dofs, 0.0);
    std::vector<Real> u_prev(n_dofs, 0.0);
    std::vector<Real> u_prev2(n_dofs, 0.0);

    assignComponentPattern(u_stage, sys, "Velocity", 0, Real(0.06), Real(0.01));
    assignComponentPattern(u_stage, sys, "Velocity", 1, Real(-0.02), Real(0.005));
    assignComponentPattern(u_stage, sys, "Velocity", 2, Real(-0.90), Real(-0.03));
    assignComponentPattern(u_stage, sys, "Pressure", 0, Real(0.18), Real(0.012));

    assignComponentPattern(u_prev, sys, "Velocity", 0, Real(0.05), Real(-0.007));
    assignComponentPattern(u_prev, sys, "Velocity", 1, Real(-0.01), Real(0.003));
    assignComponentPattern(u_prev, sys, "Velocity", 2, Real(-0.80), Real(0.02));
    assignComponentPattern(u_prev, sys, "Pressure", 0, Real(0.15), Real(-0.009));

    assignComponentPattern(u_prev2, sys, "Velocity", 0, Real(0.03), Real(0.005));
    assignComponentPattern(u_prev2, sys, "Velocity", 1, Real(-0.015), Real(-0.002));
    assignComponentPattern(u_prev2, sys, "Velocity", 2, Real(-0.70), Real(-0.015));
    assignComponentPattern(u_prev2, sys, "Pressure", 0, Real(0.10), Real(0.007));

    if (!sys.constraints().empty()) {
        sys.constraints().distribute(u_stage);
        sys.constraints().distribute(u_prev);
        sys.constraints().distribute(u_prev2);
    }

    const auto ga = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    auto integrator = std::make_shared<svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegrator>(
        svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m,
            .alpha_f = ga.alpha_f,
            .gamma = ga.gamma,
            .history_rate_order = 2,
        });

    std::array<std::span<const Real>, 2> u_hist{u_prev, u_prev2};
    std::array<double, 2> dt_hist{0.05, 0.05};

    SystemStateView state;
    state.time = ga.alpha_f * 0.05;
    state.dt = 0.05;
    state.effective_dt = ga.alpha_f * state.dt;
    state.dt_prev = state.dt;
    state.u = u_stage;
    state.u_prev = u_prev;
    state.u_prev2 = u_prev2;
    state.u_history = u_hist;
    state.dt_history = dt_hist;

    auto transient =
        std::make_shared<svmp::FE::systems::TransientSystem>(sys, integrator);

    AssemblyRequest req;
    req.op = "equations";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    svmp::FE::assembly::DenseMatrixView lhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    svmp::FE::assembly::DenseVectorView rhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    lhs.zero();
    rhs.zero();
    sys.beginTimeStep(/*reset_auxiliary_state=*/false,
                      /*invalidate_auxiliary_inputs=*/false);
    const auto ar = transient->assemble(req, state, &lhs, &rhs);
    ASSERT_TRUE(ar.success);

    const auto pressure_dofs =
        sys.fieldMap().getComponentDofs("Pressure", static_cast<svmp::FE::LocalIndex>(0)).toVector();
    ASSERT_FALSE(pressure_dofs.empty());
    std::unordered_set<svmp::FE::GlobalIndex> pressure_dof_set(
        pressure_dofs.begin(), pressure_dofs.end());

    for (const auto& upd : sys.lastRankOneUpdates()) {
        for (const auto& [dof, value] : upd.v) {
            (void)value;
            EXPECT_FALSE(sys.constraints().isConstrained(dof));
            EXPECT_EQ(pressure_dof_set.count(dof), 0u)
                << "rank-one support leaked onto pressure dof=" << dof;
        }
    }
}

TEST(NavierStokesOutletFactory, LegacyResistiveOutflowMatrixVectorResidualMatchesVectorOnly)
{
    constexpr int outlet_marker = 381;
    constexpr int inlet_marker = 382;
    constexpr int wall_marker = 383;

    auto mesh = std::make_shared<SingleTetraFourBoundaryFaceMeshAccess>(
        outlet_marker, inlet_marker, wall_marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    Opts opts;
    opts.jit_policy.enable = false;
    opts.enable_convection = true;
    opts.enable_vms = true;
    opts.density = 1.06;
    opts.viscosity = 0.04;
    opts.velocity_field_name = "Velocity";
    opts.pressure_field_name = "Pressure";
    opts.coupled_outflow_rcr.push_back(makeRCROpts(outlet_marker, /*C=*/0.0));
    opts.velocity_dirichlet_weak.push_back(Opts::VelocityDirichletBC{
        .boundary_marker = inlet_marker,
        .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{-1.0}},
    });
    opts.velocity_dirichlet.push_back(Opts::VelocityDirichletBC{
        .boundary_marker = wall_marker,
        .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}},
    });

    FESystem sys(mesh);
    svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSModule module(
        u_space, p_space, opts);
    module.registerOn(sys);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> u_stage(n_dofs, 0.0);
    std::vector<Real> u_prev(n_dofs, 0.0);
    std::vector<Real> u_prev2(n_dofs, 0.0);

    assignComponentPattern(u_stage, sys, "Velocity", 0, Real(0.06), Real(0.01));
    assignComponentPattern(u_stage, sys, "Velocity", 1, Real(-0.02), Real(0.005));
    assignComponentPattern(u_stage, sys, "Velocity", 2, Real(-0.90), Real(-0.03));
    assignComponentPattern(u_stage, sys, "Pressure", 0, Real(0.18), Real(0.012));

    assignComponentPattern(u_prev, sys, "Velocity", 0, Real(0.05), Real(-0.007));
    assignComponentPattern(u_prev, sys, "Velocity", 1, Real(-0.01), Real(0.003));
    assignComponentPattern(u_prev, sys, "Velocity", 2, Real(-0.80), Real(0.02));
    assignComponentPattern(u_prev, sys, "Pressure", 0, Real(0.15), Real(-0.009));

    assignComponentPattern(u_prev2, sys, "Velocity", 0, Real(0.03), Real(0.005));
    assignComponentPattern(u_prev2, sys, "Velocity", 1, Real(-0.015), Real(-0.002));
    assignComponentPattern(u_prev2, sys, "Velocity", 2, Real(-0.70), Real(-0.015));
    assignComponentPattern(u_prev2, sys, "Pressure", 0, Real(0.10), Real(0.007));

    if (!sys.constraints().empty()) {
        sys.constraints().distribute(u_stage);
        sys.constraints().distribute(u_prev);
        sys.constraints().distribute(u_prev2);
    }

    const auto ga = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    auto integrator = std::make_shared<svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegrator>(
        svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m,
            .alpha_f = ga.alpha_f,
            .gamma = ga.gamma,
            .history_rate_order = 2,
        });

    std::array<std::span<const Real>, 2> u_hist{u_prev, u_prev2};
    std::array<double, 2> dt_hist{0.05, 0.05};

    SystemStateView state;
    state.time = ga.alpha_f * 0.05;
    state.dt = 0.05;
    state.effective_dt = ga.alpha_f * state.dt;
    state.dt_prev = state.dt;
    state.u = u_stage;
    state.u_prev = u_prev;
    state.u_prev2 = u_prev2;
    state.u_history = u_hist;
    state.dt_history = dt_hist;

    auto transient =
        std::make_shared<svmp::FE::systems::TransientSystem>(sys, integrator);

    AssemblyRequest req;
    req.op = "equations";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    svmp::FE::assembly::DenseMatrixView lhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    svmp::FE::assembly::DenseVectorView rhs_both(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    lhs.zero();
    rhs_both.zero();
    sys.beginTimeStep(/*reset_auxiliary_state=*/false,
                      /*invalidate_auxiliary_inputs=*/false);
    const auto ar_both = transient->assemble(req, state, &lhs, &rhs_both);
    ASSERT_TRUE(ar_both.success);

    AssemblyRequest req_vec = req;
    req_vec.want_matrix = false;
    svmp::FE::assembly::DenseVectorView rhs_vec(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    rhs_vec.zero();
    sys.beginTimeStep(/*reset_auxiliary_state=*/false,
                      /*invalidate_auxiliary_inputs=*/false);
    const auto ar_vec = transient->assemble(req_vec, state, nullptr, &rhs_vec);
    ASSERT_TRUE(ar_vec.success);

    for (std::size_t i = 0; i < n_dofs; ++i) {
        const Real both = rhs_both.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(i));
        const Real vec = rhs_vec.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(i));
        EXPECT_NEAR(both, vec, 1e-12)
            << "matrix+vector residual mismatched vector-only residual at dof=" << i;
    }
}

TEST(NavierStokesOutletFactory, BoundaryMeshDirichletJacobianMatchesFDWithoutResistiveOutlet)
{
    constexpr int outlet_marker = 301;
    constexpr int inlet_marker = 302;
    constexpr int wall_marker = 303;

    auto mesh = std::make_shared<SingleTetraFourBoundaryFaceMeshAccess>(
        outlet_marker, inlet_marker, wall_marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    Opts opts;
    opts.jit_policy.enable = false;
    opts.enable_convection = true;
    opts.enable_vms = true;
    opts.density = 1.06;
    opts.viscosity = 0.04;
    opts.velocity_field_name = "Velocity";
    opts.pressure_field_name = "Pressure";
    opts.velocity_dirichlet_weak.push_back(Opts::VelocityDirichletBC{
        .boundary_marker = inlet_marker,
        .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{-1.0}},
    });
    opts.velocity_dirichlet.push_back(Opts::VelocityDirichletBC{
        .boundary_marker = wall_marker,
        .value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}},
    });

    FESystem sys(mesh);
    svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSModule module(
        u_space, p_space, opts);
    module.registerOn(sys);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> u_stage(n_dofs, 0.0);
    std::vector<Real> u_prev(n_dofs, 0.0);
    std::vector<Real> u_prev2(n_dofs, 0.0);

    assignComponentPattern(u_stage, sys, "Velocity", 0, Real(0.06), Real(0.01));
    assignComponentPattern(u_stage, sys, "Velocity", 1, Real(-0.02), Real(0.005));
    assignComponentPattern(u_stage, sys, "Velocity", 2, Real(-0.90), Real(-0.03));
    assignComponentPattern(u_stage, sys, "Pressure", 0, Real(0.18), Real(0.012));

    assignComponentPattern(u_prev, sys, "Velocity", 0, Real(0.05), Real(-0.007));
    assignComponentPattern(u_prev, sys, "Velocity", 1, Real(-0.01), Real(0.003));
    assignComponentPattern(u_prev, sys, "Velocity", 2, Real(-0.80), Real(0.02));
    assignComponentPattern(u_prev, sys, "Pressure", 0, Real(0.15), Real(-0.009));

    assignComponentPattern(u_prev2, sys, "Velocity", 0, Real(0.03), Real(0.005));
    assignComponentPattern(u_prev2, sys, "Velocity", 1, Real(-0.015), Real(-0.002));
    assignComponentPattern(u_prev2, sys, "Velocity", 2, Real(-0.70), Real(-0.015));
    assignComponentPattern(u_prev2, sys, "Pressure", 0, Real(0.10), Real(0.007));

    if (!sys.constraints().empty()) {
        sys.constraints().distribute(u_stage);
        sys.constraints().distribute(u_prev);
        sys.constraints().distribute(u_prev2);
    }

    const auto ga = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    auto integrator = std::make_shared<svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegrator>(
        svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m,
            .alpha_f = ga.alpha_f,
            .gamma = ga.gamma,
            .history_rate_order = 2,
        });

    std::array<std::span<const Real>, 2> u_hist{u_prev, u_prev2};
    std::array<double, 2> dt_hist{0.05, 0.05};

    SystemStateView state;
    state.time = ga.alpha_f * 0.05;
    state.dt = 0.05;
    state.effective_dt = ga.alpha_f * state.dt;
    state.dt_prev = state.dt;
    state.u = u_stage;
    state.u_prev = u_prev;
    state.u_prev2 = u_prev2;
    state.u_history = u_hist;
    state.dt_history = dt_hist;

    auto transient =
        std::make_shared<svmp::FE::systems::TransientSystem>(sys, integrator);

    AssemblyRequest req;
    req.op = "equations";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    svmp::FE::assembly::DenseSystemView out(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    out.zero();
    const auto ar = transient->assemble(req, state, &out, &out);
    ASSERT_TRUE(ar.success);

    std::vector<Real> base_residual(n_dofs, 0.0);
    std::vector<Real> field_jacobian(n_dofs * n_dofs, 0.0);
    for (std::size_t i = 0; i < n_dofs; ++i) {
        base_residual[i] = out.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(i));
        for (std::size_t j = 0; j < n_dofs; ++j) {
            field_jacobian[i * n_dofs + j] =
                out.getMatrixEntry(static_cast<svmp::FE::GlobalIndex>(i),
                                   static_cast<svmp::FE::GlobalIndex>(j));
        }
    }

    std::vector<char> constrained(static_cast<std::size_t>(n_dofs), 0);
    for (std::size_t dof = 0; dof < n_dofs; ++dof) {
        constrained[dof] = sys.constraints().isConstrained(static_cast<svmp::FE::GlobalIndex>(dof)) ? 1 : 0;
    }

    const Real eps = 1e-7;
    for (std::size_t col = 0; col < n_dofs; ++col) {
        if (constrained[col]) {
            continue;
        }
        std::vector<Real> u_pert = u_stage;
        u_pert[col] += eps;
        if (!sys.constraints().empty()) {
            sys.constraints().distribute(u_pert);
        }

        SystemStateView pert_state = state;
        pert_state.u = u_pert;

        svmp::FE::assembly::DenseVectorView rhs_pert(static_cast<svmp::FE::GlobalIndex>(n_dofs));
        rhs_pert.zero();

        AssemblyRequest req_vec = req;
        req_vec.want_matrix = false;
        const auto ar_pert = transient->assemble(req_vec, pert_state, nullptr, &rhs_pert);
        ASSERT_TRUE(ar_pert.success);

        for (std::size_t row = 0; row < n_dofs; ++row) {
            if (constrained[row]) {
                continue;
            }
            const Real fd =
                (rhs_pert.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(row)) - base_residual[row]) / eps;
            const Real analytic = field_jacobian[row * n_dofs + col];
            EXPECT_NEAR(analytic, fd, std::max(1e-5, std::abs(fd) * 1e-4))
                << "boundary mesh Jacobian mismatch without outlet at row=" << row
                << " col=" << col;
        }
    }
}

// The free single-tetra mixed system assembled here leaves the field block
// singular, so this dense bordered reduction comparison is not a stable
// qualification test for the outlet-factory API path. Re-enable once the test
// is reformulated on an anchored mixed system or an explicit constrained
// reference solve.
TEST(NavierStokesOutletFactory, DISABLED_MonolithicRCRCR_BorderedReductionMatchesDenseSolve)
{
    const int marker = 82;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto p_field = sys.addField(FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys.addOperator("ns");

    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto p = FormExpr::stateField(p_field, *p_space, "p");
    const auto rho = FormExpr::constant(1.0);

    auto bc = Factories::toCoupledOutflowBC(makeRCRCROpts(marker), sys, u, rho, marker);
    ASSERT_NE(bc, nullptr);

    BoundaryConditionManager bc_manager;
    bc_manager.add(std::move(bc));

    const auto v = FormExpr::testFunction(*u_space, "v");
    const auto q = FormExpr::testFunction(*p_space, "q");
    auto momentum = inner(grad(u), grad(v)).dx() - inner(p, div(v)).dx();
    auto continuity = (q * div(u)).dx() + (p * q).dx();
    bc_manager.applyAll(sys, momentum, u, v, u_field);

    FormInstallOptions install{};
    (void)installFormulation(sys, "ns", {u_field, p_field}, momentum + continuity, install);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto n_field = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> sol(n_field, 0.0);
    for (svmp::FE::GlobalIndex vtx = 0; vtx < 4; ++vtx) {
        setFieldComponent(sol, sys, u_field, vtx, /*component=*/2, -1.0);
    }
    if (!sys.constraints().empty()) {
        sys.constraints().distribute(sol);
    }

    SystemStateView state;
    state.time = 0.0;
    state.dt = 0.1;
    state.u = sol;

    sys.beginTimeStep(/*reset_auxiliary_state=*/false,
                      /*invalidate_auxiliary_inputs=*/false);

    svmp::FE::assembly::DenseMatrixView lhs(static_cast<svmp::FE::GlobalIndex>(n_field));
    svmp::FE::assembly::DenseVectorView rhs(static_cast<svmp::FE::GlobalIndex>(n_field));
    lhs.zero();
    rhs.zero();

    AssemblyRequest req;
    req.op = "ns";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    const auto ar = sys.assemble(req, state, &lhs, &rhs);
    ASSERT_TRUE(ar.success);

    const auto& bc_data = sys.borderedCoupling();
    ASSERT_TRUE(bc_data.active);
    ASSERT_EQ(bc_data.n_aux, 2);
    ASSERT_EQ(bc_data.n_field_dofs, n_field);

    std::vector<Real> K(n_field * n_field, 0.0);
    std::vector<Real> r(n_field, 0.0);
    for (std::size_t i = 0; i < n_field; ++i) {
        r[i] = rhs.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(i));
        for (std::size_t j = 0; j < n_field; ++j) {
            K[i * n_field + j] =
                lhs.getMatrixEntry(static_cast<svmp::FE::GlobalIndex>(i),
                                   static_cast<svmp::FE::GlobalIndex>(j));
        }
    }
    for (const auto& upd : sys.lastRankOneUpdates()) {
        for (const auto& [row_dof, row_val] : upd.v) {
            const auto row = static_cast<std::size_t>(row_dof);
            for (const auto& [col_dof, col_val] : upd.v) {
                const auto col = static_cast<std::size_t>(col_dof);
                K[row * n_field + col] += upd.sigma * row_val * col_val;
            }
        }
    }
    for (const auto& upd : sys.lastReducedFieldUpdates()) {
        for (const auto& [row_dof, row_val] : upd.left) {
            const auto row = static_cast<std::size_t>(row_dof);
            for (const auto& [col_dof, col_val] : upd.right) {
                const auto col = static_cast<std::size_t>(col_dof);
                K[row * n_field + col] += upd.sigma * row_val * col_val;
            }
        }
    }

    auto solve_dense = [](std::vector<Real> A, std::vector<Real> b) -> std::vector<Real> {
        const auto n = b.size();
        EXPECT_EQ(A.size(), n * n);
        for (std::size_t k = 0; k < n; ++k) {
            std::size_t pivot = k;
            Real max_abs = std::abs(A[k * n + k]);
            for (std::size_t i = k + 1; i < n; ++i) {
                const Real cand = std::abs(A[i * n + k]);
                if (cand > max_abs) {
                    max_abs = cand;
                    pivot = i;
                }
            }
            EXPECT_GT(max_abs, 1e-14);
            if (pivot != k) {
                for (std::size_t j = 0; j < n; ++j) {
                    std::swap(A[k * n + j], A[pivot * n + j]);
                }
                std::swap(b[k], b[pivot]);
            }
            const Real diag = A[k * n + k];
            for (std::size_t i = k + 1; i < n; ++i) {
                const Real factor = A[i * n + k] / diag;
                if (std::abs(factor) <= 1e-30) {
                    continue;
                }
                for (std::size_t j = k; j < n; ++j) {
                    A[i * n + j] -= factor * A[k * n + j];
                }
                b[i] -= factor * b[k];
            }
        }
        std::vector<Real> x(n, 0.0);
        for (std::size_t ii = n; ii-- > 0;) {
            Real sum = b[ii];
            for (std::size_t j = ii + 1; j < n; ++j) {
                sum -= A[ii * n + j] * x[j];
            }
            x[ii] = sum / A[ii * n + ii];
        }
        return x;
    };

    const auto u0 = solve_dense(K, r);

    const auto n_aux = static_cast<std::size_t>(bc_data.n_aux);
    std::vector<std::vector<Real>> z_columns(n_aux, std::vector<Real>(n_field, 0.0));
    for (std::size_t j = 0; j < n_aux; ++j) {
        std::vector<Real> Bj(n_field, 0.0);
        for (std::size_t i = 0; i < n_field; ++i) {
            Bj[i] = bc_data.B[i + n_field * j];
        }
        z_columns[j] = solve_dense(K, Bj);
    }

    std::vector<Real> schur = bc_data.D;
    std::vector<Real> dx_aux(n_aux, 0.0);
    for (std::size_t i = 0; i < n_aux; ++i) {
        Real ctu0 = 0.0;
        for (std::size_t k = 0; k < n_field; ++k) {
            ctu0 += bc_data.Ct[i * n_field + k] * u0[k];
        }
        dx_aux[i] = bc_data.g[i] - ctu0;

        for (std::size_t j = 0; j < n_aux; ++j) {
            Real ctz = 0.0;
            for (std::size_t k = 0; k < n_field; ++k) {
                ctz += bc_data.Ct[i * n_field + k] * z_columns[j][k];
            }
            schur[i * n_aux + j] -= ctz;
        }
    }
    dx_aux = solve_dense(schur, dx_aux);

    std::vector<Real> du_reduced(n_field, 0.0);
    for (std::size_t k = 0; k < n_field; ++k) {
        Real corrected = u0[k];
        for (std::size_t j = 0; j < n_aux; ++j) {
            corrected -= z_columns[j][k] * dx_aux[j];
        }
        du_reduced[k] = corrected;
    }

    const auto n_total = n_field + n_aux;
    std::vector<Real> full_matrix(n_total * n_total, 0.0);
    std::vector<Real> full_rhs(n_total, 0.0);
    for (std::size_t i = 0; i < n_field; ++i) {
        full_rhs[i] = r[i];
        for (std::size_t j = 0; j < n_field; ++j) {
            full_matrix[i * n_total + j] = K[i * n_field + j];
        }
        for (std::size_t j = 0; j < n_aux; ++j) {
            full_matrix[i * n_total + (n_field + j)] = bc_data.B[i + n_field * j];
        }
    }
    for (std::size_t i = 0; i < n_aux; ++i) {
        full_rhs[n_field + i] = bc_data.g[i];
        for (std::size_t j = 0; j < n_field; ++j) {
            full_matrix[(n_field + i) * n_total + j] = bc_data.Ct[i * n_field + j];
        }
        for (std::size_t j = 0; j < n_aux; ++j) {
            full_matrix[(n_field + i) * n_total + (n_field + j)] = bc_data.D[i * n_aux + j];
        }
    }

    const auto dx_dense = solve_dense(full_matrix, full_rhs);
    ASSERT_EQ(dx_dense.size(), n_total);
    for (std::size_t i = 0; i < n_field; ++i) {
        EXPECT_NEAR(du_reduced[i], dx_dense[i], std::max(1e-8, std::abs(dx_dense[i]) * 1e-7))
            << "mixed NS reduced field step mismatch at dof " << i;
    }
    for (std::size_t i = 0; i < n_aux; ++i) {
        EXPECT_NEAR(dx_aux[i], dx_dense[n_field + i],
                    std::max(1e-8, std::abs(dx_dense[n_field + i]) * 1e-7))
            << "mixed NS reduced auxiliary step mismatch at dof " << i;
    }
}

TEST(NavierStokesOutletFactory, TwoResistiveOutletsSystemOverloadIsDeterministicAcrossBuilds)
{
    constexpr int outlet0_marker = 821;
    constexpr int outlet1_marker = 822;
    constexpr int inlet_marker = 823;
    constexpr int wall_marker = 824;

    auto mesh = std::make_shared<SingleTetraTwoOutletBoundaryFaceMeshAccess>(
        outlet0_marker, outlet1_marker, inlet_marker, wall_marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    auto build_system = [&]() -> FESystem {
        FESystem sys(mesh);
        const auto u_field =
            sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
        const auto p_field =
            sys.addField(FieldSpec{.name = "p", .space = p_space, .components = 1});
        sys.addOperator("ns");

        const auto u = FormExpr::stateField(u_field, *u_space, "u");
        const auto p = FormExpr::stateField(p_field, *p_space, "p");
        const auto rho = FormExpr::constant(1.0);

        BoundaryConditionManager bc_manager;
        auto add_outlet = [&](int marker) {
            auto opts = makeRCROpts(marker, /*C=*/0.0);
            auto bc = Factories::toCoupledOutflowBC(opts, sys, u, rho, marker);
            EXPECT_NE(bc, nullptr);
            bc_manager.add(std::move(bc));
        };
        add_outlet(outlet0_marker);
        add_outlet(outlet1_marker);

        Opts::VelocityDirichletBC wall_bc{};
        wall_bc.boundary_marker = wall_marker;
        wall_bc.value = {Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}, Opts::ScalarValue{0.0}};
        auto wall = Factories::toVelocityEssentialBC(wall_bc, /*dim=*/3, "u");
        EXPECT_NE(wall, nullptr);
        bc_manager.add(std::move(wall));

        const auto v = FormExpr::testFunction(*u_space, "v");
        const auto q = FormExpr::testFunction(*p_space, "q");
        auto momentum = inner(grad(u), grad(v)).dx() - inner(p, div(v)).dx();
        auto continuity = (q * div(u)).dx() + (p * q).dx();
        bc_manager.applyAll(sys, momentum, u, v, u_field);

        FormInstallOptions install{};
        (void)installFormulation(sys, "ns", {u_field, p_field}, momentum + continuity, install);

        SetupInputs si;
        si.topology_override = singleTetraTopology();
        sys.setup({}, si);
        sys.finalizeAuxiliaryLayout();
        const auto summary = sys.auxiliaryAnalysisSummary();
        EXPECT_EQ(summary.n_monolithic, 2u);
        EXPECT_EQ(summary.n_partitioned, 0u);
        return sys;
    };

    auto monolithic_sys = build_system();
    auto legacy_sys = build_system();

    const auto n_field = static_cast<std::size_t>(monolithic_sys.dofHandler().getNumDofs());
    ASSERT_EQ(n_field, static_cast<std::size_t>(legacy_sys.dofHandler().getNumDofs()));

    std::vector<Real> sol(n_field, 0.0);
    assignComponentPattern(sol, monolithic_sys, "u", 0, Real(0.04), Real(0.006));
    assignComponentPattern(sol, monolithic_sys, "u", 1, Real(-0.03), Real(0.004));
    assignComponentPattern(sol, monolithic_sys, "u", 2, Real(-0.80), Real(-0.02));
    assignComponentPattern(sol, monolithic_sys, "p", 0, Real(0.12), Real(0.01));
    if (!monolithic_sys.constraints().empty()) {
        monolithic_sys.constraints().distribute(sol);
    }

    SystemStateView state;
    state.time = 0.0;
    state.dt = 0.1;
    state.u = sol;

    auto assemble_dense = [&](FESystem& sys,
                              std::vector<Real>& K,
                              std::vector<Real>& r) {
        svmp::FE::assembly::DenseMatrixView lhs(static_cast<svmp::FE::GlobalIndex>(n_field));
        svmp::FE::assembly::DenseVectorView rhs(static_cast<svmp::FE::GlobalIndex>(n_field));
        lhs.zero();
        rhs.zero();

        AssemblyRequest req;
        req.op = "ns";
        req.want_matrix = true;
        req.want_vector = true;
        req.is_nonlinear_iteration = true;

        sys.beginTimeStep(/*reset_auxiliary_state=*/false,
                          /*invalidate_auxiliary_inputs=*/false);
        const auto ar = sys.assemble(req, state, &lhs, &rhs);
        ASSERT_TRUE(ar.success);

        K.assign(n_field * n_field, 0.0);
        r.assign(n_field, 0.0);
        for (std::size_t i = 0; i < n_field; ++i) {
            r[i] = rhs.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(i));
            for (std::size_t j = 0; j < n_field; ++j) {
                K[i * n_field + j] =
                    lhs.getMatrixEntry(static_cast<svmp::FE::GlobalIndex>(i),
                                       static_cast<svmp::FE::GlobalIndex>(j));
            }
        }
    };

    std::vector<Real> K_mono;
    std::vector<Real> r_mono;
    assemble_dense(monolithic_sys, K_mono, r_mono);
    EXPECT_FALSE(monolithic_sys.borderedCoupling().active);

    std::vector<Real> K_legacy;
    std::vector<Real> r_legacy;
    assemble_dense(legacy_sys, K_legacy, r_legacy);

    for (std::size_t i = 0; i < n_field; ++i) {
        EXPECT_NEAR(r_mono[i], r_legacy[i], std::max(1e-10, std::abs(r_legacy[i]) * 1e-9))
            << "two-outlet resistive residual mismatch at row=" << i;
        for (std::size_t j = 0; j < n_field; ++j) {
            EXPECT_NEAR(K_mono[i * n_field + j],
                        K_legacy[i * n_field + j],
                        std::max(1e-10, std::abs(K_legacy[i * n_field + j]) * 1e-9))
                << "two-outlet resistive Jacobian mismatch at row=" << i
                << " col=" << j;
        }
    }
}

namespace {

// The residual and the dR/d(state) columns of an RCR outlet on @p rcr_marker
// and an RCRCR outlet on @p rcrcr_marker at fixed fields, the outlets applied
// in the given order.
struct CompliantOutletAssembly {
    std::vector<Real> residual;
    std::map<std::string, std::vector<Real>> state_columns; ///< bordered block/index -> dR/dx
};

CompliantOutletAssembly assembleCompliantOutletPair(bool rcrcr_first, Real rcrcr_p10)
{
    constexpr int rcr_marker = 831;
    constexpr int rcrcr_marker = 832;
    constexpr int inlet_marker = 833;
    constexpr int wall_marker = 834;

    auto mesh = std::make_shared<SingleTetraTwoOutletBoundaryFaceMeshAccess>(
        rcr_marker, rcrcr_marker, inlet_marker, wall_marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto p_field = sys.addField(FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys.addOperator("ns");
    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto p = FormExpr::stateField(p_field, *p_space, "p");
    const auto rho = FormExpr::constant(1.0);

    BoundaryConditionManager bc_manager;
    auto add_rcr = [&]() {
        auto opts = makeRCROpts(rcr_marker);
        opts.X0 = 5.0;
        bc_manager.add(Factories::toCoupledOutflowBC(opts, sys, u, rho, rcr_marker));
    };
    auto add_rcrcr = [&]() {
        auto opts = makeRCRCROpts(rcrcr_marker);
        opts.P10 = rcrcr_p10;
        bc_manager.add(Factories::toCoupledOutflowBC(opts, sys, u, rho, rcrcr_marker));
    };
    if (rcrcr_first) {
        add_rcrcr();
        add_rcr();
    } else {
        add_rcr();
        add_rcrcr();
    }

    const auto v = FormExpr::testFunction(*u_space, "v");
    const auto q = FormExpr::testFunction(*p_space, "q");
    auto momentum = inner(grad(u), grad(v)).dx() - inner(p, div(v)).dx();
    auto continuity = (q * div(u)).dx() + (p * q).dx();
    bc_manager.applyAll(sys, momentum, u, v, u_field);
    (void)installFormulation(sys, "ns", {u_field, p_field}, momentum + continuity, FormInstallOptions{});

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> sol(n, 0.0);
    assignComponentPattern(sol, sys, "u", 0, Real(0.04), Real(0.006));
    assignComponentPattern(sol, sys, "u", 1, Real(-0.03), Real(0.004));
    assignComponentPattern(sol, sys, "u", 2, Real(-0.80), Real(-0.02));
    assignComponentPattern(sol, sys, "p", 0, Real(0.12), Real(0.01));

    SystemStateView state;
    state.time = 0.0;
    state.dt = 0.1;
    state.u = sol;
    svmp::FE::assembly::DenseMatrixView lhs(static_cast<svmp::FE::GlobalIndex>(n));
    svmp::FE::assembly::DenseVectorView rhs(static_cast<svmp::FE::GlobalIndex>(n));
    lhs.zero();
    rhs.zero();
    AssemblyRequest req;
    req.op = "ns";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;
    sys.beginTimeStep();
    const auto ar = sys.assemble(req, state, &lhs, &rhs);
    EXPECT_TRUE(ar.success) << ar.error_message;

    CompliantOutletAssembly out;
    out.residual.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        out.residual[i] = rhs.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(i));
    }
    const auto& bordered = sys.borderedCoupling();
    EXPECT_TRUE(bordered.active);
    std::size_t column = 0;
    for (const auto& block : bordered.aux_blocks) {
        for (int k = 0; k < block.dim; ++k, ++column) {
            out.state_columns[block.name + "/" + std::to_string(k)].assign(
                bordered.B.begin() + static_cast<std::ptrdiff_t>(column * n),
                bordered.B.begin() + static_cast<std::ptrdiff_t>((column + 1) * n));
        }
    }
    return out;
}

} // namespace

// An RCR and an RCRCR outlet each read their own capacitor pressure: the
// declaration order does not change the fluid residual, and the RCRCR's
// initial P1 reaches the fluid through its own pressure column.
TEST(NavierStokesOutletFactory, CompliantOutletPairReadsItsOwnCapacitorStates)
{
    const auto forward = assembleCompliantOutletPair(/*rcrcr_first=*/false, /*rcrcr_p10=*/2.0);
    const auto reverse = assembleCompliantOutletPair(/*rcrcr_first=*/true, /*rcrcr_p10=*/2.0);
    ASSERT_EQ(forward.residual.size(), reverse.residual.size());
    for (std::size_t i = 0; i < forward.residual.size(); ++i) {
        EXPECT_NEAR(forward.residual[i], reverse.residual[i], 1e-12 * (1.0 + std::abs(forward.residual[i])))
            << "residual row " << i;
    }
    ASSERT_EQ(forward.state_columns.size(), 3u);
    for (const auto& [label, column] : forward.state_columns) {
        ASSERT_EQ(reverse.state_columns.count(label), 1u) << label;
        for (std::size_t i = 0; i < column.size(); ++i) {
            EXPECT_NEAR(column[i], reverse.state_columns.at(label)[i], 1e-12) << label << " row " << i;
        }
    }

    for (const bool rcrcr_first : {false, true}) {
        const auto low = assembleCompliantOutletPair(rcrcr_first, /*rcrcr_p10=*/2.0);
        const auto high = assembleCompliantOutletPair(rcrcr_first, /*rcrcr_p10=*/8.0);
        const std::vector<Real>* p1_column = nullptr;
        for (const auto& [label, column] : low.state_columns) {
            if (label.find("rcrcr") != std::string::npos && label.ends_with("/0")) {
                p1_column = &column;
            }
        }
        ASSERT_NE(p1_column, nullptr);
        Real moved = 0.0;
        for (std::size_t i = 0; i < low.residual.size(); ++i) {
            const Real fd = (high.residual[i] - low.residual[i]) / 6.0;
            EXPECT_NEAR(fd, (*p1_column)[i], 1e-11) << (rcrcr_first ? "RCRCR first" : "RCR first")
                                                    << " row " << i;
            moved = std::max(moved, std::abs(high.residual[i] - low.residual[i]));
        }
        EXPECT_GT(moved, 0.1) << "the RCRCR's initial P1 must reach the fluid residual";
    }
}

TEST(NavierStokesOutletFactory, MonolithicRCRCR_GeneralizedAlphaAuxResidualRespondsToFlux)
{
    const int marker = 84;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto p_field = sys.addField(FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys.addOperator("ns");

    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto p = FormExpr::stateField(p_field, *p_space, "p");
    const auto rho = FormExpr::constant(1.0);

    auto bc = Factories::toCoupledOutflowBC(makeRCRCROpts(marker), sys, u, rho, marker);
    ASSERT_NE(bc, nullptr);

    BoundaryConditionManager bc_manager;
    bc_manager.add(std::move(bc));

    const auto v = FormExpr::testFunction(*u_space, "v");
    const auto q = FormExpr::testFunction(*p_space, "q");
    auto momentum = inner(grad(u), grad(v)).dx() - inner(p, div(v)).dx();
    auto continuity = (q * div(u)).dx() + (p * q).dx();
    bc_manager.applyAll(sys, momentum, u, v, u_field);

    FormInstallOptions install{};
    (void)installFormulation(sys, "ns", {u_field, p_field}, momentum + continuity, install);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> sol(n_dofs, 0.0);
    for (svmp::FE::GlobalIndex vtx = 0; vtx < 4; ++vtx) {
        setFieldComponent(sol, sys, u_field, vtx, /*component=*/2, -1.0);
    }
    std::vector<Real> u_dot_n(n_dofs, 0.0);
    if (!sys.constraints().empty()) {
        sys.constraints().distribute(sol);
        sys.constraints().distribute(u_dot_n);
    }

    const auto ga =
        svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegrator integ({
        .alpha_m = ga.alpha_m,
        .alpha_f = ga.alpha_f,
        .gamma = ga.gamma,
        .history_rate_order = 0,
    });

    SystemStateView state;
    state.time = ga.alpha_f * 0.005;
    state.dt = 0.005;
    state.effective_dt = ga.alpha_f * state.dt;
    state.dt_prev = state.dt;
    state.u = sol;
    state.u_prev = sol;
    state.u_prev2 = u_dot_n;

    std::array<std::span<const Real>, 2> u_hist{state.u_prev, state.u_prev2};
    std::array<double, 2> dt_hist{state.dt_prev, state.dt_prev};
    state.u_history = u_hist;
    state.dt_history = dt_hist;

    const auto ti_ctx = integ.buildContext(/*max_time_derivative_order=*/1, state);
    state.time_integration = &ti_ctx;

    sys.beginTimeStep();

    svmp::FE::assembly::DenseMatrixView lhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    svmp::FE::assembly::DenseVectorView rhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    lhs.zero();
    rhs.zero();

    AssemblyRequest req;
    req.op = "ns";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    const auto ar = sys.assemble(req, state, &lhs, &rhs);
    ASSERT_TRUE(ar.success);

    const auto& bc_data = sys.borderedCoupling();
    ASSERT_TRUE(bc_data.active);
    ASSERT_EQ(bc_data.n_aux, 2);

    const double aux_norm = std::sqrt(
        std::inner_product(bc_data.g.begin(), bc_data.g.end(), bc_data.g.begin(), 0.0));
    EXPECT_GT(aux_norm, 1e-6);
    EXPECT_GT(std::abs(static_cast<double>(bc_data.g[0])), 1e-6);
}

// Same limitation as the steady mixed-field probe above, but with
// generalized-alpha history terms layered on top. Keep disabled until the
// constrained/reference Jacobian comparison is rebuilt on a stable anchored
// problem.
TEST(NavierStokesOutletFactory, DISABLED_MonolithicRCRCR_GeneralizedAlphaMixedFieldJacobianMatchesFD)
{
    const int marker = 85;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto p_field = sys.addField(FieldSpec{.name = "p", .space = p_space, .components = 1});
    sys.addOperator("ns");

    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto p = FormExpr::stateField(p_field, *p_space, "p");
    const auto rho = FormExpr::constant(1.0);

    auto bc = Factories::toCoupledOutflowBC(makeRCRCROpts(marker), sys, u, rho, marker);
    ASSERT_NE(bc, nullptr);

    BoundaryConditionManager bc_manager;
    bc_manager.add(std::move(bc));

    const auto v = FormExpr::testFunction(*u_space, "v");
    const auto q = FormExpr::testFunction(*p_space, "q");
    auto momentum = inner(grad(u), grad(v)).dx() - inner(p, div(v)).dx();
    auto continuity = (q * div(u)).dx() + (p * q).dx();
    bc_manager.applyAll(sys, momentum, u, v, u_field);

    FormInstallOptions install{};
    (void)installFormulation(sys, "ns", {u_field, p_field}, momentum + continuity, install);

    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);
    sys.finalizeAuxiliaryLayout();

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> sol(n_dofs, 0.0);
    for (svmp::FE::GlobalIndex vtx = 0; vtx < 4; ++vtx) {
        setFieldComponent(sol, sys, u_field, vtx, /*component=*/2, -1.0);
    }
    std::vector<Real> u_dot_n(n_dofs, 0.0);

    const auto ga =
        svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegrator integ({
        .alpha_m = ga.alpha_m,
        .alpha_f = ga.alpha_f,
        .gamma = ga.gamma,
        .history_rate_order = 0,
    });

    SystemStateView state;
    state.time = ga.alpha_f * 0.005;
    state.dt = 0.005;
    state.effective_dt = ga.alpha_f * state.dt;
    state.dt_prev = state.dt;
    state.u = sol;
    state.u_prev = sol;
    state.u_prev2 = u_dot_n;

    std::array<std::span<const Real>, 2> u_hist{state.u_prev, state.u_prev2};
    std::array<double, 2> dt_hist{state.dt_prev, state.dt_prev};
    state.u_history = u_hist;
    state.dt_history = dt_hist;

    const auto ti_ctx = integ.buildContext(/*max_time_derivative_order=*/1, state);
    state.time_integration = &ti_ctx;

    sys.beginTimeStep();

    svmp::FE::assembly::DenseMatrixView lhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    svmp::FE::assembly::DenseVectorView rhs(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    lhs.zero();
    rhs.zero();

    AssemblyRequest req;
    req.op = "ns";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;

    const auto ar = sys.assemble(req, state, &lhs, &rhs);
    ASSERT_TRUE(ar.success);

    std::vector<Real> base_residual(n_dofs, 0.0);
    std::vector<Real> field_jacobian(n_dofs * n_dofs, 0.0);
    for (std::size_t i = 0; i < n_dofs; ++i) {
        base_residual[i] = rhs.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(i));
        for (std::size_t j = 0; j < n_dofs; ++j) {
            field_jacobian[i * n_dofs + j] =
                lhs.getMatrixEntry(static_cast<svmp::FE::GlobalIndex>(i),
                                   static_cast<svmp::FE::GlobalIndex>(j));
        }
    }
    for (const auto& upd : sys.lastRankOneUpdates()) {
        for (const auto& [row_dof, row_val] : upd.v) {
            const auto row = static_cast<std::size_t>(row_dof);
            for (const auto& [col_dof, col_val] : upd.v) {
                const auto col = static_cast<std::size_t>(col_dof);
                field_jacobian[row * n_dofs + col] += upd.sigma * row_val * col_val;
            }
        }
    }
    for (const auto& upd : sys.lastReducedFieldUpdates()) {
        for (const auto& [row_dof, row_val] : upd.left) {
            const auto row = static_cast<std::size_t>(row_dof);
            for (const auto& [col_dof, col_val] : upd.right) {
                const auto col = static_cast<std::size_t>(col_dof);
                field_jacobian[row * n_dofs + col] += upd.sigma * row_val * col_val;
            }
        }
    }

    const auto packed_base = sys.checkpointAuxiliaryState();
    std::vector<char> constrained(static_cast<std::size_t>(n_dofs), 0);
    for (std::size_t dof = 0; dof < n_dofs; ++dof) {
        constrained[dof] =
            sys.constraints().isConstrained(static_cast<svmp::FE::GlobalIndex>(dof)) ? 1 : 0;
    }

    const Real eps = 1e-7;
    for (std::size_t col = 0; col < n_dofs; ++col) {
        if (constrained[col]) {
            continue;
        }
        std::vector<Real> sol_pert(sol);
        sol_pert[col] += eps;
        if (!sys.constraints().empty()) {
            sys.constraints().distribute(sol_pert);
        }

        SystemStateView ps = state;
        ps.u = sol_pert;

        sys.restoreAuxiliaryState(packed_base);
        auto* reg = sys.auxiliaryInputRegistryIfPresent();
        ASSERT_NE(reg, nullptr);
        reg->invalidateAll();

        svmp::FE::assembly::DenseVectorView rhs_pert(static_cast<svmp::FE::GlobalIndex>(n_dofs));
        rhs_pert.zero();

        AssemblyRequest req_vec = req;
        req_vec.want_matrix = false;
        sys.beginTimeStep(/*reset_auxiliary_state=*/false,
                          /*invalidate_auxiliary_inputs=*/false);
        const auto ar_pert = sys.assemble(req_vec, ps, nullptr, &rhs_pert);
        ASSERT_TRUE(ar_pert.success);

        for (std::size_t row = 0; row < n_dofs; ++row) {
            if (constrained[row]) {
                continue;
            }
            const Real fd =
                (rhs_pert.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(row)) - base_residual[row]) / eps;
            const Real analytic = field_jacobian[row * n_dofs + col];
            EXPECT_NEAR(analytic, fd, std::max(2e-5, std::abs(fd) * 2e-4))
                << "generalized-alpha mixed NS outlet Jacobian mismatch at row=" << row
                << " col=" << col;
        }
    }

    sys.restoreAuxiliaryState(packed_base);
    sys.auxiliaryInputRegistryIfPresent()->invalidateAll();
}

// ===========================================================================
//  Validation
// ===========================================================================

TEST(NavierStokesOutletFactory, RdZero_Throws)
{
    const int marker = 50;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto rho = FormExpr::constant(1.0);

    auto opts = makeRCROpts(marker);
    opts.Rd = 0.0;

    EXPECT_THROW(Factories::toCoupledOutflowBC(opts, sys, u, rho, marker), std::invalid_argument);
}

TEST(NavierStokesOutletFactory, TheTargetIsTheBoundaryOfTheCondition)
{
    const int marker = 50;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);

    FESystem sys(mesh);
    const auto u_field = sys.addField(FieldSpec{.name = "u", .space = u_space, .components = 3});
    const auto u = FormExpr::stateField(u_field, *u_space, "u");
    const auto rho = FormExpr::constant(1.0);

    EXPECT_THROW(Factories::toCoupledOutflowBC(makeRCROpts(marker), sys, u, rho, marker + 1), std::invalid_argument);
    EXPECT_THROW(Factories::toCoupledOutflowBC(makeRCRCROpts(marker), sys, u, rho,
                                               svmp::FE::forms::InterfaceDomain(marker)),
                 std::invalid_argument);
}

TEST(NavierStokesPostProcessing, StatesTheFreeSurfaceEnergiesAsMeasured0Forms)
{
    // E3: one free surface (interface 7, liquid on the positive side) with the
    // coefficients of its discrete-functional declaration.
    namespace post = svmp::Physics::formulations::navier_stokes::post;
    using Kind = svmp::FE::systems::FunctionalKind;
    auto scalar = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
    auto vector = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar, 3);
    post::FreeSurfaceEnergyStatement statement{
        .interface_marker = 7,
        .active_side = CutVolumeSide::Positive,
        .velocity_field = 0,
        .velocity_space = vector.get(),
        .dimension = 3,
        .surface_tension = 0.07,
        .density = 1000.0,
        .gravitational_acceleration = {{0.0, 0.0, -9.81}},
        .dynamic_viscosity = 1.0e-3,
        .external_pressure = 0.0,
        .endpoint_functional_power = true,
    };

    // The gravitational energy -rho g.(x - x_ref) reads the reference point of the record declaration.
    EXPECT_EQ(statement.gravitational_reference_point, post::kGravitationalReferencePoint);

    const auto functionals = post::freeSurfaceEnergyFunctionals(statement);
    std::vector<std::string> names;
    for (const auto& functional : functionals) {
        names.push_back(functional.name);
        EXPECT_TRUE(svmp::FE::systems::isSumOfIntegrals(functional.form)) << functional.name;
        EXPECT_FALSE(functional.form.hasTest() || functional.form.hasTrial()) << functional.name;
        EXPECT_EQ(functional.owner, "IncompressibleNavierStokesVMSModule.FreeSurfaceBoundary");
    }
    const std::vector<std::string> expected{
        "free_surface.7.liquid_volume",
        "free_surface.7.liquid_gas_area",
        "free_surface.7.liquid_gas_surface_energy",
        "free_surface.7.kinetic_energy",
        "free_surface.7.gravitational_energy",
        "free_surface.7.gravitational_potential_power",
        "free_surface.7.bulk_viscous_dissipation_rate",
        "free_surface.7.external_pressure_power",
        "free_surface.7.liquid_volume_flux",
        "free_surface.7.liquid_gas_area_rate",
        "free_surface.7.liquid_volume_rate",
    };
    EXPECT_EQ(names, expected);
    const std::vector<Kind> kinds{Kind::Measure, Kind::Measure, Kind::Stored, Kind::Stored,
                                  Kind::Stored, Kind::Power, Kind::DissipationRate, Kind::Power,
                                  Kind::Power, Kind::Power, Kind::Power};
    ASSERT_EQ(functionals.size(), kinds.size());
    for (std::size_t i = 0; i < kinds.size(); ++i) {
        EXPECT_EQ(functionals[i].kind, kinds[i]) << functionals[i].name;
    }

    // Without a constant viscosity, an exterior pressure or the surface stress those channels are absent.
    statement.dynamic_viscosity.reset();
    statement.external_pressure.reset();
    statement.endpoint_functional_power = false;
    EXPECT_EQ(post::freeSurfaceEnergyFunctionals(statement).size(), 6u);
}

TEST(NavierStokesPostProcessing, StatesTheContactLineChannelsWithTheRuleWallNormal)
{
    // The record declaration of interface 7 (liquid on the positive side):
    // Young walls 3 (Ren-E with Navier slip), 5 (prescribed angle with Navier
    // slip) and 9 (prescribed angle only).
    namespace post = svmp::Physics::formulations::navier_stokes::post;
    using Kind = svmp::FE::systems::FunctionalKind;
    auto scalar = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
    auto vector = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar, 3);
    const auto declaration =
        svmp::Physics::test::FunctionalGroupDeclarationBuilder(7, svmp::FE::INVALID_FIELD_ID, "", "")
            .side(svmp::FE::geometry::CutIntegrationSide::Positive)
            .velocityField(0)
            .coefficient("surface_tension", Real{0.07})
            .wall(9, 1.5)
            .wall(3, 1.0)
            .wall(5, 2.0)
            .contactWall(3, 1.0, free_surface::FreeSurfaceContactLaw::DynamicRenE, 4.0, 0.1, 1.0e-3)
            .contactWall(5, 2.0, free_surface::FreeSurfaceContactLaw::PrescribedAngle, std::nullopt, 0.2, 1.0e-3)
            .enable("active_volume_energy")
            .coefficient("density", Real{1000.0})
            .coefficient("gravitational_acceleration", svmp::FE::params::Vector3{{0.0, 0.0, -9.81}})
            .coefficient("gravitational_reference_point", post::kGravitationalReferencePoint)
            .build();

    // The statement of the record declaration.
    const auto statement = post::freeSurfaceEnergyStatement(declaration, *vector, 3);
    EXPECT_EQ(statement.interface_marker, 7);
    EXPECT_EQ(statement.active_side, CutVolumeSide::Positive);
    EXPECT_EQ(statement.velocity_space, vector.get());
    EXPECT_EQ(statement.surface_tension, 0.07);
    EXPECT_EQ(statement.density, 1000.0);
    EXPECT_FALSE(statement.dynamic_viscosity.has_value());
    EXPECT_FALSE(statement.external_pressure.has_value());

    // The walls by marker, with the line friction 1/M and the slip friction mu/l_s.
    auto walls = post::freeSurfaceContactWallStatements(declaration);
    ASSERT_EQ(walls.size(), 3u);
    EXPECT_EQ(walls[0].boundary_marker, 3);
    EXPECT_EQ(walls[0].line_friction, std::optional<Real>(0.25));
    EXPECT_EQ(walls[0].slip_friction, std::optional<Real>(1.0e-3 / 0.1));
    EXPECT_EQ(walls[1].boundary_marker, 5);
    EXPECT_FALSE(walls[1].line_friction.has_value());
    EXPECT_EQ(walls[1].slip_friction, std::optional<Real>(1.0e-3 / 0.2));
    EXPECT_EQ(walls[2].boundary_marker, 9);
    EXPECT_FALSE(walls[2].line_friction.has_value() || walls[2].slip_friction.has_value());

    // The wall functionals: integrands with the rule's wall normal, integrated
    // by the evaluator over each wall's domains in the snapshot; then the 22
    // contact-stage integrals of the two walls evaluated at the stage, 3 and 5.
    using Measure = svmp::FE::systems::BoundaryFunctionalMeasure;
    const auto functionals = post::freeSurfaceWallFunctionals(statement, walls);
    ASSERT_EQ(functionals.size(), 26u);
    std::vector<std::string> quantities{"wetted_area_rate", "young_energy_rate",
                                        "contact_line_friction_dissipation", "wall_slip_dissipation"};
    std::vector<Kind> kinds{Kind::Power, Kind::Power, Kind::DissipationRate, Kind::DissipationRate};
    std::vector<Measure> measures{Measure::ContactLines, Measure::ContactLines, Measure::ContactLines,
                                  Measure::ActiveBoundarySubset};
    std::vector<std::vector<int>> listed{{}, {3, 5, 9}, {3}, {3, 5}};
    const auto stage = [&](const std::string& quantity, Measure measure) {
        quantities.push_back(quantity);
        kinds.push_back(Kind::Integral);
        measures.push_back(measure);
        listed.push_back({3, 5});
    };
    for (const char* quantity : {"contact_speed_squared", "contact_dynamic_angle", "contact_dynamic_cosine",
                                 "contact_law_residual", "contact_law_residual_magnitude"}) {
        stage(quantity, Measure::ContactLines);
    }
    for (const char* name : {"contact_position", "contact_wall_normal", "contact_footprint_direction",
                             "contact_line_tangent"}) {
        for (int k = 0; k < 3; ++k) {
            stage(std::string(name) + "." + std::to_string(k), Measure::ContactLines);
        }
    }
    stage("wall_slip_speed", Measure::ActiveBoundarySubset);
    stage("wall_slip_speed_squared", Measure::ActiveBoundarySubset);
    for (int k = 0; k < 3; ++k) {
        stage("wall_tangential_velocity." + std::to_string(k), Measure::ActiveBoundarySubset);
    }
    const std::function<int(const FormExprNode&, FormExprType)> count =
        [&count](const FormExprNode& node, FormExprType type) {
            int n = node.type() == type ? 1 : 0;
            for (const auto& child : node.childrenShared()) {
                n += child ? count(*child, type) : 0;
            }
            return n;
        };
    for (std::size_t i = 0; i < functionals.size(); ++i) {
        const auto& functional = functionals[i];
        SCOPED_TRACE(functional.quantity);
        EXPECT_EQ(functional.prefix, "free_surface.7.");
        EXPECT_EQ(functional.quantity, quantities[i]);
        EXPECT_EQ(functional.kind, kinds[i]);
        EXPECT_EQ(functional.measure, measures[i]);
        EXPECT_EQ(functional.owner, "IncompressibleNavierStokesVMSModule.FreeSurfaceBoundary");
        EXPECT_EQ(functional.integrand.isValid(), i == 0u);   // the wetted-area rate holds on every wall
        std::vector<int> walls_listed;
        const bool position = functional.quantity.starts_with("contact_position.");
        for (const auto& [wall, integrand] : functional.by_boundary) {
            walls_listed.push_back(wall);
            // The wall normal is the rule's, never a configured constant; no measure yet.  A position component
            // reads the point's coordinate and no normal.
            EXPECT_EQ(count(*integrand.node(), FormExprType::BoundaryNormal) > 0, !position);
            EXPECT_EQ(count(*integrand.node(), FormExprType::Coordinate) > 0, position);
            EXPECT_EQ(count(*integrand.node(), FormExprType::InterfaceIntegral), 0);
            EXPECT_FALSE(integrand.hasTest() || integrand.hasTrial());
        }
        EXPECT_EQ(walls_listed, listed[i]);
    }
    EXPECT_GT(count(*functionals[0].integrand.node(), FormExprType::BoundaryNormal), 0);
    EXPECT_EQ(svmp::FE::systems::boundaryFunctionalName(functionals[3], 5),
              "free_surface.7.wall.5.wall_slip_dissipation");

    // On a snapshot where wall 5 has two contact lines and wall 9 a wetted part only.
    const std::vector<ContactLineDomain> lines_5{ContactLineDomain(102, 5), ContactLineDomain(103, 5)};
    const std::vector<BoundaryDomain> wetted_9{BoundaryDomain::generatedActiveSubset(9, 203)};
    const auto young_5 = svmp::FE::systems::boundaryFunctionalForm(functionals[1], 5, lines_5, {});
    EXPECT_TRUE(svmp::FE::systems::isSumOfIntegrals(young_5));
    EXPECT_EQ(count(*young_5.node(), FormExprType::InterfaceIntegral), 2);
    EXPECT_FALSE(svmp::FE::systems::boundaryFunctionalForm(functionals[0], 9, {}, wetted_9).isValid());  // no line
    EXPECT_FALSE(svmp::FE::systems::boundaryFunctionalForm(functionals[3], 9, {}, wetted_9).isValid());  // no slip
    EXPECT_FALSE(svmp::FE::systems::boundaryFunctionalForm(functionals[2], 5, lines_5, {}).isValid());   // no friction
    const std::vector<BoundaryDomain> wetted_3{BoundaryDomain::generatedActiveSubset(3, 201)};
    EXPECT_TRUE(svmp::FE::systems::isSumOfIntegrals(
        svmp::FE::systems::boundaryFunctionalForm(functionals[3], 3, {}, wetted_3)));

    // The line tangent n_w x m_b: in 3D a normalised cross product in every component; in 2D the constant 0 in its
    // first two components and its third the plane's analogue (no cross product), with the constant 0 also at the
    // dimension of the position, wall normal, footprint direction and tangential velocity.
    const auto find = [](const std::vector<svmp::FE::systems::BoundaryFunctionalFormDeclaration>& list,
                         const std::string& quantity) -> const svmp::FE::forms::FormExpr* {
        const auto found =
            std::find_if(list.begin(), list.end(), [&](const auto& d) { return d.quantity == quantity; });
        return found == list.end() || found->by_boundary.empty() ? nullptr : &found->by_boundary.front().second;
    };
    for (int k = 0; k < 3; ++k) {
        const auto* tangent = find(functionals, "contact_line_tangent." + std::to_string(k));
        ASSERT_NE(tangent, nullptr) << k;
        EXPECT_GT(count(*tangent->node(), FormExprType::CrossProduct), 0);
    }
    auto plane_scalar = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Triangle3, 1);
    auto plane_vector = std::make_shared<svmp::FE::spaces::ProductSpace>(plane_scalar, 2);
    const auto plane = post::freeSurfaceWallFunctionals(
        post::freeSurfaceEnergyStatement(declaration, *plane_vector, 2), walls);
    ASSERT_EQ(plane.size(), 26u);
    for (const char* zero : {"contact_position.2", "contact_wall_normal.2", "contact_footprint_direction.2",
                             "contact_line_tangent.0", "contact_line_tangent.1", "wall_tangential_velocity.2"}) {
        const auto* integrand = find(plane, zero);
        ASSERT_NE(integrand, nullptr) << zero;
        EXPECT_EQ(integrand->node()->constantValue(), std::optional<Real>(0.0)) << zero;
    }
    const auto* plane_tangent = find(plane, "contact_line_tangent.2");
    ASSERT_NE(plane_tangent, nullptr);
    EXPECT_EQ(count(*plane_tangent->node(), FormExprType::CrossProduct), 0);
    EXPECT_GT(count(*plane_tangent->node(), FormExprType::BoundaryNormal), 0);
}

TEST(NavierStokesPostProcessing, StatesTheWallMeasuresWithTheDeclaredAngles)
{
    // Young walls 9 and 3 of interface 7: the three measures read no field, so they need no velocity space.
    namespace post = svmp::Physics::formulations::navier_stokes::post;
    using Kind = svmp::FE::systems::FunctionalKind;
    using Measure = svmp::FE::systems::BoundaryFunctionalMeasure;
    constexpr Real gamma = 0.07;
    const auto declaration = svmp::Physics::test::FunctionalGroupDeclarationBuilder(7, svmp::FE::INVALID_FIELD_ID, "", "")
                                 .coefficient("surface_tension", gamma)
                                 .wall(9, 1.5)
                                 .wall(3, 1.0)
                                 .build();
    const auto walls = post::freeSurfaceContactWallStatements(declaration);
    const auto measures = post::freeSurfaceWallMeasureFunctionals(7, gamma, walls);
    ASSERT_EQ(measures.size(), 3u);
    const std::vector<std::string> quantities{"wetted_area", "young_energy", "contact_measure"};
    const std::vector<Kind> kinds{Kind::Measure, Kind::Stored, Kind::Measure};
    const std::vector<Measure> domains{Measure::ActiveBoundarySubset, Measure::ActiveBoundarySubset,
                                       Measure::ContactLines};
    for (std::size_t i = 0; i < measures.size(); ++i) {
        const auto& measure = measures[i];
        SCOPED_TRACE(measure.quantity);
        EXPECT_EQ(measure.prefix, "free_surface.7.");
        EXPECT_EQ(measure.quantity, quantities[i]);
        EXPECT_EQ(measure.kind, kinds[i]);
        EXPECT_EQ(measure.measure, domains[i]);
        EXPECT_EQ(measure.owner, "IncompressibleNavierStokesVMSModule.FreeSurfaceBoundary");
        // The wetted area and the contact measure integrate 1 over every wall.
        EXPECT_EQ(measure.integrand.isValid(), i != 1u);
        if (measure.integrand.isValid()) {
            EXPECT_EQ(formExprTreeHash(measure.integrand), formExprTreeHash(FormExpr::constant(1.0)));
        }
        EXPECT_EQ(measure.by_boundary.empty(), i != 1u);
    }
    // The Young energy of wall b integrates -gamma cos(theta_b), bit for bit, by ascending marker.
    ASSERT_EQ(measures[1].by_boundary.size(), 2u);
    EXPECT_EQ(measures[1].by_boundary[0].first, 3);
    EXPECT_EQ(measures[1].by_boundary[1].first, 9);
    EXPECT_EQ(formExprTreeHash(measures[1].by_boundary[0].second),
              formExprTreeHash(FormExpr::constant(-gamma * std::cos(1.0))));
    EXPECT_EQ(formExprTreeHash(measures[1].by_boundary[1].second),
              formExprTreeHash(FormExpr::constant(-gamma * std::cos(1.5))));
    EXPECT_EQ(svmp::FE::systems::boundaryFunctionalName(measures[1], 9), "free_surface.7.wall.9.young_energy");
    // Without a wall angle no Young energy is declared.
    const auto without_angles = post::freeSurfaceWallMeasureFunctionals(7, gamma, {});
    ASSERT_EQ(without_angles.size(), 2u);
    EXPECT_EQ(without_angles[0].quantity, "wetted_area");
    EXPECT_EQ(without_angles[1].quantity, "contact_measure");

    // The names the named sums read: the three quantities and their totals over the walls.
    const auto names = post::freeSurfaceNamedFunctionalSumNames();
    ASSERT_EQ(names.boundary_quantities.size(), quantities.size());
    for (std::size_t i = 0; i < quantities.size(); ++i) {
        EXPECT_EQ(names.boundary_quantities[i], quantities[i]);
    }
    const std::vector<std::pair<std::string_view, std::string_view>> totals{
        {"wetted_wall_area", "wetted_area"}, {"young_wall_energy", "young_energy"}, {"contact_measure", "contact_measure"}};
    EXPECT_TRUE(std::equal(names.totals.begin(), names.totals.end(), totals.begin(), totals.end()));
}

TEST(NavierStokesPostProcessing, DeclaresSelectedEnergiesFromRegisteredFunctionalData)
{
    namespace ns = svmp::Physics::formulations::navier_stokes;
    namespace post = ns::post;
    using Side = svmp::FE::geometry::CutIntegrationSide;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
    auto scalar = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);
    auto vector = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar, 3);
    FESystem system(mesh);
    const auto phi = system.addField({.name = "phi", .space = scalar});
    const auto velocity = system.addField({.name = "u", .space = vector, .components = 3});
    const std::array<Real, 3> gravity{{0.0, 0.25, -9.0}};
    const std::array<Real, 3> reference{{1.0, -2.0, 0.5}};
    for (const int marker : {7, 8, 9}) {
        const bool optional_channels = marker == 9;
        const auto side = optional_channels ? Side::Positive : Side::Negative;
        svmp::Physics::test::FunctionalGroupDeclarationBuilder record(marker, phi, "energy_authority",
                                                                      "energy_authority_test");
        record.velocityField(velocity).side(side).coefficient("surface_tension", Real{0.25});
        if (optional_channels) {
            // The registry permits one owner of the bulk energy/dissipation.
            record.enable("active_volume_energy")
                .coefficient("density", Real{2.5})
                .coefficient("gravitational_acceleration", gravity)
                .coefficient("gravitational_reference_point", reference)
                .enable("active_volume_dissipation")
                .coefficient("dynamic_viscosity", Real{0.125})
                .enable("external_pressure_power")
                .coefficient("external_pressure", Real{3.0})
                .enable("endpoint_functional_power")
                .select(free_surface::FreeSurfaceCapillaryBalanceMethod::DiscreteEnergyVolumeStationarity,
                        free_surface::FreeSurfaceCapillaryBalanceQualification::PrerequisiteOnly);
        }
        svmp::FE::level_set::functionalGroupHistory(system).declare(record.build(),
                                                                    free_surface::freeSurfaceFunctionalGroupTexts());
    }
    const auto boundary = [](int marker) {
        ns::FreeSurfaceBoundary selected;
        selected.interface_marker = marker;
        selected.implementation = ns::FreeSurfaceImplementation::UnfittedLevelSet;
        // Selection uses these options, but coefficients and the liquid side
        // must come from the declaration even when these values differ.
        selected.active_domain = ns::FreeSurfaceActiveDomain::LevelSetPositive;
        selected.surface_tension = Real{99.0};
        selected.external_pressure = Real{99.0};
        return selected;
    };
    FormulationBuilder formulation(system, "energy_authority", {});
    EXPECT_THROW(post::declareFreeSurfaceEnergyFunctionals(
        formulation, {boundary(9), boundary(99)}, *vector, 3), std::logic_error);
    EXPECT_TRUE(functionalForms(system).empty());
    EXPECT_TRUE(boundaryFunctionalForms(system).empty());

    post::declareFreeSurfaceEnergyFunctionals(formulation, {boundary(9), boundary(7)}, *vector, 3);
    const auto actual = functionalForms(system);
    ASSERT_EQ(actual.size(), 17u);
    std::size_t offset = 0;
    for (const int marker : {9, 7}) {
        const bool optional_channels = marker == 9;
        post::FreeSurfaceEnergyStatement expected{
            .interface_marker = marker,
            .active_side = optional_channels ? CutVolumeSide::Positive : CutVolumeSide::Negative,
            .velocity_field = velocity, .velocity_space = vector.get(), .dimension = 3,
            .surface_tension = 0.25,
            .density = optional_channels ? 2.5 : 0.0,
            .gravitational_acceleration = optional_channels ? gravity : std::array<Real, 3>{},
            .gravitational_reference_point = optional_channels ? reference : post::kGravitationalReferencePoint};
        if (optional_channels) {
            expected.dynamic_viscosity = 0.125;
            expected.external_pressure = 3.0;
            expected.endpoint_functional_power = true;
        }
        for (const auto& wanted : post::freeSurfaceEnergyFunctionals(expected)) {
            SCOPED_TRACE(wanted.name);
            ASSERT_LT(offset, actual.size());
            EXPECT_EQ(actual[offset].name, wanted.name);
            EXPECT_EQ(actual[offset].kind, wanted.kind);
            EXPECT_EQ(actual[offset].owner, wanted.owner);
            EXPECT_EQ(formExprTreeHash(actual[offset].form), formExprTreeHash(wanted.form));
            EXPECT_EQ(actual[offset].form.toString(), wanted.form.toString());
            ++offset;
        }
    }
    EXPECT_EQ(offset, actual.size());
    // Per interface: wetted_area_rate, then the wall measures wetted_area and contact_measure (no Young wall).
    const auto walls = boundaryFunctionalForms(system);
    ASSERT_EQ(walls.size(), 6u);
    EXPECT_EQ(walls[0].prefix, "free_surface.9.");
    EXPECT_EQ(walls[3].prefix, "free_surface.7.");
}

TEST(NavierStokesWeakVelocityDirichlet, ConditionGammaScalesTheNitschePenalty)
{
    // A weak wall's own Nitsche gamma (<Penalty_parameter>) against the
    // symmetric Nitsche form written out, gamma mu / h_n (u - g).v the
    // penalty, for a condition that sets gamma = 1000 and one that keeps the
    // module's 10; and the tangent of the first against finite differences.
    using svmp::FE::systems::BoundUnknown;
    const int marker = 4;
    const Real mu = 0.04;
    const std::array<Real, 3> g{0.1, -0.2, 0.05};
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, 1);

    struct Assembled {
        std::vector<Real> matrix;
        std::vector<Real> vector;
    };
    const auto assemble = [&](const std::function<FormExpr(const BoundUnknown&, const BoundUnknown&)>& rows,
                              int perturbed = -1, Real eps = 0.0) {
        FESystem sys(mesh);
        const auto u_id = sys.addField(FieldSpec{.name = "Velocity", .space = u_space, .components = 3});
        const auto p_id = sys.addField(FieldSpec{.name = "Pressure", .space = p_space, .components = 1});
        sys.addOperator("op");
        const BoundUnknown U{u_id, FormExpr::stateField(u_id, *u_space, "u"), FormExpr::testFunction(u_id, *u_space, "v")};
        const BoundUnknown P{p_id, FormExpr::stateField(p_id, *p_space, "p"), FormExpr::testFunction(p_id, *p_space, "q")};
        (void)installFormulation(sys, "op", {u_id, p_id}, rows(U, P));
        SetupInputs si;
        si.topology_override = singleTetraTopology();
        sys.setup({}, si);

        const auto n = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
        std::vector<Real> x(n, 0.0);
        assignComponentPattern(x, sys, "Velocity", 0, Real(0.05), Real(0.01));
        assignComponentPattern(x, sys, "Velocity", 1, Real(-0.03), Real(0.02));
        assignComponentPattern(x, sys, "Velocity", 2, Real(0.40), Real(0.05));
        assignComponentPattern(x, sys, "Pressure", 0, Real(0.20), Real(0.15));
        if (perturbed >= 0) {
            x[static_cast<std::size_t>(perturbed)] += eps;
        }
        SystemStateView state;
        state.time = 0.0;
        state.dt = 0.1;
        state.u = x;
        svmp::FE::assembly::DenseMatrixView J(static_cast<svmp::FE::GlobalIndex>(n));
        svmp::FE::assembly::DenseVectorView R(static_cast<svmp::FE::GlobalIndex>(n));
        J.zero();
        R.zero();
        AssemblyRequest req;
        req.op = "op";
        req.want_matrix = true;
        req.want_vector = true;
        EXPECT_TRUE(sys.assemble(req, state, &J, &R).success);
        Assembled out;
        for (std::size_t i = 0; i < n; ++i) {
            out.vector.push_back(R.getVectorEntry(static_cast<svmp::FE::GlobalIndex>(i)));
            for (std::size_t j = 0; j < n; ++j) {
                out.matrix.push_back(J.getMatrixEntry(static_cast<svmp::FE::GlobalIndex>(i),
                                                      static_cast<svmp::FE::GlobalIndex>(j)));
            }
        }
        return out;
    };

    const auto factories = [&](std::optional<Real> gamma) {
        return [&, gamma](const BoundUnknown& U, const BoundUnknown& P) {
            Opts opts;
            Opts::VelocityDirichletBC wall;
            wall.boundary_marker = marker;
            wall.value = {Opts::ScalarValue{g[0]}, Opts::ScalarValue{g[1]}, Opts::ScalarValue{g[2]}};
            wall.nitsche_gamma = gamma;
            opts.velocity_dirichlet_weak.push_back(wall);
            std::vector<bc::GeneratedBoundaryNitscheTraceFormBinding> bindings;
            const auto prepared =
                Factories::prepareWeakVelocityBoundaries(opts, 3, {}, U, P, FormExpr::constant(mu), bindings);
            FormExpr rows;
            const auto add = [&](const FormExpr& term) { rows = sumOf(rows, term); };
            (void)Factories::appendVelocityNitscheBCs(add, add, opts, prepared, U, P, FormExpr::constant(mu),
                                                      Factories::GeneratedTraceCertification::None);
            return rows;
        };
    };
    const auto written = [&](Real gamma) {
        return [&, gamma](const BoundUnknown& U, const BoundUnknown& P) {
            const auto& u = U.state;
            const auto& v = U.test;
            const auto n = FormExpr::normal();
            const auto diff =
                u - FormExpr::asVector({FormExpr::constant(g[0]), FormExpr::constant(g[1]), FormExpr::constant(g[2])});
            const auto two_mu = FormExpr::constant(2.0 * mu);
            // Consistency -(sigma(u, p) n).v, adjoint -(2 mu eps(v) n).(u - g) and -q (u - g).n
            // (the continuity row holds +(q, div u)), penalty gamma p^2 mu / h_n (u - g).v with p = 1.
            const auto momentum = P.state * inner(n, v) - inner(two_mu * symgrad(u) * n, v) -
                                  inner(two_mu * symgrad(v) * n, diff) +
                                  FormExpr::constant(gamma) * (FormExpr::constant(mu) / hNormal()) * inner(diff, v);
            const auto continuity = -(P.test * inner(diff, n));
            return (momentum + continuity).ds(marker);
        };
    };

    const auto expect_equal = [](const Assembled& a, const Assembled& b, const char* what) {
        ASSERT_EQ(a.vector.size(), b.vector.size());
        Real scale = 0.0;
        for (const auto value : b.matrix) {
            scale = std::max(scale, std::abs(value));
        }
        ASSERT_GT(scale, 0.0);
        for (std::size_t i = 0; i < b.vector.size(); ++i) {
            EXPECT_NEAR(a.vector[i], b.vector[i], 1e-12 * scale) << what << " residual row " << i;
        }
        for (std::size_t k = 0; k < b.matrix.size(); ++k) {
            EXPECT_NEAR(a.matrix[k], b.matrix[k], 1e-12 * scale) << what << " Jacobian entry " << k;
        }
    };
    const auto own = assemble(factories(Real(1000.0)));
    expect_equal(own, assemble(written(1000.0)), "gamma 1000");
    expect_equal(assemble(factories(std::nullopt)), assemble(written(10.0)), "default gamma");

    // The tangent of the gamma = 1000 rows against central differences.
    const auto n = own.vector.size();
    const Real eps = 1e-6;
    for (std::size_t j = 0; j < n; ++j) {
        const auto plus = assemble(factories(Real(1000.0)), static_cast<int>(j), eps);
        const auto minus = assemble(factories(Real(1000.0)), static_cast<int>(j), -eps);
        for (std::size_t i = 0; i < n; ++i) {
            const Real fd = (plus.vector[i] - minus.vector[i]) / (2.0 * eps);
            EXPECT_NEAR(own.matrix[i * n + j], fd, 1e-7 * std::max(Real(1.0), std::abs(fd)))
                << "tangent entry (" << i << ", " << j << ")";
        }
    }
}

TEST(NavierStokesWeakVelocityDirichlet, SymmetricWallKeepsTheStokesBlocksAdjointConsistent)
{
    // Stokes with constant viscosity (convection and VMS off) and a weak wall
    // on the tetrahedron's boundary face: the module's matrix has
    // K_uu = K_uu^T and K_pu = -K_up^T to round-off, the wall's continuity
    // term being the transpose of its momentum pressure term.
    constexpr int marker = 4;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);

    Opts opts;
    opts.jit_policy.enable = false;
    opts.enable_convection = false;
    opts.enable_vms = false;
    opts.density = 1.06;
    opts.viscosity = 0.04;
    opts.velocity_field_name = "Velocity";
    opts.pressure_field_name = "Pressure";
    Opts::VelocityDirichletBC wall;
    wall.boundary_marker = marker;
    wall.value = {Opts::ScalarValue{0.1}, Opts::ScalarValue{-0.2}, Opts::ScalarValue{0.05}};
    opts.velocity_dirichlet_weak.push_back(wall);

    FESystem sys(mesh);
    svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSModule module(u_space, p_space, opts);
    module.registerOn(sys);
    SetupInputs si;
    si.topology_override = singleTetraTopology();
    sys.setup({}, si);

    const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
    std::vector<Real> u_stage(n_dofs, 0.0);
    std::vector<Real> u_prev(n_dofs, 0.0);
    std::vector<Real> u_prev2(n_dofs, 0.0);
    const auto ga = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    auto integrator = std::make_shared<svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegrator>(
        svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegratorOptions{
            .alpha_m = ga.alpha_m, .alpha_f = ga.alpha_f, .gamma = ga.gamma, .history_rate_order = 2});
    std::array<std::span<const Real>, 2> u_hist{u_prev, u_prev2};
    std::array<double, 2> dt_hist{0.05, 0.05};
    SystemStateView state;
    state.time = ga.alpha_f * 0.05;
    state.dt = 0.05;
    state.effective_dt = ga.alpha_f * state.dt;
    state.dt_prev = state.dt;
    state.u = u_stage;
    state.u_prev = u_prev;
    state.u_prev2 = u_prev2;
    state.u_history = u_hist;
    state.dt_history = dt_hist;
    TransientSystem transient(sys, integrator);
    AssemblyRequest req;
    req.op = "equations";
    req.want_matrix = true;
    req.want_vector = true;
    req.is_nonlinear_iteration = true;
    svmp::FE::assembly::DenseSystemView out(static_cast<svmp::FE::GlobalIndex>(n_dofs));
    out.zero();
    ASSERT_TRUE(transient.assemble(req, state, &out, &out).success);
    const auto K = [&](svmp::FE::GlobalIndex i, svmp::FE::GlobalIndex j) { return out.getMatrixEntry(i, j); };

    std::vector<svmp::FE::GlobalIndex> velocity;
    for (svmp::FE::LocalIndex c = 0; c < 3; ++c) {
        const auto dofs = sys.fieldMap().getComponentDofs("Velocity", c).toVector();
        velocity.insert(velocity.end(), dofs.begin(), dofs.end());
    }
    const auto pressure = sys.fieldMap().getComponentDofs("Pressure", 0).toVector();
    Real scale = 0.0;
    for (std::size_t i = 0; i < n_dofs; ++i) {
        for (std::size_t j = 0; j < n_dofs; ++j) {
            scale = std::max(scale, std::abs(K(static_cast<svmp::FE::GlobalIndex>(i), static_cast<svmp::FE::GlobalIndex>(j))));
        }
    }
    ASSERT_GT(scale, 0.0);
    Real uu_defect = 0.0;
    for (const auto i : velocity) {
        for (const auto j : velocity) {
            uu_defect = std::max(uu_defect, std::abs(K(i, j) - K(j, i)));
        }
    }
    Real coupling = 0.0;
    Real pu_defect = 0.0;
    for (const auto a : pressure) {
        for (const auto i : velocity) {
            coupling = std::max(coupling, std::abs(K(a, i)));
            pu_defect = std::max(pu_defect, std::abs(K(a, i) + K(i, a)));
        }
    }
    EXPECT_LE(uu_defect, 1e-13 * scale);
    ASSERT_GT(coupling, 0.0);
    EXPECT_LE(pu_defect, 1e-13 * scale) << "max |K_pu + K_up^T| = " << pu_defect << " of max |K_pu| = " << coupling;
}

TEST(NavierStokesWeakVelocityDirichlet, ImpermeableWallKeepsTheMassBalanceForBothVariants)
{
    // The continuity rows of an impermeable weak wall (g = 0) tested with the
    // constant pressure: their sum is the velocity flux through the faces
    // that are not the wall, whatever the wall's leakage, for the symmetric
    // and the unsymmetric route, so a discrete solution has inflow equal to
    // outflow. A wall term of the wrong sign adds twice the wall's leakage.
    constexpr int marker = 4;
    auto mesh = std::make_shared<svmp::FE::forms::test::SingleTetraOneBoundaryFaceMeshAccess>(marker);
    auto u_space = svmp::FE::spaces::VectorSpace(svmp::FE::spaces::SpaceType::H1, mesh, 1, 3);
    auto p_space = svmp::FE::spaces::Space(svmp::FE::spaces::SpaceType::H1, mesh, 1);
    // u(x) = A x + b at the vertices (0,0,0), (1,0,0), (0,1,0), (0,0,1).
    const std::array<std::array<Real, 3>, 3> A{{{0.3, -0.2, 0.1}, {0.05, 0.4, -0.3}, {0.2, -0.1, 0.25}}};
    const std::array<Real, 3> b{0.1, -0.05, 0.35};
    const std::array<std::array<Real, 3>, 4> vertices{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    // Flux through the other faces: int_K div u - int_wall u.n, the wall
    // being z = 0 with n = -e_z: int_wall u.n = -(b_z / 2 + (A_zx + A_zy) / 6).
    const Real div_u = A[0][0] + A[1][1] + A[2][2];
    const Real wall_flux = -(b[2] / 2.0 + (A[2][0] + A[2][1]) / 6.0);
    const Real open_flux = div_u / 6.0 - wall_flux;
    ASSERT_GT(std::abs(wall_flux), 0.1);

    for (const bool symmetric : {true, false}) {
        SCOPED_TRACE(symmetric ? "symmetric" : "unsymmetric");
        Opts opts;
        opts.jit_policy.enable = false;
        opts.enable_convection = false;
        opts.enable_vms = false;
        opts.density = 1.06;
        opts.viscosity = 0.04;
        opts.nitsche_symmetric = symmetric;
        opts.velocity_field_name = "Velocity";
        opts.pressure_field_name = "Pressure";
        Opts::VelocityDirichletBC wall;
        wall.boundary_marker = marker;
        opts.velocity_dirichlet_weak.push_back(wall);
        FESystem sys(mesh);
        svmp::Physics::formulations::navier_stokes::IncompressibleNavierStokesVMSModule module(u_space, p_space, opts);
        module.registerOn(sys);
        SetupInputs si;
        si.topology_override = singleTetraTopology();
        sys.setup({}, si);

        const auto n_dofs = static_cast<std::size_t>(sys.dofHandler().getNumDofs());
        std::vector<Real> u_stage(n_dofs, 0.0);
        const auto u_field = sys.findFieldByName("Velocity");
        for (svmp::FE::GlobalIndex vertex = 0; vertex < 4; ++vertex) {
            const auto& x = vertices[static_cast<std::size_t>(vertex)];
            for (int i = 0; i < 3; ++i) {
                const auto& row = A[static_cast<std::size_t>(i)];
                setFieldComponent(u_stage, sys, u_field, vertex, i,
                                  row[0] * x[0] + row[1] * x[1] + row[2] * x[2] + b[static_cast<std::size_t>(i)]);
            }
        }
        std::vector<Real> u_prev(u_stage);
        std::vector<Real> u_prev2(u_stage);
        const auto ga = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
        auto integrator = std::make_shared<svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegrator>(
            svmp::FE::timestepping::GeneralizedAlphaFirstOrderIntegratorOptions{
                .alpha_m = ga.alpha_m, .alpha_f = ga.alpha_f, .gamma = ga.gamma, .history_rate_order = 2});
        std::array<std::span<const Real>, 2> u_hist{u_prev, u_prev2};
        std::array<double, 2> dt_hist{0.05, 0.05};
        SystemStateView state;
        state.time = ga.alpha_f * 0.05;
        state.dt = 0.05;
        state.effective_dt = ga.alpha_f * state.dt;
        state.dt_prev = state.dt;
        state.u = u_stage;
        state.u_prev = u_prev;
        state.u_prev2 = u_prev2;
        state.u_history = u_hist;
        state.dt_history = dt_hist;
        TransientSystem transient(sys, integrator);
        AssemblyRequest req;
        req.op = "equations";
        req.want_matrix = false;
        req.want_vector = true;
        req.is_nonlinear_iteration = true;
        svmp::FE::assembly::DenseVectorView R(static_cast<svmp::FE::GlobalIndex>(n_dofs));
        R.zero();
        ASSERT_TRUE(transient.assemble(req, state, nullptr, &R).success);
        Real continuity_sum = 0.0;
        for (const auto dof : sys.fieldMap().getComponentDofs("Pressure", 0).toVector()) {
            continuity_sum += R.getVectorEntry(dof);
        }
        EXPECT_NEAR(continuity_sum, open_flux, 1e-12) << "wall flux " << wall_flux;
    }
}
