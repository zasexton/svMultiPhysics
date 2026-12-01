/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH && defined(FE_HAS_EIGEN)
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowHistory.h"

#include "FE/Assembly/CutFieldDofMaps.h"
#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Backends/Interfaces/BackendKind.h"
#include "FE/Forms/Vocabulary.h"
#include "FE/Spaces/GlobalSpace.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/FormsInstaller.h"
#include "FE/Systems/PlanarMaterialP1Field.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "FE/Systems/TimeIntegrator.h"
#include "FE/Systems/TransientSystem.h"
#include "FE/TimeStepping/GeneralizedAlpha.h"
#include "FE/TimeStepping/TimeLoop.h"
#include "Mesh/Mesh.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace svmp::Physics::formulations::navier_stokes::free_surface
{
namespace
{
using namespace FE;
using Point = std::array<Real, 3>;
namespace ts = FE::timestepping;
using interfaces::PlanarMaterialCut;

constexpr int marker = 92;
constexpr auto negative = forms::CutVolumeSide::Negative;

std::shared_ptr<Mesh> square(const systems::CollectiveCommunicator& comm)
{
    const CellShape tri{CellFamily::Triangle, 3, 1};
    const std::vector<Real> points{0, 0, 1, 0, 0, 1, 1, 1};
    const std::vector<index_t> cells{0, 1, 2, 1, 3, 2};
#if FE_HAS_MPI
    if (comm.isParallel()) {
        auto mesh = std::make_shared<Mesh>(MeshComm(comm.native()));
        mesh->build_from_arrays_global_and_partition(
            2, points, {0, 3, 6}, cells, {tri, tri}, PartitionHint::Cells, 0,
            {{"partition_method", "block"}});
        return mesh;
    }
#else
    (void)comm;
#endif
    auto base = std::make_shared<MeshBase>();
    base->build_from_arrays(2, points, {0, 3, 6}, cells, {tri, tri});
    base->finalize();
    return create_mesh(std::move(base));
}

interfaces::CutInterfaceDomainRequest request(const assembly::IMeshAccess& mesh, std::uint64_t epoch)
{
    interfaces::CutInterfaceDomainRequest req;
    req.generated_domain_id = "flow-history";
    req.source = interfaces::LevelSetInterfaceSource::fromEvaluator("flow-history", 1, epoch);
    req.interface_marker = marker;
    req.quadrature_order = 3;
    req.mesh_topology_revision = mesh.topologyRevision();
    req.mesh_geometry_revision = mesh.geometryRevision();
    req.ownership_revision = mesh.ownershipRevision();
    return req;
}

PlanarMaterialCut seedCut(const assembly::IMeshAccess& mesh, const systems::CollectiveCommunicator& comm)
{
    std::vector<interfaces::PlanarMaterialTriangle> seeds;
    mesh.forEachOwnedCell([&](GlobalIndex cell) {
        if (mesh.getCellGlobalId(cell) != 0)
            return;
        const auto add = [&](std::uint64_t id, interfaces::PlanarTriangleCoordinates triangle) {
            auto& seed = seeds.emplace_back();
            seed.source_parent_global_id = 0;
            seed.source_region = id;
            seed.source_coordinates = seed.departure = seed.arrival = triangle;
            seed.interface_edges = {3 * id, 3 * id + 1, 3 * id + 2};
        };
        add(1, {{{.25, .125, 0}, {.375, .125, 0}, {.25, .25, 0}}});
        add(2, {{{.5, .125, 0}, {.625, .125, 0}, {.5, .25, 0}}});
    });
    return systems::buildDistributedPlanarMaterialCut(request(mesh, 1), mesh, seeds, comm);
}

PlanarMaterialCut moveCut(const PlanarMaterialCut& old, const assembly::IMeshAccess& mesh,
                          const systems::CollectiveCommunicator& comm, std::uint64_t epoch, Real dy)
{
    const auto moved = old.mapVertices(mesh, [dy](const auto&, const Point&, Point x) {
        x[1] += dy;
        return x;
    });
    return systems::buildDistributedPlanarMaterialCut(request(mesh, epoch), mesh, moved, comm);
}

using Layout = dofs::PlanarMaterialP1Layout;
using LayoutPtr = std::shared_ptr<const Layout>;

struct Flow {
    systems::FESystem system;
    FieldId u;
    FieldId p;
    FieldId background;
    FieldId multiplier{INVALID_FIELD_ID};

    explicit Flow(const systems::CollectiveCommunicator& comm, bool global = false)
        : system(square(comm))
    {
        auto scalar = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
        auto vector = std::make_shared<spaces::ProductSpace>(scalar, 2);
        u = system.addField({.name = "u", .space = vector, .components = 2});
        p = system.addField({.name = "p", .space = scalar});
        background = system.addField({.name = "background", .space = vector, .components = 2});
        if (global)
            multiplier = system.addField({.name = "multiplier",
                .space = std::make_shared<spaces::GlobalSpace>(), .scope = systems::FieldScope::Global});
        system.addOperator("flow");
        system.attachment<ts::GeneralizedAlphaEndpointFields>().algebraic_fields.insert(p);
        const auto velocity = forms::StateField(u, *vector, "u");
        const auto pressure = forms::StateField(p, *scalar, "p");
        const auto v = forms::TestField(u, *vector, "v");
        const auto q = forms::TestField(p, *scalar, "q");
        const auto z = forms::StateField(background, *vector, "background");
        const auto w = forms::TestField(background, *vector, "w");
        const auto force = forms::FormExpr::coefficient(
            "force", forms::TimeScalarCoefficient([](Real, Real, Real, Real t) { return 2 + 3 * t; }));
        const auto residual = forms::inner(forms::dt(velocity), v).dCutVolume(marker, negative) -
            (force * v.component(0) + 2.0 * force * v.component(1)).dCutVolume(marker, negative) +
            ((pressure - 4.0) * q).dCutVolume(marker, negative) + forms::inner(z, w).dx();
        systems::FormInstallOptions options;
        options.compiler_options.jit.enable = false;
        (void)systems::installFormulation(system, "flow", {u, p, background}, residual, options);
    }

    void setup(dofs::DofNumberingStrategy numbering)
    {
        systems::SetupOptions options;
        options.dof_options.numbering = numbering;
        if (multiplier != INVALID_FIELD_ID)
            options.multiplier_lowering = systems::MultiplierLowering::InMatrix;
        system.setup(options);
    }

    LayoutPtr restrictTo(const PlanarMaterialCut& cut, const systems::CollectiveCommunicator& comm,
                         dofs::DofNumberingStrategy numbering = dofs::DofNumberingStrategy::Block)
    {
        const auto& mesh = system.meshAccess();
        auto layout = std::make_shared<const Layout>(dofs::buildPlanarMaterialP1Layout(cut, mesh, comm));
        auto maps = std::make_shared<assembly::CutFieldDofMaps>();
        systems::buildPlanarMaterialP1Field(layout, cut, mesh, 2, comm).registerMaps(*maps, u);
        systems::buildPlanarMaterialP1Field(layout, cut, mesh, 1, comm).registerMaps(*maps, p);
        auto context = std::make_shared<assembly::CutIntegrationContext>();
        const auto& domain = cut.domain;
        context->addLevelSetGeometrySnapshot(interfaces::buildLevelSetGeometrySnapshot(
            domain, {}, {}, mesh, {}, cut.evaluator, domain.request().generated_domain_id,
            systems::ownershipCollective(comm)));
        context->setFieldDofMaps(maps);
        system.setCutIntegrationContext(context);
        setup(numbering);
        return layout;
    }

    GlobalIndex row(FieldId field, GlobalIndex cell, std::size_t basis) const
    {
        return system.fieldDofOffset(field) + system.fieldDofHandler(field).getCellDofs(cell)[basis];
    }

    GlobalIndex materialRow(FieldId field, GlobalIndex row, LocalIndex component = 0) const
    {
        const auto idx = system.fieldMap().getFieldIndex(system.fieldRecord(field).name);
        return system.fieldMap().componentToGlobal(idx, component, row);
    }
};

void assign(backends::GenericVector& vector, const std::vector<Real>& values,
            const systems::CollectiveCommunicator& comm = {})
{
    systems::assignFeOrderedVectorCollectively(vector, values, comm);
}

std::vector<Real> read(backends::GenericVector& vector, const systems::CollectiveCommunicator& comm = {})
{
    return systems::captureFeOrderedVectorCollectively(vector, comm);
}

void seedNodal(const Flow& flow, ts::TimeHistory& history, const systems::CollectiveCommunicator& comm)
{
    std::vector<Real> values(static_cast<std::size_t>(flow.system.dofHandler().getNumDofs()));
    const auto& mesh = flow.system.meshAccess();
    auto view = history.uPrev().createAssemblyView();
    view->beginAssemblyPhase();
    mesh.forEachCell([&](GlobalIndex cell) {
        std::vector<GlobalIndex> nodes;
        mesh.getCellNodes(cell, nodes);
        for (std::size_t i = 0; i < 3; ++i) {
            const auto x = mesh.getNodeCoordinates(nodes[i]);
            const std::array rows{flow.row(flow.u, cell, i), flow.row(flow.u, cell, 3 + i),
                                  flow.row(flow.p, cell, i), flow.row(flow.background, cell, i),
                                  flow.row(flow.background, cell, 3 + i)};
            const std::array<Real, 5> coeff{1 + 2 * x[0] - 3 * x[1], -2 + x[0] + 4 * x[1],
                                            2, 10 + 4 * x[0], 20 - x[1]};
            for (std::size_t j = 0; j < rows.size(); ++j)
                view->addVectorEntry(rows[j], coeff[j], assembly::AddMode::Insert);
        }
    });
    if (flow.multiplier != INVALID_FIELD_ID)
        view->addVectorEntry(flow.system.fieldDofOffset(flow.multiplier), 40, assembly::AddMode::Insert);
    view->finalizeAssembly();
    values = read(history.uPrev(), comm);
    auto current = values;
    for (auto& value : current)
        value += 100;
    assign(history.u(), current, comm);
    for (auto& value : values)
        value -= 50;
    assign(history.uPrev2(), values, comm);
}

ts::TimeLoopReport step(Flow& flow, const backends::BackendFactory& factory, ts::TimeHistory& history,
                        Real dt, std::vector<Real>& stage)
{
    backends::SolverOptions direct;
    direct.method = backends::SolverMethod::Direct;
    const auto linear = factory.createLinearSolver(direct);
    systems::TransientSystem transient(flow.system, std::make_shared<systems::BackwardDifferenceIntegrator>());
    ts::TimeLoopOptions options;
    options.t0 = history.time();
    options.t_end = history.time() + dt;
    options.dt = dt;
    options.scheme = ts::SchemeKind::GeneralizedAlpha;
    options.generalized_alpha_rho_inf = .5;
    options.newton.residual_op = options.newton.jacobian_op = "flow";
    options.newton.abs_tolerance = 1e-13;
    options.newton.rel_tolerance = 1e-12;
    ts::TimeLoopCallbacks callbacks;
    callbacks.on_candidate_stage = [&](const ts::CandidateStageObservation& observation) {
        ASSERT_NE(observation.state_vector, nullptr);
        systems::SystemStateView state;
        state.u_vector = observation.state_vector;
        stage = systems::captureFeOrderedVectorCollectively(state, {});
    };
    return ts::TimeLoop(options).run(transient, factory, *linear, history, callbacks);
}

TEST(PlanarMaterialFlowHistory, ContinuesANativeGeneralizedAlphaStepAcrossRestrictedRegions)
{
    const systems::CollectiveCommunicator comm;
    Flow flow(comm);
    flow.setup(dofs::DofNumberingStrategy::Block);
    const auto& mesh = flow.system.meshAccess();
    const auto old_cut = seedCut(mesh, comm);
    const auto old_layout = dofs::buildPlanarMaterialP1Layout(old_cut, mesh, comm);
    const auto still = moveCut(old_cut, mesh, comm, 2, 0);
    const auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    auto initial = ts::TimeHistory::allocate(*factory, flow.system.dofHandler().getNumDofs());
    seedNodal(flow, initial, comm);
    const auto fresh = capturePlanarMaterialFlowHistory(flow.system, initial, flow.u, flow.p, old_layout, old_cut);
    for (GlobalIndex row = 0; row < old_layout.numRows(); ++row) {
        const auto x = mesh.getNodeCoordinates(old_layout.key(row).vertex_global_id);
        EXPECT_DOUBLE_EQ(fresh.velocity(row, 0), 1 + 2 * x[0] - 3 * x[1]);
        EXPECT_DOUBLE_EQ(fresh.velocity(row, 1), -2 + x[0] + 4 * x[1]);
    }
    const auto restricted = flow.restrictTo(still, comm, dofs::DofNumberingStrategy::Interleaved);
    ASSERT_EQ(restricted->numRows(), 6);
    auto first = restorePlanarMaterialFlowHistory(fresh, old_layout, *restricted, still, flow.system, *factory, 3);
    EXPECT_FALSE(first.hasUDotState());
    EXPECT_FALSE(fresh.velocityRate(0, 0).has_value());
    EXPECT_THROW((void)fresh.velocity(0, 2), std::out_of_range);
    EXPECT_EQ(first.stepIndex(), 0);
    std::vector<Real> stage;
    const auto first_result = step(flow, *factory, first, .125, stage);
    ASSERT_TRUE(first_result.success) << first_result.message;
    ASSERT_EQ(first.stepIndex(), 1);
    ASSERT_TRUE(first.hasUDotState());
    EXPECT_DOUBLE_EQ(first.dtPrev(), .125);
    auto accepted = read(first.uPrev());
    auto rate = read(first.uDot());
    std::vector<Real> expected_initial_u;
    for (GlobalIndex i = 0; i < restricted->numRows(); ++i) {
        const auto vertex = restricted->key(i).vertex_global_id;
        const auto x = mesh.getNodeCoordinates(vertex);
        const auto u = flow.materialRow(flow.u, i);
        const auto p = flow.materialRow(flow.p, i);
        EXPECT_NEAR(stage.at(p), 4, 1e-9);
        EXPECT_NEAR(accepted.at(p), 5, 1e-9);
        EXPECT_NEAR(accepted.at(u), 1 + 2 * x[0] - 3 * x[1] + .275, 1e-9);
        EXPECT_NEAR(rate.at(u), 2.3, 1e-9);
        // Distinguishable carried endpoint rates and pressure in the two
        // supports of each parent vertex. Keep the candidate pressure at 4.
        rate[u] = 3 + restricted->key(i).anchor_region_index;
        accepted[p] += 2 * restricted->key(i).anchor_region_index;
        expected_initial_u.push_back(accepted[u]);
    }
    assign(first.u(), stage);
    assign(first.uPrev(), accepted);
    assign(first.uDot(), rate);
    const auto saved = capturePlanarMaterialFlowHistory(flow.system, first, flow.u, flow.p, *restricted, still);
    const auto next = moveCut(still, mesh, comm, 3, 0);
    const auto target = flow.restrictTo(next, comm);
    int density_samples = 0;
    auto second = restorePlanarMaterialFlowHistory(
        saved, *restricted, *target, next, flow.system, *factory, 3,
        [&](GlobalIndex, std::uint64_t, const Point& x) { ++density_samples; return 2 + x[0]; });
    EXPECT_GT(density_samples, 0);
    EXPECT_DOUBLE_EQ(second.dtPrev(), .125);
    EXPECT_DOUBLE_EQ(second.dtHistory()[0], .125);
    EXPECT_DOUBLE_EQ(second.time(), .125);
    ASSERT_TRUE(second.hasUDotState());
    const auto second_result = step(flow, *factory, second, .25, stage);
    ASSERT_TRUE(second_result.success) << second_result.message;
    const auto final = read(second.uPrev());
    const auto final_rate = read(second.uDot());
    for (GlobalIndex i = 0; i < target->numRows(); ++i) {
        const auto u = flow.materialRow(flow.u, i);
        const auto p = flow.materialRow(flow.p, i);
        const auto region = target->key(i).anchor_region_index;
        const Real incoming_rate = 3 + region;
        // With rho_inf=.5 and dt_new/dt_old=2, alpha_m=9/11 and gamma=7/11.
        // The force at the second stage t=7/24 is 23/8.
        const Real expected_rate = (23.0 / 8 - (2.0 / 11) * incoming_rate) * (11.0 / 9);
        const Real increment = .25 * ((4.0 / 11) * incoming_rate + (7.0 / 11) * expected_rate);
        EXPECT_NEAR(final_rate.at(u), expected_rate, 1e-9);
        EXPECT_NEAR(final.at(u), expected_initial_u.at(i) + increment, 1e-9);
        EXPECT_NEAR(final.at(p), 3.5 - region, 1e-9);
    }
    EXPECT_DOUBLE_EQ(second.dtPrev(), .25);
    EXPECT_DOUBLE_EQ(second.dtHistory()[1], .125);

    // Perturb one transferred input at a time and measure the effect through
    // an ordinary native step with the same receiving cut and stage equation.
    constexpr std::array controls{"wrong_rate", "stage_pressure", "stage_scaled_dt"};
    for (std::size_t wrong = 0; wrong < controls.size(); ++wrong) {
        auto control = restorePlanarMaterialFlowHistory(
            saved, *restricted, *target, next, flow.system, *factory, 3);
        if (wrong == 0) {
            auto values = read(control.uDot());
            values[flow.materialRow(flow.u, 0)] = 0;
            assign(control.uDot(), values);
        } else if (wrong == 1) {
            auto values = read(control.uPrev());
            values[flow.materialRow(flow.p, 0)] = 4;
            assign(control.uPrev(), values);
        } else {
            control.setPrevDt(.125 * (2.0 / 3));
        }
        const auto result = step(flow, *factory, control, .25, stage);
        ASSERT_TRUE(result.success) << result.message;
        const auto values = read(control.uPrev());
        const auto row = flow.materialRow(wrong == 1 ? flow.p : flow.u, 0);
        const double difference = std::abs(values.at(row) - final.at(row));
        RecordProperty(controls[wrong], std::to_string(difference));
        EXPECT_GT(difference, 1e-5) << controls[wrong];
    }
}

TEST(PlanarMaterialFlowHistory, PreservesUnrelatedFieldsAndAlgebraicRowsAcrossNumberingChanges)
{
    const systems::CollectiveCommunicator comm;
    Flow flow(comm, true);
    flow.setup(dofs::DofNumberingStrategy::Block);
    const auto& mesh = flow.system.meshAccess();
    const auto old = seedCut(mesh, comm);
    const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
    const auto arrive = moveCut(old, mesh, comm, 2, 0);
    const auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    auto initial = ts::TimeHistory::allocate(*factory, flow.system.dofHandler().getNumDofs(), 2, true);
    seedNodal(flow, initial, comm);
    assign(initial.uDot(), read(initial.u()));
    assign(initial.uDDot(), read(initial.uPrev2()));
    const auto saved = capturePlanarMaterialFlowHistory(flow.system, initial, flow.u, flow.p, source, old);
    const auto target = flow.restrictTo(arrive, comm, dofs::DofNumberingStrategy::Interleaved);
    auto restored = restorePlanarMaterialFlowHistory(saved, source, *target, arrive, flow.system, *factory, 3);
    const auto multiplier = flow.system.fieldDofOffset(flow.multiplier);
    for (auto [vector, shift] : {std::pair{&restored.u(), 100}, {&restored.uPrev(), 0},
                                {&restored.uPrev2(), -50}, {&restored.uDot(), 100}, {&restored.uDDot(), -50}}) {
        const auto values = read(*vector);
        EXPECT_DOUBLE_EQ(values.at(multiplier), 40 + shift);
        mesh.forEachCell([&](GlobalIndex cell) {
            std::vector<GlobalIndex> nodes;
            mesh.getCellNodes(cell, nodes);
            for (std::size_t i = 0; i < 3; ++i) {
                const auto x = mesh.getNodeCoordinates(nodes[i]);
                EXPECT_DOUBLE_EQ(values.at(flow.row(flow.background, cell, i)), 10 + 4 * x[0] + shift);
                EXPECT_DOUBLE_EQ(values.at(flow.row(flow.background, cell, 3 + i)), 20 - x[1] + shift);
            }
        });
    }
    // The old layout is no longer installed, so a stale vector is rejected.
    EXPECT_THROW((void)capturePlanarMaterialFlowHistory(flow.system, initial, flow.u, flow.p, source, old),
                 std::exception);
}

#if FE_HAS_MPI && defined(FE_HAS_FSILS)
TEST(PlanarMaterialFlowHistoryMPI, CarriesNativeCoefficientsToAnotherCellOwnerAndRejectsInvalidData)
{
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized)
        GTEST_SKIP() << "run with two MPI ranks";
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two cell owners";
    Flow flow(comm);
    flow.setup(dofs::DofNumberingStrategy::Interleaved);
    const auto& mesh = flow.system.meshAccess();
    const auto old = seedCut(mesh, comm);
    const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
    const auto arrive = moveCut(old, mesh, comm, 2, .5);

    const auto factoryFor = [&]() {
        backends::BackendFactory::CreateOptions options;
        options.dof_permutation = flow.system.dofPermutation();
        options.mpi_comm = comm.native();
        auto factory = backends::BackendFactory::create(backends::BackendKind::FSILS, options);
        const auto* sparsity = flow.system.distributedSparsityIfAvailable("flow");
        if (!sparsity)
            throw std::runtime_error("test requires distributed sparsity");
        (void)factory->createMatrix(*sparsity);
        return factory;
    };
    const auto initial_factory = factoryFor();
    auto initial = ts::TimeHistory::allocate(*initial_factory, flow.system.dofHandler().getNumDofs(), 2, true);
    seedNodal(flow, initial, comm);
    initial.setStepIndex(1);
    initial.setTime(.125);
    initial.setPrevDt(.125);
    auto velocity_rate = read(initial.uPrev(), comm);
    for (auto& rate : velocity_rate)
        rate *= 3;
    assign(initial.uDot(), velocity_rate, comm);
    GlobalIndex parent = -1;
    mesh.forEachOwnedCell([&](GlobalIndex cell) { parent = mesh.getCellGlobalId(cell); });

    if (parent == 0)
        initial.setPrevDt(.0625);
    EXPECT_THROW((void)capturePlanarMaterialFlowHistory(flow.system, initial, flow.u, flow.p, source, old),
                 std::exception);
    initial.setPrevDt(.125);
    auto endpoint = read(initial.uPrev(), comm);
    auto bad = endpoint;
    if (parent == 0)
        bad.at(flow.row(flow.u, 0, 0)) = std::numeric_limits<Real>::quiet_NaN();
    assign(initial.uPrev(), bad, comm);
    EXPECT_THROW((void)capturePlanarMaterialFlowHistory(flow.system, initial, flow.u, flow.p, source, old),
                 std::exception);
    assign(initial.uPrev(), endpoint, comm);
    const auto saved = capturePlanarMaterialFlowHistory(flow.system, initial, flow.u, flow.p, source, old);

    const auto target = flow.restrictTo(arrive, comm);
    const auto factory = factoryFor();
    ASSERT_EQ(target->numRows(), 6);
    const bool incoming = std::any_of(arrive.overlaps.begin(), arrive.overlaps.end(), [&](const auto& o) {
        return parent == 1 && o.source_parent_global_id == 0;
    });
    EXPECT_TRUE(systems::collectiveAnyTrue(incoming, comm));
    EXPECT_THROW((void)restorePlanarMaterialFlowHistory(
        saved, source, *target, arrive, flow.system, *factory, 3,
        [parent](GlobalIndex, std::uint64_t, const Point&) { return parent == 1 ? -1. : 1.; }),
        std::exception);
    auto result = restorePlanarMaterialFlowHistory(saved, source, *target, arrive, flow.system, *factory, 3);
    const auto state = read(result.uPrev(), comm);
    const auto rate = read(result.uDot(), comm);
    for (GlobalIndex i = 0; i < target->numRows(); ++i) {
        const auto vertex = target->key(i).vertex_global_id;
        const auto x = vertex == 1 || vertex == 3 ? 1. : 0.;
        const auto y = (vertex >= 2 ? 1. : 0.) - .5;
        const auto u = flow.materialRow(flow.u, i, 0);
        const auto v = flow.materialRow(flow.u, i, 1);
        const auto p = flow.materialRow(flow.p, i);
        EXPECT_NEAR(state.at(u), 1 + 2 * x - 3 * y, 1e-9);
        EXPECT_NEAR(state.at(v), -2 + x + 4 * y, 1e-9);
        EXPECT_NEAR(rate.at(u), 3 * (1 + 2 * x - 3 * y), 1e-9);
        EXPECT_NEAR(rate.at(v), 3 * (-2 + x + 4 * y), 1e-9);
        EXPECT_NEAR(state.at(p), 2, 1e-9);
    }
    EXPECT_DOUBLE_EQ(result.dtPrev(), .125);
}
#endif

} // namespace
} // namespace svmp::Physics::formulations::navier_stokes::free_surface
#endif
