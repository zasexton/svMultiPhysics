/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH && defined(FE_HAS_EIGEN)
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"

#include "FE/Assembly/CutFieldDofMaps.h"
#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Assembly/MeshAccess.h"
#include "FE/Backends/Interfaces/BackendKind.h"
#include "FE/Forms/Vocabulary.h"
#include "FE/LevelSet/LevelSetGeometryService.h"
#include "FE/LevelSet/LevelSetCutTopology.h"
#include "FE/Spaces/GlobalSpace.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/FormsInstaller.h"
#include "FE/Systems/PlanarMaterialP1Field.h"
#include "FE/Systems/PlanarMaterialP1Projection.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "FE/Systems/StageEndpointMap.h"
#include "FE/Systems/TimeIntegrator.h"
#include "FE/Systems/TransientSystem.h"
#include "FE/TimeStepping/TimeHistoryCheckpoint.h"
#include "FE/TimeStepping/TimeLoop.h"
#include "Mesh/Core/InterfaceMesh.h"
#include "Mesh/Mesh.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace svmp::Physics::formulations::navier_stokes::free_surface
{
namespace
{
using namespace FE;
using FE::level_set::planarMaterialHistorySlots;
using FE::level_set::restorePlanarMaterialHistory;
using Point = std::array<Real, 3>;
namespace ts = FE::timestepping;
using interfaces::PlanarMaterialCut;

constexpr int marker = 92;
constexpr int trace_label = 107;
constexpr auto negative = forms::CutVolumeSide::Negative;

std::shared_ptr<Mesh> square(const systems::CollectiveCommunicator& comm, bool reverse_owners = false,
                             Real dry_corner_x = 1)
{
    const CellShape tri{CellFamily::Triangle, 3, 1};
    const std::vector<Real> points{0, 0, 1, 0, 0, 1, dry_corner_x, 1};
    std::vector<index_t> cells{0, 1, 2, 1, 3, 2};
#if FE_HAS_MPI
    if (comm.isParallel()) {
        if (reverse_owners)
            std::rotate(cells.begin(), cells.begin() + 3, cells.end());
        auto mesh = std::make_shared<Mesh>(MeshComm(comm.native()));
        mesh->build_from_arrays_global_and_partition(
            2, points, {0, 3, 6}, cells, {tri, tri}, PartitionHint::Cells, 0,
            {{"partition_method", "block"}});
        if (reverse_owners) {
            auto ids = mesh->cell_gids();
            for (auto& id : ids)
                id = 1 - id;
            mesh->set_cell_gids(ids);
        }
        return mesh;
    }
#else
    (void)comm;
    (void)reverse_owners;
#endif
    auto base = std::make_shared<MeshBase>();
    base->build_from_arrays(2, points, {0, 3, 6}, cells, {tri, tri});
    base->finalize();
    for (index_t face = 0; face < static_cast<index_t>(base->n_faces()); ++face)
        if (base->face_cells(face)[1] == INVALID_INDEX)
            base->set_boundary_label(face, trace_label);
#if FE_HAS_MPI
    return create_mesh(std::move(base), MeshComm(comm.native()));
#else
    return create_mesh(std::move(base));
#endif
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
    FieldId trace{INVALID_FIELD_ID};
    // The module's region of the two restricted fields, with its texts.
    systems::PlanarMaterialRegion region;

    explicit Flow(const systems::CollectiveCommunicator& comm, bool global = false)
        : Flow(square(comm), global) {}

    explicit Flow(std::shared_ptr<Mesh> mesh, bool global, const std::string& background_name = "background",
                  bool background_first = false)
        : system(std::move(mesh))
    {
        auto scalar = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
        auto vector = std::make_shared<spaces::ProductSpace>(scalar, 2);
        const auto add_background = [&] { return system.addField({.name = background_name, .space = vector, .components = 2}); };
        if (background_first) background = add_background();
        u = system.addField({.name = "u", .space = vector, .components = 2});
        p = system.addField({.name = "p", .space = scalar});
        if (!background_first) background = add_background();
        if (global)
            multiplier = system.addField({.name = "multiplier",
                .space = std::make_shared<spaces::GlobalSpace>(), .scope = systems::FieldScope::Global});
        system.addOperator("flow");
        system.attachment<systems::EndpointAlgebraicFields>().algebraic_fields.insert(p);
        region.fields = {{u, 2}, {p, 1}};
        region.transport_field = u;
        region.texts = planarMaterialRegionTexts;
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

    void addTrace()
    {
        constexpr int trace_marker = 108;
        system.setInterfaceMeshFromBoundaryLabel(trace_marker, trace_label);
        auto line = std::make_shared<spaces::H1Space>(ElementType::Line2, 1);
        trace = system.addInterfaceField("trace", std::make_shared<spaces::ProductSpace>(line, 2), trace_marker);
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

systems::PlanarMaterialSlotSnapshot capture(const Flow& flow, const ts::TimeHistory& history, const Layout& layout,
                                            const PlanarMaterialCut& cut)
{
    return systems::capturePlanarMaterialSlots(flow.system, planarMaterialHistorySlots(history), flow.region, layout, cut);
}

// The row identity of a fixture's history on the material support `layout` of `cut`: the fixture's region.
systems::PersistentRowIdentity rowIdentity(const Flow& flow, const Layout& layout, const PlanarMaterialCut& cut)
{
    return systems::planarMaterialHistoryRowIdentity(flow.system, flow.region, layout, cut);
}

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
    const auto fresh = capture(flow, initial, old_layout, old_cut);
    for (GlobalIndex row = 0; row < old_layout.numRows(); ++row) {
        const auto x = mesh.getNodeCoordinates(old_layout.key(row).vertex_global_id);
        EXPECT_DOUBLE_EQ(fresh.value(0, row, 0), 1 + 2 * x[0] - 3 * x[1]);
        EXPECT_DOUBLE_EQ(fresh.value(0, row, 1), -2 + x[0] + 4 * x[1]);
    }
    const auto restricted = flow.restrictTo(still, comm, dofs::DofNumberingStrategy::Interleaved);
    ASSERT_EQ(restricted->numRows(), 6);
    auto first = restorePlanarMaterialHistory(fresh, old_layout, *restricted, still, flow.system, *factory, 3);
    EXPECT_FALSE(first.hasUDotState());
    EXPECT_FALSE(fresh.rate(0, 0, 0).has_value());
    EXPECT_THROW((void)fresh.value(0, 0, 2), std::out_of_range);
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
    const auto saved = capture(flow, first, *restricted, still);
    const auto next = moveCut(still, mesh, comm, 3, 0);
    const auto target = flow.restrictTo(next, comm);
    int density_samples = 0;
    auto second = restorePlanarMaterialHistory(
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
        auto control = restorePlanarMaterialHistory(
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
    const auto saved = capture(flow, initial, source, old);
    const auto target = flow.restrictTo(arrive, comm, dofs::DofNumberingStrategy::Interleaved);
    auto restored = restorePlanarMaterialHistory(saved, source, *target, arrive, flow.system, *factory, 3);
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
    EXPECT_THROW((void)capture(flow, initial, source, old),
                 std::exception);
}

TEST(PlanarMaterialFlowHistory, RestoresTheFixedInterfaceVectorByPhysicalBasis)
{
    const systems::CollectiveCommunicator comm;
    Flow flow(comm);
    flow.addTrace();
    const auto trace = flow.trace;
    flow.setup(dofs::DofNumberingStrategy::Block);
    const auto& mesh = flow.system.meshAccess();
    const auto& interface = flow.system.interfaceMesh(flow.system.fieldRecord(trace).interface_marker);
    ASSERT_EQ(interface.n_faces(), 4u);
    const auto first_face = flow.system.fieldDofHandler(trace).getCellDofs(0);
    const std::vector<GlobalIndex> old_local(first_face.begin(), first_face.end());
    const auto old = seedCut(mesh, comm);
    const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
    const auto arrive = moveCut(old, mesh, comm, 2, 0);
    const auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    auto initial = ts::TimeHistory::allocate(*factory, flow.system.dofHandler().getNumDofs(), 2, true);
    seedNodal(flow, initial, comm);
    const auto forTraceBasis = [&](const auto& callback) {
        for (std::size_t face = 0; face < interface.n_faces(); ++face) {
            const auto [vertices, n] = interface.face_vertices_span(static_cast<index_t>(face));
            ASSERT_EQ(n, 2u);
            for (std::size_t component = 0; component < 2; ++component)
                for (std::size_t node = 0; node < n; ++node) {
                    const auto gid = interface.vertex_gids().at(vertices[node]);
                    callback(flow.row(trace, static_cast<GlobalIndex>(face), component * n + node),
                             10 * (component + 1) + gid);
                }
        }
    };
    for (auto [vector, shift] : {std::pair{&initial.u(), 100}, {&initial.uPrev(), 0},
                                {&initial.uPrev2(), -50}, {&initial.uDot(), 200}, {&initial.uDDot(), -100}}) {
        auto values = read(*vector);
        forTraceBasis([&](GlobalIndex row, Real physical) { values.at(row) = physical + shift; });
        assign(*vector, values);
    }
    const auto saved = capture(flow, initial, source, old);
    const auto target = flow.restrictTo(arrive, comm, dofs::DofNumberingStrategy::Interleaved);
    const auto new_face = flow.system.fieldDofHandler(trace).getCellDofs(0);
    EXPECT_NE(old_local, std::vector<GlobalIndex>(new_face.begin(), new_face.end()));
    auto restored = restorePlanarMaterialHistory(saved, source, *target, arrive, flow.system, *factory, 3);
    for (auto [vector, shift] : {std::pair{&restored.u(), 100}, {&restored.uPrev(), 0},
                                {&restored.uPrev2(), -50}, {&restored.uDot(), 200}, {&restored.uDDot(), -100}}) {
        const auto values = read(*vector);
        forTraceBasis([&](GlobalIndex row, Real physical) { EXPECT_DOUBLE_EQ(values.at(row), physical + shift); });
    }
}

TEST(PlanarMaterialFlowHistory, RejectsNativeRateVectorsFromASmallerLayout)
{
    const systems::CollectiveCommunicator comm;
    Flow flow(comm);
    flow.setup(dofs::DofNumberingStrategy::Block);
    const auto& mesh = flow.system.meshAccess();
    const auto old = seedCut(mesh, comm);
    const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
    const auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    const auto n = flow.system.dofHandler().getNumDofs();
    auto initial = ts::TimeHistory::allocate(*factory, n, 2, true);
    seedNodal(flow, initial, comm);
    // The old rates still cover the flow field. The missing row belongs to
    // an unrelated field and would be read only during receiving assignment.
    auto foreign = ts::TimeHistory::allocate(*factory, n - 1, 2, true);
    auto snapshot = foreign.snapshotRateState(*factory);
    initial.restoreRateState(snapshot);
    ASSERT_EQ(initial.uDot().size(), n - 1);
    EXPECT_THROW((void)capture(flow, initial, source, old),
                 std::invalid_argument);
    initial.restoreRateState(snapshot);
    EXPECT_NO_THROW((void)capture(flow, initial, source, old));
}

TEST(PlanarMaterialFlowHistory, RejectsAReplacementSourceLayoutWithTheSameSize)
{
    const systems::CollectiveCommunicator comm;
    Flow flow(comm);
    flow.setup(dofs::DofNumberingStrategy::Block);
    const auto& mesh = flow.system.meshAccess();
    const auto old = seedCut(mesh, comm);
    const auto other = moveCut(old, mesh, comm, 2, 0);
    const auto arrive = moveCut(other, mesh, comm, 3, 0);
    const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
    const auto different = dofs::buildPlanarMaterialP1Layout(other, mesh, comm);
    ASSERT_EQ(source.numRows(), different.numRows());
    const auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    auto initial = ts::TimeHistory::allocate(*factory, flow.system.dofHandler().getNumDofs());
    seedNodal(flow, initial, comm);
    const auto selected = capture(flow, initial, source, old);
    const auto target = flow.restrictTo(arrive, comm);
    EXPECT_THROW((void)restorePlanarMaterialHistory(selected, different, *target, arrive, flow.system, *factory, 3),
                 std::invalid_argument);
}

// Independent coefficient labels for both disconnected material stars and
// every background field. The same physical value has a different FE row
// after a change of numbering or ownership.
std::vector<Real> packetValues(const Flow& flow, const Layout& layout, int slot,
                               const systems::CollectiveCommunicator& comm)
{
    std::vector<Real> values(flow.system.dofHandler().getNumDofs(), -1);
    const auto label = [slot](int id) {
        return slot == 0 && id == 600 ? -0.0 : Real(1000 * slot + id) + .125;
    };
    for (GlobalIndex i = 0; i < layout.numRows(); ++i) {
        const auto& key = layout.key(i);
        const int id = 10 * key.anchor_region_index + key.vertex_global_id;
        values.at(flow.materialRow(flow.u, i, 0)) = label(100 + id);
        values.at(flow.materialRow(flow.u, i, 1)) = label(200 + id);
        values.at(flow.materialRow(flow.p, i)) = label(400 + id);
    }
    const auto& mesh = dynamic_cast<const assembly::MeshAccess&>(flow.system.meshAccess());
    std::vector<std::uint64_t> local;
    mesh.forEachOwnedCell([&](GlobalIndex cell) {
        std::vector<GlobalIndex> vertices;
        mesh.getCellNodes(cell, vertices);
        for (std::size_t i = 0; i < vertices.size(); ++i) {
            for (int c = 0; c < 2; ++c) {
                local.push_back(flow.row(flow.background, cell, 3 * c + i));
                local.push_back(600 + 10 * c + mesh.vertexGlobalId(vertices[i]));
            }
        }
    });
    const auto background = systems::collectiveGatherWords(local, comm, "test background labels");
    for (std::size_t i = 0; i < background.size(); i += 2)
        values.at(background[i]) = label(background[i + 1]);
    if (flow.multiplier != INVALID_FIELD_ID)
        values.at(flow.system.fieldDofOffset(flow.multiplier)) = label(800);
    if (flow.trace != INVALID_FIELD_ID) {
        const auto& surface = flow.system.interfaceMesh(flow.system.fieldRecord(flow.trace).interface_marker);
        for (std::size_t face = 0; face < surface.n_faces(); ++face) {
            const auto [vertices, count] = surface.face_vertices_span(face);
            for (int i = 0; i < count; ++i)
                for (int c = 0; c < 2; ++c)
                    values.at(flow.row(flow.trace, face, count * c + i)) =
                        label(850 + 10 * c + surface.vertex_gids().at(vertices[i]));
        }
    }
    EXPECT_TRUE(std::none_of(values.begin(), values.end(), [](Real x) { return x == -1; }));
    return values;
}

std::vector<backends::GenericVector*> packetSlots(ts::TimeHistory& history)
{
    std::vector<backends::GenericVector*> slots{&history.u()};
    for (int k = 1; k <= history.historyDepth(); ++k)
        slots.push_back(&history.uPrevK(k));
    if (history.hasUDotState()) slots.push_back(&history.uDot());
    if (history.hasUDDotState()) slots.push_back(&history.uDDot());
    return slots;
}

void seedPacket(const Flow& flow, const Layout& layout, ts::TimeHistory& history,
                const systems::CollectiveCommunicator& comm)
{
    const auto slots = packetSlots(history);
    for (std::size_t i = 0; i < slots.size(); ++i)
        assign(*slots[i], packetValues(flow, layout, i, comm), comm);
    history.setStepIndex(11);
    history.setTime(1.75);
    history.setDt(.3125);
    const std::array previous{.25, .0625, .375};
    history.setDtHistory(std::span(previous).first(history.historyDepth()));
}

void checkPacket(const Flow& flow, const Layout& layout, ts::TimeHistory& history,
                 bool rates, const systems::CollectiveCommunicator& comm)
{
    EXPECT_EQ(history.stepIndex(), 11);
    EXPECT_EQ(history.time(), 1.75);
    EXPECT_EQ(history.dt(), .3125);
    EXPECT_EQ(history.dtPrev(), .25);
    const std::vector<Real> previous = rates ? std::vector<Real>{.25, .0625, .375}
                                            : std::vector<Real>{.25};
    EXPECT_EQ(std::vector<Real>(history.dtHistory().begin(), history.dtHistory().end()), previous);
    ASSERT_EQ(history.historyDepth(), previous.size());
    ASSERT_EQ(history.hasUDotState(), rates);
    ASSERT_EQ(history.hasUDDotState(), rates);
    const auto slots = packetSlots(history);
    for (std::size_t k = 0; k < slots.size(); ++k) {
        const auto actual = read(*slots[k], comm);
        const auto expected = packetValues(flow, layout, k, comm);
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t i = 0; i < actual.size(); ++i)
            EXPECT_EQ(std::bit_cast<std::uint64_t>(actual[i]), std::bit_cast<std::uint64_t>(expected[i]))
                << "slot " << k << " row " << i;
    }
}

class OpaqueVectorFactory : public backends::BackendFactory {
public:
    OpaqueVectorFactory(const BackendFactory& wrapped, backends::BackendKind label)
        : wrapped_(wrapped), label_(label) {}
    using BackendFactory::createMatrix;
    using BackendFactory::createVector;
    backends::BackendKind backendKind() const noexcept override { return label_; }
#if FE_HAS_MPI
    MPI_Comm vectorCommunicator() const override { return wrapped_.vectorCommunicator(); }
#endif
    std::unique_ptr<backends::GenericMatrix> createMatrix(const sparsity::SparsityPattern& pattern) const override
    {
        return wrapped_.createMatrix(pattern);
    }
    std::unique_ptr<backends::GenericVector> createVector(GlobalIndex n) const override
    {
        ++allocations;
        return wrapped_.createVector(n);
    }
    std::unique_ptr<backends::LinearSolver> createLinearSolver(const backends::SolverOptions& options) const override
    {
        return wrapped_.createLinearSolver(options);
    }
    mutable int allocations = 0;
protected:
    const BackendFactory& wrapped_;
private:
    backends::BackendKind label_;
};

TEST(PlanarMaterialFlowHistory, PacketRestoresUsingTheSerialCustomAllocator)
{
    const systems::CollectiveCommunicator comm;
    Flow flow(comm);
    const auto cut = seedCut(flow.system.meshAccess(), comm);
    const auto layout = flow.restrictTo(cut, comm);
    const auto native = backends::BackendFactory::create(backends::BackendKind::Eigen);
    auto saved = ts::TimeHistory::allocate(*native, flow.system.dofHandler().getNumDofs(), 3, true);
    seedPacket(flow, *layout, saved, comm);
    const auto words = ts::writeTimeHistoryPacket(flow.system, saved, rowIdentity(flow, *layout, cut),
                                                  planarMaterialHistoryPacketTexts);
    const OpaqueVectorFactory custom(*native, native->backendKind());
    auto restored = ts::readTimeHistoryPacket(flow.system, custom, rowIdentity(flow, *layout, cut), words,
                                              planarMaterialHistoryPacketTexts);
    EXPECT_EQ(custom.allocations, packetSlots(restored).size());
    checkPacket(flow, *layout, restored, true, comm);
}

TEST(PlanarMaterialFlowHistory, PacketWordsOfAFixedFixtureKeepTheirBytes)
{
    const systems::CollectiveCommunicator comm;
    Flow flow(comm);
    const auto cut = seedCut(flow.system.meshAccess(), comm);
    const auto layout = flow.restrictTo(cut, comm);
    const auto native = backends::BackendFactory::create(backends::BackendKind::Eigen);
    auto saved = ts::TimeHistory::allocate(*native, flow.system.dofHandler().getNumDofs(), 3, true);
    seedPacket(flow, *layout, saved, comm);
    const auto words = ts::writeTimeHistoryPacket(flow.system, saved, rowIdentity(flow, *layout, cut),
                                                  planarMaterialHistoryPacketTexts);
    // The magic, the geometry digest and the row count lead the packet; the fold covers every word.
    std::uint64_t fold = level_set::kCutContextHashOffset;
    for (const auto word : words) level_set::mixCutContextHash(fold, word);
    EXPECT_EQ(words.size(), 455u);
    ASSERT_GE(words.size(), 3u);
    EXPECT_EQ(words[0], 0x5356504d48495331ull); // SVPMHIS1
    EXPECT_EQ(words[1], 0x49134d7561be7ce7ull);
    EXPECT_EQ(words[2], 26u);
    EXPECT_EQ(fold, 0xd4ca2c4b31267ae2ull);
}

TEST(PlanarMaterialFlowHistory, PacketRestoresEverySlotOnRenumberedDisconnectedSupports)
{
    const systems::CollectiveCommunicator comm;
    Flow source(comm, true), target(square(comm), true, "background", true);
    source.addTrace();
    target.addTrace();
    ASSERT_NE(source.u, target.u);
    const auto cut = seedCut(source.system.meshAccess(), comm);
    const auto from = source.restrictTo(cut, comm);
    ASSERT_EQ(from->numRows(), 6);
    const auto& mesh = dynamic_cast<const assembly::MeshAccess&>(source.system.meshAccess());
    const auto& target_mesh = dynamic_cast<const assembly::MeshAccess&>(target.system.meshAccess());
    const auto geometry = systems::packPlanarMaterialCheckpoint(cut, mesh, comm);
    const auto restored_cut = systems::restorePlanarMaterialCheckpoint(request(target_mesh, 9), target_mesh, geometry, comm);
    const auto to = target.restrictTo(restored_cut, comm, dofs::DofNumberingStrategy::Interleaved);
    ASSERT_NE(source.row(source.background, 0, 1), target.row(target.background, 0, 1));
    const auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    for (bool rates : {true, false}) {
        auto history = ts::TimeHistory::allocate(*factory, source.system.dofHandler().getNumDofs(), rates ? 3 : 1, rates);
        seedPacket(source, *from, history, comm);
        const auto words = ts::writeTimeHistoryPacket(source.system, history, rowIdentity(source, *from, cut),
                                                      planarMaterialHistoryPacketTexts);
        auto resumed = ts::readTimeHistoryPacket(target.system, *factory, rowIdentity(target, *to, restored_cut), words,
                                                 planarMaterialHistoryPacketTexts);
        checkPacket(target, *to, resumed, rates, comm);
        EXPECT_EQ(ts::writeTimeHistoryPacket(target.system, resumed, rowIdentity(target, *to, restored_cut),
                                             planarMaterialHistoryPacketTexts), words);
    }
}

TEST(PlanarMaterialFlowHistory, PacketRejectsDamageWrongCutMeshAndFieldSchema)
{
    const systems::CollectiveCommunicator comm;
    Flow flow(comm);
    const auto& mesh = flow.system.meshAccess();
    const auto cut = seedCut(mesh, comm);
    const auto layout = flow.restrictTo(cut, comm);
    const auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    auto history = ts::TimeHistory::allocate(*factory, flow.system.dofHandler().getNumDofs(), 3, true);
    seedPacket(flow, *layout, history, comm);
    const auto words = ts::writeTimeHistoryPacket(flow.system, history, rowIdentity(flow, *layout, cut),
                                                  planarMaterialHistoryPacketTexts);
    ASSERT_GT(words.size(), 3u);
    auto bad = words;
    bad[bad.size() - 2] ^= 1;
    EXPECT_THROW((void)ts::readTimeHistoryPacket(flow.system, *factory, rowIdentity(flow, *layout, cut), bad,
                                                 planarMaterialHistoryPacketTexts), std::exception);
    bad = words;
    bad.pop_back();
    EXPECT_THROW((void)ts::readTimeHistoryPacket(flow.system, *factory, rowIdentity(flow, *layout, cut), bad,
                                                 planarMaterialHistoryPacketTexts), std::exception);
    bad = words;
    bad.erase(bad.end() - 2);
    bad.back() = systems::planarMaterialWordDigest(std::span(bad).first(bad.size() - 1));
    EXPECT_THROW((void)ts::readTimeHistoryPacket(flow.system, *factory, rowIdentity(flow, *layout, cut), bad,
                                                 planarMaterialHistoryPacketTexts), std::exception);
    auto short_vector = ts::TimeHistory::allocate(*factory, flow.system.dofHandler().getNumDofs() - 1, 3, true);
    EXPECT_THROW((void)ts::writeTimeHistoryPacket(flow.system, short_vector, rowIdentity(flow, *layout, cut),
                                                  planarMaterialHistoryPacketTexts), std::exception);
    const auto moved = moveCut(cut, mesh, comm, 2, .03125);
    const auto other_layout = dofs::buildPlanarMaterialP1Layout(moved, mesh, comm);
    EXPECT_THROW((void)ts::writeTimeHistoryPacket(flow.system, history, rowIdentity(flow, other_layout, cut),
                                                  planarMaterialHistoryPacketTexts), std::exception);
    EXPECT_THROW((void)ts::writeTimeHistoryPacket(flow.system, history, rowIdentity(flow, other_layout, moved),
                                                  planarMaterialHistoryPacketTexts), std::exception);
    const auto other = flow.restrictTo(moved, comm);
    EXPECT_THROW((void)ts::readTimeHistoryPacket(flow.system, *factory, rowIdentity(flow, *other, moved), words,
                                                 planarMaterialHistoryPacketTexts), std::exception);
    Flow changed_mesh(square(comm, false, 1.5), false);
    const auto wrong_cut = seedCut(changed_mesh.system.meshAccess(), comm);
    const auto wrong_layout = changed_mesh.restrictTo(wrong_cut, comm);
    EXPECT_THROW((void)ts::readTimeHistoryPacket(changed_mesh.system, *factory,
                                                 rowIdentity(changed_mesh, *wrong_layout, wrong_cut), words,
                                                 planarMaterialHistoryPacketTexts), std::exception);
    Flow renamed(square(comm), false, "replacement");
    const auto same_cut = seedCut(renamed.system.meshAccess(), comm);
    const auto same_layout = renamed.restrictTo(same_cut, comm);
    EXPECT_THROW((void)ts::readTimeHistoryPacket(renamed.system, *factory, rowIdentity(renamed, *same_layout, same_cut),
                                                 words, planarMaterialHistoryPacketTexts), std::exception);
    const auto same = flow.restrictTo(cut, comm);
    flow.system.attachment<systems::EndpointAlgebraicFields>().algebraic_fields.insert(flow.background);
    EXPECT_THROW((void)ts::readTimeHistoryPacket(flow.system, *factory, rowIdentity(flow, *same, cut), words,
                                                 planarMaterialHistoryPacketTexts), std::exception);
}

TEST(PlanarMaterialFlowHistory, PacketRejectsAnotherQuadraticBasisWithTheSamePhysicalRows)
{
    const systems::CollectiveCommunicator comm;
    // Every basis slot on a single parent has the identical incidence key
    // for the nodal and Bernstein bases. Their coefficients have different meanings.
    const auto triangle = [] {
        auto base = std::make_shared<MeshBase>();
        base->build_from_arrays(2, {0, 0, 1, 0, 0, 1}, {0, 3}, {0, 1, 2}, {{CellFamily::Triangle, 3, 1}});
        base->finalize();
        return create_mesh(std::move(base));
    };
    Flow source(triangle(), false), target(triangle(), false);
    source.system.addField({.name = "tracer",
        .space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 2, BasisType::Lagrange)});
    target.system.addField({.name = "tracer",
        .space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 2, BasisType::Bernstein)});
    const auto old = seedCut(source.system.meshAccess(), comm);
    const auto cut = seedCut(target.system.meshAccess(), comm);
    const auto from = source.restrictTo(old, comm);
    const auto to = target.restrictTo(cut, comm);
    ASSERT_EQ(source.system.dofHandler().getNumDofs(), target.system.dofHandler().getNumDofs());
    const auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    auto history = ts::TimeHistory::allocate(*factory, source.system.dofHandler().getNumDofs());
    const auto words = ts::writeTimeHistoryPacket(source.system, history, rowIdentity(source, *from, old),
                                                  planarMaterialHistoryPacketTexts);
    EXPECT_THROW((void)ts::readTimeHistoryPacket(target.system, *factory, rowIdentity(target, *to, cut), words,
                                                 planarMaterialHistoryPacketTexts),
                 std::exception);
}

TEST(PlanarMaterialFlowHistory, PacketResumesTheSameNextGeneralizedAlphaStep)
{
    const systems::CollectiveCommunicator comm;
    Flow original(comm), restarted(comm);
    const auto cut = seedCut(original.system.meshAccess(), comm);
    const auto layout = original.restrictTo(cut, comm);
    const auto& mesh = dynamic_cast<const assembly::MeshAccess&>(restarted.system.meshAccess());
    const auto geometry = systems::packPlanarMaterialCheckpoint(cut,
        dynamic_cast<const assembly::MeshAccess&>(original.system.meshAccess()), comm);
    const auto restored_cut = systems::restorePlanarMaterialCheckpoint(request(mesh, 1), mesh, geometry, comm);
    const auto receiving = restarted.restrictTo(restored_cut, comm);
    const auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    auto uninterrupted = ts::TimeHistory::allocate(*factory, original.system.dofHandler().getNumDofs(), 3);
    std::vector<Real> stage, resumed_stage;
    const auto first = step(original, *factory, uninterrupted, .125, stage);
    ASSERT_TRUE(first.success) << first.message;
    const auto words = ts::writeTimeHistoryPacket(original.system, uninterrupted, rowIdentity(original, *layout, cut),
                                                  planarMaterialHistoryPacketTexts);
    auto resumed = ts::readTimeHistoryPacket(restarted.system, *factory,
                                             rowIdentity(restarted, *receiving, restored_cut), words,
                                             planarMaterialHistoryPacketTexts);
    const auto next = step(original, *factory, uninterrupted, .25, stage);
    ASSERT_TRUE(next.success) << next.message;
    const auto repeated = step(restarted, *factory, resumed, .25, resumed_stage);
    ASSERT_TRUE(repeated.success) << repeated.message;
    EXPECT_EQ(resumed_stage, stage);
    EXPECT_EQ(resumed.stepIndex(), 2);
    EXPECT_EQ(resumed.time(), .375);
    EXPECT_EQ(ts::writeTimeHistoryPacket(restarted.system, resumed, rowIdentity(restarted, *receiving, restored_cut),
                                         planarMaterialHistoryPacketTexts),
              ts::writeTimeHistoryPacket(original.system, uninterrupted, rowIdentity(original, *layout, cut),
                                         planarMaterialHistoryPacketTexts));
}

#if FE_HAS_MPI && defined(FE_HAS_FSILS)
std::unique_ptr<backends::BackendFactory> distributedFactory(
    const Flow& flow, const systems::CollectiveCommunicator& comm)
{
    backends::BackendFactory::CreateOptions options;
    options.dof_permutation = flow.system.dofPermutation();
    options.mpi_comm = comm.native();
    auto factory = backends::BackendFactory::create(backends::BackendKind::FSILS, options);
    const auto* sparsity = flow.system.distributedSparsityIfAvailable("flow");
    if (!sparsity)
        throw std::runtime_error("test requires distributed sparsity");
    (void)factory->createMatrix(*sparsity);
    return factory;
}

TEST(PlanarMaterialFlowHistoryMPI, PacketRestoresAfterTheWetParentChangesOwner)
{
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) GTEST_SKIP() << "two cell owners";
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2) GTEST_SKIP() << "two cell owners";
    Flow source(comm), target(square(comm, true), false);
    const auto& mesh = dynamic_cast<const assembly::MeshAccess&>(source.system.meshAccess());
    const auto& target_mesh = dynamic_cast<const assembly::MeshAccess&>(target.system.meshAccess());
    const auto cut = seedCut(mesh, comm);
    const auto from = source.restrictTo(cut, comm);
    const auto geometry = systems::packPlanarMaterialCheckpoint(cut, mesh, comm);
    const auto restored_cut = systems::restorePlanarMaterialCheckpoint(request(target_mesh, 1), target_mesh, geometry, comm);
    const auto to = target.restrictTo(restored_cut, comm, dofs::DofNumberingStrategy::Interleaved);
    ASSERT_EQ(from->numRows(), 6);
    ASSERT_EQ(to->numRows(), 6);
    EXPECT_NE(from->owner(0), to->owner(0));
    const auto factory = distributedFactory(source, comm);
    const auto receiving = distributedFactory(target, comm);
    auto history = ts::TimeHistory::allocate(*factory, source.system.dofHandler().getNumDofs(), 3, true);
    seedPacket(source, *from, history, comm);
    const auto words = ts::writeTimeHistoryPacket(source.system, history, rowIdentity(source, *from, cut),
                                                  planarMaterialHistoryPacketTexts);
    auto result = ts::readTimeHistoryPacket(target.system, *receiving, rowIdentity(target, *to, restored_cut), words,
                                            planarMaterialHistoryPacketTexts);
    checkPacket(target, *to, result, true, comm);
    EXPECT_EQ(ts::writeTimeHistoryPacket(target.system, result, rowIdentity(target, *to, restored_cut),
                                         planarMaterialHistoryPacketTexts), words);

    if (comm.rank() == 0) history.setTime(2.0);
    EXPECT_THROW((void)ts::writeTimeHistoryPacket(source.system, history, rowIdentity(source, *from, cut),
                                                  planarMaterialHistoryPacketTexts), std::exception);
    history.setTime(1.75);
    auto shallow = ts::TimeHistory::allocate(*factory, source.system.dofHandler().getNumDofs(), 1);
    EXPECT_THROW((void)ts::writeTimeHistoryPacket(source.system, comm.rank() == 0 ? history : shallow,
                                                  rowIdentity(source, *from, cut), planarMaterialHistoryPacketTexts),
                 std::exception);
    auto mixed = words;
    if (comm.rank() == 0) mixed.pop_back();
    EXPECT_THROW((void)ts::readTimeHistoryPacket(target.system, *receiving, rowIdentity(target, *to, restored_cut),
                                                 mixed, planarMaterialHistoryPacketTexts), std::exception);
    history.setTime(2.0);
    const auto later = ts::writeTimeHistoryPacket(source.system, history, rowIdentity(source, *from, cut),
                                                  planarMaterialHistoryPacketTexts);
    EXPECT_THROW((void)ts::readTimeHistoryPacket(target.system, *receiving, rowIdentity(target, *to, restored_cut),
                                                 comm.rank() == 0 ? later : words, planarMaterialHistoryPacketTexts),
                 std::exception);
    const auto serial_factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    EXPECT_THROW((void)ts::readTimeHistoryPacket(target.system, comm.rank() == 0 ? *serial_factory : *receiving,
                                                 rowIdentity(target, *to, restored_cut), words,
                                                 planarMaterialHistoryPacketTexts), std::exception);
    const Layout unbound;
    EXPECT_THROW((void)ts::readTimeHistoryPacket(target.system, *receiving,
                                                 rowIdentity(target, comm.rank() == 0 ? unbound : *to, restored_cut),
                                                 words, planarMaterialHistoryPacketTexts), std::exception);
}

template<class Check>
void withRepartitionedPacket(Check check)
{
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) GTEST_SKIP() << "two receiving ranks";
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD), one(MPI_COMM_SELF);
    if (comm.size() != 2) GTEST_SKIP() << "two receiving ranks";
    // Each rank can build the identical one-rank source packet independently.
    Flow source(one);
    const auto& source_mesh = dynamic_cast<const assembly::MeshAccess&>(source.system.meshAccess());
    const auto initial = seedCut(source_mesh, one);
    const auto from = source.restrictTo(initial, one);
    const auto eigen = backends::BackendFactory::create(backends::BackendKind::Eigen);
    auto saved = ts::TimeHistory::allocate(*eigen, source.system.dofHandler().getNumDofs(), 3, true);
    seedPacket(source, *from, saved, one);
    const auto words = ts::writeTimeHistoryPacket(source.system, saved, rowIdentity(source, *from, initial),
                                                  planarMaterialHistoryPacketTexts);
    const auto geometry = systems::packPlanarMaterialCheckpoint(initial, source_mesh, one);

    Flow target(comm);
    const auto& mesh = dynamic_cast<const assembly::MeshAccess&>(target.system.meshAccess());
    const auto cut = systems::restorePlanarMaterialCheckpoint(request(mesh, 1), mesh, geometry, comm);
    const auto layout = target.restrictTo(cut, comm, dofs::DofNumberingStrategy::Interleaved);
    check(target, layout, cut, words, comm);
}

void checkUnpreparedPacketReceiver(bool all_unprepared)
{
    withRepartitionedPacket([&](auto& target, const auto& layout, const auto& cut, const auto& words, const auto& comm) {
        const auto ready = distributedFactory(target, comm);
        backends::BackendFactory::CreateOptions options;
        options.dof_permutation = target.system.dofPermutation();
        options.mpi_comm = comm.native();
        const auto fresh = backends::BackendFactory::create(backends::BackendKind::FSILS, options);
        const auto& receiver = all_unprepared || comm.rank() == 0 ? *fresh : *ready;
        EXPECT_THROW((void)ts::readTimeHistoryPacket(target.system, receiver, rowIdentity(target, *layout, cut), words,
                                                     planarMaterialHistoryPacketTexts),
                     std::exception);
        auto restored = ts::readTimeHistoryPacket(target.system, *ready, rowIdentity(target, *layout, cut), words,
                                                  planarMaterialHistoryPacketTexts);
        checkPacket(target, *layout, restored, true, comm);
        if (all_unprepared) {
            // A legitimate backend can put every FE row on rank zero. Rank one
            // still participates with its initialized matrix and empty ownership.
            const GlobalIndex n = restored.u().size();
            const GlobalIndex begin = comm.rank() == 0 ? 0 : n;
            const GlobalIndex count = n - begin;
            sparsity::DistributedSparsityPattern diagonal(begin, count, begin, count, n, n);
            diagonal.setDofIndexing(sparsity::DistributedSparsityPattern::DofIndexing::NodalInterleaved);
            for (GlobalIndex row = begin; row < n; ++row)
                diagonal.addEntry(row, row);
            diagonal.finalize();
            options.dof_permutation.reset();
            const auto sparse = backends::BackendFactory::create(backends::BackendKind::FSILS, options);
            (void)sparse->createMatrix(diagonal);
            auto sparse_history = ts::readTimeHistoryPacket(target.system, *sparse, rowIdentity(target, *layout, cut),
                                                            words, planarMaterialHistoryPacketTexts);
            EXPECT_EQ(sparse_history.u().ownedGlobalRows().size(), static_cast<std::size_t>(count));
            checkPacket(target, *layout, sparse_history, true, comm);
        }
    });
}

TEST(PlanarMaterialFlowHistoryMPI, PacketRejectsAnUnpreparedReceiverOnOneRank)
{
    checkUnpreparedPacketReceiver(false);
}

TEST(PlanarMaterialFlowHistoryMPI, PacketRejectsUnpreparedReceiversOnEveryRank)
{
    checkUnpreparedPacketReceiver(true);
}

class ForwardedVectorFactory final : public OpaqueVectorFactory, public backends::VectorAllocationDelegate {
public:
    ForwardedVectorFactory(const BackendFactory& ordinary, const BackendFactory& collective)
        : OpaqueVectorFactory(ordinary, ordinary.backendKind()), allocator(&collective) {}
    const BackendFactory& vectorAllocationFactory() const noexcept override { return *allocator; }
    const BackendFactory* allocator;
};

TEST(PlanarMaterialFlowHistoryMPI, RejectsOpaqueDistributedFactoriesBeforeAllocation)
{
    withRepartitionedPacket([&](auto& target, const auto& layout, const auto& cut, const auto& words, const auto& comm) {
        const auto native = distributedFactory(target, comm);
        for (const auto kind : {backends::BackendKind::FSILS, backends::BackendKind::Eigen}) {
            const OpaqueVectorFactory opaque(*native, kind);
            const backends::BackendFactory& wrapper = opaque;
            for (bool both : {false, true}) {
                const auto& supplied = both || comm.rank() == 0 ? wrapper : *native;
                EXPECT_THROW((void)ts::readTimeHistoryPacket(target.system, supplied, rowIdentity(target, *layout, cut),
                                                             words, planarMaterialHistoryPacketTexts), std::exception);
                EXPECT_EQ(opaque.allocations, 0);
            }
        }
        ForwardedVectorFactory cycle(*native, *native);
        cycle.allocator = &cycle;
        const backends::BackendFactory& cyclic = cycle;
        const auto& supplied = comm.rank() == 0 ? cyclic : *native;
        EXPECT_THROW((void)ts::readTimeHistoryPacket(target.system, supplied, rowIdentity(target, *layout, cut), words,
                                                     planarMaterialHistoryPacketTexts),
                     std::exception);
        EXPECT_EQ(cycle.allocations, 0);
        auto restored = ts::readTimeHistoryPacket(target.system, *native, rowIdentity(target, *layout, cut), words,
                                                  planarMaterialHistoryPacketTexts);
        checkPacket(target, *layout, restored, true, comm);
    });
}

enum class HaloMismatch { Rows, Neighbor, Context, Permutation };

void checkPreparedPacketReceiver(HaloMismatch mismatch)
{
    withRepartitionedPacket([&](auto& target, const auto& layout, const auto& cut, const auto& words, const auto& comm) {
        const GlobalIndex n = target.system.dofHandler().getNumDofs();
        const GlobalIndex begin = comm.rank() == 0 ? 0 : n / 2;
        const GlobalIndex end = comm.rank() == 0 ? n / 2 : n;
        const GlobalIndex remote = comm.rank() == 0 ? n / 2 : 0;
        MPI_Comm first, second, local_only = MPI_COMM_NULL;
        // Native handles and allocation histories are local to each process.
        if (comm.rank() == 1) MPI_Comm_dup(MPI_COMM_SELF, &local_only);
        MPI_Comm_dup(comm.native(), &first);
        MPI_Comm_dup(comm.native(), &second);
        const auto factory = [&](MPI_Comm context, int offset, bool permuted) {
            sparsity::DistributedSparsityPattern pattern(begin, end - begin, begin, end - begin, n, n);
            pattern.setDofIndexing(sparsity::DistributedSparsityPattern::DofIndexing::NodalInterleaved);
            for (auto row = begin; row < end; ++row)
                pattern.addEntry(row, row);
            if (offset >= 0) pattern.addEntry(begin, remote + offset);
            pattern.finalize();
            if (offset >= 0) pattern.setGhostRows({remote + offset}, {0, 1}, {remote + offset});
            backends::BackendFactory::CreateOptions options;
            options.mpi_comm = context;
            if (permuted) {
                auto map = std::make_shared<backends::DofPermutation>();
                for (GlobalIndex row = 0; row < n; ++row) map->forward.push_back(row);
                std::swap(map->forward[0], map->forward[1]);
                std::swap(map->forward[n / 2], map->forward[n / 2 + 1]);
                map->inverse = map->forward;
                options.dof_permutation = map;
            }
            auto result = backends::BackendFactory::create(backends::BackendKind::FSILS, options);
            (void)result->createMatrix(pattern);
            return result;
        };
        const auto check = [&](const auto& backend, int ghost_offset) {
            auto restored = ts::readTimeHistoryPacket(target.system, backend, rowIdentity(target, *layout, cut), words,
                                                      planarMaterialHistoryPacketTexts);
            checkPacket(target, *layout, restored, true, comm);
            const auto slots = packetSlots(restored);
            for (std::size_t i = 0; i < slots.size(); ++i) {
                const auto expected = packetValues(target, *layout, i, comm);
                if (ghost_offset >= 0) {
                    const auto view = slots[i]->createGhostedReadView();
                    const auto row = remote + ghost_offset;
                    EXPECT_EQ(std::bit_cast<std::uint64_t>(view->getVectorEntry(row)), std::bit_cast<std::uint64_t>(expected[row]));
                }
            }
        };
        {
            const auto a = factory(first, 0, false);
            const int offset = mismatch == HaloMismatch::Rows ? 1 : (mismatch == HaloMismatch::Neighbor ? -1 : 0);
            const bool permuted = mismatch == HaloMismatch::Permutation;
            const auto b = factory(mismatch == HaloMismatch::Context ? second : first, offset, permuted);
            const auto& mixed = comm.rank() == 0 ? *a : *b;
            EXPECT_THROW((void)ts::readTimeHistoryPacket(target.system, mixed, rowIdentity(target, *layout, cut), words,
                                                         planarMaterialHistoryPacketTexts),
                         std::exception);
            const ForwardedVectorFactory forwarded(mixed, mixed);
            const backends::BackendFactory& wrapper = forwarded;
            for (bool both : {false, true}) {
                const auto& candidate = both || comm.rank() == 0 ? wrapper : mixed;
                EXPECT_THROW((void)ts::readTimeHistoryPacket(target.system, candidate,
                                                             rowIdentity(target, *layout, cut), words,
                                                             planarMaterialHistoryPacketTexts), std::exception);
            }
            // The ordinary wrapper allocation can differ from the allocator it
            // explicitly delegates for collective use. All slots must use the latter.
            const ForwardedVectorFactory accepted(mixed, *a), nested(mixed, accepted);
            const backends::BackendFactory& forwarded_twice = nested;
            check(accepted, 0);
            check(comm.rank() == 0 ? forwarded_twice : *a, 0);
            EXPECT_EQ(forwarded.allocations, 0);
            EXPECT_EQ(accepted.allocations, 0);
            EXPECT_EQ(nested.allocations, 0);
            check(*a, 0);
            check(*b, permuted ? 1 : offset);
            const auto same = factory(first, 0, false);
            check(comm.rank() == 0 ? *a : *same, 0);
        }
        MPI_Comm_free(&first);
        MPI_Comm_free(&second);
        if (local_only != MPI_COMM_NULL) MPI_Comm_free(&local_only);
    });
}

TEST(PlanarMaterialFlowHistoryMPI, RejectsMismatchedGhostRows)
{
    checkPreparedPacketReceiver(HaloMismatch::Rows);
}

TEST(PlanarMaterialFlowHistoryMPI, RejectsAnUnmatchedGhostNeighbor)
{
    checkPreparedPacketReceiver(HaloMismatch::Neighbor);
}

TEST(PlanarMaterialFlowHistoryMPI, RejectsMismatchedGhostContexts)
{
    checkPreparedPacketReceiver(HaloMismatch::Context);
}

TEST(PlanarMaterialFlowHistoryMPI, RejectsMismatchedPublicGhostRowPermutations)
{
    checkPreparedPacketReceiver(HaloMismatch::Permutation);
}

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

    const auto initial_factory = distributedFactory(flow, comm);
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
    EXPECT_THROW((void)capture(flow, initial, source, old),
                 std::exception);
    initial.setPrevDt(.125);
    auto endpoint = read(initial.uPrev(), comm);
    auto bad = endpoint;
    if (parent == 0)
        bad.at(flow.row(flow.u, 0, 0)) = std::numeric_limits<Real>::quiet_NaN();
    assign(initial.uPrev(), bad, comm);
    EXPECT_THROW((void)capture(flow, initial, source, old),
                 std::exception);
    assign(initial.uPrev(), endpoint, comm);
    const auto saved = capture(flow, initial, source, old);

    const auto target = flow.restrictTo(arrive, comm);
    const auto factory = distributedFactory(flow, comm);
    ASSERT_EQ(target->numRows(), 6);
    const bool incoming = std::any_of(arrive.overlaps.begin(), arrive.overlaps.end(), [&](const auto& o) {
        return parent == 1 && o.source_parent_global_id == 0;
    });
    EXPECT_TRUE(systems::collectiveAnyTrue(incoming, comm));
    EXPECT_THROW((void)restorePlanarMaterialHistory(
        saved, source, *target, arrive, flow.system, *factory, 3,
        [parent](GlobalIndex, std::uint64_t, const Point&) { return parent == 1 ? -1. : 1.; }),
        std::exception);
    auto result = restorePlanarMaterialHistory(saved, source, *target, arrive, flow.system, *factory, 3);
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
TEST(PlanarMaterialFlowHistoryMPI, RejectsMixedCapturesBeforeRestoringOnADryRank)
{
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized)
        GTEST_SKIP() << "run with two MPI ranks";
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two cell owners";
    Flow flow(comm);
    flow.setup(dofs::DofNumberingStrategy::Block);
    const auto& mesh = flow.system.meshAccess();
    const auto old = seedCut(mesh, comm);
    const auto source = dofs::buildPlanarMaterialP1Layout(old, mesh, comm);
    const auto still = moveCut(old, mesh, comm, 2, 0);
    const bool dry = still.overlaps.empty();
    ASSERT_EQ(systems::collectiveSumSize(dry, comm), 1u);
    const auto another_epoch = moveCut(old, mesh, comm, 3, 0);
    const auto other_layout = dofs::buildPlanarMaterialP1Layout(another_epoch, mesh, comm);
    const auto initializer = distributedFactory(flow, comm);
    const auto n = flow.system.dofHandler().getNumDofs();
    auto native = ts::TimeHistory::allocate(*initializer, n, 2, true);
    seedNodal(flow, native, comm);
    native.setTime(.125);
    native.setPrevDt(.125);
    native.setStepIndex(1);

    // In one rank's history the rate payload has a foreign vector size.
    const auto eigen = backends::BackendFactory::create(backends::BackendKind::Eigen);
    auto foreign = ts::TimeHistory::allocate(*eigen, n - 1, 2, true);
    auto rates = foreign.snapshotRateState(*eigen);
    if (dry)
        native.restoreRateState(rates);
    try {
        (void)capture(flow, native, source, old);
        ADD_FAILURE() << "invalid vector sizes were accepted";
    } catch (const std::exception& error) {
        EXPECT_NE(std::string_view(error.what()).find("flow history vector sizes"), std::string_view::npos)
            << error.what();
    }
    if (dry)
        native.restoreRateState(rates);

    const auto base = capture(flow, native, source, old);
    const auto different_epoch = capture(flow, native, other_layout, another_epoch);
    native.setTime(.25);
    native.setPrevDt(.25);
    const auto clock = capture(flow, native, source, old);
    native.setTime(.125);
    native.setPrevDt(.125);
    const auto prior = read(native.uPrev2(), comm);
    auto altered = prior;
    altered.at(flow.system.fieldDofOffset(flow.background)) += 19;
    assign(native.uPrev2(), altered, comm);
    const auto background = capture(flow, native, source, old);
    assign(native.uPrev2(), prior, comm);
    auto deeper = ts::TimeHistory::allocate(*initializer, n, 3, true);
    seedNodal(flow, deeper, comm);
    deeper.setTime(.125);
    deeper.setPrevDt(.125);
    deeper.setStepIndex(1);
    const auto depth = capture(flow, deeper, source, old);
    auto without_rates = ts::TimeHistory::allocate(*initializer, n, 2);
    seedNodal(flow, without_rates, comm);
    without_rates.setTime(.125);
    without_rates.setPrevDt(.125);
    without_rates.setStepIndex(1);
    const auto rate_absent = capture(flow, without_rates, source, old);

    const auto target = flow.restrictTo(still, comm);
    const auto factory = distributedFactory(flow, comm);
    auto prior_receiving = restorePlanarMaterialHistory(base, source, *target, still, flow.system, *factory, 3);
    const auto values = read(prior_receiving.uPrev(), comm);
    const auto rejects = [&](const systems::PlanarMaterialSlotSnapshot& alternative) {
        try {
            (void)restorePlanarMaterialHistory(dry ? alternative : base, source, *target, still, flow.system, *factory, 3);
            return false;
        } catch (const std::exception&) {
            return true;
        }
    };
    const bool rejects_clock = rejects(clock);
    const bool rejects_background = rejects(background);
    EXPECT_TRUE(rejects_clock);
    EXPECT_TRUE(rejects_background);
    // The first two checks complete even on the old implementation. Do
    // not enter its unequal assignment schedules when running the red test.
    if (systems::collectiveAnyTrue(!rejects_clock || !rejects_background, comm))
        return;
    EXPECT_TRUE(rejects(depth));
    EXPECT_TRUE(rejects(rate_absent));
    EXPECT_THROW((void)restorePlanarMaterialHistory(
        base, dry ? other_layout : source, *target, still, flow.system, *factory, 3), std::exception);
    EXPECT_THROW((void)restorePlanarMaterialHistory(
        dry ? different_epoch : base, dry ? other_layout : source,
        *target, still, flow.system, *factory, 3), std::exception);
    EXPECT_EQ(read(prior_receiving.uPrev(), comm), values);
    EXPECT_DOUBLE_EQ(prior_receiving.dtPrev(), .125);
    auto again = restorePlanarMaterialHistory(base, source, *target, still, flow.system, *factory, 3);
    EXPECT_EQ(read(again.uPrev(), comm), values);
}

#endif

} // namespace
} // namespace svmp::Physics::formulations::navier_stokes::free_surface
#endif
