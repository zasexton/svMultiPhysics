/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>
#include <algorithm>

#if SVMP_FE_WITH_MESH && FE_HAS_EIGEN
#include "Physics/Formulations/NavierStokes/FreeSurface/PlanarMaterialFlowStage.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "FE/Assembly/CutFieldDofMaps.h"
#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Dofs/PlanarMaterialP1Layout.h"
#include "FE/Forms/Vocabulary.h"
#include "FE/LevelSet/LevelSetGeometryService.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/TimeIntegrator.h"
#include "FE/Systems/PlanarMaterialTransport.h"
#include "FE/TimeStepping/TimeLoop.h"
#include "Mesh/Mesh.h"

namespace svmp::Physics::test {
namespace {
namespace ns = formulations::navier_stokes;
namespace ts = FE::timestepping;

void checkNativeNewton(const FE::systems::CollectiveCommunicator& comm)
{
    constexpr double dt = .0125, applied_pressure = 1.75;
    const CellShape tri{CellFamily::Triangle, 3, 1};
    const std::vector<FE::Real> coordinates{0, 0, 1, 0, 0, 1, 1, 1};
    const std::vector<index_t> vertices{0, 1, 2, 1, 3, 2};
    std::shared_ptr<Mesh> mesh;
#if FE_HAS_MPI
    if (comm.isParallel()) {
        mesh = std::make_shared<Mesh>(MeshComm(comm.native()));
        mesh->build_from_arrays_global_and_partition(2, coordinates, {0, 3, 6}, vertices,
            {tri, tri}, PartitionHint::Cells, 1, {{"partition_method", "block"}});
    } else
#endif
    {
        auto base = std::make_shared<MeshBase>();
        base->build_from_arrays(2, coordinates, {0, 3, 6}, vertices, {tri, tri});
        base->finalize();
        mesh = create_mesh(base);
    }
    constexpr int vertical_wall = 7;
    for (index_t face = 0; face < static_cast<index_t>(mesh->n_faces()); ++face) {
        const auto [vertices, n] = mesh->face_vertices_span(face);
        if (n == 2 && mesh->get_vertex_coords(vertices[0])[0] == 0. &&
                      mesh->get_vertex_coords(vertices[1])[0] == 0.)
            mesh->set_boundary_label(face, vertical_wall);
    }
    FE::systems::FESystem system(mesh);
    const auto scalar = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
    const auto vector = std::make_shared<FE::spaces::ProductSpace>(scalar, 2);
    const auto phi = system.addField({.name="phi", .space=scalar, .source_kind=FE::systems::FieldSourceKind::PrescribedData});
    constexpr int marker = 27891;
    auto geometry = FE::level_set::cutGeometry(system, *mesh, {.level_set_field_name="phi",
            .domain_id="drops", .interface_marker=marker});
    (void)geometry.side(FE::forms::CutVolumeSide::Negative);
    ns::IncompressibleNavierStokesVMSOptions physics;
    physics.velocity_dirichlet.push_back({.boundary_marker=vertical_wall, .active_components={true,false,false}});
    physics.density = 1.1;
    physics.viscosity = .02;
    // A rigid rotation has zero viscous stress. With w equal to each
    // drop's translation, its relative convection is the centripetal
    // acceleration plus the rotation of the imposed velocity increment.
    constexpr double omega = .5, ax = .2, ay = -.1;
    const auto x = FE::forms::FormExpr::coordinate();
    physics.has_body_force_spacetime = true;
    physics.body_force_spacetime = {
        ax - omega * ay * dt - omega * omega * (FE::forms::component(x, 0) - .25),
        ay + omega * ax * dt - omega * omega * (FE::forms::component(x, 1) - .2), 0.};
    physics.jit_policy.enable = false;
    physics.jit_policy.enable_was_explicitly_set = true;
    ns::FreeSurfaceBoundary free_surface;
    free_surface.implementation = ns::FreeSurfaceImplementation::UnfittedLevelSet;
    free_surface.interface_marker = marker;
    free_surface.level_set_field_name = "phi";
    free_surface.generated_interface_domain_id = "drops";
    free_surface.active_domain = ns::FreeSurfaceActiveDomain::LevelSetNegative;
    free_surface.external_pressure = applied_pressure;
    free_surface.cut_cell_stabilization.enabled = true;
    free_surface.carry_material_interface = true;
    physics.free_surface.push_back(free_surface);
    ns::IncompressibleNavierStokesVMSModule(vector, scalar, physics).registerOn(system);
    system.setup();
    std::vector<FE::Real> phi_vertices(mesh->n_vertices());
    for (std::size_t i = 0; i < phi_vertices.size(); ++i) {
        const auto x = mesh->get_vertex_coords(static_cast<index_t>(i));
        phi_vertices[i] = x[0] + x[1] - .2;
    }
    std::vector<FE::Real> phi_coefficients(system.fieldDofHandler(phi).getNumDofs());
    (void)system.projectMeshVertexValuesToFieldCoefficients(phi, phi_vertices, 1, phi_coefficients);
    system.setPrescribedFieldCoefficients(phi, phi_coefficients);
    (void)geometry.refresh();
    auto request = system.cutIntegrationContext()->levelSetGeometrySnapshots().front()->interfaceDomain().request();
    ++request.source.value_revision;
    std::array<FE::interfaces::PlanarMaterialTriangle, 2> drops;
    for (std::size_t k = 0; k < drops.size(); ++k) {
        auto& t = drops[k];
        t.source_parent_global_id = 0;
        t.source_region = 1 + k;
        const double x = k == 0 ? .05 : .5;
        const double y = k == 0 ? .05 : .3;
        t.source_coordinates = t.departure = {{{x,y,0}, {x+.2,y,0}, {x,y+.2,0}}};
        t.arrival = t.departure;
        for (auto& point : t.arrival) point[0] += k * dt;
        t.interface_edges = {10 + 3*k, 11 + 3*k, 12 + 3*k};
    }
    bool owns_source = false;
    system.meshAccess().forEachOwnedCell([&](FE::GlobalIndex cell) {
        owns_source |= system.meshAccess().getCellGlobalId(cell) == 0;
    });
    const auto owned_drops = std::span(drops).first(owns_source ? drops.size() : 0);
    const auto cut = std::make_shared<FE::interfaces::PlanarMaterialCut>(
        FE::systems::buildDistributedPlanarMaterialCut(request, system.meshAccess(), owned_drops, comm));
    geometry.service()->setMaterialSource("drops", cut);
    (void)geometry.refresh();
    auto background = std::make_shared<FE::dofs::DofMap>(system.meshAccess().numCells(), 0, 0);
    for (FE::GlobalIndex cell = 0; cell < system.meshAccess().numCells(); ++cell)
        background->setCellDofs(cell, std::span<const FE::GlobalIndex>{});
    background->finalize();
    auto other_fields = std::make_shared<FE::assembly::CutFieldDofMaps>();
    other_fields->addField(background, {});
    auto frozen = std::make_shared<FE::assembly::CutIntegrationContext>(*system.cutIntegrationContext());
    frozen->setFieldDofMaps(other_fields);
    system.setCutIntegrationContext(frozen);
    auto stage = ns::free_surface::preparePlanarMaterialFlowStage(system, *cut, dt, dt);
    EXPECT_TRUE(stage.context->fieldDofMaps()->contains(background.get()));
    system.setCutIntegrationContext(stage.context);
    stage = ns::free_surface::preparePlanarMaterialFlowStage(system, *cut, dt, dt);
    EXPECT_TRUE(stage.context->fieldDofMaps()->contains(background.get()));
    system.setCutIntegrationContext(stage.context);
    system.setup();
    ASSERT_EQ(stage.layout->numRows(), 7);
    ASSERT_EQ(system.constraints().numConstraints(), 0u);
    const auto u = system.findFieldByName("u"), p = system.findFieldByName("p");
    const auto u_field = system.fieldMap().getFieldIndex(system.fieldRecord(u).name);
    const auto p_field = system.fieldMap().getFieldIndex(system.fieldRecord(p).name);
    const auto u_row = [&](FE::GlobalIndex row, int axis) {
        return system.fieldMap().componentToGlobal(u_field, axis, row);
    };
    const auto p_row = [&](FE::GlobalIndex row) {
        return system.fieldMap().componentToGlobal(p_field, 0, row);
    };
    auto kind = FE::backends::BackendKind::Eigen;
    FE::backends::BackendFactory::CreateOptions backend_options;
    FE::backends::SolverOptions lin;
    lin.method = FE::backends::SolverMethod::Direct;
#if FE_HAS_MPI && defined(FE_HAS_FSILS)
    if (comm.isParallel()) {
        kind = FE::backends::BackendKind::FSILS;
        backend_options.mpi_comm = comm.native();
        backend_options.dof_permutation = system.dofPermutation();
        lin.method = FE::backends::SolverMethod::GMRES;
        lin.preconditioner = FE::backends::PreconditionerType::RowColumnScaling;
        lin.rel_tol = 1.e-12;
        lin.krylov_dim = 30;
    }
#endif
    const auto factory = FE::backends::BackendFactory::create(kind, backend_options);
    if (comm.isParallel()) {
        const auto* pattern = system.distributedSparsityIfAvailable("equations");
        ASSERT_NE(pattern, nullptr);
        (void)factory->createMatrix(*pattern);
    }
    auto linear = factory->createLinearSolver(lin);
    auto history = ts::TimeHistory::allocate(*factory, system.dofHandler().getNumDofs());
    // The two components share background vertices. Recover which rows
    // belong to the translating component by its material provenance.
    std::vector<std::size_t> translating;
    for (const auto& piece : cut->overlaps) {
        if (piece.source_region == 2) {
            const auto& rows = stage.layout->volumeRows(
                system.meshAccess().getCellGlobalId(piece.target_parent), piece.target_region);
            translating.insert(translating.end(), rows.begin(), rows.end());
        }
    }
    translating = FE::systems::collectiveIndexUnion(std::move(translating), stage.layout->numRows(),
                                                     comm, "translating droplet support");
    ASSERT_EQ(translating.size(), 4u);
    std::vector<FE::Real> initial(system.dofHandler().getNumDofs(), 0.);
    for (FE::GlobalIndex row = 0; row < stage.layout->numRows(); ++row) {
        const auto vertex = stage.layout->key(row).vertex_global_id;
        const auto translating_speed = std::binary_search(translating.begin(), translating.end(), row) ? 1. : 0.;
        initial.at(u_row(row, 0)) = translating_speed - omega * (coordinates.at(2 * vertex + 1) - .2);
        initial.at(u_row(row, 1)) = omega * (coordinates.at(2 * vertex) - .25);
    }
    FE::systems::assignFeOrderedVectorCollectively(history.u(), initial, comm);
    for (int k = 1; k <= history.historyDepth(); ++k) history.uPrevK(k).copyFrom(history.u());
    history.primeDtHistory(dt);
    auto integrator = std::make_shared<FE::systems::BackwardDifferenceIntegrator>();
    FE::systems::TransientSystem transient(system, integrator);
    ts::TimeLoopOptions options;
    options.dt = options.t_end = dt;
    options.max_steps = 1;
    options.newton.abs_tolerance = 1.e-12;
    options.newton.rel_tolerance = 1.e-11;
    options.newton.residual_op = options.newton.jacobian_op = "equations";
    const auto report = ts::TimeLoop(options).run(transient, *factory, *linear, history);
    ASSERT_TRUE(report.success) << report.message;
    ASSERT_EQ(report.steps_taken, 1);
    const auto endpoint = FE::systems::captureFeOrderedVectorCollectively(history.uPrev(), comm);
    for (FE::GlobalIndex row = 0; row < stage.layout->numRows(); ++row) {
        EXPECT_NEAR(endpoint.at(u_row(row, 0)), initial.at(u_row(row, 0)) + ax*dt, 1.e-9);
        EXPECT_NEAR(endpoint.at(u_row(row, 1)), initial.at(u_row(row, 1)) + ay*dt, 1.e-9);
        EXPECT_NEAR(endpoint.at(p_row(row)), applied_pressure, 1.e-9);
    }

    auto transaction = geometry.service()->beginTransaction();
    const auto next = geometry.service()->stageMaterialDisplacement(
        *cut, [](const auto&) { return FE::interfaces::PlanarTriangleCoordinates{}; });
    (void)geometry.refresh();
    const auto rebound = ns::free_surface::preparePlanarMaterialFlowStage(system, *next, dt, dt);
    system.setCutIntegrationContext(rebound.context);
    EXPECT_TRUE(system.rebindCutFieldLayout());
    EXPECT_EQ(rebound.layout->numRows(), stage.layout->numRows());
    transaction->rollback();
    EXPECT_EQ(system.cutIntegrationContext(), stage.context.get());
    EXPECT_TRUE(system.cutIntegrationContext()->fieldDofMaps()->contains(background.get()));
    EXPECT_FALSE(system.rebindCutFieldLayout());
}

TEST(PlanarMaterialFlow, NativeNewtonSolvesVelocityAndAbsolutePressureInTwoIndependentDrops)
{
    checkNativeNewton({});
}

TEST(PlanarMaterialFlow, RejectsUnboundRegionalBoundaryDataBeforeRegisteringFields)
{
    const CellShape tri{CellFamily::Triangle, 3, 1};
    auto base = std::make_shared<MeshBase>();
    base->build_from_arrays(2, {0., 0., 1., 0., 0., 1.}, {0, 3}, {0, 1, 2}, {tri});
    base->finalize();
    const auto mesh = create_mesh(base);
    const auto scalar = std::make_shared<FE::spaces::H1Space>(FE::ElementType::Triangle3, 1);
    const auto vector = std::make_shared<FE::spaces::ProductSpace>(scalar, 2);
    for (const std::string reason : {"weak velocity", "node pressure", "one carried liquid"}) {
        SCOPED_TRACE(reason);
        FE::systems::FESystem system(mesh);
        system.addField({.name="phi", .space=scalar, .source_kind=FE::systems::FieldSourceKind::PrescribedData});
        ns::IncompressibleNavierStokesVMSOptions options;
        ns::FreeSurfaceBoundary bc;
        bc.implementation = ns::FreeSurfaceImplementation::UnfittedLevelSet;
        bc.interface_marker = 27891;
        bc.level_set_field_name = "phi";
        bc.generated_interface_domain_id = "drops";
        bc.active_domain = ns::FreeSurfaceActiveDomain::LevelSetNegative;
        bc.carry_material_interface = true;
        options.free_surface.push_back(bc);
        if (reason == "weak velocity")
            options.velocity_dirichlet_weak.push_back({.boundary_marker=7});
        else if (reason == "node pressure")
            options.node_pressure_constraints.values.push_back({.node_id=0});
        else
            system.attachment<ns::free_surface::PlanarMaterialFlowDomain>().domain_id = "first";
        const auto manifest = system.constraintManifestLines();
        const ns::IncompressibleNavierStokesVMSModule module(vector, scalar, options);
        try {
            module.registerOn(system);
            ADD_FAILURE() << "accepted " << reason;
        } catch (const std::invalid_argument& error) {
            EXPECT_NE(std::string(error.what()).find(reason), std::string::npos) << error.what();
        }
        EXPECT_EQ(system.findFieldByName(options.velocity_field_name), FE::INVALID_FIELD_ID);
        EXPECT_EQ(system.findFieldByName(options.pressure_field_name), FE::INVALID_FIELD_ID);
        EXPECT_EQ(system.constraintManifestLines(), manifest);
        if (reason == "one carried liquid")
            EXPECT_EQ(system.findAttachment<ns::free_surface::PlanarMaterialFlowDomain>()->domain_id, "first");
    }
}

#if FE_HAS_MPI && defined(FE_HAS_FSILS)
TEST(PlanarMaterialFlowMPI, NativeNewtonSolvesAcrossTwoWetCellOwners)
{
    const FE::systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "requires two cell owners";
    checkNativeNewton(comm);
}
#endif
} // namespace
} // namespace svmp::Physics::test
#endif
