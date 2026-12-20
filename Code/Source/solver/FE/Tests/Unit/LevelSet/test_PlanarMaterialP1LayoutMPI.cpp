/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#if SVMP_FE_WITH_MESH
#include "Assembly/CutIntegrationContext.h"
#include "Assembly/MeshAccess.h"
#include "Assembly/StandardAssembler.h"
#include "Backends/Interfaces/DofPermutation.h"
#include "Dofs/PlanarMaterialP1Layout.h"
#include "Constraints/SystemConstraint.h"
#include "Constraints/StrongDirichletConstraint.h"
#include "Systems/TimeSeries.h"
#include "Forms/CutCellForms.h"
#include "Forms/FormCompiler.h"
#include "Forms/FormKernels.h"
#include "Forms/Vocabulary.h"
#include "Mesh/Mesh.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"
#include "Systems/FESystem.h"
#include "Systems/PlanarMaterialP1Field.h"
#include "Systems/PlanarMaterialP1Projection.h"
#include "Systems/PlanarMaterialTransport.h"
#include "Systems/StageEndpointMap.h"
#include "Backends/Interfaces/BackendFactory.h"

#include <algorithm>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace svmp::FE::dofs
{
namespace
{
interfaces::CutInterfaceDomainRequest request()
{
    interfaces::CutInterfaceDomainRequest r;
    r.generated_domain_id = "restricted-material";
    r.source = interfaces::LevelSetInterfaceSource::fromEvaluator("restricted-material", 1, 2);
    r.interface_marker = 92;
    r.quadrature_order = 2;
    return r;
}

interfaces::PlanarMaterialTriangle crossing()
{
    interfaces::PlanarMaterialTriangle t;
    t.source_parent_global_id = 0;
    t.source_region = 17;
    t.source_coordinates = t.departure = {{{.25, .25, 0}, {.75, .25, 0}, {.25, .75, 0}}};
    t.arrival = {{{.375, .375, 0}, {.875, .375, 0}, {.375, .875, 0}}};
    t.interface_edges = {20, 21, 22};
    return t;
}

std::shared_ptr<svmp::Mesh> partitionedSquare(int halo)
{
    auto native = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    native->build_from_arrays_global_and_partition(2, {0, 0, 1, 0, 0, 1, 1, 1}, {0, 3, 6}, {0, 1, 2, 1, 3, 2},
                                                   {tri, tri}, svmp::PartitionHint::Cells, halo,
                                                   {{"partition_method", "block"}});
    return native;
}

TEST(PlanarMaterialP1LayoutMPI, OwnersAndRemoteLookupsAgreeWithAndWithoutHaloCells)
{
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two cell owners";
    for (const auto halo : {0, 1}) {
        auto native = partitionedSquare(halo);
        assembly::MeshAccess mesh(*native);
        EXPECT_EQ(mesh.numCells(), halo == 0 ? 1 : 2);
        GlobalIndex owned = -1;
        mesh.forEachOwnedCell([&](GlobalIndex cell) { owned = mesh.getCellGlobalId(cell); });
        std::vector<interfaces::PlanarMaterialTriangle> sources;
        if (owned == 0)
            sources.push_back(crossing());
        const auto cut = systems::buildDistributedPlanarMaterialCut(request(), mesh, sources, comm);
        const auto layout = buildPlanarMaterialP1Layout(cut, mesh, comm);
        ASSERT_EQ(layout.numRows(), 4);
        const auto shared_layout = std::make_shared<const PlanarMaterialP1Layout>(layout);
        const auto field = systems::buildPlanarMaterialP1Field(shared_layout, cut, mesh, 2, comm);
        const auto& base = field.handler->getDofMap();
        const auto& partition = field.handler->getPartition();
        EXPECT_EQ(base.getNumDofs(), 8);
        EXPECT_EQ(partition.localOwnedSize(), field.handler->getNumLocalDofs());
        assembly::CutFieldDofMaps maps;
        field.registerMaps(maps);
        for (const auto& r : cut.domain.volumeRegions()) {
            if (r.side != geometry::CutIntegrationSide::Negative)
                continue;
            const auto& rows = layout.volumeRows(r.parent_cell_global_id, r.stable_id);
            const auto local = maps.select(&base, r.stable_id)->getCellDofs(r.parent_cell);
            ASSERT_EQ(local.size(), 6u);
            for (std::size_t c = 0; c < 2; ++c)
                for (std::size_t i = 0; i < 3; ++i) {
                    const auto dof = 2 * rows[i] + static_cast<GlobalIndex>(c);
                    EXPECT_EQ(local[3 * c + i], dof);
                    EXPECT_EQ(base.getDofOwner(dof), layout.owner(rows[i]));
                    EXPECT_EQ(partition.isOwned(dof), layout.owner(rows[i]) == comm.rank());
                    EXPECT_EQ(partition.isGhost(dof), layout.owner(rows[i]) != comm.rank());
                }
        }
        EXPECT_THROW(
            (void)systems::buildPlanarMaterialP1Field(shared_layout, cut, mesh, 1 + comm.rank(), comm),
            std::exception);
        // Exchange just the registered volume and surface IDs. In the zero-halo
        // case the other cell has never been visible here, including in the cut.
        std::uint64_t volume = 0, surface = 0;
        for (const auto& region : cut.domain.volumeRegions())
            if (region.parent_cell_global_id == owned &&
                region.side == geometry::CutIntegrationSide::Negative)
                volume = region.stable_id;
        for (const auto& f : cut.domain.fragments())
            if (f.parent_cell_global_id == owned)
                surface = f.stable_id;
        const std::array<std::uint64_t, 3> local{static_cast<std::uint64_t>(owned), volume, surface};
        const auto all = systems::collectiveGatherWords(local, comm, "test planar P1 remote IDs");
        int anchor_owner = all[0] == 0 ? 0 : 1;
        for (std::size_t rank = 0; rank < 2; ++rank) {
            const auto parent = static_cast<GlobalIndex>(all[rank * 3]);
            ASSERT_NE(all[rank * 3 + 1], 0u);
            ASSERT_NE(all[rank * 3 + 2], 0u);
            const auto& rows = layout.volumeRows(parent, all[rank * 3 + 1]);
            EXPECT_EQ(rows, layout.surfaceRows(parent, all[rank * 3 + 2]));
            const std::array<GlobalIndex, 3> vertices =
                parent == 0 ? std::array<GlobalIndex, 3>{0, 1, 2} : std::array<GlobalIndex, 3>{1, 3, 2};
            for (std::size_t j = 0; j < 3; ++j) {
                const auto vertex = vertices[j];
                EXPECT_EQ(rows[j], vertex);
                EXPECT_EQ(layout.key(rows[j]), (PlanarMaterialP1Key{vertex, vertex == 3 ? 1 : 0, 0}));
                EXPECT_EQ(layout.owner(rows[j]), vertex == 3 ? 1 - anchor_owner : anchor_owner);
            }
        }
        if (halo == 1) {
            auto broken = cut;
            if (comm.rank() == 1) {
                // Lose only the visible ghost. Both owned cuts are still
                // correct, so counting owner records alone cannot detect it.
                interfaces::LevelSetInterfaceDomain incomplete(cut.domain.request());
                for (const auto& region : cut.domain.volumeRegions())
                    if (region.owner_rank == comm.rank())
                        incomplete.addVolumeRegion(region);
                for (const auto& f : cut.domain.fragments())
                    if (f.owner_rank == comm.rank())
                        incomplete.addFragment(f);
                broken.domain = std::move(incomplete);
            }
            EXPECT_THROW((void)buildPlanarMaterialP1Layout(broken, mesh, comm), std::exception);

            // Both registries have the same region IDs and vertex order, but
            // this rank's shared-edge breakpoints disagree with the peer.
            broken = cut;
            if (comm.rank() == 1) {
                auto displaced = crossing();
                displaced.arrival[0][0] += .03125;
                broken = interfaces::buildPlanarMaterialCut(request(), mesh, {&displaced, 1});
            }
            EXPECT_THROW((void)buildPlanarMaterialP1Layout(broken, mesh, comm), std::exception);
        }
    }
}

TEST(PlanarMaterialP1LayoutMPI, OwnedGhostPenaltyRowsSeparateDisjointWetCrossings)
{
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two cell owners";
    auto native = partitionedSquare(1);
    assembly::MeshAccess mesh(*native);
    std::vector<interfaces::PlanarMaterialTriangle> sources;
    mesh.forEachOwnedCell([&](auto cell) {
        if (mesh.getCellGlobalId(cell) != 0)
            return;
        const auto append = [&](std::uint64_t id, std::array<std::array<Real, 3>, 3> image) {
            auto t = crossing();
            t.source_region = id;
            t.departure = t.arrival = image;
            t.interface_edges = {3 * id, 3 * id + 1, 3 * id + 2};
            sources.push_back(t);
        };
        append(10, {{{.125, .75, 0}, {.3125, .75, 0}, {.1875, .9375, 0}}});
        append(20, {{{.6875, .125, 0}, {.9375, .125, 0}, {.8125, .375, 0}}});
        append(30, {{{.125, .125, 0}, {.25, .125, 0}, {.125, .25, 0}}});
    });
    const auto cut = systems::buildDistributedPlanarMaterialCut(request(), mesh, sources, comm);
    const auto layout = std::make_shared<PlanarMaterialP1Layout>(buildPlanarMaterialP1Layout(cut, mesh, comm));
    const auto field = systems::buildPlanarMaterialP1Field(layout, cut, mesh, 1, comm);
    const auto maps = std::make_shared<assembly::CutFieldDofMaps>();
    field.registerMaps(*maps);
    const auto marker = cut.domain.marker();
    assembly::CutFacetSetHandle handle{.marker = marker, .side = geometry::CutIntegrationSide::Negative};
    mesh.forEachInteriorFace([&](auto face, auto, auto) { handle.facets.push_back(face); });
    assembly::CutIntegrationContext context;
    context.addFacetSetHandle(handle);
    context.setFieldDofMaps(maps);
    spaces::H1Space space(ElementType::Triangle3, 1);
    const auto trial = forms::TrialFunction(space, "p"), test = forms::TestFunction(space, "q");
    const auto jump_product = forms::inner(forms::jump(forms::grad(trial)), forms::jump(forms::grad(test)));
    forms::FormKernel penalty(forms::FormCompiler().compileBilinear(
        forms::cutAdjacentFacetIntegral(jump_product, marker, forms::CutVolumeSide::Negative)));
    assembly::AssemblyOptions options;
    options.ghost_policy = assembly::GhostPolicy::OwnedRowsOnly;
    assembly::StandardAssembler assembler(options);
    assembler.setCutIntegrationContext(&context);
    assembler.setDofMap(field.handler->getDofMap());
    assembly::DenseSystemView out(layout->numRows());
    ASSERT_TRUE(assembler.assembleInteriorFaces(mesh, space, space, penalty, out, nullptr, marker, handle.side).success);

    ASSERT_EQ(layout->numRows(), 11);
    const auto& crossings = layout->edgeTraces().connections.at({0, 1});
    ASSERT_EQ(crossings.size(), 2u);
    std::map<GlobalIndex, int> group;
    int component = 0;
    for (const auto& pair : crossings) {
        ++component;
        for (GlobalIndex parent = 0; parent < 2; ++parent)
            for (auto row : layout->ownerVolumeRows(parent, pair[parent])) {
                const auto [it, inserted] = group.emplace(row, component);
                EXPECT_TRUE(inserted || it->second == component);
            }
    }
    ASSERT_EQ(group.size(), 8u);
    const auto sign = [&](GlobalIndex row) {
        const auto v = layout->key(row).vertex_global_id;
        return v == 0 || v == 3 ? -1 : 1;
    };
    for (GlobalIndex i = 0; i < layout->numRows(); ++i)
        for (GlobalIndex j = 0; j < layout->numRows(); ++j) {
            const bool coupled = layout->owner(i) == comm.rank() && group.contains(i) && group.contains(j) &&
                                 group.at(i) == group.at(j);
            const auto expected = coupled ? sign(i) * sign(j) * 2 * std::sqrt(2.) : 0.;
            EXPECT_NEAR(out.getMatrixEntry(i, j), expected, 1.e-12) << i << ", " << j;
        }
}

// A boundary value which is unavailable on its owner only after the
// transported cut has been installed at the new endpoint.
class EndpointBoundaryValue final : public constraints::ISystemConstraint {
public:
    bool fail_on_owner{false};
    int calls{};
    void apply(const systems::FESystem&, constraints::AffineConstraints&) override {}
    bool updateValues(const systems::FESystem&, constraints::AffineConstraints&, double time, double) override
    {
        ++calls;
        if (fail_on_owner && time == .25) throw std::runtime_error("endpoint boundary value unavailable");
        return false;
    }
    bool isTimeDependent() const noexcept override { return true; }
    systems::SetupStorageRequirements storageRequirements() const noexcept override { return {}; }
};

TEST(PlanarMaterialP1LayoutMPI, BackendRowsFollowMaterialOwnersWithAndWithoutABackgroundUnknown)
{
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two cell owners";
    for (bool background : {false, true}) {
        auto native = partitionedSquare(1);
        systems::FESystem system(native);
        auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
        const auto u = system.addField(
            {.name = "u", .space = std::make_shared<spaces::ProductSpace>(space, 2), .components = 2});
        const auto p = system.addField({.name = "p", .space = space, .components = 1});
        if (background)
            system.addField({.name = "phi", .space = space, .components = 1});
        auto endpoint_value = std::make_unique<EndpointBoundaryValue>();
        auto* boundary_value = endpoint_value.get();
        system.addSystemConstraint(std::move(endpoint_value));
        auto next_value = std::make_unique<EndpointBoundaryValue>();
        auto* next_callback = next_value.get();
        system.addSystemConstraint(std::move(next_value));
        system.addOperator("mass");
        system.addCutVolumeKernel("mass", request().interface_marker, geometry::CutIntegrationSide::Negative,
                                  p, std::make_shared<assembly::MassKernel>(1.));
        systems::SetupOptions opts;
        opts.dof_options.numbering = DofNumberingStrategy::Block;
        opts.use_backend_row_ownership_for_assembly = true;
        system.setup(opts);
        auto& mesh = system.meshAccess();
        auto req = request();
        req.mesh_geometry_revision = mesh.geometryRevision();
        req.mesh_topology_revision = mesh.topologyRevision();
        req.ownership_revision = mesh.ownershipRevision();
        std::vector<interfaces::PlanarMaterialTriangle> sources;
        mesh.forEachOwnedCell([&](GlobalIndex cell) {
            if (mesh.getCellGlobalId(cell) != 0)
                return;
            sources.push_back(crossing());
            auto island = crossing();
            island.departure = island.arrival =
                island.source_coordinates = {{{.0625, .0625, 0}, {.125, .0625, 0}, {.0625, .125, 0}}};
            island.source_region = 37;
            island.interface_edges = {50, 51, 52};
            sources.push_back(island);
        });
        auto cut = systems::buildDistributedPlanarMaterialCut(req, mesh, sources, comm);
        auto layout =
            std::make_shared<const PlanarMaterialP1Layout>(buildPlanarMaterialP1Layout(cut, mesh, comm));
        ASSERT_EQ(layout->numRows(), 7);
        auto maps = std::make_shared<assembly::CutFieldDofMaps>();
        systems::buildPlanarMaterialP1Field(layout, cut, mesh, 2, comm).registerMaps(*maps, u);
        systems::buildPlanarMaterialP1Field(layout, cut, mesh, 1, comm).registerMaps(*maps, p);
        auto context = std::make_shared<assembly::CutIntegrationContext>();
        context->addLevelSetGeometrySnapshot(interfaces::buildLevelSetGeometrySnapshot(
            cut.domain, {}, {}, mesh, {}, cut.evaluator, req.generated_domain_id,
            systems::ownershipCollective(comm)));
        context->setFieldDofMaps(maps);
        const auto* accepted = system.cutIntegrationContext();
        const auto accepted_rows = system.dofHandler().getNumDofs();
        ASSERT_NO_THROW(system.updateConstraints(0., .05));
        system.beginCutIntegrationContextTransaction();
        system.setCutIntegrationContext(context);
        ASSERT_TRUE(system.rebindCutFieldLayout());
        const int later_calls = next_callback->calls;
        boundary_value->fail_on_owner = comm.rank() == 0;
        EXPECT_THROW(system.updateConstraints(.25, .05), std::exception);
        EXPECT_EQ(next_callback->calls, later_calls);
        ASSERT_NO_THROW(system.rollbackCutIntegrationContextTransaction());
        EXPECT_EQ(system.lastConstraintUpdateTime(), 0.);
        EXPECT_EQ(system.cutIntegrationContext(), accepted);
        EXPECT_EQ(system.dofHandler().getNumDofs(), accepted_rows);
        boundary_value->fail_on_owner = false;
        system.setCutIntegrationContext(context);
        ASSERT_TRUE(system.rebindCutFieldLayout());
        EXPECT_NO_THROW(system.updateConstraints(.25, .05));
        const auto n = layout->numRows();
        const auto total = 3 * n + (background ? 4 : 0);
        EXPECT_EQ(system.dofHandler().getNumDofs(), total);
        auto perm = system.dofPermutation();
        ASSERT_TRUE(perm);
        EXPECT_EQ(perm->dof_per_node, background ? 1 : 3);
        ASSERT_EQ(perm->inverse.size(), static_cast<std::size_t>(total));
        ASSERT_NE(system.distributedSparsityIfAvailable("mass"), nullptr);
        for (GlobalIndex row = 0; row < n; ++row) {
            for (LocalIndex c = 0; c < 2; ++c)
                EXPECT_EQ(system.fieldMap().componentToGlobal(0, c, row), 2 * row + c);
            const auto b = perm->forward[static_cast<std::size_t>(2 * row)];
            if (!background) {
                EXPECT_EQ(b % 3, 0);
                EXPECT_EQ(perm->forward[static_cast<std::size_t>(2 * row + 1)], b + 1);
                EXPECT_EQ(perm->forward[static_cast<std::size_t>(2 * n + row)], b + 2);
            }
        }
        for (GlobalIndex fe = 0; fe < total; ++fe) {
            const auto be = static_cast<std::size_t>(perm->forward[static_cast<std::size_t>(fe)]);
            ASSERT_LT(be, perm->inverse.size());
            EXPECT_EQ(perm->inverse[be], fe);
            EXPECT_EQ(perm->owner_rank[be], system.dofHandler().getDofMap().getDofOwner(fe));
        }
    }
}

TEST(PlanarMaterialP1LayoutMPI, RegionStagePreparationMatchesTheDirectFieldsAndEveryRankRefusesTogether)
{
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two cell owners";
    auto native = partitionedSquare(1);
    systems::FESystem system(native);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    const auto u = system.addField(
        {.name = "u", .space = std::make_shared<spaces::ProductSpace>(space, 2), .components = 2});
    const auto p = system.addField({.name = "p", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCutVolumeKernel("mass", request().interface_marker, geometry::CutIntegrationSide::Negative,
                              p, std::make_shared<assembly::MassKernel>(1.));
    system.setup();
    const auto& mesh = system.meshAccess();
    auto req = request();
    req.mesh_geometry_revision = mesh.geometryRevision();
    req.mesh_topology_revision = mesh.topologyRevision();
    req.ownership_revision = mesh.ownershipRevision();
    std::vector<interfaces::PlanarMaterialTriangle> sources;
    mesh.forEachOwnedCell([&](GlobalIndex cell) {
        if (mesh.getCellGlobalId(cell) == 0)
            sources.push_back(crossing());
    });
    const auto cut = systems::buildDistributedPlanarMaterialCut(req, mesh, sources, comm);
    auto context = std::make_shared<assembly::CutIntegrationContext>();
    context->addLevelSetGeometrySnapshot(interfaces::buildLevelSetGeometrySnapshot(
        cut.domain, {}, {}, mesh, {}, cut.evaluator, req.generated_domain_id, systems::ownershipCollective(comm)));
    system.setCutIntegrationContext(context);
    constexpr systems::PlanarMaterialRegionTexts texts{
        .balance = {.agreement = "balance words", .inconsistent = "balance refusal"},
        .stage_refusal = "stage refusal",
        .region_agreement = "region words",
        .layout_agreement = "layout words",
        .stage_agreement = "stage words",
        .field_family = "family refusal"};
    auto& region = system.attachment<systems::PlanarMaterialRegion>();
    region = {INVALID_FIELD_ID, req.interface_marker, req.generated_domain_id, {{u, 2}, {p, 1}}, u, 1., 1.e-9, texts};

    const auto stage = systems::preparePlanarMaterialStage(system, cut, .25, .25);
    ASSERT_TRUE(stage.layout);
    ASSERT_TRUE(stage.context);
    EXPECT_EQ(stage.layout->numRows(), 4);
    EXPECT_TRUE(stage.context->materialTrajectoryBinding(req.interface_marker));
    for (const auto& [field, components] : {std::pair{u, 2u}, std::pair{p, 1u}}) {
        SCOPED_TRACE(components);
        const auto& bound = stage.context->fieldDofMaps()->bindings().at(field);
        const auto direct = systems::buildPlanarMaterialP1Field(stage.layout, cut, mesh, components, comm);
        EXPECT_EQ(bound.components, components);
        const auto& got = bound.handler->getDofMap();
        const auto& want = direct.handler->getDofMap();
        ASSERT_EQ(got.getNumDofs(), want.getNumDofs());
        EXPECT_EQ(bound.handler->getNumLocalDofs(), direct.handler->getNumLocalDofs());
        for (GlobalIndex dof = 0; dof < got.getNumDofs(); ++dof)
            EXPECT_EQ(got.getDofOwner(dof), want.getDofOwner(dof));
        for (GlobalIndex cell = 0; cell < mesh.numCells(); ++cell) {
            const auto a = got.getCellDofs(cell);
            const auto b = want.getCellDofs(cell);
            EXPECT_TRUE(std::equal(a.begin(), a.end(), b.begin(), b.end()));
        }
    }

    // One rank's region names another domain: that rank refuses with the
    // region's text, the other with the agreement's label.
    if (comm.rank() == 1)
        region.generated_domain_id = "another";
    try {
        (void)systems::preparePlanarMaterialStage(system, cut, .25, .25);
        ADD_FAILURE() << "accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_EQ(comm.rank(), 1);
        EXPECT_STREQ(error.what(), "stage refusal");
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(comm.rank(), 0);
        EXPECT_NE(std::string(error.what()).find("'region words'"), std::string::npos) << error.what();
    }
}

TEST(PlanarMaterialP1LayoutMPI, NormalValueFailureBeforeTheBuiltInPointExchange)
{
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2) GTEST_SKIP() << "two cell owners";
    auto native = partitionedSquare(1);
    constexpr int marker = 17;
    for (svmp::index_t face = 0; face < static_cast<svmp::index_t>(native->n_faces()); ++face) {
        const auto [vertices, n] = native->face_vertices_span(face);
        if (n == 2 && native->get_vertex_coords(vertices[0])[0] == 0. &&
                      native->get_vertex_coords(vertices[1])[0] == 0.)
            native->set_boundary_label(face, marker);
    }
    systems::FESystem system(native);
    const auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    const auto p = system.addField({.name="p", .space=space});
    const auto f = systems::timeFunction(system, "time_normal_value", [&](Real time) {
        if (time == .25 && comm.rank() == 0) {
            throw std::runtime_error("time data unavailable on rank 0");
        }
        return time;
    });
    system.addSystemConstraint(std::make_unique<constraints::StrongDirichletConstraint>(
        p, marker, f * forms::component(forms::FormExpr::normal(), 0)));
    system.addOperator("mass");
    system.addCellKernel("mass", p, std::make_shared<assembly::MassKernel>(1.));
    ASSERT_NO_THROW(system.setup());
    EXPECT_THROW(system.updateConstraints(.25, .05), std::exception);
    EXPECT_NO_THROW(system.updateConstraints(.125, .025));
}

TEST(PlanarMaterialP1LayoutMPI, AZeroHaloRejectsMixedCutIdentitiesAndAllowsLocalMeshRevisions)
{
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two cell owners";
    auto native = partitionedSquare(0);
    if (comm.rank() == 1) {
        native->local_mesh().mark_reference_geometry_changed();
        native->local_mesh().event_bus().notify(svmp::MeshEvent::TopologyChanged);
        native->set_cell_gids(native->cell_gids());
        native->set_ownership(0, svmp::EntityKind::Volume, svmp::Ownership::Owned, comm.rank());
    }
    assembly::MeshAccess mesh(*native);
    ASSERT_EQ(mesh.numCells(), 1);
    for (auto stamp : {mesh.geometryRevision(), mesh.topologyRevision(), mesh.ownershipRevision(),
                       mesh.numberingRevision()}) {
        const auto [low, high] = systems::collectiveMinMaxUint64(stamp, comm);
        EXPECT_NE(low, high);
    }
    std::vector<interfaces::PlanarMaterialTriangle> sources;
    if (mesh.getCellGlobalId(0) == 0)
        sources.push_back(crossing());
    auto common = request();
    common.source = interfaces::LevelSetInterfaceSource::fromEvaluator("field:4", 1, 2);
    const auto make_cut = [&](const auto& first, const auto& second) {
        return systems::buildDistributedPlanarMaterialCut(comm.rank() == 0 ? first : second, mesh, sources,
                                                          comm);
    };
    auto matching = common;
    matching.isovalue = -0.;
    matching.source.field_id = 123; // Unused for an evaluator source.
    const auto agreed = buildPlanarMaterialP1Layout(make_cut(common, matching), mesh, comm);
    ASSERT_EQ(agreed.numRows(), 4);
    auto next = common;
    ++next.source.value_revision;
    const auto revised = buildPlanarMaterialP1Layout(make_cut(next, next), mesh, comm);
    ASSERT_EQ(revised.numRows(), agreed.numRows());
    for (GlobalIndex row = 0; row < agreed.numRows(); ++row)
        EXPECT_EQ(revised.key(row), agreed.key(row));

    const auto reject = [&](const char* difference, auto change) {
        SCOPED_TRACE(difference);
        auto other = common;
        change(other);
        const auto cut = make_cut(common, other);
        EXPECT_THROW((void)buildPlanarMaterialP1Layout(cut, mesh, comm), std::invalid_argument);
    };
    reject("source value revision", [](auto& r) { ++r.source.value_revision; });
    reject("source layout revision", [](auto& r) { ++r.source.layout_revision; });
    reject("generated domain", [](auto& r) { r.generated_domain_id = "distinct-material"; });
    reject("registered marker", [](auto& r) { ++r.interface_marker; });
    reject("domain isovalue", [](auto& r) { r.isovalue = .5; });
    reject("evaluator identifier", [](auto& r) { r.source.evaluator_id = "field:5"; });
    reject("quadrature policy key", [](auto& r) { ++r.quadrature_policy_key; });
    reject("source kind with identical display identifier",
           [](auto& r) { r.source = interfaces::LevelSetInterfaceSource::fromField(4, 1, 2); });
    common.source = interfaces::LevelSetInterfaceSource::fromField(4, 1, 2);
    reject("field identifier", [](auto& r) { r.source.field_id = 5; });
}

TEST(PlanarMaterialP1LayoutMPI, OwnerChartAndCyclicallyPermutedGhostChartGatherTheirOwnTriangleOrder)
{
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two cell owners";
    for (bool reversed : {false, true}) {
        const int owned = reversed ? 1 - comm.rank() : comm.rank();
        auto base = std::make_shared<svmp::MeshBase>();
        const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
        const std::vector<svmp::index_t> nodes = owned == 0 ? std::vector<svmp::index_t>{0, 1, 2, 3, 2, 1}
                                                            : std::vector<svmp::index_t>{1, 2, 0, 1, 3, 2};
        base->build_from_arrays(2, {0, 0, 1, 0, 0, 1, 1, 1}, {0, 3, 6}, nodes, {tri, tri});
        base->finalize();
        auto native = std::make_shared<svmp::Mesh>(std::move(base), svmp::MeshComm(MPI_COMM_WORLD));
        native->set_vertex_gids({0, 1, 2, 3});
        native->set_cell_gids({0, 1});
        for (int parent = 0; parent < 2; ++parent)
            native->set_ownership(parent, svmp::EntityKind::Volume,
                                  parent == owned ? svmp::Ownership::Owned : svmp::Ownership::Ghost,
                                  reversed ? 1 - parent : parent);
        assembly::MeshAccess mesh(*native);
        const auto trajectory = crossing();
        const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, {&trajectory, 1});
        const auto layout = buildPlanarMaterialP1Layout(cut, mesh, comm);
        for (const auto& r : cut.domain.volumeRegions()) {
            if (r.side != geometry::CutIntegrationSide::Negative)
                continue;
            const auto parent = r.parent_cell_global_id;
            const auto& own = layout.ownerVolumeRows(parent, r.stable_id);
            const auto& local = layout.volumeRows(parent, r.stable_id);
            const auto owner_vertices =
                parent == 0 ? PlanarMaterialP1Layout::Rows{0, 1, 2} : PlanarMaterialP1Layout::Rows{1, 3, 2};
            EXPECT_EQ(own, owner_vertices);
            for (auto row : own) {
                const auto anchor = layout.key(row).anchor_parent_global_id;
                EXPECT_EQ(layout.owner(row), reversed ? 1 - anchor : anchor);
            }
            for (std::size_t j = 0; j < 3; ++j)
                EXPECT_EQ(local[j], nodes[static_cast<std::size_t>(parent) * 3 + j]);
        }
    }
}

TEST(PlanarMaterialP1LayoutMPI, SlotSnapshotCarriesEverySlotAcrossOwnersAndEveryRankRefusesTogether)
{
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two cell owners";
    auto native = partitionedSquare(1);
    systems::FESystem system(native);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    const auto u = system.addField(
        {.name = "u", .space = std::make_shared<spaces::ProductSpace>(space, 2), .components = 2});
    const auto p = system.addField({.name = "p", .space = space, .components = 1});
    const auto phi = system.addField({.name = "phi", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCutVolumeKernel("mass", request().interface_marker, geometry::CutIntegrationSide::Negative,
                              p, std::make_shared<assembly::MassKernel>(1.));
    system.addCellKernel("mass", phi, std::make_shared<assembly::MassKernel>(1.));
    systems::SetupOptions opts;
    opts.dof_options.numbering = DofNumberingStrategy::Block;
    opts.use_backend_row_ownership_for_assembly = true;
    system.setup(opts);
    system.attachment<systems::EndpointAlgebraicFields>().algebraic_fields.insert(p);
    const auto& mesh = system.meshAccess();
    auto req = request();
    req.mesh_geometry_revision = mesh.geometryRevision();
    req.mesh_topology_revision = mesh.topologyRevision();
    req.ownership_revision = mesh.ownershipRevision();
    std::vector<interfaces::PlanarMaterialTriangle> sources;
    mesh.forEachOwnedCell([&](GlobalIndex cell) {
        if (mesh.getCellGlobalId(cell) == 0)
            sources.push_back(crossing());
    });
    const auto cut = systems::buildDistributedPlanarMaterialCut(req, mesh, sources, comm);
    auto context = std::make_shared<assembly::CutIntegrationContext>();
    context->addLevelSetGeometrySnapshot(interfaces::buildLevelSetGeometrySnapshot(
        cut.domain, {}, {}, mesh, {}, cut.evaluator, req.generated_domain_id, systems::ownershipCollective(comm)));
    system.setCutIntegrationContext(context);
    constexpr systems::PlanarMaterialSlotTexts slot_texts{
        .rows_label = "rows words", .rows_system = "rows system refusal", .rows_endpoint = "rows endpoint refusal",
        .rows_support = "rows support refusal", .rows_parent = "rows parent refusal",
        .rows_cell_map = "rows cell map refusal", .rows_gather_label = "rows gather", .rows_check_label = "rows check",
        .rows_record = "rows record refusal", .rows_owner = "rows owner refusal", .rows_missing = "rows missing refusal",
        .background_label = "background words", .background_edge = "background edge refusal",
        .background_gather_label = "background gather", .background_check_label = "background check",
        .background_record = "background record refusal", .background_slot = "background slot refusal",
        .background_incidence = "background incidence refusal", .support_label = "support words",
        .support_mesh = "support mesh refusal", .capture_size_label = "size words",
        .capture_size = "size refusal", .capture_clock_label = "clock words", .capture_clock = "clock refusal",
        .capture_words_label = "snapshot words", .capture_layout_label = "snapshot layout words",
        .capture_disagreement = "snapshot disagreement", .capture_values_label = "values words",
        .capture_values = "values refusal", .slot_index = "slot index refusal", .restore_label = "restore words",
        .restore_layout = "restore layout refusal", .restore_fields = "restore fields refusal",
        .restore_words_label = "restore agreement", .restore_disagreement = "restore disagreement",
        .restore_prepare_label = "prepare words", .restore_communicator = "communicator refusal",
        .restore_background = "restore background refusal", .restore_allocate_label = "allocate words"};
    constexpr systems::PlanarMaterialRegionTexts texts{
        .balance = {.agreement = "balance words", .inconsistent = "balance refusal"},
        .stage_refusal = "stage refusal",
        .region_agreement = "region words",
        .layout_agreement = "layout words",
        .stage_agreement = "stage words",
        .field_family = "family refusal",
        .slots = slot_texts};
    auto& region = system.attachment<systems::PlanarMaterialRegion>();
    region = {INVALID_FIELD_ID, req.interface_marker, req.generated_domain_id, {{u, 2}, {p, 1}}, u, 1., 1.e-9, texts};

    const auto factoryFor = [&] {
        backends::BackendFactory::CreateOptions options;
        options.dof_permutation = system.dofPermutation();
        options.mpi_comm = comm.native();
        auto factory = backends::BackendFactory::create(backends::BackendKind::FSILS, options);
        const auto* sparsity = system.distributedSparsityIfAvailable("mass");
        if (!sparsity)
            throw std::runtime_error("the test requires a distributed sparsity");
        (void)factory->createMatrix(*sparsity);
        return factory;
    };
    // An affine value per slot and channel on the restricted fields' nodal rows; a distinct value
    // on every other row. The fixed square's vertex 0, 1, 2, 3 is (0, 0), (1, 0), (0, 1), (1, 1).
    const auto restricted = [](std::size_t slot, std::size_t channel, Real x, Real y) {
        return 100. * static_cast<Real>(slot) + 10. * static_cast<Real>(channel) + 1. + 2. * x - 3. * y;
    };
    const auto other = [](std::size_t slot, GlobalIndex row) { return -1000. * static_cast<Real>(slot + 1) - Real(row); };
    const auto source_factory = factoryFor();
    const auto n_source = system.dofHandler().getNumDofs();
    std::vector<std::unique_ptr<backends::GenericVector>> slots;
    systems::PlanarMaterialHistorySlots history{.rates = true,
                                                .clock = {.step_index = 2, .time = .5, .dt = .25, .dt_prev = .25,
                                                          .dt_history = {.25, .25}}};
    for (std::size_t slot = 0; slot < 5; ++slot) {
        std::vector<Real> values(static_cast<std::size_t>(n_source));
        for (GlobalIndex row = 0; row < n_source; ++row)
            values[static_cast<std::size_t>(row)] = other(slot, row);
        mesh.forEachCell([&](GlobalIndex cell) {
            std::vector<GlobalIndex> nodes;
            mesh.getCellNodes(cell, nodes);
            for (std::size_t i = 0; i < 3; ++i) {
                const auto x = mesh.getNodeCoordinates(nodes[i]);
                const auto w = system.fieldDofHandler(u).getCellDofs(cell);
                for (std::size_t c = 0; c < 2; ++c)
                    values[static_cast<std::size_t>(system.fieldDofOffset(u) + w[i + 3 * c])] = restricted(slot, c, x[0], x[1]);
                values[static_cast<std::size_t>(system.fieldDofOffset(p) + system.fieldDofHandler(p).getCellDofs(cell)[i])] =
                    restricted(slot, 2, x[0], x[1]);
            }
        });
        slots.push_back(source_factory->createVector(n_source));
        systems::assignFeOrderedVectorCollectively(*slots.back(), values, comm);
        history.vectors.push_back(slots.back().get());
    }
    const auto source = buildPlanarMaterialP1Layout(cut, mesh, comm);
    const auto background = systems::planarMaterialBackgroundRowKeys(system, region, comm);
    const auto snapshot = systems::capturePlanarMaterialSlots(system, history, region, source, cut);
    const auto at = [](GlobalIndex vertex) {
        return std::pair<Real, Real>{vertex == 1 || vertex == 3 ? 1. : 0., vertex >= 2 ? 1. : 0.};
    };
    for (GlobalIndex row = 0; row < source.numRows(); ++row) {
        const auto [x, y] = at(source.key(row).vertex_global_id);
        for (LocalIndex c = 0; c < 2; ++c)
            EXPECT_EQ(snapshot.value(0, row, c), restricted(1, c, x, y));
        EXPECT_EQ(snapshot.value(1, row, 0), restricted(1, 2, x, y));
    }

    // The next epoch of the same material on its restricted support, with a factory of its layout.
    auto next_req = req;
    next_req.source = interfaces::LevelSetInterfaceSource::fromEvaluator("restricted-material", 1, 3);
    const auto next = systems::buildDistributedPlanarMaterialCut(
        next_req, mesh, cut.mapVertices(mesh, [](const auto&, const auto&, std::array<Real, 3> x) { return x; }), comm);
    // The geometry refresh installs the new epoch's snapshot before the stage is prepared.
    auto refreshed = std::make_shared<assembly::CutIntegrationContext>();
    refreshed->addLevelSetGeometrySnapshot(interfaces::buildLevelSetGeometrySnapshot(
        next.domain, {}, {}, mesh, {}, next.evaluator, next_req.generated_domain_id, systems::ownershipCollective(comm)));
    system.setCutIntegrationContext(refreshed);
    const auto stage = systems::preparePlanarMaterialStage(system, next, .25, .25);
    system.setCutIntegrationContext(stage.context);
    ASSERT_TRUE(system.rebindCutFieldLayout());
    const auto factory = factoryFor();
    const auto n = system.dofHandler().getNumDofs();
    std::vector<std::unique_ptr<backends::GenericVector>> receiving;
    const auto allocate = [&](const systems::PlanarMaterialHistoryClock& clock, bool rates) {
        EXPECT_EQ(clock.dt_history, (std::vector<double>{.25, .25}));
        EXPECT_TRUE(rates);
        receiving.clear();
        std::vector<backends::GenericVector*> vectors;
        for (std::size_t slot = 0; slot < 5; ++slot) {
            receiving.push_back(factory->createVector(n));
            vectors.push_back(receiving.back().get());
        }
        return vectors;
    };
    systems::restorePlanarMaterialSlots(snapshot, source, *stage.layout, next, system, *factory, allocate, 3);
    const auto after = systems::planarMaterialBackgroundRowKeys(system, region, comm);
    ASSERT_EQ(after.size(), background.size());
    const auto& map = system.fieldMap();
    for (std::size_t slot = 0; slot < 5; ++slot) {
        SCOPED_TRACE(slot);
        const auto values = systems::captureFeOrderedVectorCollectively(*receiving[slot], comm);
        for (const auto& [key, row] : after)
            EXPECT_EQ(values[static_cast<std::size_t>(row)], other(slot, background.at(key)));
        const std::size_t from = slot == 0 ? 1 : slot;
        for (GlobalIndex row = 0; row < stage.layout->numRows(); ++row) {
            const auto [x, y] = at(stage.layout->key(row).vertex_global_id);
            for (LocalIndex c = 0; c < 2; ++c)
                EXPECT_NEAR(values[static_cast<std::size_t>(map.componentToGlobal(0, c, row))],
                            slot == 4 ? 0. : restricted(from, c, x, y), 1e-9);
            EXPECT_NEAR(values[static_cast<std::size_t>(map.componentToGlobal(1, 0, row))],
                        slot >= 3 ? 0. : restricted(from, 2, x, y), 1e-9);
        }
    }

    // One rank names another source layout: it refuses with the region's text, the other rank with
    // the agreement's label.
    const auto other_source = buildPlanarMaterialP1Layout(next, mesh, comm);
    try {
        systems::restorePlanarMaterialSlots(snapshot, comm.rank() == 1 ? other_source : source, *stage.layout, next,
                                            system, *factory, allocate, 3);
        ADD_FAILURE() << "accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_EQ(comm.rank(), 1);
        EXPECT_STREQ(error.what(), "restore layout refusal");
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(comm.rank(), 0);
        EXPECT_NE(std::string(error.what()).find("'restore words'"), std::string::npos) << error.what();
    }
}
} // namespace
} // namespace svmp::FE::dofs
#endif
