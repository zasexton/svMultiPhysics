/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Dofs/PlanarMaterialP1Layout.h"
#include "Systems/PlanarMaterialP1Field.h"
#include "Mesh/Mesh.h"
#include "Systems/PlanarMaterialTransport.h"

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
} // namespace
} // namespace svmp::FE::dofs
#endif
