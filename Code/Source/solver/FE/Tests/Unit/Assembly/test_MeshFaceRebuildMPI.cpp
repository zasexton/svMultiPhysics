/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Mesh/Mesh.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <mpi.h>

namespace {
using namespace svmp;
using Edge = std::array<svmp::gid_t, 2>;

Edge endpoints(const Mesh& mesh, index_t face)
{
    const auto vertices = mesh.base().face_vertices(face);
    Edge edge{mesh.vertex_gids().at(static_cast<size_t>(vertices.at(0))),
              mesh.vertex_gids().at(static_cast<size_t>(vertices.at(1)))};
    std::sort(edge.begin(), edge.end());
    return edge;
}

TEST(MeshFaceRebuildMPI, AssignedIdsMarkersSetsAndFieldsFollowPhysicalFacets)
{
    int size = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 2) GTEST_SKIP() << "two cell owners";

    const std::array<Edge, 5> edges{{{0, 1}, {0, 2}, {1, 2}, {1, 3}, {2, 3}}};
    const std::array<label_t, 5> markers{73, INVALID_LABEL, INVALID_LABEL, 85, INVALID_LABEL};
    enum class Operation { Build, Clear, Migrate };
    for (const auto operation : {Operation::Build, Operation::Clear, Operation::Migrate}) {
        SCOPED_TRACE(static_cast<int>(operation));
        Mesh mesh{MeshComm(MPI_COMM_WORLD)};
        const CellShape tri{CellFamily::Triangle, 3, 1};
        // The exterior edges (0,1) and (1,3) occupy the same coordinates. Their
        // separate endpoints still distinguish the two walls across the partition.
        mesh.build_from_arrays_global_and_partition(2, {0,0, 1,0, 0,1, 0,0},
            {0,3,6}, {0,1,2, 1,2,3}, {tri,tri}, PartitionHint::Cells,
            operation == Operation::Clear ? 1 : 0, {{"partition_method","block"}});

        // Swap the walls' canonical numbers. Looking up an assigned number as
        // a topology key now finds a valid face on the opposite wall.
        std::array<svmp::gid_t, 5> ids{INVALID_GID, 0, 1, INVALID_GID, 2};
        for (size_t f = 0; f < mesh.n_faces(); ++f) {
            const auto edge = endpoints(mesh, static_cast<index_t>(f));
            if (edge == edges[0]) ids[3] = mesh.face_gids()[f];
            if (edge == edges[3]) ids[0] = mesh.face_gids()[f];
        }
        MPI_Allreduce(MPI_IN_PLACE, ids.data(), static_cast<int>(ids.size()), MPI_INT64_T,
                      MPI_MAX, MPI_COMM_WORLD);

        const auto field = mesh.attach_field(EntityKind::Face, "sample", FieldScalarType::Int32, 1);
        std::vector<svmp::gid_t> assigned(mesh.n_faces());
        for (size_t f = 0; f < mesh.n_faces(); ++f) {
            const auto face = static_cast<index_t>(f);
            const auto key = endpoints(mesh, face);
            const auto i = static_cast<size_t>(std::find(edges.begin(), edges.end(), key) - edges.begin());
            assigned[f] = ids.at(i);
            if (markers[i] != INVALID_LABEL) mesh.set_boundary_label(face, markers[i]);
            if (i == 0) mesh.add_to_set(EntityKind::Face, "wall", face);
            mesh.field_data_as<std::int32_t>(field)[f] = static_cast<std::int32_t>(10 + i);
        }
        mesh.set_face_gids(std::move(assigned));

        const auto check = [&] {
            const FE::assembly::MeshAccess access(mesh);
            const auto h = mesh.field_handle(EntityKind::Face, "sample");
            const auto& wall = mesh.get_set(EntityKind::Face, "wall");
            for (size_t f = 0; f < mesh.n_faces(); ++f) {
                const auto face = static_cast<index_t>(f);
                const auto key = endpoints(mesh, face);
                const auto i = static_cast<size_t>(std::find(edges.begin(), edges.end(), key) - edges.begin());
                EXPECT_EQ(access.assignedFaceGlobalId(face), ids.at(i)) << "edge " << key[0] << "," << key[1];
                EXPECT_EQ(mesh.global_to_local_face(ids[i]), face);
                EXPECT_EQ(mesh.boundary_label(face), markers[i]);
                EXPECT_EQ(std::find(wall.begin(), wall.end(), face) != wall.end(), i == 0);
                EXPECT_EQ(mesh.field_data_as<std::int32_t>(h)[f], 10 + i);
            }
            int marked = 0;
            access.forEachBoundaryFace(73, [&](FE::GlobalIndex, FE::GlobalIndex) { ++marked; });
            MPI_Allreduce(MPI_IN_PLACE, &marked, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            EXPECT_EQ(marked, 1);
        };
        check();
        switch (operation) {
        case Operation::Build:
            mesh.build_ghost_layer(1);
            EXPECT_EQ(mesh.n_cells(), 2u);
            EXPECT_EQ(mesh.n_faces(), 5u);
            break;
        case Operation::Clear:
            mesh.clear_ghosts();
            EXPECT_EQ(mesh.n_cells(), 1u);
            EXPECT_EQ(mesh.cell_gids().at(0), rank);
            break;
        case Operation::Migrate:
            mesh.migrate({1-rank});
            EXPECT_EQ(mesh.n_cells(), 1u);
            EXPECT_EQ(mesh.cell_gids().at(0), 1-rank);
            break;
        }
        check();
    }
}
TEST(MeshFaceRebuildMPI, CoincidentUnnumberedVerticesRetainTheirDistinctAssignedWalls)
{
    int size = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 2) GTEST_SKIP() << "two cell owners";
    for (bool clear : {false, true}) {
        SCOPED_TRACE(clear ? "remove halo" : "add halo");
        Mesh mesh{MeshComm(MPI_COMM_WORLD)};
        const CellShape tri{CellFamily::Triangle, 3, 1};
        mesh.build_from_arrays_global_and_partition(2, {0,0, 1,0, 0,1, 0,0},
            {0,3,6}, {0,1,2, 1,2,3}, {tri,tri}, PartitionHint::Cells, clear ? 1 : 0,
            {{"partition_method","block"}});
        std::vector<svmp::gid_t> ids(mesh.n_faces(), INVALID_GID);
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto f = static_cast<index_t>(i);
            const auto edge = endpoints(mesh, f);
            if (edge == Edge{1, 2}) ids[i] = 0;
            if (edge == Edge{0, 1} || edge == Edge{1, 3}) {
                ids[i] = edge[0] == 0 ? 17 : 27;
                mesh.set_boundary_label(f, edge[0] == 0 ? 73 : 85);
            }
        }
        mesh.set_face_gids(std::move(ids));
        auto vertices = mesh.vertex_gids();
        for (auto& v : vertices) {
            if (v == 0 || v == 3) v = INVALID_GID;
        }
        mesh.set_vertex_gids(std::move(vertices));

        if (clear) mesh.clear_ghosts();
        else mesh.build_ghost_layer(1);
        EXPECT_EQ(mesh.n_faces(), clear ? 3u : 5u);
        const FE::assembly::MeshAccess access(mesh);
        int walls = 0;
        for (size_t i = 0; i < mesh.n_faces(); ++i) {
            const auto f = static_cast<index_t>(i);
            const auto edge = endpoints(mesh, f);
            if (edge == Edge{1, 2}) {
                EXPECT_EQ(access.assignedFaceGlobalId(f), 0);
            } else if (edge == Edge{INVALID_GID, 1}) {
                ++walls;
                const auto cells = mesh.base().face_cells(f);
                EXPECT_EQ(cells[1], INVALID_INDEX);
                const auto first_parent = mesh.cell_gids().at(static_cast<size_t>(cells[0])) == 0;
                EXPECT_EQ(access.assignedFaceGlobalId(f), first_parent ? 17 : 27);
                EXPECT_EQ(mesh.boundary_label(f), first_parent ? 73 : 85);
            } else {
                EXPECT_FALSE(access.assignedFaceGlobalId(f));
            }
        }
        EXPECT_EQ(walls, clear ? 1 : 2);
    }
}

TEST(MeshFaceRebuildMPI, SuppliedWallReservesItsIdAcrossPartitionAndHaloChanges)
{
    int size = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 2) GTEST_SKIP() << "two cell owners";

    Mesh mesh{MeshComm(MPI_COMM_WORLD)};
    const CellShape tri{CellFamily::Triangle, 3, 1};
    mesh.build_from_arrays_global_and_partition(2, {0,0, 1,0, 0,1, 1,1},
        {0,3,6}, {0,1,2, 1,3,2}, {tri,tri}, PartitionHint::Cells, 0, {{"partition_method","block"}});
    const Edge wall_a{0,1}, wall_b{1,3};
    svmp::gid_t reserved = INVALID_GID;
    for (size_t f = 0; f < mesh.n_faces(); ++f) {
        if (endpoints(mesh, f) == wall_b) reserved = mesh.face_gids()[f];
    }
    MPI_Allreduce(MPI_IN_PLACE, &reserved, 1, MPI_INT64_T, MPI_MAX, MPI_COMM_WORLD);
    std::vector<svmp::gid_t> ids(mesh.n_faces(), INVALID_GID);
    for (size_t f = 0; f < ids.size(); ++f) {
        const auto e = endpoints(mesh, f);
        if (e == wall_a) {
            ids[f] = reserved;
            mesh.set_boundary_label(f, 73);
        } else if (e == wall_b) {
            mesh.set_boundary_label(f, 85);
        } else if (e == Edge{0, 2}) {
            ids[f] = reserved + 1;
        } else {
            // An explicitly supplied ID may also equal its own canonical number.
            ids[f] = mesh.face_gids()[f];
        }
    }
    mesh.set_face_gids(std::move(ids));
    svmp::gid_t previous = INVALID_GID;
    const auto check = [&] {
        svmp::gid_t low = std::numeric_limits<svmp::gid_t>::max(), high = INVALID_GID;
        for (size_t f = 0; f < mesh.n_faces(); ++f) {
            const auto e = endpoints(mesh, f);
            const auto gid = mesh.base().assigned_face_gid(f);
            EXPECT_GE(gid, 0);
            EXPECT_EQ(mesh.global_to_local_face(gid), f);
            if (e == wall_a) {
                EXPECT_EQ(gid, reserved);
                EXPECT_EQ(mesh.boundary_label(f), 73);
            } else if (e == wall_b) {
                EXPECT_NE(gid, reserved);
                EXPECT_NE(gid, reserved + 1);
                EXPECT_EQ(mesh.boundary_label(f), 85);
                low = high = gid;
            } else if (e == Edge{0, 2}) {
                EXPECT_EQ(gid, reserved + 1);
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, &low, 1, MPI_INT64_T, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &high, 1, MPI_INT64_T, MPI_MAX, MPI_COMM_WORLD);
        EXPECT_EQ(low, high);
        if (previous != INVALID_GID) {
            EXPECT_EQ(high, previous);
        }
        previous = high;
    };
    mesh.build_exchange_patterns();
    check();
    mesh.build_ghost_layer(1);
    EXPECT_EQ(mesh.n_faces(), 5u);
    check();
    mesh.clear_ghosts();
    check();
    mesh.migrate({1-rank});
    EXPECT_EQ(mesh.cell_gids().at(0), 1-rank);
    check();

    // Two supplied faces originally equalled their own canonical hashes.
    // Renumber their shared vertex after migration and verify their provenance.
    const auto before_renumber = mesh.face_gids();
    auto vertices = mesh.vertex_gids();
    for (auto& gid : vertices) if (gid == 2) gid = 102;
    mesh.set_vertex_gids(std::move(vertices));
    mesh.build_exchange_patterns();
    EXPECT_EQ(mesh.face_gids(), before_renumber);
}

TEST(MeshFaceRebuildMPI, PartlyNumberedSharedFacetJoinsItsMissingCorner)
{
    int size = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 2) GTEST_SKIP() << "two cell owners";
    for (int incomplete_rank : {-1, 0, 1}) {
        SCOPED_TRACE(incomplete_rank);
        Mesh mesh{MeshComm(MPI_COMM_WORLD)};
        const CellShape tri{CellFamily::Triangle, 3, 1};
        mesh.build_from_arrays_global_and_partition(2, {0,0, 1,0, 0,1, 1,1},
            {0,3,6}, {0,1,2, 1,3,2}, {tri,tri}, PartitionHint::Cells, 0, {{"partition_method","block"}});
        std::vector<svmp::gid_t> ids(mesh.n_faces());
        for (size_t f = 0; f < ids.size(); ++f) {
            const auto e = endpoints(mesh, f);
            ids[f] = 10 + e[0]*4 + e[1];
        }
        mesh.set_face_gids(std::move(ids));
        auto vertices = mesh.vertex_gids();
        if (incomplete_rank < 0 || incomplete_rank == rank) {
            for (auto& gid : vertices) if (gid == 2) gid = INVALID_GID;
        }
        mesh.set_vertex_gids(std::move(vertices));
        mesh.build_ghost_layer(1);
        EXPECT_EQ(mesh.n_cells(), 2u);
        EXPECT_EQ(mesh.n_ghost_cells(), 1u);
        EXPECT_EQ(mesh.n_vertices(), 4u);
        EXPECT_EQ(mesh.n_faces(), 5u);
        const auto& after = mesh.vertex_gids();
        EXPECT_EQ(std::count(after.begin(), after.end(), INVALID_GID), incomplete_rank < 0 ? 1 : 0);
        const auto seam = mesh.global_to_local_face(16);
        ASSERT_NE(seam, INVALID_INDEX);
        EXPECT_NE(mesh.base().face_cells(seam)[0], INVALID_INDEX);
        EXPECT_NE(mesh.base().face_cells(seam)[1], INVALID_INDEX);
    }
}


TEST(MeshFaceRebuildMPI, IncomingNeighborsShareTheirProvenUnnumberedCorner)
{
    int size = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 4) GTEST_SKIP() << "one owner at each facet of a tetrahedron";

    for (int omitted : {-1, 0, 1, 2}) {
        SCOPED_TRACE(omitted);
        Mesh mesh{MeshComm(MPI_COMM_WORLD)};
        const CellShape tri{CellFamily::Triangle, 3, 1};
        mesh.build_from_arrays_global_and_partition(3, {0,0,0, 1,0,0, 0,1,0, 0,0,1},
            {0,3,6,9,12}, {0,2,1, 0,1,3, 0,3,2, 1,2,3}, {tri,tri,tri,tri},
            PartitionHint::Cells, 0, {{"partition_method","block"}});
        std::vector<svmp::gid_t> faces(mesh.n_faces());
        for (size_t f = 0; f < faces.size(); ++f) {
            const auto e = endpoints(mesh, f);
            faces[f] = e == Edge{omitted, 3} ? INVALID_GID : 10 + e[0]*4 + e[1];
        }
        mesh.set_face_gids(std::move(faces));
        auto vertices = mesh.vertex_gids();
        for (auto& gid : vertices) if (gid == 3) gid = INVALID_GID;
        mesh.set_vertex_gids(std::move(vertices));
        mesh.build_ghost_layer(1);
        // Only the owner opposite the apex can request all three neighbors
        // through fully numbered facets when a radial edge has no ID.
        if (omitted >= 0 && rank != 0) continue;
        EXPECT_EQ(mesh.n_cells(), 4u);
        EXPECT_EQ(mesh.n_ghost_cells(), 3u);
        EXPECT_EQ(mesh.n_vertices(), 4u);
        EXPECT_EQ(mesh.n_faces(), 6u);
        for (size_t f = 0; f < mesh.n_faces(); ++f) {
            EXPECT_NE(mesh.base().face_cells(f)[1], INVALID_INDEX);
            const auto gid = mesh.base().assigned_face_gid(f);
            if (gid != INVALID_GID) {
                EXPECT_EQ(mesh.global_to_local_face(gid), f);
            }
        }
    }
}

TEST(MeshFaceRebuildMPI, PendingGeneratedIdsFollowLateVertexNumbering)
{
    int size = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 2) GTEST_SKIP() << "two cell owners";

    const CellShape tri{CellFamily::Triangle, 3, 1};
    auto base = std::make_shared<MeshBase>();
    const auto coords = rank == 0 ? std::vector<real_t>{0,0, 1,0, 0,1}
                                  : std::vector<real_t>{1,0, 1,1, 0,1};
    base->build_from_arrays(2, coords, {0,3}, {0,1,2}, {tri});
    base->finalize();
    Mesh mesh{std::move(base), MeshComm(MPI_COMM_WORLD)};
    mesh.set_ownership(0, EntityKind::Volume, Ownership::Owned, rank);
    mesh.set_cell_gids({rank});
    mesh.set_vertex_gids(rank == 0 ? std::vector<svmp::gid_t>{INVALID_GID,102,103}
                                   : std::vector<svmp::gid_t>{102,104,103});
    mesh.build_ghost_layer(1);
    ASSERT_EQ(mesh.n_faces(), 5u);
    for (size_t f = 0; f < mesh.n_faces(); ++f) {
        EXPECT_EQ(mesh.base().assigned_face_gid(f) != INVALID_GID, endpoints(mesh, f)[0] != INVALID_GID);
    }
    auto vertices = mesh.vertex_gids();
    for (auto& gid : vertices) if (gid == INVALID_GID) gid = 101;
    mesh.set_vertex_gids(std::move(vertices));
    mesh.build_exchange_patterns();
    for (size_t f = 0; f < mesh.n_faces(); ++f) {
        // The production canonical ID hashes sorted vertex IDs, preceded by their count.
        const auto e = endpoints(mesh, f);
        std::uint64_t hash = 1469598103934665603ULL;
        for (auto value : {svmp::gid_t{2}, e[0], e[1]})
            hash = (hash ^ static_cast<std::uint64_t>(value)) * 1099511628211ULL;
        const auto canonical = static_cast<svmp::gid_t>(hash & 0x7fffffffffffffffULL);
        EXPECT_EQ(mesh.base().assigned_face_gid(f), canonical);
        EXPECT_EQ(mesh.global_to_local_face(canonical), f);
    }
}

TEST(MeshFaceRebuildMPI, ExchangePropagatesTheSuppliedIdOfAFullyIdentifiedFacet)
{
    int size = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 2) GTEST_SKIP() << "two cell owners";

    const CellShape tri{CellFamily::Triangle, 3, 1};
    for (int provider : {0, 1}) {
        for (svmp::gid_t incomplete : {INVALID_GID, svmp::gid_t{0}, svmp::gid_t{3}}) {
            SCOPED_TRACE(::testing::Message() << "provider " << provider << " missing " << incomplete);
            Mesh mesh{MeshComm(MPI_COMM_WORLD)};
            mesh.build_from_arrays_global_and_partition(2, {0,0, 1,0, 0,1, 1,1},
                {0,3,6}, {0,1,2, 2,1,3}, {tri,tri}, PartitionHint::Cells, 0, {{"partition_method","block"}});
            std::vector<svmp::gid_t> ids(mesh.n_faces(), INVALID_GID);
            index_t seam = INVALID_INDEX;
            for (size_t f = 0; f < ids.size(); ++f) {
                if (endpoints(mesh, f) == Edge{1,2}) {
                    seam = static_cast<index_t>(f);
                    if (rank == provider) ids[f] = 12;
                }
            }
            mesh.set_face_gids(std::move(ids));
            auto vertices = mesh.vertex_gids();
            for (auto& gid : vertices) if (gid == incomplete) gid = INVALID_GID;
            if (rank == 1 && provider == 1 && incomplete == 3) {
                EXPECT_EQ(vertices.back(), INVALID_GID);
                vertices.pop_back();
            }
            mesh.set_vertex_gids(std::move(vertices));
            mesh.build_exchange_patterns();
            EXPECT_EQ(mesh.n_cells(), 1u);
            EXPECT_EQ(mesh.global_to_local_face(12), seam);
            EXPECT_EQ(mesh.base().assigned_face_gid(static_cast<size_t>(seam)), 12);
            EXPECT_TRUE(mesh.base().face_gid_is_supplied(static_cast<size_t>(seam)));
            for (size_t f = 0; f < mesh.n_faces(); ++f) {
                const auto row = mesh.base().face_vertices(static_cast<index_t>(f));
                const auto& numbers = mesh.vertex_gids();
                if (std::any_of(row.begin(), row.end(), [&](index_t v) {
                    const auto i = static_cast<size_t>(v);
                    return i >= numbers.size() || numbers[i] == INVALID_GID;
                })) {
                    EXPECT_EQ(mesh.base().assigned_face_gid(f), INVALID_GID);
                }
            }
        }
    }
}

TEST(MeshFaceRebuildMPI, RejectsDifferentNumberedFacetsWithTheSameCanonicalHashCollectively)
{
    int size = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 2) GTEST_SKIP() << "two cell owners";

    const CellShape tri{CellFamily::Triangle, 3, 1};
    // The current canonical hash maps edges (0,1) and (1,1099511628382) to the same number.
    constexpr svmp::gid_t third = 1099511628382LL;
    for (bool split : {false, true}) {
        SCOPED_TRACE(split ? "collision across owners" : "collision on one owner");
        auto base = std::make_shared<MeshBase>();
        base->build_from_arrays(2, {0,0, 1,0, 0,1}, {0,3}, {0,1,2}, {tri});
        MeshFinalizeOptions options{};
        options.edge_storage = false;
        base->finalize(options);
        Mesh mesh{std::move(base), MeshComm(MPI_COMM_WORLD)};
        mesh.set_ownership(0, EntityKind::Volume, Ownership::Owned, rank);
        mesh.set_cell_gids({7+rank});
        mesh.set_vertex_gids(rank == 0 ? std::vector<svmp::gid_t>{0,1,split ? 42 : third}
                                      : split ? std::vector<svmp::gid_t>{1,third,64}
                                              : std::vector<svmp::gid_t>{10,11,12});
        const auto before = mesh.face_gids();
        try {
            mesh.build_exchange_patterns();
            ADD_FAILURE() << "the two different facets received the same canonical ID";
        } catch (const std::runtime_error& error) {
            EXPECT_NE(std::string(error.what()).find("canonical face GID collision"), std::string::npos);
        }
        EXPECT_EQ(mesh.face_gids(), before);
        EXPECT_THROW(mesh.migrate({1-rank}), std::runtime_error);
        EXPECT_EQ(mesh.cell_gids().at(0), 7+rank);
    }
}

} // namespace
#endif
