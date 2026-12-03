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
#include <set>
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


TEST(MeshFaceRebuildMPI, AShortVertexTableKeepsTheOwnedWallThroughHaloAndClear)
{
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) GTEST_SKIP() << "two cell owners";
    const CellShape tri{CellFamily::Triangle, 3, 1};
    for (int short_rank : {0, 1}) {
        for (bool truncate : {false, true}) {
            for (int provider : {0, 1}) {
                SCOPED_TRACE(::testing::Message() << short_rank << " short table " << truncate << " provider " << provider);
                auto base = std::make_shared<MeshBase>();
                auto coords = rank == 0 ? std::vector<real_t>{1,0, 0,1, 0,0}
                                        : std::vector<real_t>{0,1, 1,0, 1,1};
                base->build_from_arrays(2, coords, {0,3}, {0,1,2}, {tri});
                base->finalize();
                Mesh mesh{std::move(base), MeshComm(MPI_COMM_WORLD)};
                mesh.set_cell_gids({rank});
                mesh.set_ownership(0, EntityKind::Volume, Ownership::Owned, rank);
                auto ids = rank == 0 ? std::vector<svmp::gid_t>{1,2,0} : std::vector<svmp::gid_t>{2,1,3};
                mesh.set_vertex_gids(ids);
                std::vector<svmp::gid_t> faces(mesh.n_faces(), INVALID_GID);
                for (size_t f = 0; f < faces.size(); ++f) {
                    const auto e = endpoints(mesh, f);
                    if (rank == provider && e == Edge{1,2}) faces[f] = 12;
                    if (rank == short_rank && (e == Edge{0,1} || e == Edge{1,3})) mesh.set_boundary_label(f, 73);
                }
                if (rank == provider) mesh.set_face_gids(std::move(faces));
                if (rank == short_rank) {
                    if (truncate) ids.pop_back();
                    else ids.back() = INVALID_GID;
                }
                mesh.set_vertex_gids(std::move(ids));
                auto check = [&](bool halo) {
                    const auto seam = mesh.global_to_local_face(12);
                    EXPECT_NE(seam, INVALID_INDEX);
                    if (seam != INVALID_INDEX) {
                        EXPECT_EQ(mesh.base().face_cells(seam)[1] != INVALID_INDEX, halo);
                    }
                    EXPECT_EQ(mesh.n_faces(), halo ? 5u : 3u);
                    EXPECT_EQ(mesh.n_vertices(), halo ? 4u : 3u);
                    std::set<std::array<real_t,2>> positions;
                    const auto& x = mesh.base().X_ref();
                    for (size_t v = 0; v < mesh.n_vertices(); ++v) positions.insert({x[2*v],x[2*v+1]});
                    EXPECT_EQ(positions.size(), mesh.n_vertices());
                    int marked = 0;
                    FE::assembly::MeshAccess(mesh).forEachBoundaryFace(73, [&](auto,auto) { ++marked; });
                    MPI_Allreduce(MPI_IN_PLACE, &marked, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
                    EXPECT_EQ(marked, 1);
                };
                mesh.build_exchange_patterns();
                check(false);
                mesh.build_ghost_layer(1);
                check(true);
                mesh.clear_ghosts();
                check(false);
            }
        }
    }
}

TEST(MeshFaceRebuildMPI, TheProviderCanRenumberAnInheritedSeam)
{
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) GTEST_SKIP() << "two cell owners";
    const CellShape tri{CellFamily::Triangle, 3, 1};
    for (int provider : {0,1}) {
        for (bool halo_first : {false,true}) {
            Mesh mesh{MeshComm(MPI_COMM_WORLD)};
            mesh.build_from_arrays_global_and_partition(2, {0,0, 1,0, 0,1, 1,1},
                {0,3,6}, {0,1,2, 2,1,3}, {tri,tri}, PartitionHint::Cells, 0, {{"partition_method","block"}});
            const auto seam = [&] {
                for (size_t f = 0; f < mesh.n_faces(); ++f)
                    if (endpoints(mesh,f) == Edge{1,2}) return static_cast<index_t>(f);
                return INVALID_INDEX;
            };
            const auto original = mesh.face_gids().at(static_cast<size_t>(seam()));
            auto assign = [&](svmp::gid_t gid) {
                std::vector<svmp::gid_t> ids(mesh.n_faces(), INVALID_GID);
                if (rank == provider) ids[static_cast<size_t>(seam())] = gid;
                mesh.set_face_gids(std::move(ids));
            };
            for (size_t f = 0; f < mesh.n_faces(); ++f) {
                if (endpoints(mesh,f) == Edge{0,1}) mesh.set_boundary_label(f, 73);
            }
            int current_provider = provider;
            auto check = [&](svmp::gid_t gid) {
                const auto row = static_cast<size_t>(seam());
                EXPECT_EQ(mesh.base().face_gid_source(row),
                          rank == current_provider ? MeshBase::LocalFaceGid : MeshBase::InheritedFaceGid);
                EXPECT_EQ(mesh.base().assigned_face_gid(row), gid);
                EXPECT_EQ(mesh.global_to_local_face(gid), seam());
                int marked = 0;
                FE::assembly::MeshAccess(mesh).forEachBoundaryFace(73, [&](auto,auto) { ++marked; });
                MPI_Allreduce(MPI_IN_PLACE, &marked, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
                EXPECT_EQ(marked, 1);
            };
            assign(original);
            mesh.build_exchange_patterns();
            if (halo_first) {
                mesh.build_ghost_layer(1);
                mesh.clear_ghosts();
            }
            check(original);
            if (rank == provider) assign(12);
            mesh.build_exchange_patterns();
            check(12);
            mesh.build_ghost_layer(1);
            check(12);
            mesh.clear_ghosts();
            check(12);
            mesh.migrate({1-rank});
            current_provider = 1-provider;
            check(12);
            if (rank == current_provider) {
                std::vector<svmp::gid_t> ids(mesh.n_faces(), INVALID_GID);
                ids[static_cast<size_t>(seam())] = 75;
                mesh.set_face_gids(std::move(ids));
            }
            mesh.build_exchange_patterns();
            check(75);
        }
    }
}

TEST(MeshFaceRebuildMPI, EstablishedSeamSurvivesMissingEndpointAndProviderRenumbering)
{
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) GTEST_SKIP() << "two cell owners";
    const CellShape tri{CellFamily::Triangle, 3, 1};
    for (const int provider : {0, 1}) {
        for (const int partial : {0, 1}) {
            SCOPED_TRACE(::testing::Message() << "provider " << provider << " partial " << partial);
            auto base = std::make_shared<MeshBase>();
            // Compact, independently ordered coordinate tables. The shared endpoint is last.
            base->build_from_arrays(2, rank == 0 ? std::vector<real_t>{0,0, 0,1, 1,0}
                                                 : std::vector<real_t>{0,1, 1,1, 1,0},
                                    {0,3}, {0,2,1}, {tri});
            base->finalize();
            Mesh mesh{std::move(base), MeshComm(MPI_COMM_WORLD)};
            mesh.set_ownership(0, EntityKind::Volume, Ownership::Owned, rank);
            mesh.set_vertex_gids({rank == 0 ? 0 : 2, rank == 0 ? 2 : 3, 1});
            mesh.set_cell_gids({10 + rank});
            const auto seam = [&]() -> index_t {
                for (index_t f = 0; f < static_cast<index_t>(mesh.n_faces()); ++f) {
                    const auto& x = mesh.base().X_ref();
                    const auto vertices = mesh.base().face_vertices(f);
                    if (std::all_of(vertices.begin(), vertices.end(), [&](index_t v) {
                        const size_t i = 2 * static_cast<size_t>(v);
                        return x[i] + x[i+1] == 1;
                    })) return f;
                }
                return INVALID_INDEX;
            };
            auto supply = [&](svmp::gid_t id) {
                if (rank == provider) {
                    std::vector<svmp::gid_t> ids(mesh.n_faces(), INVALID_GID);
                    ids.at(static_cast<size_t>(seam())) = id;
                    mesh.set_face_gids(std::move(ids));
                }
            };
            const auto check = [&](svmp::gid_t id, bool halo) {
                const auto f = seam();
                EXPECT_EQ(mesh.global_to_local_face(id), f);
                EXPECT_EQ(mesh.base().assigned_face_gid(static_cast<size_t>(f)), id);
                EXPECT_EQ(mesh.n_ghost_cells(), halo ? 1u : 0u);
                EXPECT_EQ(mesh.base().face_cells(f)[1] != INVALID_INDEX, halo);
            };
            supply(12);
            mesh.build_exchange_patterns();
            check(12, false);
            if (rank == partial) {
                auto vertices = mesh.vertex_gids();
                vertices.pop_back();
                mesh.set_vertex_gids(std::move(vertices));
            }
            mesh.build_exchange_patterns();
            check(12, false);
            supply(75);
            mesh.build_exchange_patterns();
            check(75, false);
            EXPECT_EQ(mesh.global_to_local_face(12), INVALID_INDEX);
            mesh.build_ghost_layer(1);
            check(75, true);
            mesh.clear_ghosts();
            check(75, false);
            if (rank == provider) mesh.set_face_gids({});
            mesh.build_exchange_patterns();
            EXPECT_EQ(mesh.global_to_local_face(75), INVALID_INDEX);
        }
    }
}

TEST(MeshFaceRebuildMPI, WallNumberSurvivesRemovalOfItsSupplyingGhost)
{
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) GTEST_SKIP() << "two cell owners";
    const CellShape tri{CellFamily::Triangle, 3, 1};
    for (bool swap : {false, true}) {
        for (int provider : {0, 1}) {
            SCOPED_TRACE(::testing::Message() << "swap " << swap << " provider " << provider);
            Mesh mesh{MeshComm(MPI_COMM_WORLD)};
            mesh.build_from_arrays_global_and_partition(2, {0,0, 1,0, 0,1, 1,1},
                {0,3,6}, {0,1,2, 2,1,3}, {tri,tri}, PartitionHint::Cells, 1, {{"partition_method","block"}});
            auto wall = [&]() -> index_t {
                for (index_t f = 0; f < static_cast<index_t>(mesh.n_faces()); ++f)
                    if (endpoints(mesh, f) == Edge{0,1}) return f;
                return INVALID_INDEX;
            };
            if (rank == 0) mesh.set_boundary_label(wall(), 73);
            auto edge_ids = mesh.edge_gids();
            for (size_t e = 0; e < edge_ids.size(); ++e) {
                const auto v = mesh.base().edge_vertices(static_cast<index_t>(e));
                const auto a = mesh.vertex_gids().at(static_cast<size_t>(v[0]));
                const auto b = mesh.vertex_gids().at(static_cast<size_t>(v[1]));
                if (std::min(a,b) == 0 && std::max(a,b) == 1) {
                    edge_ids[e] = 81;
                    mesh.set_edge_label(static_cast<index_t>(e), 71);
                }
            }
            mesh.set_edge_gids(std::move(edge_ids));
            if (rank == provider) {
                std::vector<svmp::gid_t> ids(mesh.n_faces(), INVALID_GID);
                ids.at(static_cast<size_t>(wall())) = 12;
                mesh.set_face_gids(std::move(ids));
            }
            mesh.build_exchange_patterns();
            EXPECT_EQ(mesh.global_to_local_face(12), wall());
            if (swap) {
                std::vector<rank_t> destinations;
                for (const auto gid : mesh.cell_gids()) destinations.push_back(1 - gid);
                mesh.migrate(destinations);
            } else {
                mesh.clear_ghosts();
            }
            const auto check = [&] {
                const auto f = wall();
                EXPECT_EQ(mesh.global_to_local_face(12), f);
                if (f != INVALID_INDEX) {
                    EXPECT_EQ(mesh.base().assigned_face_gid(static_cast<size_t>(f)), 12);
                    EXPECT_EQ(mesh.base().face_cells(f)[1], INVALID_INDEX);
                    const auto edge = mesh.global_to_local_edge(81);
                    EXPECT_NE(edge, INVALID_INDEX);
                    if (edge != INVALID_INDEX) { EXPECT_EQ(mesh.edge_label(edge), 71); }
                }
                if (rank == static_cast<int>(swap)) {
                    EXPECT_NE(f, INVALID_INDEX);
                    if (f != INVALID_INDEX) { EXPECT_EQ(mesh.boundary_label(f), 73); }
                }
            };
            check();
            mesh.build_ghost_layer(1);
            check();
            // A provider on an owned cell follows that cell during migration.
            // A provider on a discarded ghost can write again on its rebuilt halo.
            const int writer = swap && provider == 0 ? 1 : provider;
            if (rank == writer) {
                auto numbers = mesh.vertex_gids();
                std::replace(numbers.begin(), numbers.end(), svmp::gid_t{1}, INVALID_GID);
                mesh.set_vertex_gids(std::move(numbers));
                std::vector<svmp::gid_t> ids(mesh.n_faces(), INVALID_GID);
                ids.at(static_cast<size_t>(mesh.global_to_local_face(12))) = 76;
                mesh.set_face_gids(std::move(ids));
            }
            mesh.build_exchange_patterns();
            EXPECT_NE(mesh.global_to_local_face(76), INVALID_INDEX);
            EXPECT_EQ(mesh.global_to_local_face(12), INVALID_INDEX);
        }
    }
}

TEST(MeshFaceRebuildMPI, SplittingTheProviderPartitionKeepsOneAuthoritativeCopy)
{
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) GTEST_SKIP() << "two cell owners";

    const CellShape tri{CellFamily::Triangle, 3, 1};
    auto base = std::make_shared<MeshBase>();
    if (rank == 0) {
        base->build_from_arrays(2, {0,0, 1,0, 0,1, 1,1}, {0,3,6}, {0,1,2, 2,1,3}, {tri,tri});
        base->set_vertex_gids({0,1,2,3});
        base->set_cell_gids({0,1});
    } else {
        base->build_from_arrays(2, {3,0, 4,0, 3,1}, {0,3}, {0,1,2}, {tri});
        base->set_vertex_gids({10,11,12});
        base->set_cell_gids({2});
    }
    base->finalize();
    Mesh mesh{std::move(base), MeshComm(MPI_COMM_WORLD)};
    for (size_t c = 0; c < mesh.n_cells(); ++c) {
        mesh.set_ownership(static_cast<index_t>(c), EntityKind::Volume, Ownership::Owned, rank);
    }
    const auto supply = [&](svmp::gid_t gid) {
        std::vector<svmp::gid_t> ids(mesh.n_faces(), INVALID_GID);
        for (size_t f = 0; f < ids.size(); ++f) {
            if (endpoints(mesh, static_cast<index_t>(f)) == Edge{1,2}) ids[f] = gid;
        }
        mesh.set_face_gids(std::move(ids));
    };
    if (rank == 0) supply(12);
    mesh.build_exchange_patterns();
    mesh.migrate(rank == 0 ? std::vector<rank_t>{0,1} : std::vector<rank_t>{1});
    const auto check = [&](svmp::gid_t gid) {
        const auto face = mesh.global_to_local_face(gid);
        EXPECT_NE(face, INVALID_INDEX);
        if (face != INVALID_INDEX) {
            EXPECT_EQ(endpoints(mesh, face), (Edge{1,2}));
            EXPECT_EQ(mesh.base().face_gid_source(static_cast<size_t>(face)),
                      rank == 0 ? MeshBase::LocalFaceGid : MeshBase::InheritedFaceGid);
        }
    };
    check(12);
    if (rank == 0) supply(75);
    mesh.build_exchange_patterns();
    check(75);
}

TEST(MeshFaceRebuildMPI, ExplicitlyNumberedHashCollidersMigrateWithTheirMetadata)
{
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) GTEST_SKIP() << "two cell owners";
    const CellShape tri{CellFamily::Triangle, 3, 1};
    auto base = std::make_shared<MeshBase>();
    base->build_from_arrays(2, {0,0,1,0,0,1}, {0,3}, {0,1,2}, {tri});
    MeshFinalizeOptions options{};
    options.edge_storage = false;
    base->finalize(options);
    Mesh mesh{std::move(base), MeshComm(MPI_COMM_WORLD)};
    mesh.set_ownership(0, EntityKind::Volume, Ownership::Owned, rank);
    mesh.set_cell_gids({7+rank});
    mesh.set_vertex_gids(rank == 0 ? std::vector<svmp::gid_t>{0,1,1099511628382LL}
                                  : std::vector<svmp::gid_t>{5,6,29});
    const auto number = [](Edge edge) -> svmp::gid_t {
        if (edge == Edge{0,1}) return 100;
        if (edge == Edge{1,1099511628382LL}) return 101;
        if (edge == Edge{0,1099511628382LL}) return 102;
        if (edge == Edge{5,6}) return 103;
        if (edge == Edge{6,29}) return 104;
        return 105;
    };
    auto field = mesh.attach_field(EntityKind::Face, "wall", FieldScalarType::Int32, 1);
    std::vector<svmp::gid_t> ids(mesh.n_faces());
    for (size_t f = 0; f < ids.size(); ++f) {
        const auto id = number(endpoints(mesh,f));
        ids[f] = id;
        if (id == 100 || id == 101) mesh.set_boundary_label(f, id == 100 ? 73 : 85);
        if (id == 100) mesh.add_to_set(EntityKind::Face, "selected", f);
        mesh.field_data_as<std::int32_t>(field)[f] = static_cast<std::int32_t>(id);
    }
    const auto valid = ids;
    if (rank == 0) ids[0] = ids[1];
    mesh.set_face_gids(std::move(ids));
    EXPECT_THROW(mesh.migrate({1-rank}), std::runtime_error);
    EXPECT_EQ(mesh.cell_gids().at(0), 7+rank);
    mesh.set_face_gids(valid);
    mesh.build_exchange_patterns();
    mesh.migrate({1-rank});
    EXPECT_EQ(mesh.cell_gids().at(0), 8-rank);
    EXPECT_EQ(mesh.n_edges(), 0u);
    field = mesh.field_handle(EntityKind::Face, "wall");
    for (size_t f = 0; f < mesh.n_faces(); ++f) {
        const auto id = number(endpoints(mesh,f));
        EXPECT_EQ(mesh.base().assigned_face_gid(f), id);
        EXPECT_EQ(mesh.global_to_local_face(id), f);
        EXPECT_EQ(mesh.boundary_label(f), id == 100 ? 73 : id == 101 ? 85 : INVALID_LABEL);
        EXPECT_EQ(mesh.field_data_as<std::int32_t>(field)[f], id);
        if (id == 100) {
            EXPECT_EQ(mesh.get_set(EntityKind::Face, "selected"), std::vector<index_t>({static_cast<index_t>(f)}));
        }
    }
}

TEST(MeshFaceRebuildMPI, OptionalEdgeStorageMigratesExplicitNumbersOrRejectsAmbiguityCollectively)
{
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) GTEST_SKIP() << "two cell owners";
    const CellShape tri{CellFamily::Triangle, 3, 1};
    for (bool collision : {false, true}) {
        for (bool number_collider_edges : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "collision " << collision << " numbered " << number_collider_edges);
            auto base = std::make_shared<MeshBase>();
            base->build_from_arrays(2, {0,0, 1,0, 0,1}, {0,3}, {0,1,2}, {tri});
            MeshFinalizeOptions options{};
            options.edge_storage = rank == 1 || number_collider_edges;
            base->finalize(options);
            Mesh mesh{std::move(base), MeshComm(MPI_COMM_WORLD)};
            mesh.set_ownership(0, EntityKind::Volume, Ownership::Owned, rank);
            mesh.set_cell_gids({7+rank});
            mesh.set_vertex_gids(rank ? std::vector<svmp::gid_t>{5,6,29}
                                      : std::vector<svmp::gid_t>{0,1,collision ? 1099511628382LL : 17});
            auto face_ids = mesh.face_gids();
            for (size_t f = 0; f < face_ids.size(); ++f) {
                face_ids[f] = 100 + rank*3 + static_cast<svmp::gid_t>(f);
                mesh.set_boundary_label(static_cast<index_t>(f), static_cast<label_t>(face_ids[f] - 27));
            }
            mesh.set_face_gids(face_ids);
            auto edge_ids = mesh.edge_gids();
            if (!edge_ids.empty()) {
                const auto field = mesh.attach_field(EntityKind::Edge, "tag", FieldScalarType::Int32, 1);
                for (size_t e = 0; e < edge_ids.size(); ++e) {
                    edge_ids[e] = 200 + rank*3 + static_cast<svmp::gid_t>(e);
                    mesh.set_edge_label(static_cast<index_t>(e), static_cast<label_t>(edge_ids[e] - 100));
                    mesh.field_data_as<std::int32_t>(field)[e] = static_cast<std::int32_t>(edge_ids[e]);
                }
                mesh.add_to_set(EntityKind::Edge, "rim", 0);
                mesh.set_edge_gids(edge_ids);
            }
            mesh.build_exchange_patterns();
            if (collision && !number_collider_edges) {
                EXPECT_THROW(mesh.migrate({1-rank}), std::runtime_error);
                EXPECT_EQ(mesh.cell_gids(), std::vector<svmp::gid_t>{7+rank});
                EXPECT_EQ(mesh.face_gids(), face_ids);
                EXPECT_EQ(mesh.edge_gids(), edge_ids);
                continue;
            }
            mesh.migrate({1-rank});
            EXPECT_EQ(mesh.cell_gids(), std::vector<svmp::gid_t>{8-rank});
            EXPECT_EQ(mesh.n_edges(), 3u);
            for (size_t f = 0; f < mesh.n_faces(); ++f) {
                const auto id = mesh.face_gids()[f];
                EXPECT_EQ(mesh.boundary_label(f), id-27);
                EXPECT_EQ(mesh.global_to_local_face(id), f);
            }
            if (rank == 0 || number_collider_edges) {
                const auto field = mesh.field_handle(EntityKind::Edge, "tag");
                for (int e = 0; e < 3; ++e) {
                    const auto id = 200 + (1-rank)*3 + e;
                    const auto row = mesh.global_to_local_edge(id);
                    EXPECT_NE(row, INVALID_INDEX);
                    if (row == INVALID_INDEX) continue;
                    EXPECT_EQ(mesh.edge_label(row), id-100);
                    EXPECT_EQ(mesh.field_data_as<std::int32_t>(field)[row], id);
                    if (e == 0) { EXPECT_EQ(mesh.get_set(EntityKind::Edge, "rim"), std::vector<index_t>{row}); }
                }
            }
        }
    }
}

index_t edge_with_endpoints(const Mesh& mesh, Edge pair)
{
    for (index_t e = 0; e < static_cast<index_t>(mesh.n_edges()); ++e) {
        const auto rows = mesh.base().edge_vertices(e);
        Edge key{mesh.vertex_gids().at(rows[0]), mesh.vertex_gids().at(rows[1])};
        std::sort(key.begin(), key.end());
        if (pair == key) return e;
    }
    return INVALID_INDEX;
}

TEST(MeshFaceRebuildMPI, MigrationReconcilesEdgeAuthorityByEndpointPair)
{
    int size = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 2) GTEST_SKIP() << "two cell owners";
    const CellShape tri{CellFamily::Triangle, 3, 1};
    for (bool conflict : {false, true}) {
        for (int provider : {0, 1}) {
            SCOPED_TRACE(::testing::Message() << "provider " << provider << " conflict " << conflict);
            auto base = std::make_shared<MeshBase>();
            if (rank == 0) {
                base->build_from_arrays(2, {0,0, 1,0, 0,1}, {0,3}, {0,1,2}, {tri});
                base->set_vertex_gids({10,11,12});
                base->set_cell_gids({100});
            } else {
                base->build_from_arrays(2, {0,1, 1,0, 1,1, 3,0, 4,0, 3,1},
                                        {0,3,6}, {0,1,2,3,4,5}, {tri,tri});
                base->set_vertex_gids({12,11,13,20,21,22});
                base->set_cell_gids({101,102});
            }
            base->finalize();
            Mesh mesh{std::move(base), MeshComm(MPI_COMM_WORLD)};
            for (size_t c = 0; c < mesh.n_cells(); ++c)
                mesh.set_ownership(c, EntityKind::Volume, Ownership::Owned, rank);
            mesh.build_exchange_patterns();
            const auto seam = edge_with_endpoints(mesh, {11,12});
            const auto generated = mesh.edge_gids().at(seam);
            auto other = edge_with_endpoints(mesh, rank ? Edge{11,13} : Edge{10,11});
            if (rank == provider || conflict) {
                std::vector<svmp::gid_t> ids(mesh.n_edges(), INVALID_GID);
                // A deliberate write of the hash is a real second assignment.
                ids[seam] = rank == provider ? 81 : generated;
                if (rank == provider) ids[other] = generated;
                mesh.set_edge_gids(std::move(ids));
            }
            if (!conflict) mesh.build_exchange_patterns();
            auto h = mesh.attach_field(EntityKind::Edge, "sample", FieldScalarType::Int32, 1);
            std::fill_n(mesh.field_data_as<std::int32_t>(h), mesh.n_edges(), 0);
            mesh.field_data_as<std::int32_t>(h)[seam] = 12345;
            mesh.set_edge_label(seam,71);
            mesh.add_to_set(EntityKind::Edge, "shared", seam);
            const auto owners = rank ? std::vector<rank_t>{0,1} : std::vector<rank_t>{0};
            if (conflict) {
                const auto cells = mesh.cell_gids();
                const auto ids = mesh.edge_gids();
                EXPECT_THROW(mesh.migrate(owners), std::runtime_error);
                EXPECT_EQ(mesh.cell_gids(), cells);
                EXPECT_EQ(mesh.edge_gids(), ids);
            } else {
                mesh.migrate(owners);
                EXPECT_EQ(mesh.n_cells(), rank ? 1u : 2u);
                if (rank) continue;
                const auto physical = edge_with_endpoints(mesh, {11,12});
                EXPECT_EQ(mesh.global_to_local_edge(81), physical);
                other = edge_with_endpoints(mesh, provider ? Edge{11,13} : Edge{10,11});
                EXPECT_EQ(mesh.global_to_local_edge(generated), other);
                EXPECT_EQ(mesh.edge_label(other), INVALID_LABEL);
            }
            const auto physical = edge_with_endpoints(mesh, {11,12});
            h = mesh.field_handle(EntityKind::Edge, "sample");
            EXPECT_EQ(mesh.edge_label(physical), 71);
            EXPECT_EQ(mesh.get_set(EntityKind::Edge, "shared"), std::vector<index_t>{physical});
            EXPECT_EQ(mesh.field_data_as<std::int32_t>(h)[physical], 12345);
        }
    }
}

TEST(MeshFaceRebuildMPI, HaloRetainsMetadataFromTheNumberedEdge)
{
    int size = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 2) GTEST_SKIP() << "two cell owners";

    enum class Recipient { ZeroField, MatchingAssignment, MissingField };
    for (auto recipient : {Recipient::ZeroField, Recipient::MatchingAssignment, Recipient::MissingField}) {
        for (int provider : {0, 1}) {
            SCOPED_TRACE(::testing::Message() << "provider " << provider
                                              << " recipient " << static_cast<int>(recipient));
            Mesh mesh{MeshComm(MPI_COMM_WORLD)};
            const CellShape tri{CellFamily::Triangle, 3, 1};
            mesh.build_from_arrays_global_and_partition(2, {0,0, 1,0, 0,1, 1,1},
                {0,3,6}, {0,1,2, 1,3,2}, {tri,tri}, PartitionHint::Cells, 0,
                {{"partition_method","block"}});
            const Edge seam{1,2};
            const Edge exterior = provider ? Edge{1,3} : Edge{0,1};
            auto shared = edge_with_endpoints(mesh, seam);
            const auto original_id = mesh.edge_gids().at(static_cast<size_t>(shared));
            std::vector<svmp::gid_t> ids(mesh.n_edges(), INVALID_GID);
            if (rank == provider || recipient == Recipient::MatchingAssignment)
                ids.at(static_cast<size_t>(shared)) = 81;
            if (rank == provider) {
                const auto other = edge_with_endpoints(mesh, exterior);
                ids.at(static_cast<size_t>(other)) = original_id;
                mesh.set_edge_label(other, 87);
                mesh.add_to_set(EntityKind::Edge, "exterior", other);
                mesh.set_edge_label(shared, 71);
                mesh.add_to_set(EntityKind::Edge, "selected", shared);
            } else if (recipient == Recipient::MatchingAssignment) {
                mesh.set_edge_label(shared, 72);
            }
            mesh.set_edge_gids(std::move(ids));
            if (rank == provider || recipient != Recipient::MissingField) {
                const auto tag = mesh.attach_field(EntityKind::Edge, "tag", FieldScalarType::Int32, 1);
                auto* values = mesh.field_data_as<std::int32_t>(tag);
                std::fill_n(values, mesh.n_edges(), 0);
                if (rank == provider) {
                    values[shared] = 12345;
                    values[edge_with_endpoints(mesh, exterior)] = 23456;
                }
            }
            mesh.build_ghost_layer(1);
            EXPECT_EQ(mesh.n_cells(), 2u);
            EXPECT_EQ(mesh.n_ghost_cells(), 1u);
            shared = edge_with_endpoints(mesh, seam);
            const auto other = edge_with_endpoints(mesh, exterior);
            EXPECT_EQ(mesh.global_to_local_edge(81), shared);
            EXPECT_EQ(mesh.global_to_local_edge(original_id), other);
            const bool keep_local = rank != provider && recipient == Recipient::MatchingAssignment;
            EXPECT_EQ(mesh.edge_label(shared), keep_local ? 72 : 71);
            EXPECT_EQ(mesh.edge_label(other), 87);
            EXPECT_EQ(mesh.get_set(EntityKind::Edge, "selected"), std::vector<index_t>{shared});
            EXPECT_EQ(mesh.get_set(EntityKind::Edge, "exterior"), std::vector<index_t>{other});
            const auto tag = mesh.field_handle(EntityKind::Edge, "tag");
            const auto* values = mesh.field_data_as<std::int32_t>(tag);
            EXPECT_NE(values, nullptr);
            if (values) {
                EXPECT_EQ(values[shared], keep_local ? 0 : 12345);
                EXPECT_EQ(values[other], 23456);
            }
            mesh.clear_ghosts();
            EXPECT_EQ(mesh.n_ghost_cells(), 0u);
            shared = edge_with_endpoints(mesh, seam);
            EXPECT_EQ(mesh.global_to_local_edge(81), shared);
            EXPECT_EQ(mesh.global_to_local_edge(original_id), edge_with_endpoints(mesh, exterior));
            EXPECT_EQ(mesh.edge_label(shared), keep_local ? 72 : 71);
            EXPECT_EQ(mesh.get_set(EntityKind::Edge, "selected"), std::vector<index_t>{shared});
            const auto kept = mesh.field_handle(EntityKind::Edge, "tag");
            const auto* kept_values = mesh.field_data_as<std::int32_t>(kept);
            EXPECT_NE(kept_values, nullptr);
            if (kept_values) EXPECT_EQ(kept_values[shared], keep_local ? 0 : 12345);
        }
    }
}

TEST(MeshFaceRebuildMPI, HaloRetainsSuppliedEdgeMetadataAcrossIncomingNeighbors)
{
    int size = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 4) GTEST_SKIP() << "four tetrahedra around one edge";

    for (int provider : {0, 2}) {
        SCOPED_TRACE(provider);
        Mesh mesh{MeshComm(MPI_COMM_WORLD)};
        const CellShape tet{CellFamily::Tetra, 4, 1};
        mesh.build_from_arrays_global_and_partition(3,
            {0,0,-1, 0,0,1, 1,0,0, 0,1,0, -1,0,0, 0,-1,0},
            {0,4,8,12,16}, {0,1,2,3, 0,1,3,4, 0,1,4,5, 0,1,5,2},
            {tet,tet,tet,tet}, PartitionHint::Cells, 0, {{"partition_method","block"}});
        auto seam = edge_with_endpoints(mesh, {0,1});
        const auto field = mesh.attach_field(EntityKind::Edge, "tag", FieldScalarType::Int32, 1);
        mesh.field_data_as<std::int32_t>(field)[seam] = 0;
        if (rank == provider) {
            std::vector<svmp::gid_t> ids(mesh.n_edges(), INVALID_GID);
            ids.at(static_cast<size_t>(seam)) = 81;
            mesh.set_edge_gids(std::move(ids));
            mesh.set_edge_label(seam, 71);
            mesh.field_data_as<std::int32_t>(field)[seam] = 12345;
        }
        mesh.build_ghost_layer(1);
        EXPECT_EQ(mesh.n_ghost_cells(), 2u);
        // The opposite tetrahedron is outside the supplier's one-layer halo.
        if ((rank + 2) % 4 == provider) continue;
        seam = edge_with_endpoints(mesh, {0,1});
        EXPECT_EQ(mesh.global_to_local_edge(81), seam);
        EXPECT_EQ(mesh.edge_label(seam), 71);
        const auto merged = mesh.field_handle(EntityKind::Edge, "tag");
        EXPECT_EQ(mesh.field_data_as<std::int32_t>(merged)[seam], 12345);
    }
}

TEST(MeshFaceRebuildMPI, RejectedHaloKeepsThePublishedPartition)
{
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2 && size != 4) GTEST_SKIP() << "two or four owned cells in a chain";
    for (bool existing_halo : {false, true}) {
        SCOPED_TRACE(existing_halo);
        auto base = std::make_shared<MeshBase>();
        const CellShape tri{CellFamily::Triangle, 3, 1};
        base->build_from_arrays(2, {0,0, 1,0, 0,1}, {0,3}, {0,1,2}, {tri});
        base->set_vertex_gids({10+rank, 11+rank, 12+rank});
        base->set_cell_gids({601+rank});
        base->finalize();
        Mesh mesh{base, MeshComm(MPI_COMM_WORLD)};
        mesh.set_ownership(0, EntityKind::Volume, Ownership::Owned, rank);
        mesh.build_exchange_patterns();
        if (existing_halo) mesh.build_ghost_layer(1);
        if (rank == 0) {
            const auto seam = edge_with_endpoints(mesh, {11,12});
            std::vector<svmp::gid_t> sparse(mesh.n_edges(), INVALID_GID);
            sparse.at(static_cast<size_t>(seam)) = 81;
            mesh.set_edge_gids(std::move(sparse));
        }
        if (rank == 0 || rank == size-1)
            mesh.attach_field(EntityKind::Edge, "opposite",
                              rank == 0 ? FieldScalarType::Int32 : FieldScalarType::Int64, 1);
        const auto cells = mesh.cell_gids();
        const auto ghosts = mesh.n_ghost_cells();
        const auto edges = mesh.edge_gids();
        const auto fields = mesh.field_names(EntityKind::Edge);
        const auto revision = base->topology_revision();
        EXPECT_THROW(mesh.build_ghost_layer(size == 4 ? 2 : 1), std::runtime_error);
        EXPECT_EQ(mesh.cell_gids(), cells);
        EXPECT_EQ(mesh.n_ghost_cells(), ghosts);
        EXPECT_EQ(mesh.edge_gids(), edges);
        EXPECT_EQ(mesh.field_names(EntityKind::Edge), fields);
        EXPECT_EQ(base->topology_revision(), revision);
        if (!existing_halo && size == 4) {
            // The end schemas do not meet in a single expansion.
            mesh.build_ghost_layer(1);
            EXPECT_EQ(mesh.n_ghost_cells(), rank == 0 || rank == 3 ? 1u : 2u);
            const auto h = mesh.field_handle(EntityKind::Edge, "opposite");
            EXPECT_EQ(mesh.field_type(h), rank < 2 ? FieldScalarType::Int32 : FieldScalarType::Int64);
        }
    }
}

TEST(MeshFaceRebuildMPI, DisconnectedHaloNeighborsCanUseDifferentEdgeSchemas)
{
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 4) GTEST_SKIP() << "two disjoint pairs of cells";
    auto base = std::make_shared<MeshBase>();
    const CellShape tri{CellFamily::Triangle, 3, 1};
    base->build_from_arrays(2, {0,0, 1,0, 0,1}, {0,3}, {0,1,2}, {tri});
    const auto first = 10*(rank/2) + rank%2;
    base->set_vertex_gids({first, first+1, first+2});
    base->set_cell_gids({601+rank});
    base->finalize();
    Mesh mesh{base, MeshComm(MPI_COMM_WORLD)};
    mesh.set_ownership(0, EntityKind::Volume, Ownership::Owned, rank);
    mesh.build_exchange_patterns();
    const auto type = rank < 2 ? FieldScalarType::Int32 : FieldScalarType::Int64;
    if (rank%2 == 0) mesh.attach_field(EntityKind::Edge, "sample", type, 1);
    mesh.build_ghost_layer(2);
    EXPECT_EQ(mesh.n_ghost_cells(), 1u);
    EXPECT_EQ(mesh.cell_gids(), (std::vector<svmp::gid_t>{601+rank, 601+(rank^1)}));
    EXPECT_EQ(mesh.field_type(mesh.field_handle(EntityKind::Edge, "sample")), type);
}

TEST(MeshFaceRebuildMPI, HaloValidatesNewlyMaterializedEdgesBeforeReplacingEitherPartition)
{
    int size = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (size != 2) GTEST_SKIP() << "two cell owners";
    const CellShape tri{CellFamily::Triangle, 3, 1};
    for (bool collision : {false, true}) {
        const svmp::gid_t far = collision ? 1099511628382LL : 15;
        auto base = std::make_shared<MeshBase>();
        base->build_from_arrays(2, rank ? std::vector<real_t>{0,0,1,1,1,0}
                                        : std::vector<real_t>{0,0,0,1,1,1}, {0,3}, {0,1,2}, {tri});
        base->set_vertex_gids(rank ? std::vector<svmp::gid_t>{0,far,25} : std::vector<svmp::gid_t>{0,1,far});
        base->set_cell_gids({10+rank});
        MeshFinalizeOptions options{};
        options.edge_storage = rank == 1;
        base->finalize(options);
        Mesh mesh{std::move(base), MeshComm(MPI_COMM_WORLD)};
        mesh.set_ownership(0, EntityKind::Volume, Ownership::Owned, rank);
        auto faces = mesh.face_gids();
        for (size_t f = 0; f < faces.size(); ++f)
            faces[f] = endpoints(mesh,f) == Edge{0,far} ? 102 : 110 + 3*rank + static_cast<svmp::gid_t>(f);
        mesh.set_face_gids(faces);
        if (rank) mesh.set_edge_gids({200,201,202});
        const auto field = mesh.attach_field(EntityKind::Volume, "owner", FieldScalarType::Int32, 1);
        mesh.field_data_as<std::int32_t>(field)[0] = 301 + rank;
        mesh.build_exchange_patterns();
        const auto seam = mesh.global_to_local_face(102);
        const auto edges = mesh.edge_gids();
        if (collision) {
            EXPECT_THROW(mesh.build_ghost_layer(1), std::runtime_error);
            EXPECT_EQ(mesh.cell_gids(), std::vector<svmp::gid_t>{10 + rank});
            EXPECT_EQ(mesh.n_edges(), edges.size());
            EXPECT_EQ(mesh.edge_gids(), edges);
            EXPECT_EQ(mesh.global_to_local_face(102), seam);
            const auto* values = mesh.field_data_as<std::int32_t>(field);
            ASSERT_NE(values, nullptr);
            EXPECT_EQ(values[0], 301 + rank);
        } else {
            mesh.build_ghost_layer(1);
            EXPECT_EQ(mesh.n_cells(), 2u);
            EXPECT_EQ(mesh.n_ghost_cells(), 1u);
            EXPECT_EQ(mesh.n_edges(), rank ? 5u : 0u);
            EXPECT_NE(mesh.global_to_local_face(102), INVALID_INDEX);
        }
    }
}

} // namespace
#endif
