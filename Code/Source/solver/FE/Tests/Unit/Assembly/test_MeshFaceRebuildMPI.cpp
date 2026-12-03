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
} // namespace
#endif
