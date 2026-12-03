/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject
 * to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
 * IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
 * TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
 * PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
 * OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
 * LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
 * NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/**
 * @file test_FieldGhostPolicyAccumulateMPI.cpp
 * @brief MPI test validating FieldGhostPolicy::Accumulate (sum + broadcast) behavior.
 */

#include "../../../Core/DistributedMesh.h"
#include "../../../Core/MeshBase.h"
#include "../../../Fields/MeshFields.h"

#include <mpi.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

namespace svmp::test {

#define ASSERT(cond)                                                                               \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__ << " : " #cond "\n";     \
      MPI_Abort(MPI_COMM_WORLD, 1);                                                                \
    }                                                                                              \
  } while (0)

#define ASSERT_NEAR(a, b, tol) ASSERT(std::abs((a) - (b)) < (tol))

static gid_t strip_vertex_gid(int x_plane, int y, int z) {
  // 4 vertices per x-plane with a fixed (y,z) ordering.
  return static_cast<gid_t>(x_plane * 4 + (y + 2 * z));
}

static std::shared_ptr<MeshBase> create_hex_strip_partition(int rank, int /*world_size*/) {
  // Global mesh: a strip of unit cubes along +x with consistent vertex GIDs.
  // Rank r owns cube [r,r+1]x[0,1]x[0,1].
  auto mesh = std::make_shared<MeshBase>();

  const real_t x0 = static_cast<real_t>(rank);
  const real_t x1 = static_cast<real_t>(rank + 1);

  std::vector<gid_t> vertex_gids = {
      strip_vertex_gid(rank, 0, 0),
      strip_vertex_gid(rank + 1, 0, 0),
      strip_vertex_gid(rank + 1, 1, 0),
      strip_vertex_gid(rank, 1, 0),
      strip_vertex_gid(rank, 0, 1),
      strip_vertex_gid(rank + 1, 0, 1),
      strip_vertex_gid(rank + 1, 1, 1),
      strip_vertex_gid(rank, 1, 1),
  };

  std::vector<real_t> coords = {
      x0, 0.0, 0.0,
      x1, 0.0, 0.0,
      x1, 1.0, 0.0,
      x0, 1.0, 0.0,
      x0, 0.0, 1.0,
      x1, 0.0, 1.0,
      x1, 1.0, 1.0,
      x0, 1.0, 1.0,
  };

  std::vector<offset_t> offsets = {0, 8};
  std::vector<index_t> conn = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<CellShape> shapes = {{CellFamily::Hex, 8, 1}};
  std::vector<gid_t> cell_gids = {static_cast<gid_t>(rank)};

  mesh->build_from_arrays(3, coords, offsets, conn, shapes);
  mesh->set_vertex_gids(std::move(vertex_gids));
  mesh->set_cell_gids(std::move(cell_gids));
  mesh->finalize();

  return mesh;
}

static real_t expected_strip_accum_value(int world_size, gid_t vertex_gid) {
  // vertex_gid = x_plane*4 + local_id.
  const int x_plane = static_cast<int>(vertex_gid / 4);

  // The strip has (world_size) cells and (world_size+1) x-planes.
  // Each internal plane is shared by exactly two ranks: x_plane-1 and x_plane.
  if (x_plane <= 0) {
    return static_cast<real_t>(1.0);  // rank 0 contributes 1.0
  }
  if (x_plane >= world_size) {
    return static_cast<real_t>(world_size);  // last rank contributes world_size
  }

  // sum = (x_plane-1 + 1) + (x_plane + 1) = 2*x_plane + 1
  return static_cast<real_t>(2 * x_plane + 1);
}

static void test_accumulate_policy_sums_and_broadcasts(int rank, int world_size) {
  if (world_size < 2) {
    if (rank == 0) {
      std::cout << "Skipping accumulate test (requires >= 2 ranks)\n";
    }
    return;
  }

  auto local_mesh = create_hex_strip_partition(rank, world_size);
  DistributedMesh dmesh(local_mesh, MPI_COMM_WORLD);

  FieldDescriptor desc = FieldDescriptor::scalar(EntityKind::Vertex);
  desc.ghost_policy = FieldGhostPolicy::Accumulate;
  MeshFields::attach_field_with_descriptor(dmesh.local_mesh(),
                                           EntityKind::Vertex,
                                           "v_accumulate",
                                           FieldScalarType::Float64,
                                           desc);

  dmesh.build_exchange_patterns();

  const auto h = dmesh.local_mesh().field_handle(EntityKind::Vertex, "v_accumulate");
  ASSERT(h.id != 0);
  auto* data = dmesh.local_mesh().field_data_as<real_t>(h);
  ASSERT(data != nullptr);

  // Each rank contributes a constant value (rank+1) to every local vertex.
  const real_t contrib = static_cast<real_t>(rank + 1);
  for (index_t v = 0; v < static_cast<index_t>(dmesh.local_mesh().n_vertices()); ++v) {
    data[v] = contrib;
  }

  dmesh.update_exchange_ghost_fields();

  // After Accumulate: each shared vertex value should equal the sum of rank contributions,
  // and the result should be broadcast so all copies match.
  const auto& vgids = dmesh.local_mesh().vertex_gids();
  ASSERT(vgids.size() == dmesh.local_mesh().n_vertices());

  for (index_t v = 0; v < static_cast<index_t>(dmesh.local_mesh().n_vertices()); ++v) {
    const gid_t gid = vgids[static_cast<size_t>(v)];
    ASSERT(gid >= 0);
    const real_t expected = expected_strip_accum_value(world_size, gid);
    ASSERT_NEAR(data[v], expected, 1e-12);
  }
}

// The last rank has no mesh or fields. Other ranks share a strip of hexes.
static void test_sparse_field_exchange(int rank, int world_size) {
  if (world_size < 2) return;
  const int active = world_size - 1;
  auto local = rank < active ? create_hex_strip_partition(rank, active) : std::make_shared<MeshBase>();
  if (rank >= active) {
    local->build_from_arrays(3, {}, {0}, {}, {});
    local->finalize();
  }
  DistributedMesh mesh(local, MPI_COMM_WORLD);
  if (rank < active) {
    auto desc = FieldDescriptor::scalar(EntityKind::Vertex);
    desc.ghost_policy = FieldGhostPolicy::Exchange;
    // Independent field registration must still produce the same wire order.
    for (int i = 0; i < 2; ++i) {
      const int field = rank % 2 ? 1 - i : i;
      const auto h = MeshFields::attach_field_with_descriptor(*local, EntityKind::Vertex,
          field == 0 ? "a" : "b", FieldScalarType::Float64, desc);
      auto* values = local->field_data_as<real_t>(h);
      for (size_t v = 0; v < local->n_vertices(); ++v) {
        values[v] = 1000 * field + 100 * rank + local->vertex_gids()[v];
      }
    }
  }

  // Lazy setup is collective, including the rank with no fields.
  mesh.update_exchange_ghost_fields();
  if (rank < active) {
    auto check_fields = [&]() {
      for (int field = 0; field < 2; ++field) {
        const auto h = local->field_handle(EntityKind::Vertex, field == 0 ? "a" : "b");
        const auto* values = local->field_data_as<const real_t>(h);
        ASSERT(values);
        for (size_t v = 0; v < local->n_vertices(); ++v) {
          const auto gid = local->vertex_gids()[v];
          const int owner = std::max(0, static_cast<int>(gid / 4) - 1);
          ASSERT_NEAR(values[v], 1000 * field + 100 * owner + gid, 1e-12);
        }
      }
    };
    check_fields();

    // Only the participating peers enter this exchange. Their selection order differs.
    std::vector<FieldHandle> fields{local->field_handle(EntityKind::Vertex, "a"),
                                    local->field_handle(EntityKind::Vertex, "b")};
    if (rank % 2) std::reverse(fields.begin(), fields.end());
    mesh.update_ghosts(fields);
    check_fields();
    mesh.update_exchange_ghost_coordinates(Configuration::Current);
  } else {
    ASSERT(local->field_names(EntityKind::Vertex).empty());
    ASSERT(local->n_vertices() == 0);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  if (active >= 2) {
    // A manual ghost on one rank also makes ownership discovery a collective decision.
    const auto shared_vertex = local->global_to_local_vertex(strip_vertex_gid(1, 0, 0));
    if (rank == 1) {
      ASSERT(shared_vertex != INVALID_INDEX);
      mesh.set_ownership(shared_vertex, EntityKind::Vertex, Ownership::Ghost, 0);
    }
    mesh.refresh_topology_ownership();
    mesh.build_exchange_patterns();
    if (rank == 1) {
      ASSERT(mesh.is_ghost_vertex(shared_vertex));
      ASSERT(mesh.owner_rank_vertex(shared_vertex) == 0);
    }
    mesh.build_ghost_layer(1);
    ASSERT((mesh.n_ghost_cells() > 0) == (rank < active));
  }

#ifdef SVMP_HAS_PARMETIS
  // A collective partitioner must refresh all plans if just one rank changes its GIDs.
  if (rank == 0) mesh.set_cell_gids(local->cell_gids());
  mesh.rebalance(PartitionHint::Cells, {{"partition_method", "parmetis"}, {"parmetis_algorithm", "mesh"}});
  int local_cells = static_cast<int>(mesh.n_owned_cells());
  int total_cells = 0;
  MPI_Allreduce(&local_cells, &total_cells, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  ASSERT(total_cells == active);
#endif
}

// A communicator duplicate has the same neighbor ranks and local entity indices.
static void test_congruent_communicator_peer_exchange(int rank, int world_size) {
  if (world_size < 2) return;
  auto local = rank < 2 ? create_hex_strip_partition(rank, 2) : std::make_shared<MeshBase>();
  if (rank >= 2) {
    local->build_from_arrays(3, {}, {0}, {}, {});
    local->finalize();
  }
  DistributedMesh mesh(local, MPI_COMM_WORLD);
  mesh.build_exchange_patterns();

  FieldHandle pressure;
  if (rank < 2) {
    pressure = local->attach_field(EntityKind::Vertex, "pressure", FieldScalarType::Int32, 1);
  }
  auto check_peer_exchange = [&](bool share_plane) {
    if (rank < 2) {
      auto* values = local->field_data_as<int>(pressure);
      ASSERT(values);
      for (size_t v = 0; v < local->n_vertices(); ++v) {
        values[v] = 100 * rank + local->vertex_gids()[v];
      }
      mesh.update_ghosts({pressure});
      for (size_t v = 0; v < local->n_vertices(); ++v) {
        const auto gid = local->vertex_gids()[v];
        const int owner = share_plane && gid >= 4 && gid < 8 ? 0 : rank;
        ASSERT(values[v] == 100 * owner + gid);
      }
    }
    MPI_Barrier(MPI_COMM_WORLD);
  };

  MPI_Comm duplicate;
  MPI_Comm_dup(MPI_COMM_WORLD, &duplicate);
  mesh.set_mpi_comm(duplicate);
  check_peer_exchange(true);
  MPI_Comm_free(&duplicate);

  // The mesh retains its own communicator. Rank one's local renumbering
  // removes the shared plane and invalidates just that rank's cached plan.
  if (rank == 1) {
    auto gids = local->vertex_gids();
    for (auto& gid : gids) gid += 100;
    mesh.set_vertex_gids(std::move(gids));
  }
  mesh.set_mpi_comm(MPI_COMM_WORLD);
  check_peer_exchange(false);

  mesh.set_mpi_comm(MPI_COMM_NULL);
  ASSERT(mesh.rank() == 0 && mesh.world_size() == 1);
  mesh.set_mpi_comm(MPI_COMM_SELF);
  ASSERT(mesh.rank() == 0 && mesh.world_size() == 1);
  mesh.set_mpi_comm(MPI_COMM_WORLD);
  std::vector<FieldHandle> fields;
  if (rank < 2) fields.push_back(pressure);
  mesh.update_ghosts(fields);
  check_peer_exchange(false);
}

} // namespace svmp::test

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);

  int rank = 0;
  int world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);

  svmp::test::test_accumulate_policy_sums_and_broadcasts(rank, world);
  svmp::test::test_sparse_field_exchange(rank, world);
  svmp::test::test_congruent_communicator_peer_exchange(rank, world);

  if (rank == 0) {
    std::cout << "FieldGhostPolicy::Accumulate tests PASSED\n";
  }

  MPI_Finalize();
  return 0;
}

