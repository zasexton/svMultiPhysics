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
 * @file test_PartitionedBuildBoundaryMPI.cpp
 * @brief The partitioned build from global arrays gives every rank count the
 *        same faces, the same domain boundary and the same boundary labels.
 *
 * Run with 1, 2 and 4 ranks.  The domain boundary is taken from the global
 * arrays (the faces in exactly one cell) and compared with the faces that
 * DistributedTopology::global_boundary_faces() reports on the partitioned
 * mesh, for the block and the default partition, with and without a ghost layer.
 */

#include "../../../Core/DistributedMesh.h"
#include "../../../Topology/CellShape.h"
#include "../../../Topology/DistributedTopology.h"

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace svmp::test {

#define ASSERT(cond)                                                                               \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__ << " : " #cond "\n";     \
      MPI_Abort(MPI_COMM_WORLD, 1);                                                                \
    }                                                                                              \
  } while (0)

struct GlobalArrays {
  int dim{2};
  std::vector<real_t> X;
  std::vector<offset_t> offsets{0};
  std::vector<index_t> cells;
  std::vector<CellShape> shapes;
  // Local corner lists of the faces of one cell.
  std::vector<std::vector<int>> cell_faces;
};

// The unit square cut into n x n squares, each split into two triangles.
GlobalArrays square(int n) {
  GlobalArrays g;
  g.dim = 2;
  for (int j = 0; j <= n; ++j)
    for (int i = 0; i <= n; ++i) {
      g.X.push_back(static_cast<real_t>(i) / n);
      g.X.push_back(static_cast<real_t>(j) / n);
    }
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const index_t sw = j * (n + 1) + i, nw = sw + n + 1;
      for (const auto& tri : {std::vector<index_t>{sw, sw + 1, nw + 1}, std::vector<index_t>{sw, nw + 1, nw}}) {
        g.cells.insert(g.cells.end(), tri.begin(), tri.end());
        g.offsets.push_back(static_cast<offset_t>(g.cells.size()));
        g.shapes.push_back(CellShape{CellFamily::Triangle, 3, 1});
      }
    }
  g.cell_faces = {{0, 1}, {1, 2}, {2, 0}};
  return g;
}

// The unit cube cut into n x n x n hexahedra.
GlobalArrays cube(int n) {
  GlobalArrays g;
  g.dim = 3;
  const auto id = [n](int i, int j, int k) { return static_cast<index_t>((k * (n + 1) + j) * (n + 1) + i); };
  for (int k = 0; k <= n; ++k)
    for (int j = 0; j <= n; ++j)
      for (int i = 0; i <= n; ++i) {
        g.X.push_back(static_cast<real_t>(i) / n);
        g.X.push_back(static_cast<real_t>(j) / n);
        g.X.push_back(static_cast<real_t>(k) / n);
      }
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const std::vector<index_t> hex{id(i, j, k),         id(i + 1, j, k),         id(i + 1, j + 1, k),
                                       id(i, j + 1, k),     id(i, j, k + 1),         id(i + 1, j, k + 1),
                                       id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)};
        g.cells.insert(g.cells.end(), hex.begin(), hex.end());
        g.offsets.push_back(static_cast<offset_t>(g.cells.size()));
        g.shapes.push_back(CellShape{CellFamily::Hex, 8, 1});
      }
  g.cell_faces = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};
  return g;
}

using FaceKey = std::vector<gid_t>;

// The faces in exactly one cell, keyed by their sorted vertex ids (the vertex
// gids of the partitioned mesh are the indices of the global arrays).
std::set<FaceKey> globalBoundary(const GlobalArrays& g) {
  std::map<FaceKey, int> count;
  for (std::size_t c = 0; c + 1 < g.offsets.size(); ++c) {
    for (const auto& face : g.cell_faces) {
      FaceKey key;
      for (const int corner : face) key.push_back(static_cast<gid_t>(g.cells[g.offsets[c] + corner]));
      std::sort(key.begin(), key.end());
      ++count[key];
    }
  }
  std::set<FaceKey> out;
  for (const auto& [key, n] : count)
    if (n == 1) out.insert(key);
  return out;
}

FaceKey keyOf(const MeshBase& local, index_t f) {
  FaceKey key;
  for (const auto v : local.face_vertices(f)) key.push_back(local.vertex_gids()[static_cast<std::size_t>(v)]);
  std::sort(key.begin(), key.end());
  return key;
}

// Every rank's keys, gathered on every rank (duplicates removed).
std::set<FaceKey> gatherKeys(const std::vector<FaceKey>& local, std::size_t width) {
  std::vector<long long> flat;
  for (const auto& key : local) {
    ASSERT(key.size() == width);
    for (const auto v : key) flat.push_back(static_cast<long long>(v));
  }
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  int count = static_cast<int>(flat.size());
  std::vector<int> counts(static_cast<std::size_t>(size)), displs(static_cast<std::size_t>(size), 0);
  MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
  for (int r = 1; r < size; ++r) displs[static_cast<std::size_t>(r)] = displs[static_cast<std::size_t>(r - 1)] + counts[static_cast<std::size_t>(r - 1)];
  std::vector<long long> all(static_cast<std::size_t>(displs.back() + counts.back()));
  MPI_Allgatherv(flat.data(), count, MPI_LONG_LONG, all.data(), counts.data(), displs.data(), MPI_LONG_LONG,
                 MPI_COMM_WORLD);
  std::set<FaceKey> out;
  for (std::size_t i = 0; i < all.size(); i += width) {
    FaceKey key(all.begin() + static_cast<std::ptrdiff_t>(i), all.begin() + static_cast<std::ptrdiff_t>(i + width));
    out.insert(key);
  }
  return out;
}

long long sumOverRanks(long long v) {
  long long total = 0;
  MPI_Allreduce(&v, &total, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  return total;
}

void check(const GlobalArrays& g, const std::string& name, int ghost_layers,
           const std::unordered_map<std::string, std::string>& options) {
  constexpr label_t wall = 7;
  DistributedMesh mesh(MeshComm(MPI_COMM_WORLD));
  mesh.build_from_arrays_global_and_partition(g.dim, g.X, g.offsets, g.cells, g.shapes, PartitionHint::Cells,
                                              ghost_layers, options);
  auto& local = mesh.local_mesh();
  // Every rank holds faces: the domain boundary is a face query.
  ASSERT(local.n_faces() > 0);

  const auto expected = globalBoundary(g);
  const std::size_t width = g.cell_faces.front().size();

  // Owned domain-boundary faces: each one counted once over the ranks.
  const auto owned = DistributedTopology::global_boundary_faces(mesh, /*owned_only=*/true);
  const long long owned_total = sumOverRanks(static_cast<long long>(owned.size()));

  // Label every domain-boundary face the rank holds and gather the labelled faces.
  for (const auto f : DistributedTopology::global_boundary_faces(mesh, /*owned_only=*/false))
    local.set_boundary_label(f, wall);
  std::vector<FaceKey> labelled;
  std::vector<FaceKey> owned_keys;
  for (index_t f = 0; f < static_cast<index_t>(local.n_faces()); ++f)
    if (local.boundary_label(f) == wall) labelled.push_back(keyOf(local, f));
  for (const auto f : owned) owned_keys.push_back(keyOf(local, f));
  const auto labelled_all = gatherKeys(labelled, width);
  const auto owned_all = gatherKeys(owned_keys, width);

  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (rank == 0)
    std::cout << name << " ranks=" << size << " ghost_layers=" << ghost_layers
              << " partition=" << (options.empty() ? std::string("default") : options.at("partition_method"))
              << " boundary=" << expected.size() << " owned_total=" << owned_total
              << " labelled=" << labelled_all.size() << '\n';
  ASSERT(owned_total == static_cast<long long>(expected.size()));
  ASSERT(owned_all == expected);
  ASSERT(labelled_all == expected);
}

}  // namespace svmp::test

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  using namespace svmp::test;
  const std::unordered_map<std::string, std::string> block{{"partition_method", "block"}};
  const std::unordered_map<std::string, std::string> none{};
  for (const int ghost_layers : {0, 1}) {
    check(square(4), "Tri3 square 4x4", ghost_layers, block);
    check(square(4), "Tri3 square 4x4", ghost_layers, none);
    check(cube(2), "Hex8 cube 2x2x2", ghost_layers, block);
  }
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank == 0) std::cout << "test_PartitionedBuildBoundaryMPI: PASS\n";
  MPI_Finalize();
  return 0;
}
