/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

// Two-rank parity of the PDE velocity extension: the distributed result on
// every local vertex (owned and ghost) must equal the serial result on the
// same global mesh.

#include <gtest/gtest.h>

#include "LevelSet/Extension/LevelSetPdeVelocityExtension.h"
#include "Backends/MUMPS/MumpsDistributedSolver.h"
#include "Mesh/Core/MeshBase.h"
#include "Mesh/Mesh.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

namespace {

using svmp::FE::level_set::PdeVelocityExtensionOperator;
using svmp::FE::level_set::PdeVelocityExtensionOptions;
using svmp::FE::level_set::BoundaryVelocityExtensionConstraint;

constexpr svmp::label_t kPdeSideWall = 21;
constexpr int kPdeCells = 12;

struct PdeMeshArrays {
  std::vector<svmp::real_t> x;
  std::vector<svmp::offset_t> offsets{0};
  std::vector<svmp::index_t> connectivity;
  std::vector<svmp::CellShape> shapes;
};

PdeMeshArrays makePdeArrays()
{
  PdeMeshArrays a;
  const int n = kPdeCells;
  for (int j = 0; j <= n; ++j) {
    for (int i = 0; i <= n; ++i) {
      a.x.push_back(static_cast<svmp::real_t>(i) / n);
      a.x.push_back(static_cast<svmp::real_t>(j) / n);
    }
  }
  const auto vid = [n](int i, int j) {
    return static_cast<svmp::index_t>(j * (n + 1) + i);
  };
  svmp::CellShape triangle{};
  triangle.family = svmp::CellFamily::Triangle;
  triangle.num_corners = 3;
  triangle.order = 1;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const auto p = vid(i, j), q = vid(i + 1, j), r = vid(i + 1, j + 1),
                 s = vid(i, j + 1);
      const std::array<std::array<svmp::index_t, 3>, 2> tris =
          (i + j) % 2 == 0
              ? std::array<std::array<svmp::index_t, 3>, 2>{{{p, q, r}, {p, r, s}}}
              : std::array<std::array<svmp::index_t, 3>, 2>{{{p, q, s}, {q, r, s}}};
      for (const auto& tri : tris) {
        a.connectivity.insert(a.connectivity.end(), tri.begin(), tri.end());
        a.offsets.push_back(static_cast<svmp::offset_t>(a.connectivity.size()));
        a.shapes.push_back(triangle);
      }
    }
  }
  return a;
}

void labelSideWalls(svmp::Mesh& mesh)
{
  auto& local = mesh.local_mesh();
  for (const auto face : local.boundary_faces()) {
    const auto center = local.face_center(face);
    if (std::abs(center[0]) < 1e-12 || std::abs(center[0] - 1.0) < 1e-12) {
      mesh.set_boundary_label(face, kPdeSideWall);
    }
  }
}

double phiAt(double x, double y) { return y - 0.41 - 0.08 * std::sin(5.0 * x); }

std::array<double, 2> uAt(double x, double y)
{
  return {std::sin(2.0 * x) * std::cosh(y), std::cos(2.0 * x) * std::sinh(y)};
}

// A source whose x component is odd about x = 1/2: its extension keeps that
// sign up to the top, so it leaves through both side walls, the inflow-only
// wall hold stays empty, and each cached call factors exactly one system.
std::array<double, 2> uLeavingAt(double x, double y)
{
  return {2.0 * (x - 0.5), uAt(x, y)[1]};
}

// A flat level set and a source that enters through both side walls (u_x > 0
// at the left wall, u_x < 0 at the right): with the harmonic operator the
// hold of the dry wall vertices grows twice, so one call solves three systems.
double phiFlatAt(double, double y) { return y - 0.43; }

std::array<double, 2> uEnteringBothWallsAt(double x, double)
{
  return {2.0 * (1.0 - x) * (1.0 - x) - 0.1, 1.0};
}

// Extension on `mesh`, returned per vertex coordinate (rounded key).
std::map<std::pair<long long, long long>, std::array<double, 2>> extend(
    const svmp::Mesh& mesh, const svmp::MeshComm& comm,
    PdeVelocityExtensionOperator op,
    svmp::FE::level_set::PdeVelocityExtensionFactorization factorization =
        svmp::FE::level_set::PdeVelocityExtensionFactorization::LuColamd)
{
  const auto n = mesh.n_vertices();
  const auto& X = mesh.X_ref();
  std::vector<double> phi(n), source(2 * n);
  std::vector<std::uint8_t> known(n, 0u);
  for (std::size_t v = 0; v < n; ++v) {
    const double x = X[2 * v], y = X[2 * v + 1];
    phi[v] = phiAt(x, y);
    const auto u = uAt(x, y);
    source[2 * v] = u[0];
    source[2 * v + 1] = u[1];
    known[v] = phi[v] < 0.0 ? 1u : 0u;
  }
  const auto& local = mesh.local_mesh();
  for (svmp::index_t c = 0; c < local.n_cells(); ++c) {
    auto [cv, count] = local.cell_vertices_span(c);
    bool neg = false, pos = false;
    for (std::size_t i = 0; i < count; ++i) {
      neg = neg || phi[static_cast<std::size_t>(cv[i])] < 0.0;
      pos = pos || phi[static_cast<std::size_t>(cv[i])] >= 0.0;
    }
    if (neg && pos) {
      for (std::size_t i = 0; i < count; ++i) {
        known[static_cast<std::size_t>(cv[i])] = 1u;
      }
    }
  }
  // A ghost vertex may miss a cut cell of its star; the extension takes the
  // union of the known mask over the communicator.
  const std::vector<BoundaryVelocityExtensionConstraint> walls{
      {.boundary_label = kPdeSideWall,
       .constrained_components = {true, false, false}}};
  PdeVelocityExtensionOptions options;
  options.op = op;
  options.factorization = factorization;
  std::vector<double> out;
  (void)svmp::FE::level_set::extendVelocityByPde(
      mesh, comm, phi, source, 2u, known, 2u,
      std::span<const BoundaryVelocityExtensionConstraint>(walls), options, out);
  std::map<std::pair<long long, long long>, std::array<double, 2>> result;
  for (std::size_t v = 0; v < n; ++v) {
    const auto key = std::make_pair(std::llround(X[2 * v] * kPdeCells),
                                    std::llround(X[2 * v + 1] * kPdeCells));
    result[key] = {out[2 * v], out[2 * v + 1]};
  }
  return result;
}

} // namespace

TEST(LevelSetPdeVelocityExtensionMPI, RejectsAnUndefinedNormalOnOneRankAndRecovers)
{
  svmp::MeshComm comm(MPI_COMM_WORLD);
  ASSERT_EQ(comm.size(), 2);
  const auto arrays = makePdeArrays();
  svmp::Mesh mesh(comm);
  mesh.build_from_arrays_global_and_partition(
      2, arrays.x, arrays.offsets, arrays.connectivity, arrays.shapes,
      svmp::PartitionHint::Cells, 1, {{"partition_method", "block"}});

  const auto n = mesh.n_vertices();
  std::vector<double> phi(n), source(n, 0.5), extended{42.0};
  std::vector<std::uint8_t> known(n);
  for (std::size_t v = 0; v < n; ++v) {
    const auto y = mesh.X_ref()[2 * v + 1];
    // The upper partition alone owns cells wholly inside the plateau.
    phi[v] = std::min<double>(y, 0.75) - 0.25;
    known[v] = y <= 0.25;
  }
  PdeVelocityExtensionOptions options;
  options.op = PdeVelocityExtensionOperator::LeastSquaresNormal;
  options.enforce_wall_impermeability = false;
  svmp::FE::level_set::PdeVelocityExtensionCache cache;
  const auto extend = [&] {
    return svmp::FE::level_set::extendVelocityByPde(
        mesh, comm, phi, source, 1, known, 1, {}, options, extended, nullptr, &cache);
  };
  try {
    (void)extend();
    ADD_FAILURE() << "Expected a collective rejection of the flat inactive cells";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("normal is undefined"), std::string::npos);
  }
  EXPECT_EQ(extended, (std::vector<double>{42.0}));
  for (std::size_t v = 0; v < n; ++v) {
    phi[v] = mesh.X_ref()[2 * v + 1] - 0.25;
  }
  if (comm.rank() == 0) {
    source.pop_back();
  }
  EXPECT_THROW(extend(), std::runtime_error);
  EXPECT_EQ(extended, (std::vector<double>{42.0}));
  source.assign(n, 0.5);

  EXPECT_NO_THROW(extend());
  ASSERT_EQ(extended.size(), n);
  for (const double value : extended) {
    EXPECT_NEAR(value, 0.5, 1.e-12);
  }
}

TEST(LevelSetPdeVelocityExtensionMPI, TwoRankResultMatchesSerialOnEveryLocalVertex)
{
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  ASSERT_EQ(size, 2) << "This parity test requires exactly two ranks.";

  const auto arrays = makePdeArrays();
  auto distributed = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
  distributed->build_from_arrays_global_and_partition(
      2, arrays.x, arrays.offsets, arrays.connectivity, arrays.shapes,
      svmp::PartitionHint::Cells, /*ghost_layers=*/1,
      {{"partition_method", "block"}});
  labelSideWalls(*distributed);
  ASSERT_LT(distributed->n_vertices(),
            static_cast<std::size_t>((kPdeCells + 1) * (kPdeCells + 1)));

  auto base = std::make_shared<svmp::MeshBase>();
  base->build_from_arrays(2, arrays.x, arrays.offsets, arrays.connectivity,
                          arrays.shapes);
  base->finalize();
  auto serial = svmp::create_mesh(std::move(base));
  labelSideWalls(*serial);

  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    const auto reference = extend(*serial, svmp::MeshComm::self(), op);
    const auto parallel = extend(*distributed, svmp::MeshComm(MPI_COMM_WORLD), op);
    int local_failures = 0;
    for (const auto& [key, value] : parallel) {
      const auto found = reference.find(key);
      ASSERT_NE(found, reference.end());
      for (int c = 0; c < 2; ++c) {
        const double scale = std::max(1.0, std::abs(found->second[c]));
        if (std::abs(value[c] - found->second[c]) > 1e-13 * scale) {
          ++local_failures;
        }
      }
    }
    int failures = 0;
    MPI_Allreduce(&local_failures, &failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_EQ(failures, 0) << svmp::FE::level_set::pdeVelocityExtensionOperatorName(op);
  }
}

namespace {

// The square of makePdeArrays() with Quad9 cells, or two Triangle6 cells per
// square, in the VTK node order (corners, edge midpoints, centre).
PdeMeshArrays makeQuadraticPdeArrays(bool quads)
{
  PdeMeshArrays a;
  const int m = 2 * kPdeCells;
  for (int j = 0; j <= m; ++j) {
    for (int i = 0; i <= m; ++i) {
      a.x.push_back(static_cast<svmp::real_t>(i) / m);
      a.x.push_back(static_cast<svmp::real_t>(j) / m);
    }
  }
  const auto vid = [m](int i, int j) {
    return static_cast<svmp::index_t>(j * (m + 1) + i);
  };
  svmp::CellShape shape{};
  shape.family = quads ? svmp::CellFamily::Quad : svmp::CellFamily::Triangle;
  shape.num_corners = quads ? 4 : 3;
  shape.order = 2;
  std::vector<std::vector<svmp::index_t>> cells;
  for (int j = 0; j < kPdeCells; ++j) {
    for (int i = 0; i < kPdeCells; ++i) {
      const int p = 2 * i, q = 2 * j;
      if (quads) {
        cells.push_back({vid(p, q), vid(p + 2, q), vid(p + 2, q + 2),
                         vid(p, q + 2), vid(p + 1, q), vid(p + 2, q + 1),
                         vid(p + 1, q + 2), vid(p, q + 1), vid(p + 1, q + 1)});
      } else {
        cells.push_back({vid(p, q), vid(p + 2, q), vid(p + 2, q + 2),
                         vid(p + 1, q), vid(p + 2, q + 1), vid(p + 1, q + 1)});
        cells.push_back({vid(p, q), vid(p + 2, q + 2), vid(p, q + 2),
                         vid(p + 1, q + 1), vid(p + 1, q + 2), vid(p, q + 1)});
      }
    }
  }
  for (const auto& cell : cells) {
    a.connectivity.insert(a.connectivity.end(), cell.begin(), cell.end());
    a.offsets.push_back(static_cast<svmp::offset_t>(a.connectivity.size()));
    a.shapes.push_back(shape);
  }
  return a;
}

using LatticeKey = std::pair<long long, long long>;

// The extension and its rows keyed by vertex position (half-cell lattice),
// so runs on different partitions compare vertex by vertex.
struct KeyedExtension {
  std::map<LatticeKey, std::array<double, 2>> values;
  // (vertex, component) -> sorted (field, vertex, component, coefficient).
  std::map<std::tuple<long long, long long, int>,
           std::vector<std::tuple<int, long long, long long, int, double>>>
      rows;
  std::size_t local_rows{0u};
};

// prescribed_walls: the side walls prescribe their velocity (u_x =
// sin(2) cosh(y) on the right wall) instead of a zero normal velocity.
KeyedExtension extendQuadratic(const svmp::Mesh& mesh,
                               const svmp::MeshComm& comm,
                               PdeVelocityExtensionOperator op,
                               bool prescribed_walls = false)
{
  const auto n = mesh.n_vertices();
  const auto& X = mesh.X_ref();
  const auto key = [&](std::size_t v) {
    return LatticeKey{std::llround(X[2 * v] * 2 * kPdeCells),
                      std::llround(X[2 * v + 1] * 2 * kPdeCells)};
  };
  std::vector<double> phi(n), source(2 * n);
  std::vector<std::uint8_t> known(n, 0u);
  for (std::size_t v = 0; v < n; ++v) {
    const double x = X[2 * v], y = X[2 * v + 1];
    phi[v] = phiAt(x, y);
    const auto u = uAt(x, y);
    source[2 * v] = u[0];
    source[2 * v + 1] = u[1];
    known[v] = phi[v] < 0.0 ? 1u : 0u;
  }
  const auto& local = mesh.local_mesh();
  for (svmp::index_t c = 0; c < local.n_cells(); ++c) {
    auto [cv, count] = local.cell_vertices_span(c);
    bool neg = false, pos = false;
    for (std::size_t i = 0; i < count; ++i) {
      neg = neg || phi[static_cast<std::size_t>(cv[i])] < 0.0;
      pos = pos || phi[static_cast<std::size_t>(cv[i])] >= 0.0;
    }
    if (neg && pos) {
      for (std::size_t i = 0; i < count; ++i) {
        known[static_cast<std::size_t>(cv[i])] = 1u;
      }
    }
  }
  const std::vector<BoundaryVelocityExtensionConstraint> walls{
      {.boundary_label = kPdeSideWall,
       .constrained_components = {true, false, false},
       .prescribed_velocity = prescribed_walls}};
  PdeVelocityExtensionOptions options;
  options.op = op;
  std::vector<double> out;
  std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow> rows;
  (void)svmp::FE::level_set::extendVelocityByPde(
      mesh, comm, phi, source, 2u, known, 2u,
      std::span<const BoundaryVelocityExtensionConstraint>(walls), options, out,
      &rows);
  KeyedExtension result;
  for (std::size_t v = 0; v < n; ++v) {
    result.values[key(v)] = {out[2 * v], out[2 * v + 1]};
  }
  result.local_rows = rows.size();
  for (const auto& row : rows) {
    const auto at = key(static_cast<std::size_t>(row.vertex));
    auto& dependencies = result.rows[{at.first, at.second, row.component}];
    for (const auto& dependency : row.dependencies) {
      const auto from = key(static_cast<std::size_t>(dependency.vertex));
      dependencies.emplace_back(static_cast<int>(dependency.field),
                                from.first, from.second,
                                dependency.component, dependency.coefficient);
    }
    std::sort(dependencies.begin(), dependencies.end());
  }
  return result;
}

int globalSum(int value);

} // namespace

// Quadratic cells on two ranks: the extension on every local vertex (owned
// and ghost, corner and mid-edge/centre alike) and every owner-local row
// equal the serial ones bit for bit, and each row is emitted by exactly one
// rank.
TEST(LevelSetPdeVelocityExtensionMPI, TwoRankQuadraticCellsMatchSerialOnEveryVertexAndRow)
{
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  ASSERT_EQ(size, 2) << "This parity test requires exactly two ranks.";

  for (const bool quads : {true, false}) {
    SCOPED_TRACE(quads ? "Quad9" : "Triangle6");
    const auto arrays = makeQuadraticPdeArrays(quads);
    auto distributed =
        std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
    // A row needs the whole cell star of its vertex on the owner rank.  One
    // face-neighbour layer holds it for quads (mid-edge and centre nodes
    // included); a triangle that touches the partition only at a corner
    // needs a second layer.
    distributed->build_from_arrays_global_and_partition(
        2, arrays.x, arrays.offsets, arrays.connectivity, arrays.shapes,
        svmp::PartitionHint::Cells, /*ghost_layers=*/quads ? 1 : 2,
        {{"partition_method", "block"}});
    labelSideWalls(*distributed);
    ASSERT_LT(distributed->n_vertices(), arrays.x.size() / 2u);
    auto base = std::make_shared<svmp::MeshBase>();
    base->build_from_arrays(2, arrays.x, arrays.offsets, arrays.connectivity,
                            arrays.shapes);
    base->finalize();
    auto serial = svmp::create_mesh(std::move(base));
    labelSideWalls(*serial);

    for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                          PdeVelocityExtensionOperator::LeastSquaresNormal}) {
      const auto reference =
          extendQuadratic(*serial, svmp::MeshComm::self(), op);
      const auto parallel =
          extendQuadratic(*distributed, svmp::MeshComm(MPI_COMM_WORLD), op);
      int local_failures = 0;
      for (const auto& [key, value] : parallel.values) {
        const auto found = reference.values.find(key);
        ASSERT_NE(found, reference.values.end());
        for (std::size_t c = 0; c < 2u; ++c) {
          if (std::memcmp(&value[c], &found->second[c], sizeof(double)) != 0) {
            ++local_failures;
          }
        }
      }
      int local_high_order_rows = 0;
      for (const auto& [key, dependencies] : parallel.rows) {
        const auto found = reference.rows.find(key);
        if (found == reference.rows.end() || found->second != dependencies) {
          ++local_failures;
        }
        local_high_order_rows +=
            (std::get<0>(key) % 2 != 0 || std::get<1>(key) % 2 != 0) ? 1 : 0;
      }
      EXPECT_EQ(globalSum(local_failures), 0)
          << svmp::FE::level_set::pdeVelocityExtensionOperatorName(op);
      EXPECT_EQ(globalSum(static_cast<int>(parallel.local_rows)),
                static_cast<int>(reference.local_rows));
      EXPECT_GT(globalSum(local_high_order_rows), 0);
    }
  }
}

// Walls with a prescribed velocity on two ranks, on P1 triangles and on
// Quad9 and Triangle6 cells: the extension on every local vertex and every
// owner-local row equal the serial ones bit for bit, and the dry vertices of
// the right wall keep the source velocity.
TEST(LevelSetPdeVelocityExtensionMPI, TwoRankPrescribedWallsMatchSerial)
{
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  ASSERT_EQ(size, 2) << "This parity test requires exactly two ranks.";

  for (const char* name : {"Triangle3", "Quad9", "Triangle6"}) {
    SCOPED_TRACE(name);
    const bool quads = std::string(name) == "Quad9";
    const auto arrays = std::string(name) == "Triangle3"
                            ? makePdeArrays()
                            : makeQuadraticPdeArrays(quads);
    auto distributed =
        std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
    distributed->build_from_arrays_global_and_partition(
        2, arrays.x, arrays.offsets, arrays.connectivity, arrays.shapes,
        svmp::PartitionHint::Cells, /*ghost_layers=*/quads ? 1 : 2,
        {{"partition_method", "block"}});
    labelSideWalls(*distributed);
    auto base = std::make_shared<svmp::MeshBase>();
    base->build_from_arrays(2, arrays.x, arrays.offsets, arrays.connectivity,
                            arrays.shapes);
    base->finalize();
    auto serial = svmp::create_mesh(std::move(base));
    labelSideWalls(*serial);

    for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                          PdeVelocityExtensionOperator::LeastSquaresNormal}) {
      const auto reference = extendQuadratic(*serial, svmp::MeshComm::self(),
                                             op, /*prescribed_walls=*/true);
      const auto parallel =
          extendQuadratic(*distributed, svmp::MeshComm(MPI_COMM_WORLD), op,
                          /*prescribed_walls=*/true);
      int local_failures = 0;
      int local_right_wall = 0;
      for (const auto& [key, value] : parallel.values) {
        const auto found = reference.values.find(key);
        ASSERT_NE(found, reference.values.end());
        for (std::size_t c = 0; c < 2u; ++c) {
          if (std::memcmp(&value[c], &found->second[c], sizeof(double)) != 0) {
            ++local_failures;
          }
        }
        const double x = static_cast<double>(key.first) / (2 * kPdeCells);
        const double y = static_cast<double>(key.second) / (2 * kPdeCells);
        if (key.first == 2 * kPdeCells && phiAt(x, y) > 0.2) {
          ++local_right_wall;
          if (value[0] != uAt(x, y)[0]) {
            ++local_failures;
          }
        }
      }
      for (const auto& [key, dependencies] : parallel.rows) {
        const auto found = reference.rows.find(key);
        if (found == reference.rows.end() || found->second != dependencies) {
          ++local_failures;
        }
      }
      EXPECT_EQ(globalSum(local_failures), 0)
          << svmp::FE::level_set::pdeVelocityExtensionOperatorName(op);
      EXPECT_GT(globalSum(local_right_wall), 0);
      EXPECT_EQ(globalSum(static_cast<int>(parallel.local_rows)),
                static_cast<int>(reference.local_rows));
    }
  }
}

namespace {

struct PdeCachedRun {
  std::vector<double> extended;
  std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow> rows;
  bool reused{false};
  bool distributed{false};
  bool self_checked{false};
  std::size_t shared_factorizations{0u};
  std::size_t cache_capacity{0u};
  std::array<std::size_t, 3> unknowns{0u, 0u, 0u};
};

// Known set as in extend(), plus the vertices at the given (i, j) lattice
// points; source velocity uLeavingAt (or u_at) scaled by `scale`, level set
// phiAt (or phi_at).
PdeCachedRun extendCached(const svmp::Mesh& mesh, const svmp::MeshComm& comm,
                          PdeVelocityExtensionOperator op, double scale,
                          const std::vector<std::pair<long long, long long>>& extra,
                          svmp::FE::level_set::PdeVelocityExtensionCache* cache,
                          svmp::FE::level_set::PdeVelocityExtensionFactorization factorization =
                              svmp::FE::level_set::PdeVelocityExtensionFactorization::LuColamd,
                          bool all_components_on_walls = false,
                          double (*phi_at)(double, double) = phiAt,
                          std::array<double, 2> (*u_at)(double, double) = uLeavingAt)
{
  const auto n = mesh.n_vertices();
  const auto& X = mesh.X_ref();
  std::vector<double> phi(n), source(2 * n);
  std::vector<std::uint8_t> known(n, 0u);
  for (std::size_t v = 0; v < n; ++v) {
    const double x = X[2 * v], y = X[2 * v + 1];
    phi[v] = phi_at(x, y);
    const auto u = u_at(x, y);
    source[2 * v] = scale * u[0];
    source[2 * v + 1] = scale * u[1] + (scale - 1.0);
    known[v] = phi[v] < 0.0 ? 1u : 0u;
    const auto key = std::make_pair(std::llround(x * kPdeCells),
                                    std::llround(y * kPdeCells));
    if (std::find(extra.begin(), extra.end(), key) != extra.end()) {
      known[v] = 1u;
    }
  }
  const auto& local = mesh.local_mesh();
  for (svmp::index_t c = 0; c < local.n_cells(); ++c) {
    auto [cv, count] = local.cell_vertices_span(c);
    bool neg = false, pos = false;
    for (std::size_t i = 0; i < count; ++i) {
      neg = neg || phi[static_cast<std::size_t>(cv[i])] < 0.0;
      pos = pos || phi[static_cast<std::size_t>(cv[i])] >= 0.0;
    }
    if (neg && pos) {
      for (std::size_t i = 0; i < count; ++i) {
        known[static_cast<std::size_t>(cv[i])] = 1u;
      }
    }
  }
  // The side walls constrain the wall-normal component (x), or every
  // component (then all components have the same unknowns).
  const std::vector<BoundaryVelocityExtensionConstraint> walls{
      {.boundary_label = kPdeSideWall,
       .constrained_components = {true, all_components_on_walls,
                                  all_components_on_walls}}};
  PdeVelocityExtensionOptions options;
  options.op = op;
  options.factorization = factorization;
  PdeCachedRun out;
  const auto report = svmp::FE::level_set::extendVelocityByPde(
      mesh, comm, phi, source, 2u, known, 2u,
      std::span<const BoundaryVelocityExtensionConstraint>(walls), options,
      out.extended, &out.rows, cache,
      svmp::FE::level_set::PdeVelocityExtensionMeshRevisions{
          .geometry = 1u, .topology = 1u, .ownership = 1u, .numbering = 1u});
  out.reused = report.reused_factorization;
  out.distributed = report.distributed_solves;
  out.self_checked = report.self_checked;
  out.shared_factorizations = report.shared_factorizations;
  out.cache_capacity = report.cache_capacity;
  out.unknowns = report.unknowns;
  return out;
}

// Number of local mismatches between two runs (values and rows, bitwise).
int bitwiseMismatches(const PdeCachedRun& a, const PdeCachedRun& b)
{
  int mismatches = 0;
  if (a.extended.size() != b.extended.size() || a.rows.size() != b.rows.size()) {
    return 1;
  }
  if (!a.extended.empty() &&
      std::memcmp(a.extended.data(), b.extended.data(),
                  a.extended.size() * sizeof(double)) != 0) {
    ++mismatches;
  }
  for (std::size_t r = 0; r < a.rows.size(); ++r) {
    const auto& ra = a.rows[r];
    const auto& rb = b.rows[r];
    if (ra.vertex != rb.vertex || ra.component != rb.component ||
        ra.dependencies.size() != rb.dependencies.size()) {
      ++mismatches;
      continue;
    }
    for (std::size_t d = 0; d < ra.dependencies.size(); ++d) {
      const auto& da = ra.dependencies[d];
      const auto& db = rb.dependencies[d];
      if (da.field != db.field || da.vertex != db.vertex ||
          da.component != db.component ||
          std::memcmp(&da.coefficient, &db.coefficient, sizeof(double)) != 0) {
        ++mismatches;
      }
    }
  }
  return mismatches;
}

// Reuse flags over the ranks: {all reused, any reused}.
std::pair<bool, bool> reuseOverRanks(bool reused)
{
  int local = reused ? 1 : 0;
  int all = 0;
  int any = 0;
  MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&local, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return {all != 0, any != 0};
}

int globalSum(int value)
{
  int sum = 0;
  MPI_Allreduce(&value, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  return sum;
}

} // namespace

TEST(LevelSetPdeVelocityExtensionMPI, CacheReuseDecisionIsCollective)
{
  int size = 1;
  int rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  ASSERT_EQ(size, 2) << "This test requires exactly two ranks.";

  const auto arrays = makePdeArrays();
  auto distributed = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
  distributed->build_from_arrays_global_and_partition(
      2, arrays.x, arrays.offsets, arrays.connectivity, arrays.shapes,
      svmp::PartitionHint::Cells, /*ghost_layers=*/3,
      {{"partition_method", "block"}});
  labelSideWalls(*distributed);
  const svmp::MeshComm comm(MPI_COMM_WORLD);

  // A dry vertex present on exactly one rank: marking it known changes only
  // that rank's contribution.
  const std::pair<long long, long long> lone{kPdeCells / 2, kPdeCells - 1};
  int present = 0;
  {
    const auto& X = distributed->X_ref();
    for (std::size_t v = 0; v < distributed->n_vertices(); ++v) {
      if (std::llround(X[2 * v] * kPdeCells) == lone.first &&
          std::llround(X[2 * v + 1] * kPdeCells) == lone.second) {
        present = 1;
      }
    }
  }
  ASSERT_EQ(globalSum(present), 1);

  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    SCOPED_TRACE(svmp::FE::level_set::pdeVelocityExtensionOperatorName(op));
    svmp::FE::level_set::PdeVelocityExtensionCache cache(1u);  // one entry: a changed known set evicts the last
    const auto check = [&](double scale,
                           const std::vector<std::pair<long long, long long>>& extra,
                           bool expect_reuse, const char* what) {
      SCOPED_TRACE(what);
      const auto cached = extendCached(*distributed, comm, op, scale, extra, &cache);
      const auto reference =
          extendCached(*distributed, comm, op, scale, extra, nullptr);
      const auto [all, any] = reuseOverRanks(cached.reused);
      EXPECT_EQ(all, any) << "ranks disagree on reuse";
      EXPECT_EQ(all, expect_reuse);
      EXPECT_FALSE(reference.reused);
      EXPECT_EQ(globalSum(bitwiseMismatches(cached, reference)), 0);
    };

    check(1.0, {}, false, "first call");
    check(1.5, {}, true, "new velocity");
    // One rank drops its entry: every rank refactors.
    if (rank == 1) {
      cache.clear();
    }
    check(0.5, {}, false, "entry dropped on rank 1");
    check(2.0, {}, true, "reuse after the collective rebuild");
    // The known set changes on one rank only: every rank refactors.
    check(1.0, {lone}, false, "known set changed on one rank");
    check(1.25, {lone}, true, "reuse of the new known set");
    check(1.25, {}, false, "known set restored");
  }
}

namespace {

class ScopedEnvironment {
public:
  ScopedEnvironment(const char* name, const char* value) : name_(name)
  {
    if (const char* previous = std::getenv(name); previous != nullptr) {
      previous_ = std::string(previous);
    }
    ::setenv(name, value, 1);
  }
  ~ScopedEnvironment()
  {
    if (previous_.has_value()) {
      ::setenv(name_, previous_->c_str(), 1);
    } else {
      ::unsetenv(name_);
    }
  }
  ScopedEnvironment(const ScopedEnvironment&) = delete;
  ScopedEnvironment& operator=(const ScopedEnvironment&) = delete;

private:
  const char* name_;
  std::optional<std::string> previous_;
};

std::pair<bool, bool> flagOverRanks(bool flag) { return reuseOverRanks(flag); }

} // namespace

// A call whose held set grows twice solves three systems.  The held set is
// united over the ranks and the passes end on a reduced count, so every rank
// counts the same systems, raises the default capacity alike (2 -> 3 for
// replicated solves), keeps the same three entries and reuses all three on the
// repeated call, bit for bit equal to the uncached solve.
TEST(LevelSetPdeVelocityExtensionMPI, ThreeSystemCallsSizeTheCacheAlikeOnEveryRank)
{
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    GTEST_SKIP() << "This test requires exactly two ranks.";
  }
  ScopedEnvironment unset("SVMP_PDE_EXTENSION_CACHE_ENTRIES", "");
  const auto arrays = makePdeArrays();
  auto distributed = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
  distributed->build_from_arrays_global_and_partition(
      2, arrays.x, arrays.offsets, arrays.connectivity, arrays.shapes,
      svmp::PartitionHint::Cells, /*ghost_layers=*/3,
      {{"partition_method", "block"}});
  labelSideWalls(*distributed);
  const svmp::MeshComm comm(MPI_COMM_WORLD);
  const auto run = [&](svmp::FE::level_set::PdeVelocityExtensionCache* cache) {
    return extendCached(*distributed, comm, PdeVelocityExtensionOperator::Harmonic, 1.0, {},
                        cache, svmp::FE::level_set::PdeVelocityExtensionFactorization::LuColamd,
                        /*all_components_on_walls=*/false, phiFlatAt, uEnteringBothWallsAt);
  };
  // The value on every rank equals `expected`.
  const auto expectOnEveryRank = [](std::uint64_t value, std::uint64_t expected, const char* what) {
    std::uint64_t low = 0u;
    std::uint64_t high = 0u;
    MPI_Allreduce(&value, &low, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&value, &high, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
    EXPECT_EQ(low, expected) << what;
    EXPECT_EQ(high, expected) << what;
  };

  const auto reference = run(nullptr);
  svmp::FE::level_set::PdeVelocityExtensionCache cache;
  const auto first = run(&cache);
  EXPECT_FALSE(first.distributed);
  expectOnEveryRank(cache.statistics().misses, 3u, "misses of the first call");
  expectOnEveryRank(cache.statistics().hits, 0u, "hits of the first call");
  expectOnEveryRank(first.cache_capacity, 3u, "capacity after the first call");
  expectOnEveryRank(cache.size(), 3u, "entries after the first call");
  const auto second = run(&cache);
  const auto [all, any] = reuseOverRanks(second.reused);
  EXPECT_TRUE(all);
  EXPECT_TRUE(any);
  expectOnEveryRank(cache.statistics().misses, 3u, "misses after the repeated call");
  expectOnEveryRank(cache.statistics().hits, 3u, "hits of the repeated call");
  EXPECT_EQ(globalSum(bitwiseMismatches(first, reference)), 0);
  EXPECT_EQ(globalSum(bitwiseMismatches(second, reference)), 0);
}

// Four ranks: rank c factorizes and solves component c and broadcasts the
// solution; the result must equal the replicated uncached solve bit for bit,
// with several cache entries and collective reuse decisions.
TEST(LevelSetPdeVelocityExtensionMPI, FourRankDistributedSolvesMatchTheReplicatedSolve)
{
  int size = 1;
  int rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (size != 4) {
    GTEST_SKIP() << "This test requires exactly four ranks.";
  }

  const auto arrays = makePdeArrays();
  auto distributed = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
  distributed->build_from_arrays_global_and_partition(
      2, arrays.x, arrays.offsets, arrays.connectivity, arrays.shapes,
      svmp::PartitionHint::Cells, /*ghost_layers=*/3,
      {{"partition_method", "block"}});
  labelSideWalls(*distributed);
  const svmp::MeshComm comm(MPI_COMM_WORLD);

  // A dry vertex owned by exactly one rank's local mesh (see the two-rank
  // test): marking it known changes one rank's contribution only.
  std::vector<std::pair<long long, long long>> lone_candidates;
  for (long long i = 1; i < kPdeCells; ++i) {
    lone_candidates.emplace_back(i, kPdeCells - 1);
  }
  std::pair<long long, long long> lone{-1, -1};
  for (const auto& candidate : lone_candidates) {
    int present = 0;
    const auto& X = distributed->X_ref();
    for (std::size_t v = 0; v < distributed->n_vertices(); ++v) {
      if (std::llround(X[2 * v] * kPdeCells) == candidate.first &&
          std::llround(X[2 * v + 1] * kPdeCells) == candidate.second) {
        present = 1;
      }
    }
    if (globalSum(present) == 1) {
      lone = candidate;
      break;
    }
  }
  const std::pair<long long, long long> other{kPdeCells / 2, kPdeCells - 2};

  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    SCOPED_TRACE(svmp::FE::level_set::pdeVelocityExtensionOperatorName(op));
    svmp::FE::level_set::PdeVelocityExtensionCache cache(3u);
    const auto check = [&](double scale,
                           const std::vector<std::pair<long long, long long>>& extra,
                           bool expect_reuse, const char* what) {
      SCOPED_TRACE(what);
      const auto cached = extendCached(*distributed, comm, op, scale, extra, &cache);
      const auto reference =
          extendCached(*distributed, comm, op, scale, extra, nullptr);
      const auto [all, any] = reuseOverRanks(cached.reused);
      EXPECT_EQ(all, any) << "ranks disagree on reuse";
      EXPECT_EQ(all, expect_reuse);
      const auto [all_distributed, any_distributed] =
          flagOverRanks(cached.distributed);
      EXPECT_TRUE(all_distributed);
      EXPECT_TRUE(any_distributed);
      EXPECT_FALSE(reference.distributed);
      EXPECT_EQ(globalSum(bitwiseMismatches(cached, reference)), 0);
    };

    check(1.0, {}, false, "first call");
    check(1.5, {}, true, "new velocity");
    check(1.0, {other}, false, "second known set");
    check(0.75, {}, true, "first known set kept");
    check(1.25, {other}, true, "second known set kept");
    if (lone.first >= 0) {
      // Entries, most recently used first: [B A] -> C: [C B A] -> A: [A C B]
      // -> B: [B A C] -> D evicts C: [D B A] -> C again is rebuilt.
      check(1.0, {lone}, false, "known set changed on one rank");
      check(1.0, {}, true, "first known set still kept");
      check(2.0, {other}, true, "second known set still kept");
      check(1.0, {other, lone}, false, "fourth known set evicts the oldest");
      check(1.5, {lone}, false, "evicted known set is rebuilt");
    }
    // One rank drops its entries: the next call refactors on every rank.
    if (rank == 2) {
      cache.clear();
    }
    check(0.5, {}, false, "entries dropped on rank 2");
    check(2.0, {}, true, "reuse after the collective rebuild");

    {
      ScopedEnvironment self_check("SVMP_PDE_EXTENSION_SELF_CHECK", "1");
      const auto checked = extendCached(*distributed, comm, op, 1.75, {}, &cache);
      const auto [all_checked, any_checked] = flagOverRanks(checked.self_checked);
      EXPECT_TRUE(all_checked);
      EXPECT_TRUE(any_checked);
    }
    {
      ScopedEnvironment replicated("SVMP_PDE_EXTENSION_REPLICATED_SOLVES", "1");
      svmp::FE::level_set::PdeVelocityExtensionCache replicated_cache(2u);
      const auto miss =
          extendCached(*distributed, comm, op, 1.0, {}, &replicated_cache);
      const auto hit =
          extendCached(*distributed, comm, op, 1.5, {}, &replicated_cache);
      const auto [any_miss_distributed, unused] = flagOverRanks(miss.distributed);
      (void)unused;
      EXPECT_FALSE(any_miss_distributed);
      EXPECT_EQ(reuseOverRanks(hit.reused).first, true);
      EXPECT_EQ(globalSum(bitwiseMismatches(
                    miss, extendCached(*distributed, comm, op, 1.0, {}, nullptr))),
                0);
      EXPECT_EQ(globalSum(bitwiseMismatches(
                    hit, extendCached(*distributed, comm, op, 1.5, {}, nullptr))),
                0);
    }
    // A failure on the rank that solves component 1 is raised on every rank,
    // and every rank drops its entries.
    {
      ScopedEnvironment failure("SVMP_PDE_EXTENSION_FAIL_COMPONENT", "1");
      int threw = 0;
      std::string message;
      try {
        (void)extendCached(*distributed, comm, op, 3.0, {other}, &cache);
      } catch (const std::runtime_error& error) {
        threw = 1;
        message = error.what();
      }
      EXPECT_EQ(globalSum(threw), size);
      EXPECT_NE(message.find("injected failure of component 1"), std::string::npos)
          << message;
      EXPECT_TRUE(cache.empty());
    }
    check(1.0, {}, false, "after the failure");
  }
}

// Opt-in MUMPS factorization distributed over all ranks (any rank count):
// the result matches the default factorization on the same mesh and
// communicator to round-off (the default is independent of the partition,
// see TwoRankResultMatchesSerialOnEveryLocalVertex; on one rank the
// partitioned build is a local build, so it is not compared with a separately
// built serial mesh here), a reused factorization is applied collectively and
// matches a fresh one, components are never solved on separate ranks, the
// cache keeps the distributed-entry capacity on two or more ranks and the
// self-check passes.  Distributed MUMPS is not run-to-run reproducible (on
// three or more ranks repeated factorizations and solves differ at
// round-off, 2e-16 to 5e-15 relative), so reuse is compared with a fresh
// solve to round-off and the bitwise status is only printed.
TEST(LevelSetPdeVelocityExtensionMPI, MumpsFactorizationMatchesDefaultOnAnyRankCount)
{
  if (!svmp::FE::backends::mumpsAvailable()) {
    GTEST_SKIP() << "Built without FE_ENABLE_MUMPS.";
  }
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  using svmp::FE::level_set::PdeVelocityExtensionFactorization;

  const auto arrays = makePdeArrays();
  auto distributed = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
  distributed->build_from_arrays_global_and_partition(
      2, arrays.x, arrays.offsets, arrays.connectivity, arrays.shapes,
      svmp::PartitionHint::Cells, /*ghost_layers=*/3,
      {{"partition_method", "block"}});
  labelSideWalls(*distributed);
  const svmp::MeshComm comm(MPI_COMM_WORLD);

  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    const auto reference = extend(*distributed, comm, op);
    const auto mumps =
        extend(*distributed, comm, op, PdeVelocityExtensionFactorization::Mumps);
    ASSERT_EQ(mumps.size(), reference.size());
    int local_failures = 0;
    for (const auto& [key, value] : mumps) {
      const auto found = reference.find(key);
      ASSERT_NE(found, reference.end());
      for (int c = 0; c < 2; ++c) {
        const double scale = std::max(1.0, std::abs(found->second[c]));
        if (std::abs(value[c] - found->second[c]) > 1e-11 * scale) {
          ++local_failures;
        }
      }
    }
    EXPECT_EQ(globalSum(local_failures), 0)
        << svmp::FE::level_set::pdeVelocityExtensionOperatorName(op) << " ranks=" << size;
  }

  // Cached: the second call with new velocities reuses the factorization on
  // every rank and matches an uncached MUMPS solve; the self-check (round-off
  // tolerance for MUMPS) passes on both calls.
  svmp::FE::level_set::PdeVelocityExtensionCache cache;
  PdeCachedRun first;
  PdeCachedRun second;
  {
    ScopedEnvironment self_check("SVMP_PDE_EXTENSION_SELF_CHECK", "1");
    first = extendCached(*distributed, comm, PdeVelocityExtensionOperator::Harmonic, 1.0, {},
                         &cache, PdeVelocityExtensionFactorization::Mumps);
    second = extendCached(*distributed, comm, PdeVelocityExtensionOperator::Harmonic, 1.5, {},
                          &cache, PdeVelocityExtensionFactorization::Mumps);
  }
  const auto fresh = extendCached(*distributed, comm, PdeVelocityExtensionOperator::Harmonic,
                                  1.5, {}, nullptr, PdeVelocityExtensionFactorization::Mumps);
  EXPECT_FALSE(reuseOverRanks(first.reused).second);
  EXPECT_TRUE(reuseOverRanks(second.reused).first);
  EXPECT_FALSE(reuseOverRanks(second.distributed).second);
  EXPECT_TRUE(reuseOverRanks(first.self_checked).first);
  EXPECT_TRUE(reuseOverRanks(second.self_checked).first);
  EXPECT_EQ(second.cache_capacity,
            size > 1 ? svmp::FE::level_set::PdeVelocityExtensionCache::kDefaultDistributedEntries
                     : svmp::FE::level_set::PdeVelocityExtensionCache::kDefaultEntries);
  int local_far = 0;
  ASSERT_EQ(second.extended.size(), fresh.extended.size());
  for (std::size_t i = 0; i < second.extended.size(); ++i) {
    const double scale = std::max(1.0, std::abs(fresh.extended[i]));
    if (std::abs(second.extended[i] - fresh.extended[i]) > 1e-12 * scale) {
      ++local_far;
    }
  }
  EXPECT_EQ(globalSum(local_far), 0);
  const int bitwise = globalSum(bitwiseMismatches(second, fresh));
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank == 0) {
    std::printf("MUMPS reuse vs fresh factorization: %s on %d ranks\n",
                bitwise == 0 ? "bitwise identical" : "round-off differences", size);
  }
}

// Opt-in sequential MUMPS per component (any rank count), the recommended
// opt-in: matches the default factorization to round-off, is bitwise
// reproducible (a reused factorization reproduces a fresh solve bit for bit,
// the bitwise self-check passes) and uses the distributed component solves
// like the default.  Its independence of the rank count is checked across
// processes (SVMP_PDE_EXTENSION_DUMP of this test on several rank counts).
TEST(LevelSetPdeVelocityExtensionMPI, MumpsSerialIsDeterministicAndMatchesDefault)
{
  if (!svmp::FE::backends::mumpsAvailable()) {
    GTEST_SKIP() << "Built without FE_ENABLE_MUMPS.";
  }
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  using svmp::FE::level_set::PdeVelocityExtensionFactorization;
  const auto arrays = makePdeArrays();
  auto distributed = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
  distributed->build_from_arrays_global_and_partition(
      2, arrays.x, arrays.offsets, arrays.connectivity, arrays.shapes,
      svmp::PartitionHint::Cells, /*ghost_layers=*/3,
      {{"partition_method", "block"}});
  labelSideWalls(*distributed);
  const svmp::MeshComm comm(MPI_COMM_WORLD);

  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    const auto reference = extend(*distributed, comm, op);
    const auto serial_mumps =
        extend(*distributed, comm, op, PdeVelocityExtensionFactorization::MumpsSerial);
    ASSERT_EQ(serial_mumps.size(), reference.size());
    int local_failures = 0;
    for (const auto& [key, value] : serial_mumps) {
      const auto found = reference.find(key);
      ASSERT_NE(found, reference.end());
      for (int c = 0; c < 2; ++c) {
        const double scale = std::max(1.0, std::abs(found->second[c]));
        if (std::abs(value[c] - found->second[c]) > 1e-11 * scale) {
          ++local_failures;
        }
      }
    }
    EXPECT_EQ(globalSum(local_failures), 0)
        << svmp::FE::level_set::pdeVelocityExtensionOperatorName(op) << " ranks=" << size;
  }

  svmp::FE::level_set::PdeVelocityExtensionCache cache;
  PdeCachedRun first;
  PdeCachedRun second;
  {
    ScopedEnvironment self_check("SVMP_PDE_EXTENSION_SELF_CHECK", "1");
    first = extendCached(*distributed, comm, PdeVelocityExtensionOperator::Harmonic, 1.0, {},
                         &cache, PdeVelocityExtensionFactorization::MumpsSerial);
    second = extendCached(*distributed, comm, PdeVelocityExtensionOperator::Harmonic, 1.5, {},
                          &cache, PdeVelocityExtensionFactorization::MumpsSerial);
  }
  const auto fresh = extendCached(*distributed, comm, PdeVelocityExtensionOperator::Harmonic,
                                  1.5, {}, nullptr, PdeVelocityExtensionFactorization::MumpsSerial);
  EXPECT_FALSE(reuseOverRanks(first.reused).second);
  EXPECT_TRUE(reuseOverRanks(second.reused).first);
  EXPECT_TRUE(reuseOverRanks(first.self_checked).first);
  EXPECT_TRUE(reuseOverRanks(second.self_checked).first);
  EXPECT_EQ(reuseOverRanks(second.distributed).first, size >= 3);
  EXPECT_EQ(second.shared_factorizations, 0u);
  EXPECT_EQ(globalSum(bitwiseMismatches(second, fresh)), 0);
}

// When the side walls constrain every component, all components have the
// same unknowns and matrix: MUMPS factorizes it once per new system, the
// result matches the default factorization and the cache keeps the shared
// factorization.  With only the wall-normal component constrained, the
// components differ (wherever the walls fix vertices) and nothing is shared.
TEST(LevelSetPdeVelocityExtensionMPI, MumpsSharesTheFactorizationOfIdenticalComponents)
{
  if (!svmp::FE::backends::mumpsAvailable()) {
    GTEST_SKIP() << "Built without FE_ENABLE_MUMPS.";
  }
  using svmp::FE::level_set::PdeVelocityExtensionFactorization;
  const auto arrays = makePdeArrays();
  auto distributed = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
  distributed->build_from_arrays_global_and_partition(
      2, arrays.x, arrays.offsets, arrays.connectivity, arrays.shapes,
      svmp::PartitionHint::Cells, /*ghost_layers=*/3,
      {{"partition_method", "block"}});
  labelSideWalls(*distributed);
  const svmp::MeshComm comm(MPI_COMM_WORLD);

  for (const auto op : {PdeVelocityExtensionOperator::Harmonic,
                        PdeVelocityExtensionOperator::LeastSquaresNormal}) {
    const auto reference = extendCached(*distributed, comm, op, 1.0, {}, nullptr,
                                        PdeVelocityExtensionFactorization::LuColamd,
                                        /*all_components_on_walls=*/true);
    const auto mumps = extendCached(*distributed, comm, op, 1.0, {}, nullptr,
                                    PdeVelocityExtensionFactorization::Mumps,
                                    /*all_components_on_walls=*/true);
    EXPECT_EQ(mumps.unknowns[0], mumps.unknowns[1]);
    EXPECT_EQ(reference.shared_factorizations, 0u);
    EXPECT_EQ(globalSum(static_cast<int>(mumps.shared_factorizations)), comm.size())
        << svmp::FE::level_set::pdeVelocityExtensionOperatorName(op);
    ASSERT_EQ(mumps.extended.size(), reference.extended.size());
    int local_far = 0;
    for (std::size_t i = 0; i < mumps.extended.size(); ++i) {
      const double scale = std::max(1.0, std::abs(reference.extended[i]));
      if (std::abs(mumps.extended[i] - reference.extended[i]) > 1e-11 * scale) {
        ++local_far;
      }
    }
    EXPECT_EQ(globalSum(local_far), 0)
        << svmp::FE::level_set::pdeVelocityExtensionOperatorName(op);
    const auto normal_only = extendCached(*distributed, comm, op, 1.0, {}, nullptr,
                                          PdeVelocityExtensionFactorization::Mumps);
    if (normal_only.unknowns[0] != normal_only.unknowns[1]) {
      EXPECT_EQ(globalSum(static_cast<int>(normal_only.shared_factorizations)), 0);
    }
  }

  svmp::FE::level_set::PdeVelocityExtensionCache cache;
  const auto first = extendCached(*distributed, comm, PdeVelocityExtensionOperator::Harmonic,
                                  1.0, {}, &cache, PdeVelocityExtensionFactorization::Mumps,
                                  /*all_components_on_walls=*/true);
  const auto second = extendCached(*distributed, comm, PdeVelocityExtensionOperator::Harmonic,
                                   1.5, {}, &cache, PdeVelocityExtensionFactorization::Mumps,
                                   /*all_components_on_walls=*/true);
  const auto fresh = extendCached(*distributed, comm, PdeVelocityExtensionOperator::Harmonic,
                                  1.5, {}, nullptr, PdeVelocityExtensionFactorization::Mumps,
                                  /*all_components_on_walls=*/true);
  EXPECT_FALSE(reuseOverRanks(first.reused).second);
  EXPECT_EQ(globalSum(static_cast<int>(first.shared_factorizations)), comm.size());
  EXPECT_TRUE(reuseOverRanks(second.reused).first);
  EXPECT_EQ(second.shared_factorizations, 0u);
  ASSERT_EQ(second.extended.size(), fresh.extended.size());
  int local_far = 0;
  for (std::size_t i = 0; i < second.extended.size(); ++i) {
    const double scale = std::max(1.0, std::abs(fresh.extended[i]));
    if (std::abs(second.extended[i] - fresh.extended[i]) > 1e-12 * scale) {
      ++local_far;
    }
  }
  EXPECT_EQ(globalSum(local_far), 0);
  EXPECT_GT(cache.statistics().bytes, 0u);
}
