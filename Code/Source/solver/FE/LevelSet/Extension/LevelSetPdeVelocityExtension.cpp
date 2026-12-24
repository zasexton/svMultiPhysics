/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/Extension/LevelSetPdeVelocityExtension.h"

#include "Assembly/GlobalSystemView.h"
#include "Assembly/MeshAccess.h"
#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/BackendKind.h"
#include "Backends/Interfaces/GenericMatrix.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Backends/Interfaces/LinearSolver.h"
#include "Backends/Utils/BackendOptions.h"
#include "Core/LogRecord.h"
#include "Elements/ElementTransform.h"
#include "Elements/LagrangeElement.h"
#include "Geometry/MappingFactory.h"
#include "Sparsity/SparsityPattern.h"
#include "Mesh/Topology/DistributedTopology.h"

#include "Backends/MUMPS/MumpsDistributedSolver.h"
#include "Core/EnvironmentNames.h"

#if defined(FE_HAS_EIGEN)
#include "Backends/Eigen/EigenMatrix.h"
#include "Backends/Eigen/EigenVector.h"

#include <Eigen/OrderingMethods>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>

#ifdef MESH_HAS_MPI
#include <mpi.h>
#endif

namespace svmp {
namespace FE {
namespace level_set {
namespace {

constexpr std::uint8_t kKnownFlag = 1u;
constexpr std::uint8_t kExtensionFlag = 2u;

[[nodiscard]] const char* cellFamilyName(svmp::CellFamily family) noexcept
{
  switch (family) {
  case svmp::CellFamily::Point:
    return "Point";
  case svmp::CellFamily::Line:
    return "Line";
  case svmp::CellFamily::Triangle:
    return "Triangle";
  case svmp::CellFamily::Quad:
    return "Quad";
  case svmp::CellFamily::Tetra:
    return "Tetra";
  case svmp::CellFamily::Hex:
    return "Hex";
  case svmp::CellFamily::Wedge:
    return "Wedge";
  case svmp::CellFamily::Pyramid:
    return "Pyramid";
  case svmp::CellFamily::Polygon:
    return "Polygon";
  case svmp::CellFamily::Polyhedron:
    return "Polyhedron";
  }
  return "unknown";
}

[[nodiscard]] std::string normalizedMethodToken(std::string_view raw)
{
  std::string token;
  token.reserve(raw.size());
  for (const char character : raw) {
    if (character == '_' || character == '-' ||
        std::isspace(static_cast<unsigned char>(character))) {
      continue;
    }
    token.push_back(static_cast<char>(
        std::tolower(static_cast<unsigned char>(character))));
  }
  return token;
}

[[nodiscard]] std::vector<svmp::gid_t> localVertexGids(const svmp::Mesh& mesh)
{
  const auto n = mesh.n_vertices();
  const auto& gids = mesh.local_mesh().vertex_gids();
  std::vector<svmp::gid_t> out(n);
  for (std::size_t v = 0; v < n; ++v) {
    out[v] = (gids.size() == n && gids[v] != svmp::INVALID_GID)
                 ? gids[v]
                 : static_cast<svmp::gid_t>(v);
  }
  return out;
}

[[nodiscard]] std::vector<svmp::gid_t> localCellGids(const svmp::Mesh& mesh)
{
  const auto& local_mesh = mesh.local_mesh();
  const auto n = static_cast<std::size_t>(local_mesh.n_cells());
  const auto& gids = local_mesh.cell_gids();
  std::vector<svmp::gid_t> out(n);
  for (std::size_t c = 0; c < n; ++c) {
    out[c] = (gids.size() == n && gids[c] != svmp::INVALID_GID)
                 ? gids[c]
                 : static_cast<svmp::gid_t>(c);
  }
  return out;
}

template <typename T>
[[nodiscard]] std::vector<T> allGatherV(const std::vector<T>& local,
                                        const svmp::MeshComm& comm)
{
  if (!comm.is_parallel()) {
    return local;
  }
#ifdef MESH_HAS_MPI
  static_assert(std::is_trivially_copyable_v<T>);
  const auto max_bytes = static_cast<std::size_t>(std::numeric_limits<int>::max());
  const int local_bytes = local.size() > max_bytes / sizeof(T)
      ? -1 : static_cast<int>(local.size() * sizeof(T));
  std::vector<int> counts(static_cast<std::size_t>(comm.size()), 0);
  MPI_Allgather(&local_bytes, 1, MPI_INT, counts.data(), 1, MPI_INT,
                comm.native());
  std::vector<int> displacements(counts.size(), 0);
  long long total = 0;
  for (std::size_t rank = 0; rank < counts.size(); ++rank) {
    if (counts[rank] < 0) {
      throw std::runtime_error(
          "PDE velocity extension: gathered record block exceeds MPI int range");
    }
    displacements[rank] = static_cast<int>(total);
    total += counts[rank];
    if (total > std::numeric_limits<int>::max()) {
      throw std::runtime_error(
          "PDE velocity extension: gathered record total exceeds MPI int range");
    }
  }
  std::vector<T> gathered(static_cast<std::size_t>(total) / sizeof(T));
  MPI_Allgatherv(local.empty() ? nullptr : local.data(), local_bytes,
                 MPI_BYTE, gathered.empty() ? nullptr : gathered.data(),
                 counts.data(), displacements.data(), MPI_BYTE,
                 comm.native());
  return gathered;
#else
  return local;
#endif
}

// Union of a vertex mask over the communicator (by global vertex ID).
void unionVertexMask(const svmp::Mesh& mesh,
                     const svmp::MeshComm& comm,
                     std::span<const svmp::gid_t> gids,
                     std::vector<std::uint8_t>& mask)
{
  if (!comm.is_parallel()) {
    return;
  }
  std::vector<svmp::gid_t> marked;
  for (std::size_t v = 0; v < mask.size(); ++v) {
    if (mask[v] != 0u) {
      marked.push_back(gids[v]);
    }
  }
  const auto all = allGatherV(marked, comm);
  std::unordered_map<svmp::gid_t, std::size_t> local_by_gid;
  local_by_gid.reserve(gids.size());
  for (std::size_t v = 0; v < gids.size(); ++v) {
    local_by_gid.emplace(gids[v], v);
  }
  for (const auto gid : all) {
    if (const auto it = local_by_gid.find(gid); it != local_by_gid.end()) {
      mask[it->second] = 1u;
    }
  }
  (void)mesh;
}

[[nodiscard]] bool ownsVertex(const svmp::Mesh& mesh,
                              const svmp::MeshComm& comm,
                              std::size_t vertex)
{
  if (!comm.is_parallel()) {
    return true;
  }
  return mesh.owner_rank_vertex(static_cast<svmp::index_t>(vertex)) ==
         comm.rank();
}

[[nodiscard]] double globalMax(double value, const svmp::MeshComm& comm)
{
#ifdef MESH_HAS_MPI
  if (comm.is_parallel()) {
    double global = value;
    MPI_Allreduce(&value, &global, 1, MPI_DOUBLE, MPI_MAX, comm.native());
    return global;
  }
#endif
  (void)comm;
  return value;
}

[[nodiscard]] std::size_t globalSum(std::size_t value,
                                    const svmp::MeshComm& comm)
{
#ifdef MESH_HAS_MPI
  if (comm.is_parallel()) {
    auto local = static_cast<unsigned long long>(value);
    unsigned long long global = local;
    MPI_Allreduce(&local, &global, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                  comm.native());
    return static_cast<std::size_t>(global);
  }
#endif
  (void)comm;
  return value;
}

// All local work in the callback must finish before any rank enters its next
// collective. Preserve the serial exception and share one failing rank's reason.
template<class Work>
void runLocalExtensionPhase(const svmp::MeshComm& comm, Work&& work)
{
#ifdef MESH_HAS_MPI
  if (comm.is_parallel()) {
    int local_rank = comm.size();
    std::string reason;
    try {
      work();
    } catch (const std::exception& error) {
      local_rank = comm.rank();
      reason = error.what();
    } catch (...) {
      local_rank = comm.rank();
      reason = "Unknown exception in PDE velocity extension";
    }

    int first_rank = comm.size();
    MPI_Allreduce(&local_rank, &first_rank, 1, MPI_INT, MPI_MIN, comm.native());
    if (first_rank == comm.size()) {
      return;
    }
    if (comm.rank() != first_rank) {
      reason.clear();
    }
    const auto bytes = allGatherV(std::vector<char>(reason.begin(), reason.end()), comm);
    throw std::runtime_error(std::string(bytes.begin(), bytes.end()) +
                             " (PDE velocity extension rank " + std::to_string(first_rank) + ")");
  }
#endif
  (void)comm;
  work();
}

// Gradients of the P1 barycentric functions and the measure of an affine
// simplex.  Returns false for a degenerate cell.
bool simplexGradients(const std::array<std::array<double, 3>, 4>& x,
                      int dim,
                      std::array<std::array<double, 3>, 4>& grad,
                      double& measure)
{
  // Jacobian columns e_k = x_{k+1} - x_0; gradients of lambda_{k+1} are the
  // rows of J^{-1}; lambda_0 = 1 - sum.
  std::array<std::array<double, 3>, 3> J{};
  for (int k = 0; k < dim; ++k) {
    for (int d = 0; d < dim; ++d) {
      J[d][k] = x[k + 1][d] - x[0][d];
    }
  }
  std::array<std::array<double, 3>, 3> inv{};
  double det = 0.0;
  if (dim == 2) {
    det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
    if (!(std::abs(det) > 0.0) || !std::isfinite(det)) {
      return false;
    }
    inv[0][0] = J[1][1] / det;
    inv[0][1] = -J[0][1] / det;
    inv[1][0] = -J[1][0] / det;
    inv[1][1] = J[0][0] / det;
    measure = 0.5 * std::abs(det);
  } else {
    det = J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) -
          J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
          J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
    if (!(std::abs(det) > 0.0) || !std::isfinite(det)) {
      return false;
    }
    inv[0][0] = (J[1][1] * J[2][2] - J[1][2] * J[2][1]) / det;
    inv[0][1] = (J[0][2] * J[2][1] - J[0][1] * J[2][2]) / det;
    inv[0][2] = (J[0][1] * J[1][2] - J[0][2] * J[1][1]) / det;
    inv[1][0] = (J[1][2] * J[2][0] - J[1][0] * J[2][2]) / det;
    inv[1][1] = (J[0][0] * J[2][2] - J[0][2] * J[2][0]) / det;
    inv[1][2] = (J[0][2] * J[1][0] - J[0][0] * J[1][2]) / det;
    inv[2][0] = (J[1][0] * J[2][1] - J[1][1] * J[2][0]) / det;
    inv[2][1] = (J[0][1] * J[2][0] - J[0][0] * J[2][1]) / det;
    inv[2][2] = (J[0][0] * J[1][1] - J[0][1] * J[1][0]) / det;
    measure = std::abs(det) / 6.0;
  }
  for (auto& g : grad) {
    g = {0.0, 0.0, 0.0};
  }
  for (int k = 0; k < dim; ++k) {
    for (int d = 0; d < dim; ++d) {
      grad[k + 1][d] = inv[k][d];
      grad[0][d] -= inv[k][d];
    }
  }
  return true;
}

// Element matrices of the other first-order cells (Quad4, Hex8, Wedge6,
// Pyramid5, ...) and of the high-order Lagrange cells (Triangle6, Quad9,
// Tetra10, Hex27, ...) from the FE Lagrange element of the cell type and
// geometry order: its basis and stiffness quadrature, the isoparametric map
// of the cell vertices (Mesh and FE share the VTK node order, high-order
// nodes included) and the physical basis gradients.  One element and one
// map per type and order, reused from cell to cell.
class LagrangeCellMatrices {
public:
  // True when FE has a Lagrange element of `type` and `order` with `count`
  // nodes.
  [[nodiscard]] bool supports(svmp::FE::ElementType type,
                              int order,
                              std::size_t count)
  {
    const auto* entry = typeEntry(type, order);
    return entry != nullptr && entry->element->num_nodes() == count;
  }

  // matrix[i * count + j] of the harmonic operator, sum_q w_q |det J_q|
  // grad N_i . grad N_j, or of the least-squares normal operator, with
  // n_q = grad phi_h(x_q) / |grad phi_h(x_q)| at every quadrature point.
  // False for a degenerate cell (a zero, non-finite or sign-changing
  // Jacobian determinant).
  template <std::size_t N>
  [[nodiscard]] bool compute(svmp::FE::ElementType type,
                             int order,
                             int dim,
                             std::span<const std::array<double, 3>> x,
                             std::span<const double> phi,
                             PdeVelocityExtensionOperator op,
                             std::array<double, N * N>& matrix)
  {
    auto* entry = typeEntry(type, order);
    const auto count = x.size();
    if (entry == nullptr || entry->element->num_nodes() != count ||
        count > N) {
      return false;
    }
    nodes_.assign(count, svmp::FE::math::Vector<svmp::FE::Real, 3>{});
    for (std::size_t i = 0; i < count; ++i) {
      for (std::size_t d = 0; d < 3u; ++d) {
        nodes_[i][d] = static_cast<svmp::FE::Real>(x[i][d]);
      }
    }
    if (!entry->mapping) {
      entry->mapping = svmp::FE::geometry::MappingFactory::create(
          svmp::FE::geometry::MappingRequest{.element_type = type,
                                             .geometry_order = order,
                                             .use_affine = false},
          nodes_);
    } else {
      entry->mapping->resetNodes(nodes_);
    }
    const auto& basis = entry->element->basis();
    const auto& rule = *entry->element->quadrature();
    matrix.fill(0.0);
    double orientation = 0.0;
    for (std::size_t q = 0; q < rule.num_points(); ++q) {
      const auto xi = rule.point(q);
      const double det =
          static_cast<double>(entry->mapping->jacobian_determinant(xi));
      if (!std::isfinite(det) || det == 0.0 ||
          (orientation != 0.0 && det * orientation <= 0.0)) {
        return false;
      }
      orientation = det > 0.0 ? 1.0 : -1.0;
      basis.evaluate_gradients(xi, reference_);
      svmp::FE::elements::ElementTransform::gradients_to_physical(
          *entry->mapping, xi, reference_, physical_);
      const double weight = static_cast<double>(rule.weight(q)) * std::abs(det);
      if (op == PdeVelocityExtensionOperator::Harmonic) {
        for (std::size_t i = 0; i < count; ++i) {
          for (std::size_t j = 0; j < count; ++j) {
            double dot = 0.0;
            for (int d = 0; d < dim; ++d) {
              const auto c = static_cast<std::size_t>(d);
              dot += static_cast<double>(physical_[i][c]) *
                     static_cast<double>(physical_[j][c]);
            }
            matrix[i * count + j] += weight * dot;
          }
        }
        continue;
      }
      std::array<double, 3> gphi{0.0, 0.0, 0.0};
      for (std::size_t i = 0; i < count; ++i) {
        for (int d = 0; d < dim; ++d) {
          const auto c = static_cast<std::size_t>(d);
          gphi[c] += phi[i] * static_cast<double>(physical_[i][c]);
        }
      }
      const double gnorm =
          std::sqrt(gphi[0] * gphi[0] + gphi[1] * gphi[1] + gphi[2] * gphi[2]);
      if (!(gnorm > 0.0) || !std::isfinite(gnorm)) {
        throw std::runtime_error(
            "PDE least-squares normal extension found a inactive cell with a zero "
            "level-set gradient; the normal is undefined");
      }
      std::array<double, N> ndg{};
      for (std::size_t i = 0; i < count; ++i) {
        for (int d = 0; d < dim; ++d) {
          const auto c = static_cast<std::size_t>(d);
          ndg[i] += gphi[c] / gnorm * static_cast<double>(physical_[i][c]);
        }
      }
      for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t j = 0; j < count; ++j) {
          matrix[i * count + j] += weight * ndg[i] * ndg[j];
        }
      }
    }
    return true;
  }

private:
  struct TypeEntry {
    std::unique_ptr<svmp::FE::elements::LagrangeElement> element;
    std::shared_ptr<svmp::FE::geometry::GeometryMapping> mapping;
  };

  [[nodiscard]] TypeEntry* typeEntry(svmp::FE::ElementType type, int order)
  {
    const auto key = std::make_pair(type, order);
    const auto found = types_.find(key);
    if (found != types_.end()) {
      return found->second.element ? &found->second : nullptr;
    }
    auto& entry = types_[key];
    try {
      entry.element =
          std::make_unique<svmp::FE::elements::LagrangeElement>(type, order);
    } catch (const std::exception&) {
      entry.element.reset();
    }
    return entry.element ? &entry : nullptr;
  }

  std::map<std::pair<svmp::FE::ElementType, int>, TypeEntry> types_;
  std::vector<svmp::FE::math::Vector<svmp::FE::Real, 3>> nodes_;
  std::vector<svmp::FE::basis::Gradient> reference_;
  std::vector<svmp::FE::math::Vector<svmp::FE::Real, 3>> physical_;
};

// One gathered cell: global cell ID, vertex count, vertex GIDs, element
// matrix (count x count, row major).
template <std::size_t N>
struct CellRecordOf {
  std::int64_t cell_gid{0};
  std::int64_t count{0};
  std::array<std::int64_t, N> vertex_gid{};
  std::array<double, N * N> matrix{};
};
// Cells with at most four vertices (Triangle3, Quad4, Tetra4).
using CellRecord = CellRecordOf<4>;
// Cells with five to eight vertices (Pyramid5, Wedge6, Hex8, Triangle6),
// gathered separately so that meshes without them exchange the same records
// as before.
constexpr std::size_t kMaxCellVertices = 8u;
using WideCellRecord = CellRecordOf<kMaxCellVertices>;
// High-order cells with nine to 27 vertices (Quad9, Tetra10, Pyramid14,
// Wedge18, Hex27, and the cubic Triangle10, Quad16 and Tetra20), gathered
// separately as well.
constexpr std::size_t kMaxHighOrderCellVertices = 27u;
using HighOrderCellRecord = CellRecordOf<kMaxHighOrderCellVertices>;

// One gathered vertex (owned copy only).  wall[c]: 0 free, kZeroWall fixed
// to zero, kPrescribedWall fixed to the source value.
struct VertexRecord {
  std::int64_t gid{0};
  std::uint8_t flags{0u};
  std::array<std::uint8_t, 3> wall{0u, 0u, 0u};
  std::array<double, 3> value{0.0, 0.0, 0.0};
};
constexpr std::uint8_t kZeroWall = 1u;
constexpr std::uint8_t kPrescribedWall = 2u;

// ---- factorization reuse -----------------------------------------------------

// Bumped whenever the content of the cache key changes.
constexpr std::uint64_t kCacheSignatureVersion = 1u;

constexpr std::uint8_t kOwnedVertexBit = 1u;
constexpr std::uint8_t kKnownVertexBit = 2u;
constexpr std::uint8_t kDomainVertexBit = 4u;
constexpr std::uint8_t kWallVertexBit = 8u;  // shifted by the component

static_assert(std::is_trivially_copyable_v<CellRecord> &&
                  sizeof(CellRecord) ==
                      6u * sizeof(std::int64_t) + 16u * sizeof(double),
              "CellRecord must be padding-free for bitwise comparison");
static_assert(std::is_trivially_copyable_v<WideCellRecord> &&
                  sizeof(WideCellRecord) ==
                      10u * sizeof(std::int64_t) + 64u * sizeof(double),
              "WideCellRecord must be padding-free for bitwise comparison");
static_assert(std::is_trivially_copyable_v<HighOrderCellRecord> &&
                  sizeof(HighOrderCellRecord) ==
                      29u * sizeof(std::int64_t) + 729u * sizeof(double),
              "HighOrderCellRecord must be padding-free for bitwise comparison");

// The gathered inactive-region cells in canonical order (the narrow records by
// cell ID, then the wide records by cell ID, then the high-order records by
// cell ID) with the canonical index of every cell vertex.
struct GatheredCells {
  std::vector<CellRecord> narrow;
  std::vector<std::array<std::size_t, 4>> narrow_vertices;
  std::vector<WideCellRecord> wide;
  std::vector<std::array<std::size_t, kMaxCellVertices>> wide_vertices;
  std::vector<HighOrderCellRecord> high_order;
  std::vector<std::array<std::size_t, kMaxHighOrderCellVertices>>
      high_order_vertices;

  [[nodiscard]] std::size_t size() const noexcept
  {
    return narrow.size() + wide.size() + high_order.size();
  }

  // f(cell, vertices) for every cell, in canonical order.
  template <typename F>
  void forEach(F&& f) const
  {
    for (std::size_t k = 0; k < narrow.size(); ++k) {
      f(narrow[k], narrow_vertices[k]);
    }
    for (std::size_t k = 0; k < wide.size(); ++k) {
      f(wide[k], wide_vertices[k]);
    }
    for (std::size_t k = 0; k < high_order.size(); ++k) {
      f(high_order[k], high_order_vertices[k]);
    }
  }

  [[nodiscard]] std::size_t bytes() const noexcept
  {
    return narrow.capacity() * sizeof(CellRecord) +
           narrow_vertices.capacity() * sizeof(narrow_vertices.front()) +
           wide.capacity() * sizeof(WideCellRecord) +
           wide_vertices.capacity() * sizeof(wide_vertices.front()) +
           high_order.capacity() * sizeof(HighOrderCellRecord) +
           high_order_vertices.capacity() *
               sizeof(high_order_vertices.front());
  }
};

// This rank's exact contribution to the inactive-region systems and rows.
// prescribed_wall_masks (kWallVertexBit << c where a wall with a prescribed
// velocity fixes component c) is empty when no wall has one.
struct LocalSignature {
  std::vector<std::uint64_t> scalars;
  std::vector<svmp::gid_t> vertex_gids;
  std::vector<std::uint8_t> vertex_masks;
  std::vector<CellRecord> cells;
  std::vector<WideCellRecord> wide_cells;
  std::vector<HighOrderCellRecord> high_order_cells;
  std::vector<std::uint8_t> prescribed_wall_masks;
};

template <typename T>
[[nodiscard]] bool sameBytes(const std::vector<T>& a, const std::vector<T>& b)
{
  static_assert(std::is_trivially_copyable_v<T>);
  return a.size() == b.size() &&
         (a.empty() ||
          std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

[[nodiscard]] bool sameContent(const LocalSignature& a, const LocalSignature& b)
{
  return sameBytes(a.scalars, b.scalars) &&
         sameBytes(a.vertex_gids, b.vertex_gids) &&
         sameBytes(a.vertex_masks, b.vertex_masks) &&
         sameBytes(a.cells, b.cells) && sameBytes(a.wide_cells, b.wide_cells) &&
         sameBytes(a.high_order_cells, b.high_order_cells) &&
         sameBytes(a.prescribed_wall_masks, b.prescribed_wall_masks);
}

[[nodiscard]] bool sameDoubleBits(double a, double b) noexcept
{
  return std::memcmp(&a, &b, sizeof(double)) == 0;
}

// Rows compared field by field, coefficients bit for bit.
[[nodiscard]] bool sameVelocityExtensionRows(
    const std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow>& a,
    const std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow>& b)
{
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t r = 0; r < a.size(); ++r) {
    const auto& ra = a[r];
    const auto& rb = b[r];
    if (ra.vertex != rb.vertex || ra.component != rb.component ||
        ra.dependencies.size() != rb.dependencies.size()) {
      return false;
    }
    for (std::size_t d = 0; d < ra.dependencies.size(); ++d) {
      const auto& da = ra.dependencies[d];
      const auto& db = rb.dependencies[d];
      if (da.field != db.field || da.vertex != db.vertex ||
          da.component != db.component ||
          !sameDoubleBits(da.coefficient, db.coefficient)) {
        return false;
      }
    }
  }
  return true;
}

// Every computed report field (not the cache and self-check bookkeeping).
[[nodiscard]] bool sameReportContent(const PdeVelocityExtensionReport& a,
                                     const PdeVelocityExtensionReport& b)
{
  return a.known_vertices == b.known_vertices &&
         a.extension_vertices == b.extension_vertices &&
         a.outside_vertices == b.outside_vertices &&
         a.extension_cells == b.extension_cells && a.unknowns == b.unknowns &&
         a.wall_fixed == b.wall_fixed &&
         sameDoubleBits(a.max_known_speed, b.max_known_speed) &&
         sameDoubleBits(a.max_extended_speed, b.max_extended_speed) &&
         sameDoubleBits(a.max_relative_residual, b.max_relative_residual) &&
         sameDoubleBits(a.max_wall_normal_velocity,
                        b.max_wall_normal_velocity) &&
         sameDoubleBits(a.max_prescribed_wall_speed,
                        b.max_prescribed_wall_speed);
}

// The parallel MUMPS factorization is not reproducible bit for bit (its
// dynamic scheduling changes the summation order from one factorization to
// the next), so with MUMPS the self-check compares the solution values and
// the solution-derived report fields within kMumpsSelfCheckTolerance times
// the velocity scale; counts, known speeds and rows stay exact.
constexpr double kMumpsSelfCheckTolerance = 1.0e-9;

[[nodiscard]] bool closeValues(const std::vector<double>& a,
                               const std::vector<double>& b, double tolerance)
{
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!(std::abs(a[i] - b[i]) <= tolerance)) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool closeReportContent(const PdeVelocityExtensionReport& a,
                                      const PdeVelocityExtensionReport& b,
                                      double tolerance)
{
  return a.known_vertices == b.known_vertices &&
         a.extension_vertices == b.extension_vertices &&
         a.outside_vertices == b.outside_vertices &&
         a.extension_cells == b.extension_cells && a.unknowns == b.unknowns &&
         a.wall_fixed == b.wall_fixed &&
         sameDoubleBits(a.max_known_speed, b.max_known_speed) &&
         sameDoubleBits(a.max_prescribed_wall_speed,
                        b.max_prescribed_wall_speed) &&
         std::abs(a.max_extended_speed - b.max_extended_speed) <= tolerance &&
         std::abs(a.max_wall_normal_velocity - b.max_wall_normal_velocity) <=
             tolerance;
}

// 64-bit content hash, word at a time.
class ContentHasher {
public:
  void addWord(std::uint64_t word) noexcept
  {
    state_ ^= word * 0x9e3779b97f4a7c15ull;
    state_ = (state_ << 31u) | (state_ >> 33u);
    state_ *= 0xbf58476d1ce4e5b9ull;
  }

  void addBytes(const void* data, std::size_t size) noexcept
  {
    addWord(static_cast<std::uint64_t>(size));
    const auto* bytes = static_cast<const unsigned char*>(data);
    std::size_t offset = 0u;
    for (; offset + sizeof(std::uint64_t) <= size;
         offset += sizeof(std::uint64_t)) {
      std::uint64_t word = 0u;
      std::memcpy(&word, bytes + offset, sizeof(word));
      addWord(word);
    }
    if (offset < size) {
      std::uint64_t word = 0u;
      std::memcpy(&word, bytes + offset, size - offset);
      addWord(word);
    }
  }

  template <typename T>
  void addVector(const std::vector<T>& values) noexcept
  {
    static_assert(std::is_trivially_copyable_v<T>);
    addBytes(values.data(), values.size() * sizeof(T));
  }

  [[nodiscard]] std::uint64_t value() const noexcept
  {
    std::uint64_t z = state_;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31u);
  }

private:
  std::uint64_t state_{0x84222325cbf29ce4ull};
};

[[nodiscard]] std::uint64_t signatureHash(const LocalSignature& signature)
{
  ContentHasher hasher;
  hasher.addVector(signature.scalars);
  hasher.addVector(signature.vertex_gids);
  hasher.addVector(signature.vertex_masks);
  hasher.addVector(signature.cells);
  if (!signature.wide_cells.empty()) {
    hasher.addVector(signature.wide_cells);
  }
  if (!signature.high_order_cells.empty()) {
    hasher.addVector(signature.high_order_cells);
  }
  if (!signature.prescribed_wall_masks.empty()) {
    hasher.addVector(signature.prescribed_wall_masks);
  }
  return hasher.value();
}

// One rank's reuse vote; every field enters the collective decision.  Slot i
// describes the rank's i-th most recently used cache entry.
struct ReuseVote {
  static constexpr std::size_t kSlots = 8u;
  std::uint64_t local_hash{0u};
  std::uint64_t entry_count{0u};
  std::array<std::uint64_t, kSlots> keys{};
  std::array<std::uint64_t, kSlots> epochs{};
  std::array<std::uint64_t, kSlots> match{};
};

[[nodiscard]] bool environmentFlag(const char* name) noexcept
{
  const char* text = environment::value(name);
  return text != nullptr && text[0] != '\0' && std::string(text) != "0";
}

// Components are solved on one rank each when a factorization cache is used
// on at least as many ranks as there are components (3 components: rank c
// solves component c).  SVMP_PDE_EXTENSION_REPLICATED_SOLVES=1 keeps the
// solve of every component on every rank.
[[nodiscard]] bool distributedComponentSolves(
    bool store_factorization,
    const svmp::MeshComm& comm,
    PdeVelocityExtensionFactorization factorization)
{
  // The MUMPS factorization of a component runs on every rank, so its
  // components are solved one after another on all ranks.
  return store_factorization && comm.is_parallel() && comm.size() >= 3 &&
         factorization != PdeVelocityExtensionFactorization::Mumps &&
         !environmentFlag("SVMP_PDE_EXTENSION_REPLICATED_SOLVES");
}

// Cache entries of distributed component solves, and of MUMPS factorizations
// on two or more ranks (their factors are spread over the ranks), cost each
// rank a fraction of a replicated entry: the cache keeps more of them.
[[nodiscard]] bool distributedFactorizations(
    bool distributed_solves,
    const svmp::MeshComm& comm,
    PdeVelocityExtensionFactorization factorization) noexcept
{
  return distributed_solves ||
         (comm.is_parallel() &&
          factorization == PdeVelocityExtensionFactorization::Mumps);
}

[[nodiscard]] int componentSolveRank(std::size_t component) noexcept
{
  return static_cast<int>(component);
}

[[nodiscard]] double secondsSince(
    std::chrono::steady_clock::time_point start) noexcept
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

// Test hook: SVMP_PDE_EXTENSION_FAIL_COMPONENT=c makes the solve of
// component c throw (exercises the failure reporting of distributed solves).
[[nodiscard]] bool injectedComponentFailure(std::size_t component)
{
  const char* text = environment::value("SVMP_PDE_EXTENSION_FAIL_COMPONENT");
  return text != nullptr && text[0] != '\0' &&
         std::string(text) == std::to_string(component);
}

// SVMP_PDE_EXTENSION_DUMP: rank 0 writes the canonical solution of the first
// calls of the process (see the header).
void dumpCanonicalSolution(const std::vector<VertexRecord>& vertices,
                           const std::vector<double>& solution,
                           const svmp::MeshComm& comm)
{
  const char* prefix = environment::value("SVMP_PDE_EXTENSION_DUMP");
  if (prefix == nullptr || prefix[0] == '\0') {
    return;
  }
  static std::atomic<std::uint64_t> calls{0u};
  const auto call = calls.fetch_add(1u);
  std::uint64_t limit = 2u;
  if (const char* text = environment::value("SVMP_PDE_EXTENSION_DUMP_CALLS");
      text != nullptr && text[0] != '\0') {
    limit = std::strtoull(text, nullptr, 10);
  }
  if (call >= limit || comm.rank() != 0) {
    return;
  }
  std::ofstream out(std::string(prefix) + "." + std::to_string(call) + ".bin",
                    std::ios::binary);
  const std::uint64_t n = vertices.size();
  out.write(reinterpret_cast<const char*>(&n), sizeof(n));
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    const std::int64_t gid = vertices[i].gid;
    out.write(reinterpret_cast<const char*>(&gid), sizeof(gid));
    out.write(reinterpret_cast<const char*>(&solution[i * 3u]),
              3u * sizeof(double));
  }
}

// The outcome of one component solve, as broadcast by its rank.
struct ComponentSolveHeader {
  std::int32_t failed{0};
  std::int32_t converged{0};
  std::int32_t has_factorization{0};
  std::int32_t reserved{0};
  double relative_residual{0.0};
  std::uint64_t message_bytes{0u};
  std::uint64_t solution_size{0u};
};

// Mirrors SVMP_FE_EIGEN_FACTOR_DIAGNOSTICS of the FE Eigen backend: while
// its diagnostics are requested every solve goes through the backend.
[[nodiscard]] bool backendFactorDiagnosticsRequested()
{
  const char* env = environment::value("SVMP_FE_EIGEN_FACTOR_DIAGNOSTICS");
  return env != nullptr && env[0] != '\0' && std::string(env) != "0";
}

#if defined(FE_HAS_EIGEN)
constexpr bool kFactorizationReuseAvailable = true;

using ColumnMajorMatrix =
    Eigen::SparseMatrix<svmp::FE::Real, Eigen::ColMajor,
                        svmp::FE::backends::EigenMatrix::StorageIndex>;

// A inactive-region factorization kept between calls.
class InactiveRegionFactorization {
public:
  virtual ~InactiveRegionFactorization() = default;
  // x = A^{-1} b with the stored factors; false if Eigen reports a failure.
  [[nodiscard]] virtual bool solveInto(const Eigen::VectorXd& b,
                                       Eigen::VectorXd& x) const = 0;
  // Footprint of the stored factors.
  [[nodiscard]] virtual std::size_t bytes() const noexcept = 0;
};

// The Eigen::SparseLU instantiation of the FE Eigen backend's direct solve
// (solve_direct in EigenLinearSolver.cpp).
class InactiveRegionLu final : public InactiveRegionFactorization,
                          public Eigen::SparseLU<ColumnMajorMatrix> {
public:
  [[nodiscard]] bool solveInto(const Eigen::VectorXd& b,
                               Eigen::VectorXd& x) const override
  {
    x = this->solve(b);
    return this->info() == Eigen::Success;
  }

  [[nodiscard]] std::size_t bytes() const noexcept override
  {
    const auto vector_bytes = [](const auto& vector) {
      using Element = typename std::decay_t<decltype(vector)>::Scalar;
      return static_cast<std::size_t>(vector.size()) * sizeof(Element);
    };
    std::size_t total = sizeof(*this);
    total += vector_bytes(m_glu.xsup) + vector_bytes(m_glu.supno) +
             vector_bytes(m_glu.lusup) + vector_bytes(m_glu.lsub) +
             vector_bytes(m_glu.xlusup) + vector_bytes(m_glu.xlsub) +
             vector_bytes(m_glu.ucol) + vector_bytes(m_glu.usub) +
             vector_bytes(m_glu.xusub) + vector_bytes(m_etree) +
             vector_bytes(m_perm_c.indices()) +
             vector_bytes(m_perm_r.indices());
    total += static_cast<std::size_t>(m_mat.data().allocatedSize()) *
                 (sizeof(svmp::FE::Real) + sizeof(StorageIndex)) +
             static_cast<std::size_t>(m_mat.outerSize() + 1) *
                 sizeof(StorageIndex) +
             (m_mat.isCompressed()
                  ? 0u
                  : static_cast<std::size_t>(m_mat.outerSize()) *
                        sizeof(StorageIndex));
    return total;
  }
};

// Opt-in LDLT^T factorization with AMD ordering of the symmetric operator
// (lower triangle).
class InactiveRegionLdlt final
    : public InactiveRegionFactorization,
      public Eigen::SimplicialLDLT<
          ColumnMajorMatrix, Eigen::Lower,
          Eigen::AMDOrdering<
              svmp::FE::backends::EigenMatrix::StorageIndex>> {
public:
  [[nodiscard]] bool solveInto(const Eigen::VectorXd& b,
                               Eigen::VectorXd& x) const override
  {
    x = this->solve(b);
    return this->info() == Eigen::Success;
  }

  [[nodiscard]] std::size_t bytes() const noexcept override
  {
    std::size_t total = sizeof(*this);
    total += static_cast<std::size_t>(m_matrix.data().allocatedSize()) *
                 (sizeof(svmp::FE::Real) + sizeof(StorageIndex)) +
             static_cast<std::size_t>(m_matrix.outerSize() + 1) *
                 sizeof(StorageIndex);
    total += static_cast<std::size_t>(m_diag.size()) * sizeof(svmp::FE::Real);
    total += static_cast<std::size_t>(m_P.indices().size() +
                                      m_Pinv.indices().size()) *
             sizeof(StorageIndex);
    total += static_cast<std::size_t>(m_parent.size() + m_nonZerosPerCol.size()) *
             sizeof(StorageIndex);
    return total;
  }
};

#if defined(FE_HAS_MUMPS) && FE_HAS_MUMPS && defined(MESH_HAS_MPI)
// Opt-in factorization distributed over every rank of the communicator
// (MUMPS LDL^T: positive definite for the harmonic operator, symmetric
// indefinite pivoting otherwise).  Collective: every rank holds the same
// assembled matrix, passes the lower triangle of its share of the rows and
// takes part in the factorization and in every solve.  Every rank receives
// the full solution.
class InactiveRegionMumps final : public InactiveRegionFactorization {
public:
  // `log`: this rank prints the factorization diagnostics (when requested).
  InactiveRegionMumps(const svmp::MeshComm& comm, PdeVelocityExtensionOperator op,
                 bool log)
      : log_(log), solver_(comm.native(),
                op == PdeVelocityExtensionOperator::Harmonic
                    ? svmp::FE::backends::MumpsDistributedSolver::Symmetry::
                          SymmetricPositiveDefinite
                    : svmp::FE::backends::MumpsDistributedSolver::Symmetry::
                          GeneralSymmetric)
  {
  }

  // Collective.  False on every rank if MUMPS reports a failure.
  [[nodiscard]] bool factorize(const svmp::FE::backends::EigenMatrix& matrix,
                               const svmp::MeshComm& comm,
                               const char* log_source)
  {
    const auto& A = matrix.eigen();
    using Matrix = std::decay_t<decltype(A)>;
    std::vector<svmp::FE::GlobalIndex> rows;
    std::vector<svmp::FE::GlobalIndex> cols;
    std::vector<svmp::FE::Real> values;
    const auto size = static_cast<Eigen::Index>(std::max(comm.size(), 1));
    const auto rank = static_cast<Eigen::Index>(comm.rank());
    for (Eigen::Index outer = 0; outer < A.outerSize(); ++outer) {
      for (typename Matrix::InnerIterator it(A, outer); it; ++it) {
        const auto row = static_cast<Eigen::Index>(it.row());
        const auto col = static_cast<Eigen::Index>(it.col());
        if (col > row || row % size != rank) {
          continue;
        }
        rows.push_back(static_cast<svmp::FE::GlobalIndex>(row));
        cols.push_back(static_cast<svmp::FE::GlobalIndex>(col));
        values.push_back(it.value());
      }
    }
    const bool ok = solver_.factorize(
        static_cast<svmp::FE::GlobalIndex>(A.rows()), rows, cols, values);
    // SVMP_PDE_EXTENSION_MUMPS_DIAGNOSTICS (or the level-set advection trace):
    // rank 0 logs every factorization.
    if (log_ &&
        (environmentFlag("SVMP_PDE_EXTENSION_MUMPS_DIAGNOSTICS") ||
         environmentFlag("SVMP_TRACE_LEVEL_SET_ADVECTION"))) {
      const auto& s = solver_.statistics();
      svmp::FE::LogRecord record(log_source, "factorization");
      record.diagnostic("pde_extension_mumps")
          .boolean("ok", ok)
          .value("ranks", comm.size())
          .value("n", s.n)
          .value("entries", s.entries)
          .value("factor_entries", s.factor_entries)
          .value("analyze_s", s.analyze_seconds)
          .value("factor_s", s.factor_seconds)
          .value("peak_mb_max_rank", s.peak_memory_mb_max_rank)
          .value("peak_mb_total", s.peak_memory_mb_total)
          .value("relaxation_percent", s.memory_relaxation_percent);
      if (!ok) {
        record.quoted("error", solver_.lastError());
      }
      svmp::FE::logRecord(record);
    }
    return ok;
  }

  [[nodiscard]] bool solveInto(const Eigen::VectorXd& b,
                               Eigen::VectorXd& x) const override
  {
    std::vector<svmp::FE::Real> solution;
    if (!solver_.solveReplicated(
            std::span<const svmp::FE::Real>(b.data(),
                                            static_cast<std::size_t>(b.size())),
            solution)) {
      return false;
    }
    x = Eigen::Map<const Eigen::VectorXd>(
        solution.data(), static_cast<Eigen::Index>(solution.size()));
    return true;
  }

  [[nodiscard]] std::size_t bytes() const noexcept override
  {
    return sizeof(*this) + solver_.localFactorBytes();
  }

private:
  bool log_{false};
  // Solving does not change the factors; MUMPS' C interface is not const.
  mutable svmp::FE::backends::MumpsDistributedSolver solver_;
};
#endif

// The factorization step of solve_direct (or the opt-in LDLT or MUMPS).
// Returns null if the factorization reports a failure (collectively for
// MUMPS).
[[nodiscard]] std::unique_ptr<InactiveRegionFactorization> factorizeInactiveRegion(
    const svmp::FE::backends::GenericMatrix& matrix,
    const PdeVelocityExtensionOptions& options,
    const svmp::MeshComm& comm)
{
  const auto kind = options.factorization;
  const auto op = options.op;
  const auto* A =
      dynamic_cast<const svmp::FE::backends::EigenMatrix*>(&matrix);
  if (A == nullptr) {
    throw std::runtime_error(
        "PDE velocity extension factorization requires an Eigen matrix");
  }
  if (kind == PdeVelocityExtensionFactorization::Mumps ||
      kind == PdeVelocityExtensionFactorization::MumpsSerial) {
#if defined(FE_HAS_MUMPS) && FE_HAS_MUMPS && defined(MESH_HAS_MPI)
    // MumpsSerial: this rank alone (MPI_COMM_SELF) factorizes the whole
    // replicated matrix.
    const svmp::MeshComm self = svmp::MeshComm::self();
    const auto& factor_comm =
        kind == PdeVelocityExtensionFactorization::Mumps ? comm : self;
    auto factorization =
        std::make_unique<InactiveRegionMumps>(factor_comm, op, comm.rank() == 0);
    if (!factorization->factorize(*A, factor_comm, options.factorization_log_source)) {
      return nullptr;
    }
    return factorization;
#else
    (void)op;
    (void)comm;
    throw std::runtime_error(
        "PDE velocity extension: the mumps factorization needs a build with "
        "FE_ENABLE_MUMPS=ON and MPI");
#endif
  }
  (void)op;
  (void)comm;
  const ColumnMajorMatrix Acol = A->eigen();
  if (kind == PdeVelocityExtensionFactorization::LdltAmd) {
    auto factorization = std::make_unique<InactiveRegionLdlt>();
    factorization->analyzePattern(Acol);
    factorization->factorize(Acol);
    if (factorization->info() != Eigen::Success) {
      return nullptr;
    }
    return factorization;
  }
  auto factorization = std::make_unique<InactiveRegionLu>();
  factorization->analyzePattern(Acol);
  factorization->factorize(Acol);
  if (factorization->info() != Eigen::Success) {
    return nullptr;
  }
  return factorization;
}

// The solve step of solve_direct with a stored factorization: the same
// residual metrics and the same convergence test (check_convergence).
// Returns false if Eigen reports a failure.
[[nodiscard]] bool solveWithFactorization(
    const InactiveRegionFactorization& factorization,
    const svmp::FE::backends::GenericMatrix& matrix,
    svmp::FE::backends::GenericVector& solution,
    const svmp::FE::backends::GenericVector& rhs,
    const svmp::FE::backends::SolverOptions& options,
    svmp::FE::backends::SolverReport& report)
{
  const auto* A =
      dynamic_cast<const svmp::FE::backends::EigenMatrix*>(&matrix);
  auto* x = dynamic_cast<svmp::FE::backends::EigenVector*>(&solution);
  const auto* b = dynamic_cast<const svmp::FE::backends::EigenVector*>(&rhs);
  if (A == nullptr || x == nullptr || b == nullptr) {
    throw std::runtime_error(
        "PDE velocity extension factorization requires Eigen objects");
  }
  report = svmp::FE::backends::SolverReport{};
  report.initial_residual_norm =
      (b->eigen() - A->eigen() * x->eigen()).norm();
  if (!factorization.solveInto(b->eigen(), x->eigen())) {
    return false;
  }
  report.final_residual_norm = (b->eigen() - A->eigen() * x->eigen()).norm();
  const svmp::FE::Real denominator =
      std::max<svmp::FE::Real>(report.initial_residual_norm, 1e-30);
  report.relative_residual = report.final_residual_norm / denominator;
  report.iterations = 1;
  const bool has_abs = options.abs_tol > 0.0;
  const bool has_rel = options.rel_tol > 0.0;
  report.converged =
      (!has_abs && !has_rel) ||
      (has_abs && report.final_residual_norm <= options.abs_tol) ||
      (has_rel && report.relative_residual <= options.rel_tol);
  report.message = "direct";
  return true;
}
#else
constexpr bool kFactorizationReuseAvailable = false;

class InactiveRegionFactorization {
public:
  [[nodiscard]] std::size_t bytes() const noexcept { return 0u; }
};

[[nodiscard]] std::unique_ptr<InactiveRegionFactorization> factorizeInactiveRegion(
    const svmp::FE::backends::GenericMatrix&,
    const PdeVelocityExtensionOptions&,
    const svmp::MeshComm&)
{
  return nullptr;
}

[[nodiscard]] bool solveWithFactorization(
    const InactiveRegionFactorization&,
    const svmp::FE::backends::GenericMatrix&,
    svmp::FE::backends::GenericVector&,
    const svmp::FE::backends::GenericVector&,
    const svmp::FE::backends::SolverOptions&,
    svmp::FE::backends::SolverReport&)
{
  return false;
}
#endif

[[nodiscard]] std::size_t rowsBytes(
    const std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow>&
        rows)
{
  std::size_t total = rows.capacity() * sizeof(rows.front());
  for (const auto& row : rows) {
    total += row.dependencies.capacity() * sizeof(row.dependencies.front());
  }
  return total;
}

} // namespace

// Cached gathered system, factorizations and rows of one key.
struct PdeVelocityExtensionCache::Entry {
  struct Component {
    svmp::FE::GlobalIndex unknowns{0};
    // Rank that holds the matrix and factorization and solves the component;
    // -1: every rank does.
    int owner{-1};
    // Components with the same unknowns (same wall masks) have the same
    // matrix; with MUMPS they share one matrix and factorization.
    std::shared_ptr<svmp::FE::backends::GenericMatrix> matrix;
    std::shared_ptr<InactiveRegionFactorization> factorization;
  };

  std::uint64_t key{0u};
  std::uint64_t epoch{0u};
  bool distributed_solves{false};
  LocalSignature signature;
  // Gathered system in canonical order (sorted cell and vertex IDs).  The
  // vertex values are replaced on every reuse.
  GatheredCells cells;
  std::vector<VertexRecord> vertices;
  std::unordered_map<std::int64_t, std::size_t> vertex_index;
  // Position in the vertex-record gather -> canonical vertex index.
  std::vector<std::size_t> gathered_to_sorted;
  std::array<Component, 3> components{};
  bool has_rows{false};
  std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow> rows;

  [[nodiscard]] std::size_t bytes() const
  {
    std::size_t total = sizeof(*this);
    total += signature.scalars.capacity() * sizeof(std::uint64_t) +
             signature.vertex_gids.capacity() * sizeof(svmp::gid_t) +
             signature.vertex_masks.capacity() +
             signature.cells.capacity() * sizeof(CellRecord) +
             signature.wide_cells.capacity() * sizeof(WideCellRecord) +
             signature.high_order_cells.capacity() *
                 sizeof(HighOrderCellRecord);
    total += cells.bytes() +
             vertices.capacity() * sizeof(VertexRecord) +
             gathered_to_sorted.capacity() * sizeof(std::size_t);
    // Hash map: buckets plus one node per entry.
    total += vertex_index.bucket_count() * sizeof(void*) +
             vertex_index.size() *
                 (sizeof(std::pair<const std::int64_t, std::size_t>) +
                  2u * sizeof(void*));
    for (std::size_t c = 0; c < components.size(); ++c) {
      const auto& component = components[c];
      // A matrix or factorization shared with an earlier component counts once.
      bool shared_matrix = false;
      bool shared_factorization = false;
      for (std::size_t p = 0; p < c; ++p) {
        shared_matrix = shared_matrix ||
                        (component.matrix && component.matrix == components[p].matrix);
        shared_factorization =
            shared_factorization ||
            (component.factorization &&
             component.factorization == components[p].factorization);
      }
#if defined(FE_HAS_EIGEN)
      if (const auto* matrix =
              shared_matrix
                  ? nullptr
                  : dynamic_cast<const svmp::FE::backends::EigenMatrix*>(
                        component.matrix.get())) {
        total += static_cast<std::size_t>(matrix->eigen().nonZeros()) *
                     (sizeof(svmp::FE::Real) +
                      sizeof(svmp::FE::backends::EigenMatrix::StorageIndex)) +
                 static_cast<std::size_t>(matrix->eigen().outerSize() + 1) *
                     sizeof(svmp::FE::backends::EigenMatrix::StorageIndex);
      }
#endif
      if (component.factorization && !shared_factorization) {
        total += component.factorization->bytes();
      }
    }
    total += rowsBytes(rows);
    return total;
  }
};

struct PdeVelocityExtensionCacheAccess {
  [[nodiscard]] static std::vector<
      std::unique_ptr<PdeVelocityExtensionCache::Entry>>&
  entries(PdeVelocityExtensionCache& cache) noexcept
  {
    return cache.entries_;
  }
  [[nodiscard]] static PdeVelocityExtensionCache::Statistics& statistics(
      PdeVelocityExtensionCache& cache) noexcept
  {
    return cache.statistics_;
  }
  static void setBytes(PdeVelocityExtensionCache& cache, std::size_t bytes)
  {
    cache.statistics_.bytes = bytes;
    cache.statistics_.peak_bytes =
        std::max(cache.statistics_.peak_bytes, bytes);
  }
};

namespace {

[[nodiscard]] std::size_t cacheCapacityFromEnvironment() noexcept
{
  const char* text = environment::value("SVMP_PDE_EXTENSION_CACHE_ENTRIES");
  if (text == nullptr || text[0] == '\0') {
    return 0u;
  }
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || value < 1) {
    return 0u;
  }
  return std::min<std::size_t>(static_cast<std::size_t>(value),
                               PdeVelocityExtensionCache::kMaxEntries);
}

} // namespace

PdeVelocityExtensionCache::PdeVelocityExtensionCache()
    : capacity_(cacheCapacityFromEnvironment())
{
}

PdeVelocityExtensionCache::PdeVelocityExtensionCache(std::size_t capacity)
    : capacity_(std::clamp<std::size_t>(capacity, 1u, kMaxEntries))
{
}

PdeVelocityExtensionCache::~PdeVelocityExtensionCache() = default;
PdeVelocityExtensionCache::PdeVelocityExtensionCache(
    PdeVelocityExtensionCache&&) noexcept = default;
PdeVelocityExtensionCache& PdeVelocityExtensionCache::operator=(
    PdeVelocityExtensionCache&&) noexcept = default;

void PdeVelocityExtensionCache::clear() noexcept
{
  entries_.clear();
  statistics_.bytes = 0u;
}

bool PdeVelocityExtensionCache::empty() const noexcept
{
  return entries_.empty();
}

std::size_t PdeVelocityExtensionCache::size() const noexcept
{
  return entries_.size();
}

std::size_t PdeVelocityExtensionCache::capacity(
    bool distributed_solves) const noexcept
{
  if (capacity_ != 0u) {
    return capacity_;
  }
  return std::max(distributed_solves ? kDefaultDistributedEntries : kDefaultEntries,
                  systems_per_call_);
}

const PdeVelocityExtensionCache::Statistics&
PdeVelocityExtensionCache::statistics() const noexcept
{
  return statistics_;
}

namespace {

// Clears the cache unless the call completes (fail-closed).
class CacheFailureGuard {
public:
  explicit CacheFailureGuard(PdeVelocityExtensionCache* cache) noexcept
      : cache_(cache)
  {
  }
  CacheFailureGuard(const CacheFailureGuard&) = delete;
  CacheFailureGuard& operator=(const CacheFailureGuard&) = delete;
  ~CacheFailureGuard()
  {
    if (cache_ != nullptr) {
      cache_->clear();
    }
  }
  void dismiss() noexcept { cache_ = nullptr; }

private:
  PdeVelocityExtensionCache* cache_;
};

} // namespace

std::string_view pdeVelocityExtensionOperatorName(
    PdeVelocityExtensionOperator op) noexcept
{
  switch (op) {
  case PdeVelocityExtensionOperator::LeastSquaresNormal:
    return "pde_normal";
  case PdeVelocityExtensionOperator::Harmonic:
    return "pde_harmonic";
  }
  return "unknown";
}

std::optional<PdeVelocityExtensionOperator>
pdeVelocityExtensionOperatorFromToken(std::string_view token)
{
  const auto normalized = normalizedMethodToken(token);
  if (normalized == "pdenormal" || normalized == "pdeleastsquaresnormal") {
    return PdeVelocityExtensionOperator::LeastSquaresNormal;
  }
  if (normalized == "pdeharmonic") {
    return PdeVelocityExtensionOperator::Harmonic;
  }
  return std::nullopt;
}

std::string_view pdeVelocityExtensionFactorizationName(
    PdeVelocityExtensionFactorization factorization) noexcept
{
  switch (factorization) {
  case PdeVelocityExtensionFactorization::LuColamd:
    return "lu_colamd";
  case PdeVelocityExtensionFactorization::LdltAmd:
    return "ldlt_amd";
  case PdeVelocityExtensionFactorization::Mumps:
    return "mumps";
  case PdeVelocityExtensionFactorization::MumpsSerial:
    return "mumps_serial";
  }
  return "unknown";
}

std::optional<PdeVelocityExtensionFactorization>
pdeVelocityExtensionFactorizationFromToken(std::string_view token)
{
  const auto normalized = normalizedMethodToken(token);
  if (normalized == "lu" || normalized == "lucolamd" ||
      normalized == "default") {
    return PdeVelocityExtensionFactorization::LuColamd;
  }
  if (normalized == "ldlt" || normalized == "ldltamd") {
    return PdeVelocityExtensionFactorization::LdltAmd;
  }
  if (normalized == "mumps" || normalized == "mumpsdistributed") {
    return PdeVelocityExtensionFactorization::Mumps;
  }
  if (normalized == "mumpsserial" || normalized == "mumpssequential") {
    return PdeVelocityExtensionFactorization::MumpsSerial;
  }
  return std::nullopt;
}

std::uint64_t communicatorCombinedRevision(std::uint64_t local_key,
                                          const svmp::MeshComm& comm)
{
  const auto keys = allGatherV(std::vector<std::uint64_t>{local_key}, comm);
  std::uint64_t hash = 1469598103934665603ull;
  for (const auto key : keys) {
    for (std::size_t byte = 0u; byte < sizeof(key); ++byte) {
      hash ^= (key >> (byte * 8u)) & 0xffu;
      hash *= 1099511628211ull;
    }
  }
  return hash == 0u ? 1u : hash;
}

namespace {

/// One solve of the extension in which a homogeneous wall holds component c
/// of an inactive vertex v only where held_walls[3 v + c] is set (a prescribed
/// wall always holds its components).
PdeVelocityExtensionReport extendVelocityByPdePass(
    const svmp::Mesh& mesh,
    const svmp::MeshComm& comm,
    std::span<const double> level_set,
    std::span<const double> source,
    std::size_t source_components,
    std::span<const std::uint8_t> known,
    std::size_t target_components,
    std::span<const BoundaryVelocityExtensionConstraint> walls,
    const PdeVelocityExtensionOptions& options,
    std::vector<double>& extended,
    std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow>* rows,
    PdeVelocityExtensionCache* cache,
    const PdeVelocityExtensionMeshRevisions& revisions,
    std::span<const std::uint8_t> held_walls)
{
  CacheFailureGuard cache_guard(cache);
  const auto call_start = std::chrono::steady_clock::now();
  const auto n_vertices = mesh.n_vertices();
  const int dim = mesh.dim();
  runLocalExtensionPhase(comm, [&] {
    if (dim != 2 && dim != 3) {
      throw std::invalid_argument(
          "PDE velocity extension requires a 2D or 3D mesh");
    }
    if (level_set.size() != n_vertices || known.size() != n_vertices ||
        source_components == 0u || target_components == 0u ||
        target_components > 3u ||
        source.size() / source_components < n_vertices) {
      throw std::invalid_argument(
          "PDE velocity extension received incompatible input sizes");
    }
    if (options.enforce_wall_impermeability && walls.empty()) {
      throw std::invalid_argument(
          "PDE velocity extension wall impermeability requires at least one "
          "strong wall mask (zero or prescribed velocity)");
    }
  });

  const auto copy_components = std::min(source_components, target_components);
  const auto& local_mesh = mesh.local_mesh();
  const auto& coords = mesh.X_ref();
  const auto vertex_gids = localVertexGids(mesh);
  const auto cell_gids = localCellGids(mesh);
  const auto n_cells = static_cast<std::size_t>(local_mesh.n_cells());

  // ---- extension domain --------------------------------------------------
  // Make the known set communicator-consistent: a vertex is known if any
  // rank marks it (a ghost may not see every cut cell of its star).
  std::vector<std::uint8_t> known_mask(known.begin(), known.end());
  unionVertexMask(mesh, comm, vertex_gids, known_mask);
  std::vector<std::uint8_t> domain(n_vertices, 0u);
  if (options.band_layers <= 0) {
    for (std::size_t v = 0; v < n_vertices; ++v) {
      domain[v] = known_mask[v] == 0u ? 1u : 0u;
    }
  } else {
    std::vector<std::uint8_t> reached(known_mask);
    for (int layer = 0; layer < options.band_layers; ++layer) {
      std::vector<std::uint8_t> next(reached);
      for (std::size_t c = 0; c < n_cells; ++c) {
        auto [cv, count] =
            local_mesh.cell_vertices_span(static_cast<svmp::index_t>(c));
        bool touches = false;
        for (std::size_t i = 0; i < count; ++i) {
          touches = touches || reached[static_cast<std::size_t>(cv[i])] != 0u;
        }
        if (!touches) {
          continue;
        }
        for (std::size_t i = 0; i < count; ++i) {
          next[static_cast<std::size_t>(cv[i])] = 1u;
        }
      }
      unionVertexMask(mesh, comm, vertex_gids, next);
      reached.swap(next);
    }
    for (std::size_t v = 0; v < n_vertices; ++v) {
      domain[v] = (reached[v] != 0u && known_mask[v] == 0u) ? 1u : 0u;
    }
  }

  // ---- wall component masks ------------------------------------------------
  // wall_mask: the component is fixed on a boundary; prescribed_mask: a wall with
  // a prescribed velocity fixes it to the source value (it wins over a
  // homogeneous wall at a shared vertex, where the source carries the strong
  // value its own constraints chose).
  std::array<std::vector<std::uint8_t>, 3> wall_mask{
      std::vector<std::uint8_t>(n_vertices, 0u),
      std::vector<std::uint8_t>(n_vertices, 0u),
      std::vector<std::uint8_t>(n_vertices, 0u)};
  std::array<std::vector<std::uint8_t>, 3> prescribed_mask;
  const bool prescribed_walls =
      options.enforce_wall_impermeability &&
      std::any_of(walls.begin(), walls.end(),
                  [](const auto& wall) { return wall.prescribed_velocity; });
  if (prescribed_walls) {
    for (auto& mask : prescribed_mask) {
      mask.assign(n_vertices, 0u);
    }
  }
  if (options.enforce_wall_impermeability) {
    runLocalExtensionPhase(comm, [&] {
      auto boundary_faces = svmp::DistributedTopology::global_boundary_faces(
          mesh, /*owned_only=*/false);
      if (boundary_faces.empty()) {
        boundary_faces = local_mesh.boundary_faces();
      }
      for (const auto& wall : walls) {
        if (wall.project_boundary_normal) {
          throw std::invalid_argument(
              "PDE velocity extension supports only axis-aligned strong "
              "wall component masks, not boundary-normal projection");
        }
        bool any = false;
        for (int d = 0; d < dim; ++d) {
          any = any || wall.constrained_components[static_cast<std::size_t>(d)];
        }
        if (!any) {
          throw std::invalid_argument(
              "PDE velocity extension received an empty wall component mask");
        }
      }
      for (const auto face : boundary_faces) {
        if (face < 0 || face >= local_mesh.n_faces()) {
          continue;
        }
        const auto label = local_mesh.boundary_label(face);
        const auto raw_normal = local_mesh.face_normal(face);
        const double norm = std::sqrt(raw_normal[0] * raw_normal[0] +
                                      raw_normal[1] * raw_normal[1] +
                                      raw_normal[2] * raw_normal[2]);
        for (const auto& wall : walls) {
          if (wall.boundary_label != svmp::INVALID_LABEL &&
              wall.boundary_label != label) {
            continue;
          }
          // A mask is impermeable only if it constrains the wall normal.
          if (norm > 0.0 && std::isfinite(norm)) {
            double unconstrained2 = 0.0;
            for (int d = 0; d < dim; ++d) {
              if (!wall.constrained_components[static_cast<std::size_t>(d)]) {
                const double nd = raw_normal[static_cast<std::size_t>(d)] / norm;
                unconstrained2 += nd * nd;
              }
            }
            if (unconstrained2 > 1.0e-20) {
              throw std::runtime_error(
                  "PDE velocity extension received a strong wall component "
                  "mask that does not constrain the wall-normal direction");
            }
          }
          auto [fv, count] = local_mesh.face_vertices_span(face);
          for (std::size_t i = 0; fv != nullptr && i < count; ++i) {
            if (fv[i] < 0 || static_cast<std::size_t>(fv[i]) >= n_vertices) {
              continue;
            }
            for (int d = 0; d < dim; ++d) {
              if (wall.constrained_components[static_cast<std::size_t>(d)]) {
                wall_mask[static_cast<std::size_t>(d)]
                         [static_cast<std::size_t>(fv[i])] = 1u;
                if (wall.prescribed_velocity) {
                  prescribed_mask[static_cast<std::size_t>(d)]
                                 [static_cast<std::size_t>(fv[i])] = 1u;
                }
              }
            }
          }
        }
      }
    });
    for (int d = 0; d < dim; ++d) {
      unionVertexMask(mesh, comm, vertex_gids,
                      wall_mask[static_cast<std::size_t>(d)]);
      if (prescribed_walls) {
        unionVertexMask(mesh, comm, vertex_gids,
                        prescribed_mask[static_cast<std::size_t>(d)]);
      }
    }
  }
  // True when a wall with a prescribed velocity fixes component c of v.
  const auto prescribed = [&](std::size_t c, std::size_t v) {
    return prescribed_walls && prescribed_mask[c][v] != 0u;
  };
  // On the inactive vertices, a homogeneous wall holds only the components the
  // inflow test selected.
  for (std::size_t c = 0; c < 3u; ++c) {
    for (std::size_t v = 0; v < n_vertices; ++v) {
      if (domain[v] != 0u && wall_mask[c][v] != 0u && !prescribed(c, v) && held_walls[3u * v + c] == 0u) {
        wall_mask[c][v] = 0u;
      }
    }
  }

  // ---- local records -------------------------------------------------------
  std::vector<CellRecord> local_cells;
  std::vector<WideCellRecord> local_wide_cells;
  std::vector<HighOrderCellRecord> local_high_order_cells;
  const svmp::FE::assembly::MeshAccess mesh_access(mesh);
  LagrangeCellMatrices lagrange_matrices;
  std::vector<VertexRecord> local_vertices;
  // Over the known vertices and the prescribed wall components of the inactive
  // vertices: the data of the extension.
  double max_known_speed = 0.0;
  double max_prescribed_wall_speed = 0.0;
  // Both loops build partition-local records before the first gather.
  runLocalExtensionPhase(comm, [&] {
    for (std::size_t c = 0; c < n_cells; ++c) {
      const auto cell = static_cast<svmp::index_t>(c);
      if (!mesh.is_owned_cell(cell)) {
        continue;
      }
      auto [cv, count] = local_mesh.cell_vertices_span(cell);
      if (cv == nullptr || count == 0u) {
        continue;
      }
      bool has_domain = false;
      bool inside = true;
      for (std::size_t i = 0; i < count; ++i) {
        const auto v = static_cast<std::size_t>(cv[i]);
        has_domain = has_domain || domain[v] != 0u;
        inside = inside && (domain[v] != 0u || known_mask[v] != 0u);
      }
      if (!has_domain || !inside) {
        continue;
      }
      const auto shape = local_mesh.cell_shape(cell);
      const bool simplex =
          shape.order == 1 &&
          ((dim == 2 && shape.family == svmp::CellFamily::Triangle &&
            count == 3u) ||
           (dim == 3 && shape.family == svmp::CellFamily::Tetra &&
            count == 4u));
      if (!simplex) {
        // Other first-order cells and the high-order Lagrange cells: the FE
        // Lagrange element of the cell type and geometry order, whose nodes are
        // the cell vertices.
        std::optional<svmp::FE::ElementType> type;
        if (shape.order >= 1) {
          try {
            const auto candidate = mesh_access.getCellType(
                static_cast<svmp::FE::GlobalIndex>(cell));
            if (svmp::FE::element_dimension(candidate) == dim &&
                count <= kMaxHighOrderCellVertices &&
                lagrange_matrices.supports(candidate, shape.order, count)) {
              type = candidate;
            }
          } catch (const std::exception&) {
            type.reset();
          }
        }
        if (!type.has_value()) {
          throw std::runtime_error(
              "PDE velocity extension requires Lagrange cells with at most 27 "
              "nodes in the inactive region; inactive cell " + std::to_string(cell_gids[c]) +
              " is a " + cellFamilyName(shape.family) + " cell with " +
              std::to_string(count) + " vertices (order " + std::to_string(shape.order) + ").");
        }
        std::array<std::array<double, 3>, kMaxHighOrderCellVertices> x{};
        std::array<double, kMaxHighOrderCellVertices> phi{};
        for (std::size_t i = 0; i < count; ++i) {
          const auto v = static_cast<std::size_t>(cv[i]);
          for (int d = 0; d < dim; ++d) {
            x[i][static_cast<std::size_t>(d)] = static_cast<double>(
                coords[v * static_cast<std::size_t>(dim) +
                       static_cast<std::size_t>(d)]);
          }
          phi[i] = level_set[v];
          if (options.op != PdeVelocityExtensionOperator::Harmonic &&
              !std::isfinite(phi[i])) {
            throw std::runtime_error(
                "PDE velocity extension found a non-finite level set");
          }
        }
        const auto fill = [&](auto& record) {
          record.cell_gid = static_cast<std::int64_t>(cell_gids[c]);
          record.count = static_cast<std::int64_t>(count);
          for (std::size_t i = 0; i < count; ++i) {
            record.vertex_gid[i] = static_cast<std::int64_t>(
                vertex_gids[static_cast<std::size_t>(cv[i])]);
          }
          constexpr std::size_t n = std::tuple_size_v<
              std::remove_reference_t<decltype(record.vertex_gid)>>;
          if (!lagrange_matrices.compute<n>(
                  *type, shape.order, dim,
                  std::span<const std::array<double, 3>>(x.data(), count),
                  std::span<const double>(phi.data(), count), options.op,
                  record.matrix)) {
            throw std::runtime_error(
                "PDE velocity extension found a degenerate cell");
          }
        };
        if (count <= 4u) {
          CellRecord record;
          fill(record);
          local_cells.push_back(record);
        } else if (count <= kMaxCellVertices) {
          WideCellRecord record;
          fill(record);
          local_wide_cells.push_back(record);
        } else {
          local_high_order_cells.emplace_back();
          fill(local_high_order_cells.back());
        }
        continue;
      }
      std::array<std::array<double, 3>, 4> x{};
      for (std::size_t i = 0; i < count; ++i) {
        const auto v = static_cast<std::size_t>(cv[i]);
        for (int d = 0; d < dim; ++d) {
          x[i][static_cast<std::size_t>(d)] = static_cast<double>(
              coords[v * static_cast<std::size_t>(dim) +
                     static_cast<std::size_t>(d)]);
        }
      }
      std::array<std::array<double, 3>, 4> grad{};
      double measure = 0.0;
      if (!simplexGradients(x, dim, grad, measure)) {
        throw std::runtime_error(
            "PDE velocity extension found a degenerate cell");
      }
      CellRecord record;
      record.cell_gid = static_cast<std::int64_t>(cell_gids[c]);
      record.count = static_cast<std::int64_t>(count);
      for (std::size_t i = 0; i < count; ++i) {
        record.vertex_gid[i] = static_cast<std::int64_t>(
            vertex_gids[static_cast<std::size_t>(cv[i])]);
      }
      if (options.op == PdeVelocityExtensionOperator::Harmonic) {
        for (std::size_t i = 0; i < count; ++i) {
          for (std::size_t j = 0; j < count; ++j) {
            double dot = 0.0;
            for (int d = 0; d < dim; ++d) {
              dot += grad[i][static_cast<std::size_t>(d)] *
                     grad[j][static_cast<std::size_t>(d)];
            }
            record.matrix[i * count + j] = measure * dot;
          }
        }
      } else {
        std::array<double, 3> gphi{0.0, 0.0, 0.0};
        for (std::size_t i = 0; i < count; ++i) {
          const double value = level_set[static_cast<std::size_t>(cv[i])];
          if (!std::isfinite(value)) {
            throw std::runtime_error(
                "PDE velocity extension found a non-finite level set");
          }
          for (int d = 0; d < dim; ++d) {
            gphi[static_cast<std::size_t>(d)] +=
                value * grad[i][static_cast<std::size_t>(d)];
          }
        }
        const double gnorm = std::sqrt(gphi[0] * gphi[0] + gphi[1] * gphi[1] +
                                       gphi[2] * gphi[2]);
        if (!(gnorm > 0.0) || !std::isfinite(gnorm)) {
          throw std::runtime_error(
              "PDE least-squares normal extension found a inactive cell with a zero "
              "level-set gradient; the normal is undefined");
        }
        std::array<double, 4> ndg{0.0, 0.0, 0.0, 0.0};
        for (std::size_t i = 0; i < count; ++i) {
          for (int d = 0; d < dim; ++d) {
            ndg[i] += gphi[static_cast<std::size_t>(d)] / gnorm *
                      grad[i][static_cast<std::size_t>(d)];
          }
        }
        for (std::size_t i = 0; i < count; ++i) {
          for (std::size_t j = 0; j < count; ++j) {
            record.matrix[i * count + j] = measure * ndg[i] * ndg[j];
          }
        }
      }
      local_cells.push_back(record);
    }
    for (std::size_t v = 0; v < n_vertices; ++v) {
      if (known_mask[v] != 0u) {
        double speed2 = 0.0;
        for (std::size_t c = 0; c < copy_components; ++c) {
          const double value = source[v * source_components + c];
          speed2 += value * value;
        }
        max_known_speed = std::max(max_known_speed, std::sqrt(speed2));
      } else if (prescribed_walls && domain[v] != 0u) {
        double speed2 = 0.0;
        for (std::size_t c = 0; c < copy_components; ++c) {
          const double value = source[v * source_components + c];
          if (!prescribed(c, v)) {
            continue;
          }
          if (!std::isfinite(value)) {
            throw std::runtime_error(
                "PDE velocity extension found a non-finite prescribed wall "
                "velocity");
          }
          speed2 += value * value;
        }
        max_prescribed_wall_speed =
            std::max(max_prescribed_wall_speed, std::sqrt(speed2));
      }
      if ((known_mask[v] == 0u && domain[v] == 0u) || !ownsVertex(mesh, comm, v)) {
        continue;
      }
      VertexRecord record;
      record.gid = static_cast<std::int64_t>(vertex_gids[v]);
      record.flags = static_cast<std::uint8_t>(
          (known_mask[v] != 0u ? kKnownFlag : 0u) |
          (domain[v] != 0u ? kExtensionFlag : 0u));
      for (std::size_t c = 0; c < 3u; ++c) {
        record.wall[c] = prescribed(c, v) ? kPrescribedWall : wall_mask[c][v];
        if (c < copy_components) {
          const double value = source[v * source_components + c];
          if (known_mask[v] != 0u && !std::isfinite(value)) {
            throw std::runtime_error(
                "PDE velocity extension found a non-finite known velocity");
          }
          record.value[c] = std::isfinite(value) ? value : 0.0;
        }
      }
      local_vertices.push_back(record);
    }
  });
  max_known_speed = globalMax(max_known_speed, comm);
  if (prescribed_walls) {
    max_prescribed_wall_speed = globalMax(max_prescribed_wall_speed, comm);
    max_known_speed = std::max(max_known_speed, max_prescribed_wall_speed);
  }

  // ---- reuse of the cached systems -------------------------------------------
  // The key is this rank's exact contribution plus the mesh revisions; every
  // vote is gathered so that all ranks take the same decision.
  const bool store_factorization = cache != nullptr &&
                                   kFactorizationReuseAvailable &&
                                   !backendFactorDiagnosticsRequested();
  LocalSignature signature;
  PdeVelocityExtensionCache::Entry* cached = nullptr;
  std::uint64_t cache_key = 0u;
  std::uint64_t cache_epoch = 0u;
  if (cache != nullptr) {
    auto& entries = PdeVelocityExtensionCacheAccess::entries(*cache);
    signature.scalars = {
        kCacheSignatureVersion,
        static_cast<std::uint64_t>(options.op),
        static_cast<std::uint64_t>(options.factorization),
        static_cast<std::uint64_t>(static_cast<std::int64_t>(
            options.band_layers)),
        options.enforce_wall_impermeability ? 1u : 0u,
        static_cast<std::uint64_t>(source_components),
        static_cast<std::uint64_t>(target_components),
        static_cast<std::uint64_t>(dim),
        static_cast<std::uint64_t>(n_vertices),
        static_cast<std::uint64_t>(n_cells),
        static_cast<std::uint64_t>(comm.size()),
        static_cast<std::uint64_t>(comm.rank()),
        revisions.geometry,
        revisions.topology,
        revisions.ownership,
        revisions.numbering};
    signature.vertex_gids = vertex_gids;
    signature.vertex_masks.resize(n_vertices, 0u);
    for (std::size_t v = 0; v < n_vertices; ++v) {
      std::uint8_t bits = 0u;
      bits |= ownsVertex(mesh, comm, v) ? kOwnedVertexBit : 0u;
      bits |= known_mask[v] != 0u ? kKnownVertexBit : 0u;
      bits |= domain[v] != 0u ? kDomainVertexBit : 0u;
      for (std::size_t c = 0; c < 3u; ++c) {
        bits |= wall_mask[c][v] != 0u
                    ? static_cast<std::uint8_t>(kWallVertexBit << c)
                    : 0u;
      }
      signature.vertex_masks[v] = bits;
    }
    if (prescribed_walls) {
      signature.prescribed_wall_masks.resize(n_vertices, 0u);
      for (std::size_t v = 0; v < n_vertices; ++v) {
        for (std::size_t c = 0; c < 3u; ++c) {
          signature.prescribed_wall_masks[v] |=
              prescribed(c, v) ? static_cast<std::uint8_t>(kWallVertexBit << c)
                               : 0u;
        }
      }
    }
    signature.cells = local_cells;
    signature.wide_cells = local_wide_cells;
    signature.high_order_cells = local_high_order_cells;

    static_assert(ReuseVote::kSlots >= PdeVelocityExtensionCache::kMaxEntries);
    ReuseVote vote;
    vote.local_hash = signatureHash(signature);
    vote.entry_count = std::min<std::size_t>(entries.size(), ReuseVote::kSlots);
    for (std::size_t slot = 0; slot < vote.entry_count; ++slot) {
      const auto& candidate = *entries[slot];
      vote.keys[slot] = candidate.key;
      vote.epochs[slot] = candidate.epoch;
      vote.match[slot] =
          store_factorization && sameContent(candidate.signature, signature)
              ? 1u
              : 0u;
    }
    const auto votes = allGatherV(std::vector<ReuseVote>{vote}, comm);
    // Communicator key: the local content hashes in rank order.
    std::uint64_t key = 1469598103934665603ull;
    for (const auto& rank_vote : votes) {
      for (std::size_t byte = 0u; byte < sizeof(rank_vote.local_hash); ++byte) {
        key ^= (rank_vote.local_hash >> (byte * 8u)) & 0xffu;
        key *= 1099511628211ull;
      }
    }
    cache_key = key == 0u ? 1u : key;
    std::uint64_t max_epoch = 0u;
    for (const auto& rank_vote : votes) {
      for (std::size_t slot = 0; slot < rank_vote.entry_count; ++slot) {
        max_epoch = std::max(max_epoch, rank_vote.epochs[slot]);
      }
    }
    cache_epoch = max_epoch + 1u;
    // The most recently used entry (in rank 0's order) that every rank holds
    // and whose content matches this call's on every rank.
    std::uint64_t reuse_epoch = 0u;
    if (!votes.empty()) {
      const auto& first = votes.front();
      for (std::size_t slot = 0; slot < first.entry_count && reuse_epoch == 0u;
           ++slot) {
        const auto candidate = first.epochs[slot];
        bool everywhere = candidate != 0u;
        for (const auto& rank_vote : votes) {
          bool matched = false;
          for (std::size_t other = 0; other < rank_vote.entry_count; ++other) {
            if (rank_vote.epochs[other] == candidate) {
              matched = rank_vote.match[other] != 0u &&
                        rank_vote.keys[other] == cache_key;
              break;
            }
          }
          everywhere = everywhere && matched;
        }
        if (everywhere) {
          reuse_epoch = candidate;
        }
      }
    }
    auto& statistics = PdeVelocityExtensionCacheAccess::statistics(*cache);
    const auto reused_entry =
        std::find_if(entries.begin(), entries.end(), [&](const auto& item) {
          return reuse_epoch != 0u && item->epoch == reuse_epoch;
        });
    if (reused_entry != entries.end()) {
      // Most recently used first.
      std::rotate(entries.begin(), reused_entry, reused_entry + 1);
      cached = entries.front().get();
      ++statistics.hits;
    } else {
      // Refactor.  Evict the least recently used entries first so that the
      // entry built below keeps the footprint within the capacity.
      const auto capacity = cache->capacity(distributedFactorizations(
          distributedComponentSolves(store_factorization, comm,
                                     options.factorization),
          comm, options.factorization));
      while (!entries.empty() && entries.size() >= capacity) {
        entries.pop_back();
      }
      ++statistics.misses;
    }
  }
  const bool reuse = cached != nullptr;

  // ---- replicated global system -------------------------------------------
  GatheredCells gathered_cells;
  std::vector<VertexRecord> vertices;
  std::unordered_map<std::int64_t, std::size_t> gathered_vertex_index;
  std::vector<std::size_t> gathered_to_sorted;
  if (reuse) {
    // Same structure: only the vertex values are gathered, in the order of
    // the cached record gather.
    std::vector<std::array<double, 3>> local_values;
    local_values.reserve(local_vertices.size());
    for (const auto& record : local_vertices) {
      local_values.push_back(record.value);
    }
    const auto values = allGatherV(local_values, comm);
    if (values.size() != cached->gathered_to_sorted.size()) {
      throw std::runtime_error(
          "PDE velocity extension cache found a changed vertex record layout");
    }
    vertices = cached->vertices;
    for (std::size_t g = 0; g < values.size(); ++g) {
      vertices[cached->gathered_to_sorted[g]].value = values[g];
    }
  } else {
    auto& cells = gathered_cells;
    auto& vertex_index = gathered_vertex_index;
    cells.narrow = allGatherV(local_cells, comm);
    cells.wide = allGatherV(local_wide_cells, comm);
    cells.high_order = allGatherV(local_high_order_cells, comm);
    vertices = allGatherV(local_vertices, comm);
    std::vector<std::int64_t> gathered_gids;
    if (store_factorization) {
      gathered_gids.reserve(vertices.size());
      for (const auto& vertex : vertices) {
        gathered_gids.push_back(vertex.gid);
      }
    }
    std::sort(cells.narrow.begin(), cells.narrow.end(),
              [](const CellRecord& a, const CellRecord& b) {
                return a.cell_gid < b.cell_gid;
              });
    std::sort(cells.wide.begin(), cells.wide.end(),
              [](const WideCellRecord& a, const WideCellRecord& b) {
                return a.cell_gid < b.cell_gid;
              });
    std::sort(cells.high_order.begin(), cells.high_order.end(),
              [](const HighOrderCellRecord& a, const HighOrderCellRecord& b) {
                return a.cell_gid < b.cell_gid;
              });
    std::sort(vertices.begin(), vertices.end(),
              [](const VertexRecord& a, const VertexRecord& b) {
                return a.gid < b.gid;
              });
    vertex_index.reserve(vertices.size());
    for (std::size_t i = 0; i < vertices.size(); ++i) {
      if (!vertex_index.emplace(vertices[i].gid, i).second) {
        throw std::runtime_error(
            "PDE velocity extension gathered duplicate vertex records");
      }
    }
    const auto index_vertices = [&](const auto& records, auto& indices) {
      for (const auto& cell : records) {
        for (std::int64_t i = 0; i < cell.count; ++i) {
          if (vertex_index.find(cell.vertex_gid[static_cast<std::size_t>(i)]) ==
              vertex_index.end()) {
            throw std::runtime_error(
                "PDE velocity extension found a cell vertex without an owned "
                "vertex record");
          }
        }
      }
      indices.resize(records.size());
      for (std::size_t k = 0; k < records.size(); ++k) {
        for (std::int64_t i = 0; i < records[k].count; ++i) {
          const auto a = static_cast<std::size_t>(i);
          indices[k][a] = vertex_index.at(records[k].vertex_gid[a]);
        }
      }
    };
    index_vertices(cells.narrow, cells.narrow_vertices);
    index_vertices(cells.wide, cells.wide_vertices);
    index_vertices(cells.high_order, cells.high_order_vertices);
    gathered_to_sorted.reserve(gathered_gids.size());
    for (const auto gid : gathered_gids) {
      gathered_to_sorted.push_back(vertex_index.at(gid));
    }
  }
  // The cells and the canonical index of every cell vertex.
  const auto& cells = reuse ? cached->cells : gathered_cells;
  const auto& vertex_index =
      reuse ? cached->vertex_index : gathered_vertex_index;

  PdeVelocityExtensionReport report;
  report.reused_factorization = reuse;
  report.extension_cells = cells.size();
  for (const auto& vertex : vertices) {
    report.known_vertices += (vertex.flags & kKnownFlag) != 0u ? 1u : 0u;
    report.extension_vertices +=
        (vertex.flags & kExtensionFlag) != 0u ? 1u : 0u;
  }
  report.max_known_speed = max_known_speed;
  report.max_prescribed_wall_speed = max_prescribed_wall_speed;

  // solution[i * 3 + c] for gathered vertex i.
  std::vector<double> solution(vertices.size() * 3u, 0.0);
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    if ((vertices[i].flags & kKnownFlag) != 0u) {
      for (std::size_t c = 0; c < 3u; ++c) {
        solution[i * 3u + c] = vertices[i].value[c];
      }
    }
  }

  const auto factory = svmp::FE::backends::BackendFactory::create(
      svmp::FE::backends::BackendKind::Eigen);
  if (!factory) {
    throw std::runtime_error(
        "PDE velocity extension requires the FE Eigen backend");
  }
  svmp::FE::backends::SolverOptions solver_options;
  solver_options.method = svmp::FE::backends::SolverMethod::Direct;
  solver_options.rel_tol = 1.0e-10;

  // Systems built by this call, kept by the cache.
  std::array<PdeVelocityExtensionCache::Entry::Component, 3> built{};
  bool built_complete = store_factorization && !reuse;

  // Unknown numbering of every component (inactive vertices that are not
  // wall-fixed, in canonical vertex order).
  std::array<std::vector<svmp::FE::GlobalIndex>, 3> unknowns_by_component;
  std::array<svmp::FE::GlobalIndex, 3> n_unknowns{0, 0, 0};
  for (std::size_t component = 0; component < copy_components; ++component) {
    auto& unknown = unknowns_by_component[component];
    unknown.assign(vertices.size(), -1);
    svmp::FE::GlobalIndex n_unknown = 0;
    for (std::size_t i = 0; i < vertices.size(); ++i) {
      if ((vertices[i].flags & kExtensionFlag) == 0u) {
        continue;
      }
      if (vertices[i].wall[component] != 0u) {
        ++report.wall_fixed[component];
        solution[i * 3u + component] =
            vertices[i].wall[component] == kPrescribedWall
                ? vertices[i].value[component]
                : 0.0;
        continue;
      }
      unknown[i] = n_unknown++;
    }
    report.unknowns[component] = static_cast<std::size_t>(n_unknown);
    n_unknowns[component] = n_unknown;
  }

  // With MUMPS, a component whose unknowns are those of an earlier component
  // (same wall masks) has the same matrix, so it solves with that
  // component's matrix and factorization of this call: one collective
  // factorization instead of one per component.  The decision uses the
  // replicated system only, so every rank takes it alike.  The other
  // factorizations keep one system per component.
  std::array<int, 3> same_system_as{-1, -1, -1};
  std::array<bool, 3> shared_later{false, false, false};
  std::array<PdeVelocityExtensionCache::Entry::Component, 3> call_systems{};
  if (options.factorization == PdeVelocityExtensionFactorization::Mumps &&
      !reuse) {
    for (std::size_t c = 1; c < copy_components; ++c) {
      for (std::size_t p = 0; p < c; ++p) {
        if (same_system_as[p] < 0 && n_unknowns[c] > 0 &&
            n_unknowns[p] == n_unknowns[c] &&
            unknowns_by_component[p] == unknowns_by_component[c]) {
          same_system_as[c] = static_cast<int>(p);
          shared_later[p] = true;
          break;
        }
      }
    }
  }

  // The solve of one component: its matrix (assembled or cached), the
  // Dirichlet right-hand side, the factorization (new or cached) and the
  // residual.  Components are independent; a component reads only the known
  // and wall-fixed values of `solution`.
  struct ComponentSolve {
    std::vector<double> x;
    double relative_residual{0.0};
    bool converged{false};
    PdeVelocityExtensionCache::Entry::Component stored{};
  };
  const auto solve_component = [&](std::size_t component) -> ComponentSolve {
    const auto& unknown = unknowns_by_component[component];
    const auto n_unknown = n_unknowns[component];
    if (injectedComponentFailure(component)) {
      throw std::runtime_error(
          "PDE velocity extension: injected failure of component " +
          std::to_string(component) + " (SVMP_PDE_EXTENSION_FAIL_COMPONENT)");
    }
    ComponentSolve out;
    std::shared_ptr<svmp::FE::backends::GenericMatrix> assembled;
    const InactiveRegionFactorization* factorization = nullptr;
    // Factorization of an identical component of this call (MUMPS only).
    std::shared_ptr<InactiveRegionFactorization> shared_factorization;
    const int same_as = same_system_as[component];
    if (reuse) {
      const auto& stored = cached->components[component];
      if (stored.unknowns != n_unknown || !stored.matrix ||
          !stored.factorization) {
        throw std::runtime_error(
            "PDE velocity extension cache lost a component system");
      }
      factorization = stored.factorization.get();
    } else if (same_as >= 0 &&
               call_systems[static_cast<std::size_t>(same_as)].matrix &&
               call_systems[static_cast<std::size_t>(same_as)].factorization) {
      const auto& system = call_systems[static_cast<std::size_t>(same_as)];
      assembled = system.matrix;
      shared_factorization = system.factorization;
      factorization = shared_factorization.get();
      ++report.shared_factorizations;
    } else {
      svmp::FE::sparsity::SparsityPattern pattern(n_unknown, n_unknown);
      cells.forEach([&](const auto& cell, const auto& cell_vertices) {
        const auto count = static_cast<std::size_t>(cell.count);
        for (std::size_t a = 0; a < count; ++a) {
          const auto ia = unknown[cell_vertices[a]];
          if (ia < 0) {
            continue;
          }
          for (std::size_t b = 0; b < count; ++b) {
            const auto ib = unknown[cell_vertices[b]];
            if (ib >= 0) {
              pattern.addEntry(ia, ib);
            }
          }
        }
      });
      for (svmp::FE::GlobalIndex i = 0; i < n_unknown; ++i) {
        pattern.addEntry(i, i);
      }
      pattern.finalize();

      assembled = factory->createMatrix(pattern);
      if (!assembled) {
        throw std::runtime_error(
            "PDE velocity extension could not create backend objects");
      }
      assembled->zero();
      {
        auto view = assembled->createAssemblyView();
        view->beginAssemblyPhase();
        cells.forEach([&](const auto& cell, const auto& cell_vertices) {
          constexpr std::size_t n_max = std::tuple_size_v<
              std::remove_reference_t<decltype(cell.vertex_gid)>>;
          const auto count = static_cast<std::size_t>(cell.count);
          std::array<svmp::FE::GlobalIndex, n_max> dofs{};
          std::array<std::size_t, n_max> local{};
          std::size_t n_local = 0u;
          for (std::size_t a = 0; a < count; ++a) {
            const auto ia = unknown[cell_vertices[a]];
            if (ia >= 0) {
              dofs[n_local] = ia;
              local[n_local] = a;
              ++n_local;
            }
          }
          if (n_local == 0u) {
            return;
          }
          std::array<double, n_max * n_max> block{};
          for (std::size_t p = 0; p < n_local; ++p) {
            for (std::size_t q = 0; q < n_local; ++q) {
              block[p * n_local + q] = cell.matrix[local[p] * count + local[q]];
            }
          }
          view->addMatrixEntries(
              std::span<const svmp::FE::GlobalIndex>(dofs.data(), n_local),
              std::span<const double>(block.data(), n_local * n_local),
              svmp::FE::assembly::AddMode::Add);
        });
        view->endAssemblyPhase();
        view->finalizeAssembly();
      }
      assembled->finalizeAssembly();
    }
    const auto& A = reuse ? *cached->components[component].matrix : *assembled;

    auto b = factory->createVector(n_unknown);
    auto x = factory->createVector(n_unknown);
    if (!b || !x) {
      throw std::runtime_error(
          "PDE velocity extension could not create backend objects");
    }
    b->zero();
    x->zero();
    // Dirichlet data of the known and wall-fixed vertices, accumulated in the
    // canonical cell order.
    std::vector<double> rhs(static_cast<std::size_t>(n_unknown), 0.0);
    cells.forEach([&](const auto& cell, const auto& cell_vertices) {
      const auto count = static_cast<std::size_t>(cell.count);
      for (std::size_t a = 0; a < count; ++a) {
        const auto ia = unknown[cell_vertices[a]];
        if (ia < 0) {
          continue;
        }
        for (std::size_t bb = 0; bb < count; ++bb) {
          const auto j = cell_vertices[bb];
          if (unknown[j] < 0) {
            rhs[static_cast<std::size_t>(ia)] -=
                cell.matrix[a * count + bb] * solution[j * 3u + component];
          }
        }
      }
    });
    {
      auto span = b->localSpan();
      std::copy(rhs.begin(), rhs.end(), span.begin());
    }

    svmp::FE::backends::SolverReport solve_report;
    std::unique_ptr<InactiveRegionFactorization> new_factorization;
    try {
      bool solved = false;
      if (factorization != nullptr) {
        solved = solveWithFactorization(*factorization, A, *x, *b,
                                        solver_options, solve_report);
        if (!solved) {
          shared_factorization.reset();
        }
      } else if (store_factorization ||
                 options.factorization !=
                     PdeVelocityExtensionFactorization::LuColamd) {
        new_factorization =
            factorizeInactiveRegion(A, options, comm);
        solved = new_factorization != nullptr &&
                 solveWithFactorization(*new_factorization, A, *x, *b,
                                        solver_options, solve_report);
        if (!solved) {
          new_factorization.reset();
        }
      }
      if (!solved) {
        // The backend's direct solve (with its failure diagnostics).
        x->zero();
        auto solver = factory->createLinearSolver(solver_options);
        solve_report = solver->solve(A, *x, *b);
      }
    } catch (const std::exception& error) {
      throw std::runtime_error(
          std::string("PDE velocity extension (") +
          std::string(pdeVelocityExtensionOperatorName(options.op)) +
          ") could not solve its inactive-region system; the operator is "
          "singular for this level set and known set: " + error.what());
    }
    auto r = factory->createVector(n_unknown);
    A.mult(*x, *r);
    double residual2 = 0.0;
    double rhs2 = 0.0;
    {
      const auto ax = r->localSpan();
      for (std::size_t i = 0; i < rhs.size(); ++i) {
        const double diff = rhs[i] - ax[i];
        residual2 += diff * diff;
        rhs2 += rhs[i] * rhs[i];
      }
    }
    out.relative_residual =
        rhs2 > 0.0 ? std::sqrt(residual2 / rhs2) : std::sqrt(residual2);
    out.converged = solve_report.converged;
    const auto xs = x->localSpan();
    out.x.assign(xs.begin(), xs.end());
    std::shared_ptr<InactiveRegionFactorization> kept =
        new_factorization
            ? std::shared_ptr<InactiveRegionFactorization>(std::move(new_factorization))
            : std::move(shared_factorization);
    if (kept && shared_later[component]) {
      call_systems[component].unknowns = n_unknown;
      call_systems[component].matrix = assembled;
      call_systems[component].factorization = kept;
    }
    if (store_factorization && kept) {
      out.stored.unknowns = n_unknown;
      out.stored.matrix = std::move(assembled);
      out.stored.factorization = std::move(kept);
    }
    return out;
  };

  // Checks one component's result and gathers it, in component order.
  const auto accept_component = [&](std::size_t component,
                                    ComponentSolve& result,
                                    bool has_factorization,
                                    int owner) {
    const double relative_residual = result.relative_residual;
    report.max_relative_residual =
        std::max(report.max_relative_residual, relative_residual);
    if (!result.converged || !std::isfinite(relative_residual) ||
        relative_residual > 1.0e-8) {
      throw std::runtime_error(
          std::string("PDE velocity extension (") +
          std::string(pdeVelocityExtensionOperatorName(options.op)) +
          ") failed its inactive-region solve (relative residual " +
          std::to_string(relative_residual) + ")");
    }
    const auto& unknown = unknowns_by_component[component];
    if (result.x.size() != static_cast<std::size_t>(n_unknowns[component])) {
      throw std::runtime_error(
          "PDE velocity extension received a component solution of the wrong "
          "size");
    }
    for (std::size_t i = 0; i < vertices.size(); ++i) {
      if (unknown[i] >= 0) {
        solution[i * 3u + component] =
            result.x[static_cast<std::size_t>(unknown[i])];
      }
    }
    if (built_complete) {
      if (has_factorization) {
        built[component] = std::move(result.stored);
        built[component].unknowns = n_unknowns[component];
        built[component].owner = owner;
      } else {
        built_complete = false;
      }
    }
  };

  const bool distributed_solves =
      reuse ? cached->distributed_solves
            : distributedComponentSolves(store_factorization, comm,
                                         options.factorization);
  report.distributed_solves = distributed_solves;
  if (!distributed_solves) {
    for (std::size_t component = 0; component < copy_components; ++component) {
      if (n_unknowns[component] == 0) {
        continue;
      }
      const auto solve_start = std::chrono::steady_clock::now();
      auto result = solve_component(component);
      report.component_solve_seconds += secondsSince(solve_start);
      const bool has_factorization = result.stored.factorization != nullptr;
      accept_component(component, result, has_factorization, -1);
    }
  } else {
    // Each component is factorized and solved by one rank; every rank first
    // solves its own components, then the results are broadcast, so the
    // components run concurrently.  A failure is broadcast too and raised on
    // every rank in component order.
    std::array<int, 3> owner{-1, -1, -1};
    for (std::size_t component = 0; component < copy_components; ++component) {
      owner[component] = reuse ? cached->components[component].owner
                               : componentSolveRank(component);
      if (n_unknowns[component] > 0 &&
          (owner[component] < 0 || owner[component] >= comm.size())) {
        throw std::runtime_error(
            "PDE velocity extension found an invalid component solve rank");
      }
    }
    std::array<ComponentSolve, 3> results{};
    std::array<ComponentSolveHeader, 3> headers{};
    std::array<std::string, 3> messages{};
    for (std::size_t component = 0; component < copy_components; ++component) {
      if (n_unknowns[component] == 0 || owner[component] != comm.rank()) {
        continue;
      }
      auto& header = headers[component];
      const auto solve_start = std::chrono::steady_clock::now();
      try {
        results[component] = solve_component(component);
        header.converged = results[component].converged ? 1 : 0;
        header.has_factorization =
            results[component].stored.factorization != nullptr ? 1 : 0;
        header.relative_residual = results[component].relative_residual;
        header.solution_size = results[component].x.size();
      } catch (const std::exception& error) {
        header.failed = 1;
        messages[component] = error.what();
      } catch (...) {
        header.failed = 1;
        messages[component] =
            "PDE velocity extension: unknown failure of a component solve";
      }
      report.component_solve_seconds += secondsSince(solve_start);
      header.message_bytes = messages[component].size();
    }
#ifdef MESH_HAS_MPI
    for (std::size_t component = 0; component < copy_components; ++component) {
      if (n_unknowns[component] == 0) {
        continue;
      }
      const int root = owner[component];
      auto& header = headers[component];
      MPI_Bcast(&header, static_cast<int>(sizeof(header)), MPI_BYTE, root,
                comm.native());
      if (header.message_bytes >
              static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
          header.solution_size >
              static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(
            "PDE velocity extension component result exceeds the MPI int range");
      }
      if (comm.rank() != root) {
        messages[component].assign(
            static_cast<std::size_t>(header.message_bytes), '\0');
        results[component].x.assign(
            static_cast<std::size_t>(header.solution_size), 0.0);
        results[component].converged = header.converged != 0;
        results[component].relative_residual = header.relative_residual;
      }
      if (header.message_bytes > 0u) {
        MPI_Bcast(messages[component].data(),
                  static_cast<int>(header.message_bytes), MPI_CHAR, root,
                  comm.native());
      }
      if (header.solution_size > 0u) {
        MPI_Bcast(results[component].x.data(),
                  static_cast<int>(header.solution_size), MPI_DOUBLE, root,
                  comm.native());
      }
    }
#endif
    for (std::size_t component = 0; component < copy_components; ++component) {
      if (n_unknowns[component] == 0) {
        continue;
      }
      if (headers[component].failed != 0) {
        throw std::runtime_error(messages[component]);
      }
      accept_component(component, results[component],
                       headers[component].has_factorization != 0,
                       owner[component]);
    }
  }

  {
    ContentHasher hasher;
    hasher.addVector(solution);
    report.solution_hash = hasher.value();
  }
  dumpCanonicalSolution(vertices, solution, comm);

  // ---- owner-local algebraic rows (monolithic coupling) ---------------------
  // The rows depend only on the cached content; cached rows passed every
  // check below when they were built.
  const bool rows_from_cache = rows != nullptr && reuse && cached->has_rows;
  double max_extended_speed = 0.0;
  double max_wall_normal = 0.0;
  std::size_t outside = 0u;
  runLocalExtensionPhase(comm, [&] {
    if (rows_from_cache) {
      *rows = cached->rows;
    }
    if (rows != nullptr && !rows_from_cache) {
      rows->clear();
      std::unordered_map<std::int64_t, std::size_t> local_by_gid;
      local_by_gid.reserve(n_vertices);
      for (std::size_t v = 0; v < n_vertices; ++v) {
        local_by_gid.emplace(static_cast<std::int64_t>(vertex_gids[v]), v);
      }
      // Operator row of every owned inactive vertex, accumulated in the canonical
      // (sorted cell) order used for the solve.
      std::unordered_map<std::int64_t, std::map<std::int64_t, double>> row_entries;
      for (std::size_t v = 0; v < n_vertices; ++v) {
        if (domain[v] != 0u && ownsVertex(mesh, comm, v)) {
          row_entries.emplace(static_cast<std::int64_t>(vertex_gids[v]),
                              std::map<std::int64_t, double>{});
        }
      }
      cells.forEach([&](const auto& cell, const auto&) {
        const auto count = static_cast<std::size_t>(cell.count);
        for (std::size_t a = 0; a < count; ++a) {
          const auto found = row_entries.find(cell.vertex_gid[a]);
          if (found == row_entries.end()) {
            continue;
          }
          for (std::size_t b = 0; b < count; ++b) {
            found->second[cell.vertex_gid[b]] += cell.matrix[a * count + b];
          }
        }
      });
      for (std::size_t v = 0; v < n_vertices; ++v) {
        if (!ownsVertex(mesh, comm, v)) {
          continue;
        }
        for (std::size_t c = 0; c < target_components; ++c) {
          svmp::FE::level_set::VelocityExtensionConstraintRow row;
          row.vertex = static_cast<svmp::FE::GlobalIndex>(v);
          row.component = static_cast<int>(c);
          if (known_mask[v] != 0u ||
              (domain[v] != 0u && c < copy_components && prescribed(c, v))) {
            if (c < copy_components) {
              row.dependencies.push_back(
                  svmp::FE::level_set::VelocityExtensionDependency{
                      .field = svmp::FE::level_set::
                          VelocityExtensionDependencyField::SourceVelocity,
                      .vertex = static_cast<svmp::FE::GlobalIndex>(v),
                      .component = static_cast<int>(c),
                      .coefficient = 1.0});
            }
          } else if (domain[v] != 0u && c < copy_components &&
                     wall_mask[c][v] == 0u) {
            const auto gid = static_cast<std::int64_t>(vertex_gids[v]);
            const auto& entries = row_entries.at(gid);
            const auto diagonal = entries.find(gid);
            if (diagonal == entries.end() || !(diagonal->second > 0.0)) {
              throw std::runtime_error(
                  std::string("PDE velocity extension (") +
                  std::string(pdeVelocityExtensionOperatorName(options.op)) +
                  ") found a inactive vertex with a non-positive operator diagonal; "
                  "its algebraic row is undefined");
            }
            for (const auto& [neighbor_gid, value] : entries) {
              if (neighbor_gid == gid) {
                continue;
              }
              const auto local = local_by_gid.find(neighbor_gid);
              if (local == local_by_gid.end()) {
                throw std::runtime_error(
                    "PDE velocity extension row depends on a vertex that is not "
                    "present on its owner rank (ghost layer too thin)");
              }
              row.dependencies.push_back(
                  svmp::FE::level_set::VelocityExtensionDependency{
                      .field = svmp::FE::level_set::
                          VelocityExtensionDependencyField::ExtensionVelocity,
                      .vertex = static_cast<svmp::FE::GlobalIndex>(local->second),
                      .component = static_cast<int>(c),
                      .coefficient = -value / diagonal->second});
            }
          }
          rows->push_back(std::move(row));
        }
      }
    }

    // ---- scatter back ----------------------------------------------------------
    extended.assign(n_vertices * target_components, 0.0);
    for (std::size_t v = 0; v < n_vertices; ++v) {
      if (known_mask[v] != 0u) {
        for (std::size_t c = 0; c < copy_components; ++c) {
          extended[v * target_components + c] = source[v * source_components + c];
        }
        continue;
      }
      if (domain[v] == 0u) {
        outside += ownsVertex(mesh, comm, v) ? 1u : 0u;
        continue;
      }
      const auto found =
          vertex_index.find(static_cast<std::int64_t>(vertex_gids[v]));
      if (found == vertex_index.end()) {
        throw std::runtime_error(
            "PDE velocity extension lost a local inactive vertex in the gathered "
            "system");
      }
      double speed2 = 0.0;
      for (std::size_t c = 0; c < copy_components; ++c) {
        const double value = solution[found->second * 3u + c];
        if (!std::isfinite(value)) {
          throw std::runtime_error(
              "PDE velocity extension produced a non-finite velocity");
        }
        extended[v * target_components + c] = value;
        speed2 += value * value;
        if (wall_mask[c][v] != 0u && !prescribed(c, v)) {
          max_wall_normal = std::max(max_wall_normal, std::abs(value));
        }
      }
      max_extended_speed = std::max(max_extended_speed, std::sqrt(speed2));
    }
  });
  report.outside_vertices = globalSum(outside, comm);
  report.max_extended_speed = globalMax(max_extended_speed, comm);
  report.max_wall_normal_velocity = globalMax(max_wall_normal, comm);

  if (report.max_extended_speed >
      kVelocityExtensionMaxActiveToInactiveAmplification *
          std::max(report.max_known_speed, 1.0e-12)) {
    throw std::runtime_error(
        "PDE velocity extension amplified the known speed beyond the fixed "
        "active-to-inactive guard (max_known_speed=" +
        std::to_string(report.max_known_speed) + ", max_extended_speed=" +
        std::to_string(report.max_extended_speed) + ")");
  }

  // ---- cache update (only after every check passed) --------------------------
  if (cache != nullptr) {
    auto& entries = PdeVelocityExtensionCacheAccess::entries(*cache);
    if (reuse) {
      if (rows != nullptr && !cached->has_rows) {
        cached->rows = *rows;
        cached->has_rows = true;
      }
    } else if (built_complete) {
      auto fresh = std::make_unique<PdeVelocityExtensionCache::Entry>();
      fresh->key = cache_key;
      fresh->epoch = cache_epoch;
      fresh->distributed_solves = distributed_solves;
      fresh->signature = std::move(signature);
      fresh->cells = std::move(gathered_cells);
      fresh->vertices = std::move(vertices);
      for (auto& vertex : fresh->vertices) {
        vertex.value = {0.0, 0.0, 0.0};
      }
      fresh->vertex_index = std::move(gathered_vertex_index);
      fresh->gathered_to_sorted = std::move(gathered_to_sorted);
      fresh->components = std::move(built);
      if (rows != nullptr) {
        fresh->rows = *rows;
        fresh->has_rows = true;
      }
      entries.insert(entries.begin(), std::move(fresh));
      while (entries.size() >
             cache->capacity(distributedFactorizations(
                 distributed_solves, comm, options.factorization))) {
        entries.pop_back();
      }
    }
    std::size_t bytes = 0u;
    for (const auto& item : entries) {
      bytes += item->bytes();
    }
    PdeVelocityExtensionCacheAccess::setBytes(*cache, bytes);
    report.cache_entries = entries.size();
    report.cache_capacity = cache->capacity(distributedFactorizations(
        distributed_solves, comm, options.factorization));
  }

  report.elapsed_seconds = secondsSince(call_start);

  // ---- self-check: the uncached replicated solve, bit for bit (MUMPS: to
  // round-off, see kMumpsSelfCheckTolerance) ---------------------------------
  if (cache != nullptr && environmentFlag("SVMP_PDE_EXTENSION_SELF_CHECK")) {
    std::vector<double> reference_extended;
    std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow>
        reference_rows;
    const auto reference = extendVelocityByPdePass(
        mesh, comm, level_set, source, source_components, known,
        target_components, walls, options, reference_extended,
        rows != nullptr ? &reference_rows : nullptr, nullptr, revisions,
        held_walls);
    std::size_t mismatches = 0u;
    const bool round_off =
        options.factorization == PdeVelocityExtensionFactorization::Mumps;
    const double tolerance =
        kMumpsSelfCheckTolerance *
        std::max(reference.max_known_speed, reference.max_extended_speed);
    if (round_off ? !closeValues(extended, reference_extended, tolerance)
                  : !sameBytes(extended, reference_extended)) {
      ++mismatches;
    }
    if (rows != nullptr && !sameVelocityExtensionRows(*rows, reference_rows)) {
      ++mismatches;
    }
    if (round_off ? !closeReportContent(report, reference, tolerance)
                  : !sameReportContent(report, reference)) {
      ++mismatches;
    }
    if (globalSum(mismatches, comm) != 0u) {
      throw std::runtime_error(
          "PDE velocity extension self-check (SVMP_PDE_EXTENSION_SELF_CHECK): "
          "the cached or distributed result differs from the uncached "
          "replicated solve (reused_factorization=" +
          std::to_string(report.reused_factorization ? 1 : 0) +
          " distributed_solves=" +
          std::to_string(report.distributed_solves ? 1 : 0) +
          " local_mismatches=" + std::to_string(mismatches) + ")");
    }
    report.self_checked = true;
  }
  cache_guard.dismiss();
  return report;
}

} // namespace

PdeVelocityExtensionReport extendVelocityByPde(
    const svmp::Mesh& mesh,
    const svmp::MeshComm& comm,
    std::span<const double> level_set,
    std::span<const double> source,
    std::size_t source_components,
    std::span<const std::uint8_t> known,
    std::size_t target_components,
    std::span<const BoundaryVelocityExtensionConstraint> walls,
    const PdeVelocityExtensionOptions& options,
    std::vector<double>& extended,
    std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow>* rows,
    PdeVelocityExtensionCache* cache,
    const PdeVelocityExtensionMeshRevisions& revisions)
{
  // A inactive vertex of a homogeneous wall is held (u_c = 0) only against inflow
  // (u . n < 0 through one of its wall faces): the level-set equation needs
  // data only on its inflow boundary, and holding the normal velocity of inactive
  // wall vertices would slow a front that approaches the wall.  The held set
  // grows from empty, one solve per change, and is the same on every rank.
  const auto n_vertices = mesh.n_vertices();
  std::vector<std::uint8_t> held(3u * n_vertices, 0u);
  const auto pass = [&] {
    return extendVelocityByPdePass(mesh, comm, level_set, source, source_components, known, target_components,
                                   walls, options, extended, rows, cache, revisions, held);
  };
  if (!options.enforce_wall_impermeability ||
      std::all_of(walls.begin(), walls.end(), [](const auto& wall) { return wall.prescribed_velocity; })) {
    return pass();
  }
  const auto& local_mesh = mesh.local_mesh();
  auto boundary_faces = svmp::DistributedTopology::global_boundary_faces(mesh, /*owned_only=*/false);
  if (boundary_faces.empty()) {
    boundary_faces = local_mesh.boundary_faces();
  }
  const auto vertex_gids = localVertexGids(mesh);
  const auto dim = static_cast<std::size_t>(mesh.dim());
  const auto copy_components = std::min({source_components, target_components, dim});
  bool every_pass_reused = true;
  // The systems of this call, counted alike on every rank (the held set is).
  std::size_t systems = 0u;
  while (true) {
    if (cache != nullptr) {
      cache->noteSystemsPerCall(++systems);
    }
    auto report = pass();
    every_pass_reused = every_pass_reused && report.reused_factorization;
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon() *
                             std::max(report.max_known_speed, report.max_extended_speed);
    std::array<std::vector<std::uint8_t>, 3> inflow{std::vector<std::uint8_t>(n_vertices, 0u),
                                                    std::vector<std::uint8_t>(n_vertices, 0u),
                                                    std::vector<std::uint8_t>(n_vertices, 0u)};
    for (const auto face : boundary_faces) {
      if (face < 0 || face >= local_mesh.n_faces()) {
        continue;
      }
      const auto label = local_mesh.boundary_label(face);
      auto raw = local_mesh.face_normal(face);
      const double norm = std::sqrt(raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]);
      const auto& cells = local_mesh.face_cells(face);
      const auto cell = cells[0] != svmp::INVALID_INDEX ? cells[0] : cells[1];
      if (!(norm > 0.0) || !std::isfinite(norm) || cell == svmp::INVALID_INDEX) {
        continue;
      }
      // Outward: away from the cell that holds the face.
      const auto face_center = local_mesh.face_center(face);
      const auto cell_center = local_mesh.cell_center(cell);
      double outward = 0.0;
      for (std::size_t c = 0; c < 3u; ++c) {
        outward += raw[c] * (face_center[c] - cell_center[c]);
      }
      if (outward < 0.0) {
        for (auto& c : raw) {
          c = -c;
        }
      }
      auto [fv, count] = local_mesh.face_vertices_span(face);
      for (const auto& wall : walls) {
        if (wall.prescribed_velocity ||
            (wall.boundary_label != svmp::INVALID_LABEL && wall.boundary_label != label)) {
          continue;
        }
        for (std::size_t i = 0; fv != nullptr && i < count; ++i) {
          const auto v = static_cast<std::size_t>(fv[i]);
          if (fv[i] < 0 || v >= n_vertices || known[v] != 0u) {
            continue;
          }
          double un = 0.0;
          for (std::size_t c = 0; c < copy_components; ++c) {
            un += extended[v * target_components + c] * raw[c] / norm;
          }
          if (!(un < -tolerance)) {
            continue;
          }
          for (std::size_t c = 0; c < dim; ++c) {
            if (wall.constrained_components[c] && std::abs(raw[c]) > 1.0e-12 * norm) {
              inflow[c][v] = 1u;
            }
          }
        }
      }
    }
    std::size_t added = 0u;
    for (std::size_t c = 0; c < 3u; ++c) {
      unionVertexMask(mesh, comm, vertex_gids, inflow[c]);
      for (std::size_t v = 0; v < n_vertices; ++v) {
        if (inflow[c][v] != 0u && held[3u * v + c] == 0u) {
          held[3u * v + c] = 1u;
          ++added;
        }
      }
    }
    if (globalMax(static_cast<double>(added), comm) == 0.0) {
      report.reused_factorization = every_pass_reused;
      return report;
    }
  }
}

} // namespace level_set
} // namespace FE
} // namespace svmp
