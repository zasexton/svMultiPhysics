/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#pragma once

// PDE-based extension of the physical velocity into the inactive part of an
// unfitted level-set mesh.  The result is the advection velocity w of the
// level-set transport: w = u on every "known" vertex (the active vertices and all
// vertices of the retained interface cells, so that w_h = u_h on the
// interface), and on the remaining (inactive) vertices w solves a parameter-free
// linear problem with that Dirichlet data:
//
//   Harmonic:            find w with  (grad w, grad v)_D = 0          for all v,
//   LeastSquaresNormal:  find w with  ((n.grad) w, (n.grad) v)_D = 0  for all v,
//                        n = grad(phi_h)/|grad(phi_h)| per cell, i.e. the
//                        minimizer of ||(n.grad) w||^2 (w constant along the
//                        level-set normals).
//
// D is the union of the cells that contain an inactive vertex.  The outer boundary
// of D carries the natural (zero-flux) condition.  Velocity components that a
// strong wall Dirichlet condition constrains are known data on inactive boundary
// vertices for a wall whose velocity is prescribed (any value; the source
// carries the prescribed value there).  A homogeneous condition holds them
// at zero only against inflow: where the solve without them gives
// w . n < 0 through a wall face of the vertex, and the solve is repeated
// until that set no longer grows.  The level-set equation needs data only on
// its inflow boundary, and holding the normal velocity of inactive boundary vertices
// would slow a front that approaches the wall.  The other components keep
// the natural condition.  Components are independent because every supported
// wall mask is axis-aligned.
//
// Cells: every first-order Lagrange cell (Triangle3 and Quad4 in 2D; Tetra4,
// Hex8, Wedge6 and Pyramid5 in 3D) and every high-order Lagrange cell with
// at most 27 nodes (Triangle6, Quad9, Tetra10, Pyramid14, Wedge18, Hex27,
// ...), mixed freely.  The vertices of a mesh are its geometry nodes, so on a
// high-order cell they include the edge, face and interior nodes, and w is
// the Lagrange interpolant of the cell's order on them: a P2 field on Quad9
// cells is extended at its corner, mid-edge and centre DOFs, and the known
// set holds every node of the retained interface cells.  First-order
// simplices use their constant P1 gradients and cell normal; the other cells
// use the FE Lagrange element of their type and geometry order (basis,
// stiffness quadrature, isoparametric map) and, for LeastSquaresNormal, the
// normal of grad(phi_h) at every quadrature point.  Other inactive cells fail on
// every rank with a message that names them.  The active-to-inactive guard and the
// convergence assume shape-regular inactive cells next to the known set.
//
// The system is small (inactive vertices only).  Each rank contributes the element
// matrices of its owned cells; every rank assembles the same global system in
// a canonical order (sorted global IDs; a high-order node has its own global
// vertex ID like a corner) and solves it with the FE Eigen backend's direct
// solver, so the result does not depend on the partition.
// With a factorization cache on three or more ranks, component c is
// factorized and solved on rank c only and its solution is broadcast bit for
// bit (the components are independent systems); the result is the same.
//
// Moved from Application/Core/LevelSetPdeVelocityExtension.{h,cpp} with the
// bodies, messages and environment names unchanged.

#include "Core/Types.h"
#include "LevelSet/LevelSetRecordLabels.h"
#include "LevelSet/Extension/LevelSetVelocityExtensionWall.h"
#include "LevelSet/LevelSetVelocityExtensionConstraint.h"
#include "Mesh/Core/MeshComm.h"
#include "Mesh/Core/MeshTypes.h"
#include "Mesh/Mesh.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace svmp {
namespace FE {
namespace level_set {

enum class PdeVelocityExtensionOperator : std::uint8_t {
  LeastSquaresNormal,
  Harmonic,
};

[[nodiscard]] std::string_view pdeVelocityExtensionOperatorName(
    PdeVelocityExtensionOperator op) noexcept;

// Maps an input method token (case, '_' and '-' insensitive) to an operator:
// pde_normal / pde_least_squares_normal -> LeastSquaresNormal, pde_harmonic
// -> Harmonic.  Any other token returns nullopt.
[[nodiscard]] std::optional<PdeVelocityExtensionOperator>
pdeVelocityExtensionOperatorFromToken(std::string_view token);

// Sparse direct factorization of the inactive-region systems.
//   LuColamd (default): Eigen::SparseLU with COLAMD ordering, the FE Eigen
//     backend's direct solve.
//   LdltAmd (opt-in): Eigen::SimplicialLDLT with AMD ordering.  Valid for the
//     symmetric positive definite harmonic operator only; much less fill in
//     3D.  Its results differ from LuColamd at round-off level (they are still
//     independent of the partition and the rank count).
//   Mumps (opt-in, FE_ENABLE_MUMPS builds): MUMPS LDL^T (METIS ordering)
//     distributed over every rank of the communicator; positive definite
//     mode for the harmonic operator, symmetric indefinite otherwise.  The
//     components are factorized and solved one after another on all ranks
//     (no per-rank component solves); every rank receives the solution.
//     Components with the same unknowns (the same wall masks) have the same
//     matrix and share one factorization.  Its results differ from LuColamd
//     at round-off level and may depend on the rank count at round-off
//     level.  They are not run-to-run reproducible: MUMPS' dynamic
//     scheduling changes the summation order, so on three or more ranks
//     separate runs, refactorizations of the same matrix and even repeated
//     solves differ (2e-16 to 5e-15 relative in the tests; on two ranks
//     refactorizations within a run can differ too).  A reused factorization
//     therefore matches a fresh one only to round-off and the self-check uses
//     a tolerance.  The recommended opt-in is MumpsSerial.
//   MumpsSerial (opt-in, FE_ENABLE_MUMPS builds): sequential MUMPS LDL^T
//     (METIS ordering) of each component on the rank that solves it, like
//     LuColamd (one rank per component with distributed component solves,
//     otherwise every rank).  Bitwise reproducible and, like LuColamd,
//     independent of the partition and the rank count (every rank holds the
//     same replicated matrix); its results differ from LuColamd at round-off
//     level.  The recommended opt-in factorization.
enum class PdeVelocityExtensionFactorization : std::uint8_t {
  LuColamd,
  LdltAmd,
  Mumps,
  MumpsSerial,
};

[[nodiscard]] std::string_view pdeVelocityExtensionFactorizationName(
    PdeVelocityExtensionFactorization factorization) noexcept;

// Maps a token (case, '_' and '-' insensitive) to a factorization:
// lu / lu_colamd / default -> LuColamd, ldlt / ldlt_amd -> LdltAmd,
// mumps / mumps_distributed -> Mumps, mumps_serial / mumps_sequential ->
// MumpsSerial.  Any other token returns nullopt.
[[nodiscard]] std::optional<PdeVelocityExtensionFactorization>
pdeVelocityExtensionFactorizationFromToken(std::string_view token);

struct PdeVelocityExtensionOptions {
  PdeVelocityExtensionOperator op{PdeVelocityExtensionOperator::Harmonic};
  // <= 0: the extension domain is every inactive vertex of the mesh (default).
  // > 0: diagnostic truncation to this many vertex rings beyond the known
  // set; vertices outside receive zero.
  int band_layers{0};
  bool enforce_wall_impermeability{true};
  PdeVelocityExtensionFactorization factorization{
      PdeVelocityExtensionFactorization::LuColamd};
  const char* factorization_log_source{defaultLevelSetRecordLabels.extension_factorization_source};
};

struct PdeVelocityExtensionReport {
  std::size_t known_vertices{0u};
  std::size_t extension_vertices{0u};
  std::size_t outside_vertices{0u};
  std::size_t extension_cells{0u};
  std::array<std::size_t, 3> unknowns{0u, 0u, 0u};
  std::array<std::size_t, 3> wall_fixed{0u, 0u, 0u};
  double max_known_speed{0.0};
  double max_extended_speed{0.0};
  double max_relative_residual{0.0};
  // Largest |w| of a component held by a homogeneous wall.
  double max_wall_normal_velocity{0.0};
  // Largest speed of the prescribed wall components of the inactive vertices
  // (zero without a wall with a prescribed velocity).  max_known_speed
  // includes it.
  double max_prescribed_wall_speed{0.0};
  // True when every solve of the call reused a cached inactive-region
  // factorization (and rows).
  bool reused_factorization{false};
  // True when the components were factorized and solved on one rank each.
  bool distributed_solves{false};
  // True when SVMP_PDE_EXTENSION_SELF_CHECK compared the result with the
  // uncached replicated solve and found it bitwise identical (with the Mumps
  // factorization: identical to 1e-9 of the velocity scale, rows and counts
  // exactly).
  bool self_checked{false};
  // Components of a new system that were solved with the factorization of an
  // earlier component with the same unknowns (MUMPS only, see
  // PdeVelocityExtensionFactorization).
  std::size_t shared_factorizations{0u};
  // Entries held by the cache after the call and the capacity it applied.
  std::size_t cache_entries{0u};
  std::size_t cache_capacity{0u};
  // Content hash of the inactive-region solution in canonical (global vertex ID)
  // order; the same on every rank.
  std::uint64_t solution_hash{0u};
  // Wall time of the call on this rank and of this rank's component solves
  // (factorization and solve).
  double elapsed_seconds{0.0};
  double component_solve_seconds{0.0};
};

// Mesh revisions that, together with the exact system content, key a cached
// inactive-region factorization (see PdeVelocityExtensionCache).
struct PdeVelocityExtensionMeshRevisions {
  std::uint64_t geometry{0u};
  std::uint64_t topology{0u};
  std::uint64_t ownership{0u};
  std::uint64_t numbering{0u};
};

// Reuse of the inactive-region systems between calls of extendVelocityByPde.
//
// The inactive-region matrix does not depend on the velocity.  For the harmonic
// operator it depends only on the mesh geometry, the known set, the inactive cells
// and the wall masks; for the least-squares normal operator it also depends on
// the level-set normal of every inactive cell.  The cache keeps the gathered
// system, the sparse LU factorization of every velocity component and the
// owner-local algebraic rows.  Its key is
//   - the mesh geometry, topology, ownership and numbering revisions, and
//   - the exact content of each rank's contribution: local vertex IDs,
//     vertex ownership, known set, extension domain, wall masks and the
//     element matrices of the owned inactive cells, compared bitwise (the element
//     matrices carry the level-set normals of the least-squares operator),
// combined over the communicator.  The ranks agree on reuse collectively: a
// change on any rank refactors on every rank.  A reused call applies the same
// factorization to the new right-hand sides, so its result is bitwise
// identical to a fresh solve (Mumps on two or more ranks: identical to
// round-off), and it skips the gather of the element matrices.  Any failure
// leaves the cache empty.
//
// The cache keeps several entries (most recently used first): the known set
// of successive outer passes can return to an earlier state, whose entry is
// then reused, and a call that holds inactive vertices of impermeable boundary
// facets solves one system more each time the held set grows (first without
// held components, then with each larger held set), so one call can need two,
// three or more systems.  An entry is reused only if it matches on every rank; entries
// are added and evicted by collective decisions, so every rank holds the
// same entries.  With distributed component solves an entry keeps the matrix
// and factorization of a component only on the rank that solves it, so
// kDefaultDistributedEntries entries cost those ranks what one replicated
// entry costs every rank.  The capacity is SVMP_PDE_EXTENSION_CACHE_ENTRIES
// (1 to kMaxEntries) when set.  Otherwise it is the larger of the most systems
// one call has solved (noteSystemsPerCall, at most kMaxEntries) and
// kDefaultEntries for replicated or kDefaultDistributedEntries for distributed
// solves (and for Mumps factorizations on two or more ranks, whose factors are
// spread over the ranks).  With fewer entries than one call's systems, each
// system of a repeated call evicts the entry its next system needs, and every
// system is factorized again.
class PdeVelocityExtensionCache {
public:
  static constexpr std::size_t kMaxEntries = 8u;
  static constexpr std::size_t kDefaultEntries = 2u;
  static constexpr std::size_t kDefaultDistributedEntries = 3u;

  struct Statistics {
    std::uint64_t hits{0u};
    std::uint64_t misses{0u};
    // Footprint of the cached entries (estimate) and its peak.
    std::size_t bytes{0u};
    std::size_t peak_bytes{0u};
  };
  struct Entry;

  // Capacity from SVMP_PDE_EXTENSION_CACHE_ENTRIES, else the defaults.
  PdeVelocityExtensionCache();
  // Fixed capacity, clamped to [1, kMaxEntries].
  explicit PdeVelocityExtensionCache(std::size_t capacity);
  ~PdeVelocityExtensionCache();
  PdeVelocityExtensionCache(PdeVelocityExtensionCache&&) noexcept;
  PdeVelocityExtensionCache& operator=(PdeVelocityExtensionCache&&) noexcept;
  PdeVelocityExtensionCache(const PdeVelocityExtensionCache&) = delete;
  PdeVelocityExtensionCache& operator=(const PdeVelocityExtensionCache&) =
      delete;

  // Drops the cached entries on this rank.  The next call then refactors on
  // every rank of its communicator.
  void clear() noexcept;
  [[nodiscard]] bool empty() const noexcept;
  [[nodiscard]] std::size_t size() const noexcept;
  // Entries kept for replicated or distributed factorizations (distributed
  // component solves, or Mumps on two or more ranks).
  [[nodiscard]] std::size_t capacity(bool distributed_solves) const noexcept;
  // Records that one call solves `systems` distinct systems.  extendVelocityByPde
  // calls it before each system of a call, with the same count on every rank,
  // so the default capacity covers that system before it is looked up.  A fixed
  // capacity (the constructor's or SVMP_PDE_EXTENSION_CACHE_ENTRIES) is kept.
  void noteSystemsPerCall(std::size_t systems) noexcept
  {
    systems_per_call_ = std::max(systems_per_call_, std::min(systems, kMaxEntries));
  }
  [[nodiscard]] const Statistics& statistics() const noexcept;

private:
  friend struct PdeVelocityExtensionCacheAccess;
  std::vector<std::unique_ptr<Entry>> entries_;
  // 0: the defaults.
  std::size_t capacity_{0u};
  // The most systems one call has solved (at most kMaxEntries).
  std::size_t systems_per_call_{0u};
  Statistics statistics_{};
};

// Diagnostics: SVMP_PDE_EXTENSION_DUMP=<prefix> makes rank 0 write the
// canonical inactive-region solution of the first SVMP_PDE_EXTENSION_DUMP_CALLS
// (default 2) calls of the process to <prefix>.<call>.bin (uint64 vertex
// count, then per vertex its int64 global ID and three doubles).
//
// level_set: one value per local vertex (only its gradient is used).
// source: source_components values per local vertex.
// known: mask of the known vertices (made communicator-consistent inside).
// Invalid local fields, extension cells and wall constraints are reported
// on every mesh-communicator rank before the next collective.
// extended: resized to n_vertices * target_components on return; it holds
// the solution of the inactive-region system.
// rows (optional): the same discrete problem as owner-local algebraic rows
// for the monolithic coupling, one per owned vertex and component:
//   known vertex:          w_c = u_c                       (source dependency),
//   inactive vertex:            w_{i,c} = sum_j (-A_ij / A_ii) w_{j,c}
//                          over the vertices j sharing a inactive-region cell
//                          with i (extension dependencies),
//   fixed by a wall with a prescribed velocity:  w_c = u_c,
//   held by a homogeneous wall (inflow) or outside the band:  w_c = 0.
// Together with the physical velocity these rows determine exactly the
// extension returned in `extended`.
// cache (optional): reuse of the inactive-region factorization and rows between
// calls, keyed on `revisions` and the exact system content.  It must be
// either non-null on every rank of the communicator or null on every rank.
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
    std::vector<svmp::FE::level_set::VelocityExtensionConstraintRow>* rows =
        nullptr,
    PdeVelocityExtensionCache* cache = nullptr,
    const PdeVelocityExtensionMeshRevisions& revisions = {});

// Combines one rank-local revision key per rank (in rank order) into a key
// that is identical on every rank of the communicator.
[[nodiscard]] std::uint64_t communicatorCombinedRevision(
    std::uint64_t local_key, const svmp::MeshComm& comm);

} // namespace level_set
} // namespace FE
} // namespace svmp
