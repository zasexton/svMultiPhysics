/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/LevelSetGeometryService.h"
#include "Systems/PlanarMaterialTransport.h"

#include "Assembly/Assembler.h"
#include "Assembly/CutFieldDofMaps.h"
#include "Assembly/CutGeometryMemoryReport.h"
#include "Assembly/CutIntegrationContext.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Basis/BasisCache.h"
#include "Core/DeterministicParallel.h"
#include "Core/LogRecord.h"
#include "Core/RankLog.h"
#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "Interfaces/GeneratedActiveBoundaryDomain.h"
#include "Interfaces/GeneratedInterfaceBoundaryIntersectionDomain.h"
#include "Interfaces/LevelSetInterfaceDomain.h"
#include "LevelSet/LevelSetCellEvaluator.h"
#include "LevelSet/LevelSetCutVolumeMeasures.h"
#include "LevelSet/LevelSetImplicitCutQuadratureBackend.h"
#include "Systems/CutIntegrationInvalidation.h"
#include "Systems/FESystem.h"
#include "Systems/SystemState.h"
#include "TimeStepping/TimeHistory.h"
#include "Core/EnvironmentNames.h"
#include "Core/WordDigest.h"
#include "Systems/PlanarMaterialP1VertexTrace.h"
#include "TimeStepping/StepIntegration.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#if FE_HAS_MPI
#include <mpi.h>
#endif

namespace svmp {
namespace FE {
namespace level_set {

namespace {

// The moved bodies keep the names of the driver's helpers.  Each
// communicator helper forwards to the FE/Systems collective that the
// driver's helper of the same name calls, so every rank issues the same MPI
// calls in the same order as before the move.
using Clock = std::chrono::steady_clock;

void installActiveCutContext(systems::FESystem& system,
                             std::shared_ptr<const assembly::CutIntegrationContext> context)
{
  const auto has_bound_fields = [](const assembly::CutIntegrationContext* cut) {
    return cut && cut->fieldDofMaps() && !cut->fieldDofMaps()->bindings().empty();
  };
  // Publication checks the bound field IDs on all ranks. Ordinary level
  // sets keep their existing constraint-only refresh.
  const bool has_layout = has_bound_fields(system.cutIntegrationContext()) || has_bound_fields(context.get());
  system.setCutIntegrationContext(std::move(context));
  logCutGeometryMemory("after_install");
  if (!has_layout || !system.rebindCutFieldLayout())
    system.rebuildConstraintState();
}

double secondsSince(Clock::time_point start)
{
  return std::chrono::duration<double>(Clock::now() - start).count();
}

bool parseBoolEnv(const char* name, bool default_value)
{
  const char* env = environment::value(name);
  if (!env) {
    return default_value;
  }
  std::string v(env);
  std::transform(v.begin(), v.end(), v.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (v == "1" || v == "true" || v == "on" || v == "yes") {
    return true;
  }
  if (v == "0" || v == "false" || v == "off" || v == "no") {
    return false;
  }
  return default_value;
}

using svmp::FE::systems::requireCollectivePhasePreparation;

double globalSumDouble(
    double local, const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveSumDouble(local, comm);
}

double globalMinDouble(
    double local, const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveMinDouble(local, comm);
}

double globalMaxDouble(
    double local, const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveMaxDouble(local, comm);
}

std::pair<std::uint64_t, std::uint64_t> globalMinMaxUint64(
    std::uint64_t local,
    const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveMinMaxUint64(local, comm);
}

std::size_t globalSumSize(
    std::size_t local, const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveSumSize(local, comm);
}

bool globalAnyBool(
    bool local, const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveAnyTrue(local, comm);
}

svmp::FE::systems::CollectiveTimingStatistics reduceOutputTiming(
    double local, const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveTimingStatistics(local, comm);
}

svmp::FE::interfaces::LevelSetGeometryOwnershipCollective
snapshotOwnershipCollective(
    const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::ownershipCollective(comm);
}

std::vector<svmp::FE::Real> gatherFeOrderedSolution(
    svmp::FE::backends::GenericVector& solution,
    const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::captureFeOrderedVectorCollectively(
      solution, comm);
}

std::vector<svmp::FE::Real> gatherFeOrderedSolution(
    const svmp::FE::systems::SystemStateView& state,
    const svmp::FE::systems::CollectiveCommunicator& comm)
{
  if (state.u_vector != nullptr) {
    auto* solution =
        const_cast<svmp::FE::backends::GenericVector*>(state.u_vector);
    return gatherFeOrderedSolution(*solution, comm);
  }
  if (!state.u.empty()) {
    return std::vector<svmp::FE::Real>(state.u.begin(), state.u.end());
  }
  throw std::runtime_error(
      "[svMultiPhysics::Application] Could not collectively gather FE-ordered state values.");
}

// Host services (LevelSetGeometryHost) under the driver's names.
void validateEquationLevelCutVolumeConsumer(
    const LevelSetGeometryHost& sim,
    const svmp::FE::systems::FESystem& system,
    const ActiveCutVolumeRequest& request,
    int resolved_marker)
{
  if (sim.validate_cut_volume_consumer) {
    sim.validate_cut_volume_consumer(system, request, resolved_marker);
  }
}

bool generatedCutNeedsEveryGhostLayer(
    const LevelSetGeometryHost& sim,
    const std::vector<ActiveCutVolumeRequest>& requests)
{
  return !sim.generated_cut_needs_every_ghost_layer ||
         sim.generated_cut_needs_every_ghost_layer(requests);
}

} // namespace

// Moved from Application/Core/ApplicationDriver.cpp with bodies, messages,
// environment names and collective order unchanged.

std::vector<int> communicatorWideBoundaryMarkers(
    const svmp::FE::assembly::IMeshAccess& mesh,
    const svmp::FE::systems::CollectiveCommunicator& comm)
{
  auto markers = svmp::FE::interfaces::boundaryMarkers(mesh);

#if FE_HAS_MPI
  if (!comm.isParallel()) {
    return markers;
  }
  if (markers.size() >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Too many local boundary markers for "
        "MPI active-cut refresh.");
  }

  const int local_count = static_cast<int>(markers.size());
  std::vector<int> counts(static_cast<std::size_t>(comm.size()), 0);
  MPI_Allgather(&local_count,
                1,
                MPI_INT,
                counts.data(),
                1,
                MPI_INT,
                comm.native());

  std::vector<int> displacements(counts.size(), 0);
  std::size_t total_count = 0u;
  for (std::size_t rank = 0; rank < counts.size(); ++rank) {
    if (counts[rank] < 0 ||
        total_count >
            static_cast<std::size_t>(std::numeric_limits<int>::max()) -
                static_cast<std::size_t>(counts[rank])) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Communicator-wide boundary-marker "
          "union exceeds MPI count limits.");
    }
    displacements[rank] = static_cast<int>(total_count);
    total_count += static_cast<std::size_t>(counts[rank]);
  }

  std::vector<int> gathered(total_count, 0);
  MPI_Allgatherv(markers.empty() ? nullptr : markers.data(),
                 local_count,
                 MPI_INT,
                 gathered.empty() ? nullptr : gathered.data(),
                 counts.data(),
                 displacements.data(),
                 MPI_INT,
                 comm.native());
  std::sort(gathered.begin(), gathered.end());
  gathered.erase(std::unique(gathered.begin(), gathered.end()),
                 gathered.end());
  return gathered;
#else
  (void)comm;
  return markers;
#endif
}

namespace {

svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionSummary
ownedBoundaryIntersectionSummary(
    const svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionDomain&
        domain,
    const svmp::FE::assembly::IMeshAccess& mesh)
{
  svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionSummary summary;
  summary.interface_marker = domain.request().interface_marker;
  summary.boundary_marker = domain.request().boundary_marker;
  summary.intersection_marker = domain.marker();
  for (const auto& fragment : domain.fragments()) {
    const auto parent_cell =
        static_cast<svmp::FE::GlobalIndex>(fragment.parent_cell);
    if (parent_cell < 0 || parent_cell >= mesh.numCells() ||
        !mesh.isOwnedCell(parent_cell)) {
      continue;
    }
    ++summary.fragment_count;
    if (!fragment.active()) {
      ++summary.skipped_fragment_count;
      if (!svmp::FE::interfaces::rejectsGeneratedContactRefresh(fragment)) {
        ++summary.vanishing_measure_count;
      }
      continue;
    }
    ++summary.active_fragment_count;
    summary.quadrature_point_count += fragment.quadrature_points.size();
    summary.measure += fragment.measure;
  }
  return summary;
}

} // namespace

// Opt-in (SVMP_CUT_MEMORY_REPORT=1) storage breakdown of the generated cut
// geometry, printed at the phases of an active-cut context rebuild.
bool cutGeometryMemoryReportEnabled()
{
  static const bool enabled = [] {
    const char* value = environment::value("SVMP_CUT_MEMORY_REPORT");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
  }();
  return enabled;
}

void logCutGeometryMemory(
    const char* phase,
    const std::function<void(svmp::FE::LogRecord&)>& details)
{
  if (!cutGeometryMemoryReportEnabled()) {
    return;
  }
  const auto memory = svmp::FE::readProcessMemoryUsage();
  svmp::FE::LogRecord record("LevelSetGeometryService", "cut geometry memory");
  record.diagnostic("cut_geometry_memory")
      .text("phase", phase)
      .value("rss_kb", memory.rss_kb)
      .value("hwm_kb", memory.peak_rss_kb);
  if (details) {
    details(record);
  }
  svmp::FE::logRecord(record);
}

namespace {

struct ActiveSideRegionSummary {
  svmp::FE::Real active_volume{0.0};
  svmp::FE::Real pruned_volume{0.0};
  std::size_t active_volume_regions{0};
  std::size_t pruned_volume_regions{0};
  std::size_t active_quadrature_points{0};
  std::size_t nonempty_active_cells{0};
  std::size_t cut_cell_count{0};
  std::size_t full_active_cell_count{0};
  std::size_t inactive_cell_count{0};
  std::size_t nonfinite_measure_regions{0};
  std::size_t negative_measure_regions{0};
  std::size_t empty_quadrature_regions{0};
  svmp::FE::Real min_volume_fraction{std::numeric_limits<svmp::FE::Real>::infinity()};
  svmp::FE::Real max_volume_fraction{-std::numeric_limits<svmp::FE::Real>::infinity()};
};

struct CutAdjacentFacetScaleSummary {
  std::size_t metadata_count{0};
  std::size_t zero_scale_count{0};
  std::size_t nonfinite_scale_count{0};
  std::size_t capped_scale_count{0};
  svmp::FE::Real min_scale{std::numeric_limits<svmp::FE::Real>::infinity()};
  svmp::FE::Real max_scale{-std::numeric_limits<svmp::FE::Real>::infinity()};
  svmp::FE::Real mean_scale{0.0};
};

} // namespace

const char* activeSideName(LevelSetActiveSide side) noexcept
{
  return side == LevelSetActiveSide::Negative
             ? "LevelSetNegative"
             : "LevelSetPositive";
}

namespace {

const char* cutIntegrationSideName(
    svmp::FE::geometry::CutIntegrationSide side) noexcept
{
  switch (side) {
  case svmp::FE::geometry::CutIntegrationSide::Negative:
    return "Negative";
  case svmp::FE::geometry::CutIntegrationSide::Positive:
    return "Positive";
  case svmp::FE::geometry::CutIntegrationSide::Interface:
    return "Interface";
  }
  return "Unknown";
}

svmp::FE::geometry::CutIntegrationSide oppositeCutIntegrationSide(
    svmp::FE::geometry::CutIntegrationSide side) noexcept
{
  return side == svmp::FE::geometry::CutIntegrationSide::Negative
             ? svmp::FE::geometry::CutIntegrationSide::Positive
             : svmp::FE::geometry::CutIntegrationSide::Negative;
}

const char* retainedVolumeSidesName(
    ActiveCutVolumeRetention retention) noexcept
{
  return retention == ActiveCutVolumeRetention::ActiveAndInactive
             ? "active_and_inactive"
             : "active_only";
}

ActiveSideRegionSummary summarizeActiveSideRegions(
    const svmp::FE::interfaces::LevelSetInterfaceDomain& domain,
    LevelSetActiveSide active_side,
    const svmp::FE::assembly::IMeshAccess& mesh)
{
  ActiveSideRegionSummary summary;
  const auto n_cells = static_cast<std::size_t>(
      std::max<svmp::FE::GlobalIndex>(0, mesh.numCells()));
  const bool exact_material = domain.hasExactMaterialGeometry();
  enum class CellCoverage : unsigned char { Dry, Cut, Full };
  std::vector<CellCoverage> material_coverage(exact_material ? n_cells : 0u, CellCoverage::Dry);
  std::vector<double> active_fraction(exact_material ? 0u : n_cells, 0.0);
  const auto side = cutIntegrationSide(active_side);
  for (const auto& region : domain.volumeRegions()) {
    const auto parent_cell =
        static_cast<svmp::FE::GlobalIndex>(region.parent_cell);
    if (!region.active() || region.side != side || parent_cell < 0 ||
        parent_cell >= mesh.numCells() || !mesh.isOwnedCell(parent_cell)) {
      continue;
    }
    if (!exact_material && !region.full_cell_equivalent &&
        std::isfinite(region.volume_fraction) &&
        region.volume_fraction > svmp::FE::Real{0.0} &&
        region.volume_fraction <
            svmp::FE::assembly::CutIntegrationContext::
                minGeneratedCutVolumeFraction()) {
      ++summary.pruned_volume_regions;
      if (std::isfinite(region.measure) &&
          region.measure > svmp::FE::Real{0.0}) {
        summary.pruned_volume += region.measure;
      }
      continue;
    }
    ++summary.active_volume_regions;
    summary.active_volume += region.measure;
    summary.active_quadrature_points += region.quadrature_points.empty()
        ? 1u
        : region.quadrature_points.size();
    if (!std::isfinite(region.measure)) {
      ++summary.nonfinite_measure_regions;
    }
    if (region.measure < svmp::FE::Real{0.0}) {
      ++summary.negative_measure_regions;
    }
    if (region.quadrature_points.empty()) {
      ++summary.empty_quadrature_regions;
    }
    if (std::isfinite(region.volume_fraction)) {
      summary.min_volume_fraction =
          std::min(summary.min_volume_fraction, region.volume_fraction);
      summary.max_volume_fraction =
          std::max(summary.max_volume_fraction, region.volume_fraction);
    }
    const auto cell = static_cast<std::size_t>(parent_cell);
    if (exact_material) {
      material_coverage[cell] = region.full_cell_equivalent ? CellCoverage::Full : CellCoverage::Cut;
    } else {
      active_fraction[cell] = std::clamp(
          active_fraction[cell] + static_cast<double>(region.volume_fraction), 0.0, 1.0);
    }
  }

  constexpr double fraction_tol = 1.0e-12;
  for (std::size_t cell = 0; cell < n_cells; ++cell) {
    if (!mesh.isOwnedCell(static_cast<svmp::FE::GlobalIndex>(cell))) {
      continue;
    }
    const bool dry = exact_material ? material_coverage[cell] == CellCoverage::Dry
                                    : active_fraction[cell] <= fraction_tol;
    const bool full = exact_material ? material_coverage[cell] == CellCoverage::Full
                                     : active_fraction[cell] >= 1.0 - fraction_tol;
    if (dry) {
      ++summary.inactive_cell_count;
    } else if (full) {
      ++summary.full_active_cell_count;
      ++summary.nonempty_active_cells;
    } else {
      ++summary.cut_cell_count;
      ++summary.nonempty_active_cells;
    }
  }
  if (!std::isfinite(summary.min_volume_fraction)) {
    summary.min_volume_fraction = svmp::FE::Real{0.0};
  }
  if (!std::isfinite(summary.max_volume_fraction)) {
    summary.max_volume_fraction = svmp::FE::Real{0.0};
  }
  return summary;
}

CutAdjacentFacetScaleSummary summarizeCutAdjacentFacetScales(
    const svmp::FE::assembly::CutFacetSetHandle& handle)
{
  CutAdjacentFacetScaleSummary summary;
  summary.metadata_count = handle.facet_metadata.size();
  svmp::FE::Real sum = svmp::FE::Real{0.0};
  for (const auto& metadata : handle.facet_metadata) {
    const auto scale = metadata.stabilization_scale;
    if (!std::isfinite(scale)) {
      ++summary.nonfinite_scale_count;
      continue;
    }
    if (scale <= svmp::FE::Real{0.0}) {
      ++summary.zero_scale_count;
    }
    if (scale >=
        svmp::FE::assembly::CutIntegrationContext::maxCutCellStabilizationScale()) {
      ++summary.capped_scale_count;
    }
    summary.min_scale = std::min(summary.min_scale, scale);
    summary.max_scale = std::max(summary.max_scale, scale);
    sum += scale;
  }
  if (summary.metadata_count > 0u) {
    summary.mean_scale =
        sum / static_cast<svmp::FE::Real>(summary.metadata_count);
  }
  if (!std::isfinite(summary.min_scale)) {
    summary.min_scale = svmp::FE::Real{0.0};
  }
  if (!std::isfinite(summary.max_scale)) {
    summary.max_scale = svmp::FE::Real{0.0};
  }
  return summary;
}

std::vector<svmp::FE::systems::CutInteriorFacetAdjacency>
collectInteriorFacetAdjacencies(const svmp::FE::assembly::IMeshAccess& mesh)
{
  std::vector<svmp::FE::systems::CutInteriorFacetAdjacency> adjacencies;
  adjacencies.reserve(static_cast<std::size_t>(std::max<svmp::FE::GlobalIndex>(
      0, mesh.numInteriorFaces())));
  mesh.forEachInteriorFace(
      [&](svmp::FE::GlobalIndex face_id,
          svmp::FE::GlobalIndex first_cell,
          svmp::FE::GlobalIndex second_cell) {
        adjacencies.push_back(
            svmp::FE::systems::CutInteriorFacetAdjacency{
                .facet = static_cast<svmp::FE::MeshIndex>(face_id),
                .first_cell = static_cast<svmp::FE::MeshIndex>(first_cell),
                .second_cell = static_cast<svmp::FE::MeshIndex>(second_cell)});
      });
  return adjacencies;
}

} // namespace

std::vector<svmp::FE::MeshIndex> activeCutCellsForMarkerAndSide(
    const svmp::FE::assembly::CutIntegrationContext& context,
    int marker,
    LevelSetActiveSide active_side)
{
  std::vector<svmp::FE::MeshIndex> cells;
  const auto metadata =
      context.generatedVolumeMetadataForMarkerAndSide(
          marker, cutIntegrationSide(active_side));
  constexpr svmp::FE::Real full_fraction_tol = svmp::FE::Real{1.0e-12};
  for (const auto* entry : metadata) {
    if (entry == nullptr ||
        entry->parent_entity < static_cast<svmp::FE::MeshIndex>(0) ||
        !std::isfinite(entry->volume_fraction) ||
        entry->volume_fraction <= svmp::FE::Real{0.0} ||
        entry->volume_fraction >= svmp::FE::Real{1.0} - full_fraction_tol) {
      continue;
    }
    cells.push_back(entry->parent_entity);
  }
  std::sort(cells.begin(), cells.end());
  cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
  return cells;
}

namespace {

std::vector<svmp::FE::MeshIndex> activeSupportCellsForMarkerAndSide(
    const svmp::FE::assembly::CutIntegrationContext& context,
    int marker,
    LevelSetActiveSide active_side)
{
  std::vector<svmp::FE::MeshIndex> cells;
  const auto metadata =
      context.generatedVolumeMetadataForMarkerAndSide(
          marker, cutIntegrationSide(active_side));
  for (const auto* entry : metadata) {
    if (entry == nullptr ||
        entry->parent_entity < static_cast<svmp::FE::MeshIndex>(0) ||
        !std::isfinite(entry->volume_fraction) ||
        entry->volume_fraction <= svmp::FE::Real{0.0}) {
      continue;
    }
    cells.push_back(entry->parent_entity);
  }
  std::sort(cells.begin(), cells.end());
  cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
  return cells;
}

std::vector<svmp::FE::systems::CutAdjacentInteriorFacet>
filterCutAdjacentFacetsToActiveSupport(
    const std::vector<svmp::FE::systems::CutAdjacentInteriorFacet>& facets,
    const std::vector<svmp::FE::MeshIndex>& active_support_cells)
{
  std::vector<svmp::FE::systems::CutAdjacentInteriorFacet> active_facets;
  active_facets.reserve(facets.size());
  const auto is_active = [&active_support_cells](svmp::FE::MeshIndex cell) {
    return std::binary_search(
        active_support_cells.begin(), active_support_cells.end(), cell);
  };
  for (const auto& facet : facets) {
    if (is_active(facet.first_cell) && is_active(facet.second_cell)) {
      active_facets.push_back(facet);
    }
  }
  return active_facets;
}

svmp::FE::assembly::CutFacetSetHandle addGeneratedCutAdjacentFacetSet(
    svmp::FE::assembly::CutIntegrationContext& context,
    const svmp::FE::interfaces::LevelSetInterfaceDomain& domain,
    const svmp::FE::assembly::IMeshAccess& mesh,
    LevelSetActiveSide active_side)
{
  const auto active_cut_cells =
      activeCutCellsForMarkerAndSide(context, domain.marker(), active_side);
  const auto& cut_cells =
      active_cut_cells.empty() ? domain.cutCells() : active_cut_cells;
  const auto adjacent_facets =
      svmp::FE::systems::identifyCutAdjacentInteriorFacets(
          cut_cells, collectInteriorFacetAdjacencies(mesh));
  const auto active_support_cells =
      activeSupportCellsForMarkerAndSide(context, domain.marker(), active_side);
  const auto active_adjacent_facets =
      filterCutAdjacentFacetsToActiveSupport(
          adjacent_facets, active_support_cells);
  const auto handle =
      svmp::FE::systems::makeCutAdjacentFacetSetHandle(
          domain.marker(),
          "generated-cut-adjacent-facets",
          active_adjacent_facets);

  svmp::FE::assembly::CutFacetSetHandle stored_handle;
  stored_handle.marker = handle.marker;
  stored_handle.name = handle.name;
  stored_handle.side = cutIntegrationSide(active_side);
  stored_handle.facets = handle.facets;
  stored_handle.facet_metadata.reserve(handle.facet_metadata.size());
  for (const auto& facet : handle.facet_metadata) {
    svmp::FE::assembly::CutFacetSetFacetMetadata metadata;
    metadata.facet = facet.facet;
    metadata.first_cell = facet.first_cell;
    metadata.second_cell = facet.second_cell;
    metadata.stabilization_scale = facet.stabilization_scale;
    metadata.stable_id = facet.stable_id;
    stored_handle.facet_metadata.push_back(metadata);
  }
  stored_handle.stable_id = handle.stable_id;
  context.bindFacetStabilizationScalesForMarkerAndSide(
      stored_handle,
      domain.marker(),
      cutIntegrationSide(active_side));
  return context.addFacetSetHandle(std::move(stored_handle));
}

} // namespace

void logCutTopologyChange(
    const ActiveCutContextRefreshReport& report,
    svmp::FE::timestepping::NewtonOptions::StateSynchronizationPoint point,
    std::optional<std::uint64_t>& previous_topology_key,
    const char* solve_kind)
{
  if (!report.refreshed) {
    return;
  }
  const bool changed =
      previous_topology_key.has_value() &&
      *previous_topology_key != report.topology_key;
  if (changed && svmp::FE::rank_log::oopTraceEnabled()) {
    svmp::FE::logRecord(
        svmp::FE::LogRecord("LevelSetGeometryService", "cut topology changed during a nonlinear solve")
            .diagnostic("cut_topology_change_nonsmooth_event")
            .value("solve_kind", solve_kind)
            .text("event_class", "nonsmooth_cut_topology_change")
            .text("newton_consistency", "not_expected")
            .text("jacobian_validity", "piecewise_smooth_topology_only")
            .value("sync_point", svmp::FE::timestepping::generatedStateSyncPointName(point))
            .value("previous_topology_key", *previous_topology_key)
            .value("topology_key", report.topology_key)
            .value("active_cut_request_policy_key", report.request_policy_key)
            .value("cut_context_revision", report.value_revision)
            .value("cell_count", report.cell_count)
            .value("corner_linearized_cells", report.corner_linearized_cell_count)
            .value("interface_fragments", report.interface_fragments)
            .value("active_volume_regions", report.active_volume_regions)
            .value("active_cut_cells", report.active_cut_cells)
            .value("active_quadrature_points", report.active_quadrature_points)
            .value("domain_interface_quadrature_point_count", report.domain_interface_quadrature_point_count)
            .value("domain_volume_quadrature_point_count", report.domain_volume_quadrature_point_count)
            .value("domain_total_quadrature_point_count", report.domain_total_quadrature_point_count)
            .value("backend_volume_quadrature_point_count", report.backend_volume_quadrature_point_count)
            .value("backend_interface_quadrature_point_count", report.backend_interface_quadrature_point_count)
            .value("backend_total_quadrature_point_count", (report.backend_volume_quadrature_point_count + report.backend_interface_quadrature_point_count))
            .value("backend_elapsed_seconds", report.backend_elapsed_seconds)
            .text("generated_cell_work_scope", "summed_rank_local_including_ghost_cells")
            .value("generated_cell_cache_hits", report.generated_cell_cache_hits)
            .value("generated_cell_cache_misses", report.generated_cell_cache_misses)
            .value("generated_cell_cache_unchanged_dof_hits", report.generated_cell_cache_unchanged_dof_hits)
            .value("generated_cell_refresh_candidates", report.generated_cell_refresh_candidates)
            .value("generated_cell_directly_affected", report.generated_cell_directly_affected)
            .value("generated_cell_affected_neighborhood", report.generated_cell_affected_neighborhood)
            .value("generated_domain_cache_hits", report.generated_domain_cache_hits)
            .value("linear_full_cell_fast_path_cells", report.linear_full_cell_fast_path_count)
            .value("process_vm_kb", report.process_vm_kb)
            .value("process_rss_kb", report.process_rss_kb)
            .value("basis_cache_entries", report.basis_cache_entries)
            .text("cut_adjacent_scope", "summed_rank_local_including_ghost_cells")
            .value("cut_adjacent_facets", report.cut_adjacent_facets)
            .value("negative_volume", report.negative_volume)
            .value("negative_reference_volume", report.negative_volume)
            .value("negative_physical_volume", report.negative_physical_volume)
            .value("positive_volume", report.positive_volume)
            .value("positive_reference_volume", report.positive_volume)
            .value("positive_physical_volume", report.positive_physical_volume)
            .rootOnly());
  }
  previous_topology_key = report.topology_key;
}

namespace {

void logCornerLinearizedCutWarningOnce(
    const ActiveCutVolumeRequest& request,
    const svmp::FE::level_set::LevelSetGeneratedInterfaceResult& result,
    std::size_t global_corner_linearized_cell_count,
    std::size_t global_cell_count)
{
  if (global_corner_linearized_cell_count == 0u) {
    return;
  }

  static std::set<std::string> warned_keys;
  const std::string key = request.level_set_field_name + "|" +
                          request.domain_id + "|" +
                          std::to_string(result.interface_marker);
  if (!warned_keys.insert(key).second) {
    return;
  }

  svmp::FE::logRecord(
      svmp::FE::LogRecord("LevelSetGeometryService", "generated interface uses corner-linearized cut geometry", svmp::FE::LogLevel::WARNING)
          .diagnostic("high_order_level_set_cut_uses_corners")
          .value("marker", result.interface_marker)
          .quoted("field", request.level_set_field_name)
          .quoted("domain_id", request.domain_id)
          .value("corner_linearized_cells", global_corner_linearized_cell_count)
          .value("cell_count", global_cell_count)
          .value("max_cell_node_count", result.max_cell_node_count)
          .value("max_corner_node_count", result.max_corner_node_count)
          .rootOnly());
}

} // namespace

std::uint64_t requireActiveCutRequestConsensus(
    const svmp::FE::systems::FESystem& system,
    const std::vector<ActiveCutVolumeRequest>& requests)
{
  if (requests.size() >
      static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max())) {
    throw std::runtime_error(
        "Active-cut request count exceeds the collective contract range.");
  }
  const auto comm = systems::activeCollectiveCommunicator(system);
  const auto local_count = static_cast<std::uint64_t>(requests.size());
  const auto local_policy_fingerprint =
      activeCutVolumeRequestPolicyKey(requests);

  // Always execute both fixed-order reductions before diagnosing either
  // mismatch.  The count is exact; the 64-bit policy key is a bounded
  // fingerprint of request semantics, not a collision-proof proof.
  const auto [minimum_count, maximum_count] =
      globalMinMaxUint64(local_count, comm);
  const auto [minimum_policy, maximum_policy] =
      globalMinMaxUint64(local_policy_fingerprint, comm);
  if (minimum_count != maximum_count) {
    throw std::runtime_error(
        "Active-cut request counts differ across the FE communicator before refresh collective entry.");
  }
  if (minimum_policy != maximum_policy) {
    throw std::runtime_error(
        "Active-cut request policy fingerprints differ across the FE communicator before refresh collective entry.");
  }
  return local_policy_fingerprint;
}

namespace {

std::string formatImplicitCutBackendCounts(
    const std::array<std::size_t, 5>& counts)
{
  using Backend = svmp::FE::level_set::ImplicitCutQuadratureBackend;
  constexpr std::array<Backend, 5> backends{
      Backend::LinearCorner,
      Backend::SayeHyperrectangle,
      Backend::HighOrderSubcell,
      Backend::MomentFit,
      Backend::Auto};

  std::ostringstream oss;
  bool first = true;
  for (std::size_t i = 0; i < backends.size(); ++i) {
    if (counts[i] == 0u) {
      continue;
    }
    if (!first) {
      oss << ",";
    }
    first = false;
    oss << svmp::FE::level_set::implicitCutQuadratureBackendName(backends[i])
        << ":" << counts[i];
  }
  return first ? std::string{"none"} : oss.str();
}

std::size_t implicitCutQualificationIndex(
    svmp::FE::level_set::ImplicitCutQuadratureBackendQualification qualification) noexcept
{
  using Qualification =
      svmp::FE::level_set::ImplicitCutQuadratureBackendQualification;
  switch (qualification) {
  case Qualification::Unavailable:
    return 0u;
  case Qualification::Experimental:
    return 1u;
  case Qualification::ProductionQualified:
    return 2u;
  }
  return 0u;
}

std::string formatImplicitCutBackendQualificationCounts(
    const std::array<std::size_t, 3>& counts)
{
  using Qualification =
      svmp::FE::level_set::ImplicitCutQuadratureBackendQualification;
  constexpr std::array<Qualification, 3> qualifications{
      Qualification::Unavailable,
      Qualification::Experimental,
      Qualification::ProductionQualified};

  std::ostringstream oss;
  bool first = true;
  for (std::size_t i = 0; i < qualifications.size(); ++i) {
    if (counts[i] == 0u) {
      continue;
    }
    if (!first) {
      oss << ",";
    }
    first = false;
    oss << svmp::FE::level_set::implicitCutQuadratureBackendQualificationName(
               qualifications[i])
        << ":" << counts[i];
  }
  return first ? std::string{"none"} : oss.str();
}

svmp::FE::level_set::ImplicitCutQuadratureBackend
selectedImplicitCutBackendForCell(
    svmp::FE::level_set::ImplicitCutQuadratureBackend requested_backend,
    svmp::FE::level_set::ImplicitCutFallbackPolicy fallback_policy,
    int mesh_dimension,
    svmp::FE::ElementType element_type) noexcept
{
  using Backend = svmp::FE::level_set::ImplicitCutQuadratureBackend;
  using Fallback = svmp::FE::level_set::ImplicitCutFallbackPolicy;

  if (requested_backend == Backend::Auto) {
    if (svmp::FE::level_set::implicitCutQuadratureBackendCapability(
            Backend::SayeHyperrectangle,
            mesh_dimension,
            element_type)
            .supports_element_type) {
      return Backend::SayeHyperrectangle;
    }
    if (svmp::FE::level_set::implicitCutQuadratureBackendCapability(
            Backend::HighOrderSubcell,
            mesh_dimension,
            element_type)
            .supports_element_type) {
      return Backend::HighOrderSubcell;
    }
    return Backend::Auto;
  }

  if (svmp::FE::level_set::implicitCutQuadratureBackendCapability(
          requested_backend,
          mesh_dimension,
          element_type)
          .supports_element_type) {
    return requested_backend;
  }

  if (fallback_policy == Fallback::LinearCorner &&
      svmp::FE::level_set::implicitCutQuadratureBackendCapability(
          Backend::LinearCorner,
          mesh_dimension,
          element_type)
          .supports_element_type) {
    return Backend::LinearCorner;
  }

  return requested_backend;
}

std::array<std::size_t, 3> localImplicitCutBackendQualificationCounts(
    const svmp::FE::assembly::IMeshAccess& mesh,
    svmp::FE::level_set::ImplicitCutQuadratureBackend requested_backend,
    svmp::FE::level_set::ImplicitCutFallbackPolicy fallback_policy)
{
  std::array<std::size_t, 3> counts{};
  mesh.forEachOwnedCell([&](svmp::FE::GlobalIndex cell_id) {
    const auto element_type = mesh.getCellType(cell_id);
    const auto selected_backend =
        selectedImplicitCutBackendForCell(
            requested_backend,
            fallback_policy,
            mesh.dimension(),
            element_type);
    const auto capability =
        svmp::FE::level_set::implicitCutQuadratureBackendCapability(
            selected_backend,
            mesh.dimension(),
            element_type);
    ++counts[implicitCutQualificationIndex(capability.qualification)];
  });
  return counts;
}

} // namespace

std::vector<double> evaluateVertexField(
    const svmp::FE::systems::FESystem& system,
    const svmp::Mesh& mesh,
    svmp::FE::FieldId field,
    const svmp::FE::systems::SystemStateView& state,
    std::size_t components,
    std::string_view action)
{
  const auto n_vertices = mesh.n_vertices();
  std::vector<double> values(n_vertices * components, 0.0);
  const bool use_vertex_fast_path =
      !parseBoolEnv("SVMP_DISABLE_VERTEX_FIELD_FAST_PATH", false);
  if (use_vertex_fast_path && system.evaluateFieldAtVertices(
          field,
          state,
          static_cast<svmp::FE::GlobalIndex>(n_vertices),
          std::span<double>(values.data(), values.size()))) {
    return values;
  }

  const int mesh_dim = mesh.dim();
  const auto& coords = mesh.X_ref();
  for (std::size_t v = 0; v < n_vertices; ++v) {
    std::array<svmp::FE::Real, 3> point{0.0, 0.0, 0.0};
    for (int d = 0; d < mesh_dim; ++d) {
      point[static_cast<std::size_t>(d)] =
          static_cast<svmp::FE::Real>(
              coords[v * static_cast<std::size_t>(mesh_dim) +
                     static_cast<std::size_t>(d)]);
    }
    const auto value = system.evaluateFieldAtPoint(field, state, point);
    if (!value) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Could not evaluate field at mesh vertex while " +
          std::string(action) + ".");
    }
    for (std::size_t c = 0; c < components; ++c) {
      values[v * components + c] = static_cast<double>((*value)[c]);
    }
  }
  return values;
}

namespace {

ActiveLevelSetMeshFieldCheckpoint captureActiveLevelSetMeshFields(
    const LevelSetGeometryHost& sim,
    const std::vector<ActiveCutVolumeRequest>& requests)
{
  ActiveLevelSetMeshFieldCheckpoint checkpoint;
  if (!sim.primary_mesh) {
    return checkpoint;
  }
  auto& mesh = *sim.primary_mesh;
  checkpoint.valid = true;
  checkpoint.revisions = mesh.event_bus().revision_state();
  std::set<std::string> visited_fields;
  for (const auto& request : requests) {
    if (!visited_fields.insert(request.level_set_field_name).second ||
        !mesh.has_field(
            svmp::EntityKind::Vertex, request.level_set_field_name)) {
      continue;
    }
    const auto handle = mesh.field_handle(
        svmp::EntityKind::Vertex, request.level_set_field_name);
    if (mesh.field_type(handle) != svmp::FieldScalarType::Float64) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Cannot checkpoint a non-Float64 active level-set mesh field.");
    }
    ActiveLevelSetMeshFieldCheckpoint::Field field;
    field.name = request.level_set_field_name;
    field.components = mesh.field_components(handle);
    field.entity_count = mesh.field_entity_count(handle);
    const auto value_count = field.components * field.entity_count;
    const auto* data = static_cast<const double*>(mesh.field_data(handle));
    if (value_count > 0u && data == nullptr) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Cannot checkpoint an empty active level-set mesh field.");
    }
    if (value_count > 0u) {
      field.values.assign(data, data + value_count);
    }
    checkpoint.fields.push_back(std::move(field));
  }
  return checkpoint;
}

void restoreActiveLevelSetMeshFields(
    const LevelSetGeometryHost& sim,
    const ActiveLevelSetMeshFieldCheckpoint& checkpoint)
{
  if (!checkpoint.valid) {
    return;
  }
  if (!sim.primary_mesh) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Cannot restore active level-set mesh fields without the checkpointed mesh.");
  }
  auto& mesh = *sim.primary_mesh;
  for (const auto& field : checkpoint.fields) {
    if (!mesh.has_field(svmp::EntityKind::Vertex, field.name)) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] A checkpointed active level-set mesh field disappeared during maintenance.");
    }
    const auto handle =
        mesh.field_handle(svmp::EntityKind::Vertex, field.name);
    if (mesh.field_type(handle) != svmp::FieldScalarType::Float64 ||
        mesh.field_components(handle) != field.components ||
        mesh.field_entity_count(handle) != field.entity_count) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] A checkpointed active level-set mesh field changed layout during maintenance.");
    }
    auto* data = static_cast<double*>(mesh.field_data(handle));
    if (!field.values.empty() && data == nullptr) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] A checkpointed active level-set mesh field has no restore storage.");
    }
    if (!field.values.empty()) {
      std::copy(field.values.begin(), field.values.end(), data);
    }
  }
  if (!checkpoint.fields.empty()) {
    mesh.event_bus().notify(svmp::MeshEvent::FieldsChanged);
  }
  mesh.event_bus().restore_revision_state(checkpoint.revisions);
}

} // namespace

std::size_t syncActiveLevelSetVertexFieldsFromSolution(
    const LevelSetGeometryHost& sim,
    const std::vector<ActiveCutVolumeRequest>& requests,
    std::span<const svmp::FE::Real> fe_solution)
{
  if (!sim.fe_system || !sim.primary_mesh || requests.empty()) {
    return 0u;
  }

  auto& system = *sim.fe_system;
  auto& mesh = *sim.primary_mesh;
  const auto n_vertices =
      static_cast<svmp::FE::GlobalIndex>(mesh.n_vertices());
  std::set<std::string> visited_fields;
  std::size_t changed_fields = 0u;

  for (const auto& request : requests) {
    if (!visited_fields.insert(request.level_set_field_name).second) {
      continue;
    }
    if (!mesh.has_field(svmp::EntityKind::Vertex,
                        request.level_set_field_name)) {
      continue;
    }

    const auto field = system.findFieldByName(request.level_set_field_name);
    if (field == svmp::FE::INVALID_FIELD_ID) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Active level-set support refresh could not find FE field '" +
          request.level_set_field_name + "'.");
    }
    const auto& rec = system.fieldRecord(field);
    if (rec.components != 1) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Active level-set support refresh requires scalar FE field '" +
          rec.name + "'.");
    }
    (void)levelSetFieldCoefficients(system, field, fe_solution);

    const auto handle = mesh.field_handle(
        svmp::EntityKind::Vertex, request.level_set_field_name);
    if (mesh.field_type(handle) != svmp::FieldScalarType::Float64 ||
        mesh.field_components(handle) < 1u ||
        mesh.field_entity_count(handle) <
            static_cast<std::size_t>(n_vertices)) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Active level-set support refresh requires a scalar Float64 vertex mesh field.");
    }
    auto* data = static_cast<double*>(mesh.field_data(handle));
    if (data == nullptr) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Active level-set support refresh found an empty vertex mesh field.");
    }

    const auto components = mesh.field_components(handle);
    bool field_changed = false;
    svmp::FE::systems::SystemStateView state_view{};
    state_view.u = fe_solution;
    const auto sampled =
        evaluateVertexField(system,
                            mesh,
                            field,
                            state_view,
                            1u,
                            "refreshing active level-set support");
    for (svmp::FE::GlobalIndex vertex = 0; vertex < n_vertices; ++vertex) {
      const auto vertex_index = static_cast<std::size_t>(vertex);
      const auto value = sampled[vertex_index];
      auto& target = data[vertex_index * components];
      if (target != value) {
        target = value;
        field_changed = true;
      }
    }
    if (field_changed) {
      ++changed_fields;
    }
  }

  if (changed_fields > 0u) {
    mesh.event_bus().notify(svmp::MeshEvent::FieldsChanged);
  }

  return changed_fields;
}

bool fullCellPointsRequested(const environment::EnvironmentNameRegistry& names,
                             std::string_view name)
{
  const char* value = names.value(name);
  return value != nullptr && value[0] != '\0' && value[0] != '0';
}

namespace {

// A classified full cell can rematerialize its quadrature from the parent mesh.
bool snapshotMayStoreFullCellsClassificationOnly(
    const LevelSetGeometryHost& sim)
{
  static const bool keep_points = fullCellPointsRequested(
      environment::EnvironmentNameRegistry::solver(), "SVMP_KEEP_FULL_CELL_POINTS");
  return !keep_points &&
         !sim.consumer_requires_full_cell_volume_points;
}

// Incremental cut-geometry rebuilds reuse, from one rebuild to the next,
// the work for cells whose inputs did not change (bitwise identical results).
// SVMP_DISABLE_INCREMENTAL_REBUILD=1 rebuilds everything;
// SVMP_INCREMENTAL_REBUILD_SELF_CHECK=1 also rebuilds everything from scratch
// and fails unless the incremental result is identical bit for bit.
bool incrementalRebuildEnabled()
{
  static const bool enabled =
      !parseBoolEnv("SVMP_DISABLE_INCREMENTAL_REBUILD", false);
  return enabled;
}

bool incrementalRebuildSelfCheckEnabled()
{
  static const bool enabled =
      incrementalRebuildEnabled() &&
      parseBoolEnv("SVMP_INCREMENTAL_REBUILD_SELF_CHECK", false);
  return enabled;
}

void addCutGeometryContextMemory(
    svmp::FE::LogRecord& record,
    const std::string& prefix,
    const svmp::FE::assembly::CutIntegrationContext* context)
{
  namespace report = svmp::FE::assembly::memory_report;
  if (context == nullptr) {
    record.integer(prefix + "_mb", 0);
    return;
  }
  report::addContext(record, prefix, report::contextStorage(*context));
  std::size_t index = 0u;
  for (const auto& snapshot : context->levelSetGeometrySnapshots()) {
    if (snapshot) {
      report::addSnapshot(record,
                          prefix + "_snapshot" + std::to_string(index),
                          report::snapshotStorage(*snapshot));
    }
    ++index;
  }
}

void addCutGeometryLifecycleMemory(
    svmp::FE::LogRecord& record,
    const svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle)
{
  namespace report = svmp::FE::assembly::memory_report;
  const auto storage = lifecycle.storage();
  record.real("lifecycle_cells_mb", report::megabytes(storage.cell_cache_bytes))
      .value("lifecycle_cell_points", storage.cell_cache_region_points)
      .real("lifecycle_domain_mb", report::megabytes(storage.domain_cache_bytes))
      .value("lifecycle_domain_points", storage.domain_cache_region_points)
      .real("lifecycle_adjacency_mb", report::megabytes(storage.adjacency_bytes))
      .real("lifecycle_backup_mb",
            report::megabytes(storage.transaction_backup_bytes));
}

// ---- ghost-layer audit (diagnostics only) ----------------------------------
//
// SVMP_AUDIT_GHOST_LAYERS=1 prints, on every rank, how the generated cut
// geometry is distributed over the ghost layers (face-adjacency distance from
// the owned cells; owned cells are layer 0).
// SVMP_AUDIT_WITHHOLD_GHOST_CUT_LAYERS=k removes the generated fragments,
// volume regions and sensitivity records of ghost cells beyond layer k from
// the domain every downstream consumer reads (snapshot, active boundary,
// context, constraints, assembly, ...), to find which consumers need cut data
// how deep into the halo; it acts after the production restriction to
// ActiveCutVolumeRequest::generated_cut_ghost_layers (set that to -1 to audit
// against every layer).  It is an audit tool.
constexpr int kGhostLayerAuditBuckets = 16;

} // namespace

std::vector<int> ghostCellLayers(
    const svmp::FE::assembly::IMeshAccess& mesh)
{
  const auto n_cells = static_cast<std::size_t>(
      std::max<svmp::FE::GlobalIndex>(0, mesh.numCells()));
  std::vector<int> layer(n_cells, std::numeric_limits<int>::max());
  std::vector<std::vector<svmp::FE::GlobalIndex>> neighbors(n_cells);
  mesh.forEachInteriorFace([&](svmp::FE::GlobalIndex,
                               svmp::FE::GlobalIndex a,
                               svmp::FE::GlobalIndex b) {
    if (a < 0 || b < 0 || static_cast<std::size_t>(a) >= n_cells ||
        static_cast<std::size_t>(b) >= n_cells) {
      return;
    }
    neighbors[static_cast<std::size_t>(a)].push_back(b);
    neighbors[static_cast<std::size_t>(b)].push_back(a);
  });
  std::vector<svmp::FE::GlobalIndex> frontier;
  for (std::size_t cell = 0; cell < n_cells; ++cell) {
    if (mesh.isOwnedCell(static_cast<svmp::FE::GlobalIndex>(cell))) {
      layer[cell] = 0;
      frontier.push_back(static_cast<svmp::FE::GlobalIndex>(cell));
    }
  }
  int depth = 0;
  while (!frontier.empty()) {
    ++depth;
    std::vector<svmp::FE::GlobalIndex> next;
    for (const auto cell : frontier) {
      for (const auto neighbor : neighbors[static_cast<std::size_t>(cell)]) {
        auto& value = layer[static_cast<std::size_t>(neighbor)];
        if (value == std::numeric_limits<int>::max()) {
          value = depth;
          next.push_back(neighbor);
        }
      }
    }
    frontier.swap(next);
  }
  return layer;
}

namespace {

[[nodiscard]] std::size_t ghostLayerBucket(int layer) noexcept
{
  return static_cast<std::size_t>(
      std::min(layer, kGhostLayerAuditBuckets - 1));
}

std::string ghostLayerHistogramText(
    const std::array<std::size_t, kGhostLayerAuditBuckets>& counts)
{
  std::string text = "[";
  for (std::size_t i = 0; i < counts.size(); ++i) {
    text += (i == 0 ? "" : ",") + std::to_string(counts[i]);
  }
  return text + "]";
}

} // namespace

// Removes the generated fragments, volume regions and sensitivity records of
// cells beyond face layer `keep_layers` (layers from ghostCellLayers) from
// the domain, keeping the order of the rest.
GhostCutWithholding withholdGhostCutLayersBeyond(
    svmp::FE::interfaces::LevelSetInterfaceDomain& domain,
    const std::vector<int>& layers,
    int keep_layers)
{
  const auto layer_of = [&](svmp::FE::MeshIndex cell) {
    return cell >= 0 && static_cast<std::size_t>(cell) < layers.size()
               ? layers[static_cast<std::size_t>(cell)]
               : std::numeric_limits<int>::max();
  };
  GhostCutWithholding withheld;
  svmp::FE::interfaces::LevelSetInterfaceDomain kept(domain.request());
  for (const auto& fragment : domain.fragments()) {
    if (layer_of(fragment.parent_cell) > keep_layers) {
      ++withheld.fragments;
      continue;
    }
    kept.addFragment(fragment);
  }
  for (const auto& region : domain.volumeRegions()) {
    if (layer_of(region.parent_cell) > keep_layers) {
      ++withheld.regions;
      continue;
    }
    kept.addVolumeRegion(region);
  }
  for (const auto& record : domain.sensitivityRecords()) {
    if (layer_of(record.parent_cell) > keep_layers) {
      ++withheld.sensitivity_records;
      continue;
    }
    kept.addSensitivityRecord(record);
  }
  domain = std::move(kept);
  return withheld;
}

namespace {

void auditGhostLayers(
    const svmp::FE::assembly::IMeshAccess& mesh,
    svmp::FE::interfaces::LevelSetInterfaceDomain& domain,
    const svmp::FE::systems::CollectiveCommunicator& comm,
    std::string_view domain_id)
{
  const bool print = parseBoolEnv("SVMP_AUDIT_GHOST_LAYERS", false);
  const char* withhold_text =
      environment::value("SVMP_AUDIT_WITHHOLD_GHOST_CUT_LAYERS");
  const bool withhold =
      withhold_text != nullptr && withhold_text[0] != '\0';
  if (!print && !withhold) {
    return;
  }
  const int keep_layers = withhold ? std::atoi(withhold_text) : 0;
  const auto layers = ghostCellLayers(mesh);
  const auto layer_of = [&](svmp::FE::MeshIndex cell) {
    return cell >= 0 && static_cast<std::size_t>(cell) < layers.size()
               ? layers[static_cast<std::size_t>(cell)]
               : std::numeric_limits<int>::max();
  };
  std::array<std::size_t, kGhostLayerAuditBuckets> cells{};
  std::array<std::size_t, kGhostLayerAuditBuckets> cut_cells{};
  std::array<std::size_t, kGhostLayerAuditBuckets> fragments{};
  std::array<std::size_t, kGhostLayerAuditBuckets> regions{};
  for (const auto layer : layers) {
    ++cells[ghostLayerBucket(layer)];
  }
  std::vector<std::uint8_t> is_cut(layers.size(), 0u);
  for (const auto& fragment : domain.fragments()) {
    ++fragments[ghostLayerBucket(layer_of(fragment.parent_cell))];
    if (fragment.parent_cell >= 0 &&
        static_cast<std::size_t>(fragment.parent_cell) < is_cut.size()) {
      is_cut[static_cast<std::size_t>(fragment.parent_cell)] = 1u;
    }
  }
  for (std::size_t cell = 0; cell < is_cut.size(); ++cell) {
    if (is_cut[cell] != 0u) {
      ++cut_cells[ghostLayerBucket(layers[cell])];
    }
  }
  for (const auto& region : domain.volumeRegions()) {
    ++regions[ghostLayerBucket(layer_of(region.parent_cell))];
  }
  if (print) {
    svmp::FE::logRecord(
        svmp::FE::LogRecord("LevelSetGeometryService", "ghost-layer audit")
            .diagnostic("ghost_layer_audit")
            .quoted("domain_id", domain_id)
            .value("rank", comm.rank())
            .value("cells_by_layer", ghostLayerHistogramText(cells))
            .value("cut_cells_by_layer", ghostLayerHistogramText(cut_cells))
            .value("fragments_by_layer", ghostLayerHistogramText(fragments))
            .value("regions_by_layer", ghostLayerHistogramText(regions)));
  }
  if (!withhold) {
    return;
  }
  const auto withheld =
      withholdGhostCutLayersBeyond(domain, layers, keep_layers);
  const auto withheld_fragments = withheld.fragments;
  const auto withheld_regions = withheld.regions;
  const auto withheld_sensitivity = withheld.sensitivity_records;
  svmp::FE::logRecord(
      svmp::FE::LogRecord("LevelSetGeometryService", "ghost-layer cut withholding")
          .diagnostic("ghost_layer_audit_withhold")
          .quoted("domain_id", domain_id)
          .value("keep_layers", keep_layers)
          .value("withheld_fragments", globalSumSize(withheld_fragments, comm))
          .value("withheld_regions", globalSumSize(withheld_regions, comm))
          .value("withheld_sensitivity_records", globalSumSize(withheld_sensitivity, comm))
          .rootOnly());
}

// A cell evaluator caches its last field coefficients. Each snapshot worker
// gets its own evaluator while retaining the backend selected for each rule.
interfaces::LevelSetGeometryScalarEvaluator
nodalSnapshotEvaluator(std::shared_ptr<LevelSetCellEvaluator> field)
{
  const auto linear = [](const geometry::CutQuadratureProvenance& p) {
    const auto& backend = p.selected_implicit_quadrature_backend;
    if (backend == "LinearCorner")
      return true;
    if (backend == "SayeHyperrectangle" || backend == "HighOrderSubcell")
      return false;
    throw std::runtime_error(
        "Authoritative level-set geometry rule has an unsupported represented implicit backend '" + backend +
        "'.");
  };
  interfaces::LevelSetGeometryScalarEvaluator scalar;
  scalar.value = [field, linear](GlobalIndex cell, const std::array<Real, 3>& xi, const auto& p) {
    return linear(p) ? field->evaluateLinearCornerValue(cell, xi) : field->evaluate(cell, xi).value;
  };
  scalar.reference_gradient = [field, linear](GlobalIndex cell, const std::array<Real, 3>& xi,
                                              const auto& p) {
    return linear(p) ? field->evaluateLinearCorner(cell, xi).reference_gradient
                     : field->evaluate(cell, xi).reference_gradient;
  };
  scalar.make_concurrent_copy = [field]() {
    return nodalSnapshotEvaluator(std::make_shared<LevelSetCellEvaluator>(*field));
  };
  return scalar;
}

} // namespace

ActiveCutContextRefreshReport refreshActiveCutIntegrationContextFromSolution(
    const LevelSetGeometryHost& sim,
    const std::vector<ActiveCutVolumeRequest>& active_cut_requests,
    std::span<const svmp::FE::Real> fe_solution,
    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
    const char* provenance,
    const char* solution_source,
    bool request_consensus_already_checked)
{
  ActiveCutContextRefreshReport report{};
  const auto& requests = active_cut_requests;
  if (!sim.fe_system) {
    if (!requests.empty()) {
      throw std::runtime_error(
          "Active-cut refresh has configured requests but no FE system; communicator consensus is unavailable.");
    }
    return report;
  }
  report.request_policy_key =
      request_consensus_already_checked
          ? activeCutVolumeRequestPolicyKey(requests)
          : requireActiveCutRequestConsensus(*sim.fe_system, requests);
  if (requests.empty()) {
    return report;
  }

  const auto comm = systems::activeCollectiveCommunicator(*sim.fe_system);
  std::size_t synchronized_level_set_fields{0u};
  std::shared_ptr<svmp::FE::assembly::CutIntegrationContext> context;
  std::vector<ActiveCutTopologySnapshotBinding> topology_bindings;
  // The cut-structure keys of the non-LinearCorner requests, which the
  // bindings point into (reserved, so the pointers stay valid).
  std::vector<std::map<svmp::FE::GlobalIndex, std::uint64_t>>
      cell_structure_keys;
  std::exception_ptr local_refresh_preparation_failure;
  try {
    synchronized_level_set_fields =
        syncActiveLevelSetVertexFieldsFromSolution(
            sim, requests, fe_solution);
    // The new context reuses the rule storage of the contexts it replaces
    // (CutIntegrationContext::makeReplacing()).
    context = svmp::FE::assembly::CutIntegrationContext::makeReplacing(
        sim.fe_system->cutIntegrationContext());
    topology_bindings.reserve(requests.size());
    cell_structure_keys.reserve(requests.size());
  } catch (...) {
    local_refresh_preparation_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_refresh_preparation_failure,
      comm,
      "active_cut_source_sync_before_snapshot_build");
  report.refreshed = true;
  const auto& mesh_access = sim.fe_system->meshAccess();
  // Every rank decides alike: the assembler policy and the deck are shared.
  const bool keep_every_ghost_cut_layer =
      comm.size() <= 1 || generatedCutNeedsEveryGhostLayer(sim, requests);
  if (cutGeometryMemoryReportEnabled()) {
    logCutGeometryMemory(
        "refresh_begin", [&](svmp::FE::LogRecord& record) {
          addCutGeometryLifecycleMemory(record, lifecycle);
          addCutGeometryContextMemory(
              record, "installed", sim.fe_system->cutIntegrationContext());
        });
  }

  for (const auto& request : requests) {
    const auto backend_start = Clock::now();
    std::optional<
        svmp::FE::level_set::LevelSetGeneratedInterfaceOptions>
        options_storage;
    std::optional<
        svmp::FE::level_set::LevelSetGeneratedInterfaceResult>
        result_storage;
    std::exception_ptr local_build_failure;
    try {
      auto& options = options_storage.emplace(
          generatedInterfaceOptionsForActiveCut(
              request, mesh_access.dimension()));
      result_storage.emplace(
          lifecycle.build(*sim.fe_system, options, fe_solution));
      if (!result_storage->success) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Generated active-domain "
            "interface '" + request.domain_id +
            "' for level-set field '" + request.level_set_field_name +
            "' failed: " + result_storage->diagnostic);
      }
    } catch (...) {
      local_build_failure = std::current_exception();
    }
    const auto local_backend_seconds = secondsSince(backend_start);
    requireCollectivePhasePreparation(
        local_build_failure,
        comm,
        "active_cut_lifecycle_build");
    const auto backend_timing =
        reduceOutputTiming(local_backend_seconds, comm);
    auto& options = *options_storage;
    auto& result = *result_storage;
    const auto material = lifecycle.materialSource(request.domain_id);
    // A carried trajectory and its regional basis refer to the producer's
    // frozen domain on every locally visible parent, including ghosts.
    const int kept_ghost_cut_layers =
        material || keep_every_ghost_cut_layer ? -1 : request.generated_cut_ghost_layers;
    GhostCutWithholding ghost_cut_withheld;
    std::exception_ptr local_ghost_restriction_failure;
    try {
      if (kept_ghost_cut_layers >= 0) {
        ghost_cut_withheld = withholdGhostCutLayersBeyond(
            result.domain, ghostCellLayers(mesh_access),
            kept_ghost_cut_layers);
      }
    } catch (...) {
      local_ghost_restriction_failure = std::current_exception();
    }
    requireCollectivePhasePreparation(
        local_ghost_restriction_failure,
        comm,
        "active_cut_ghost_layer_restriction");
    const auto global_withheld_ghost_cut_fragments =
        globalSumSize(ghost_cut_withheld.fragments, comm);
    const auto global_withheld_ghost_cut_regions =
        globalSumSize(ghost_cut_withheld.regions, comm);
    auditGhostLayers(mesh_access, result.domain, comm, request.domain_id);
    if (svmp::FE::geometryThreadsSelfCheckEnabled()) {
      // Every rank reads the same environment, so the reduction is matched.
      svmp::FE::logRecord(
          svmp::FE::LogRecord("LevelSetGeometryService", "geometry-thread self-check")
              .diagnostic("geometry_threads_self_check")
              .text("stage", "generated_cells")
              .quoted("domain_id", request.domain_id)
              .text("identical", "1")
              .value("checked_cells", globalSumSize(result.thread_self_checked_cell_count, comm))
              .rootOnly());
    }
    if (cutGeometryMemoryReportEnabled()) {
      logCutGeometryMemory(
          "after_lifecycle_build", [&](svmp::FE::LogRecord& record) {
            addCutGeometryLifecycleMemory(record, lifecycle);
            svmp::FE::assembly::memory_report::addDomain(
                record,
                "result_domain",
                svmp::FE::assembly::memory_report::domainStorage(
                    result.domain));
          });
    }
    const bool local_missing_source_topology =
        std::any_of(
            result.domain.fragments().begin(),
            result.domain.fragments().end(),
            [](const auto& fragment) {
              return fragment.parent_corner_topology_key == 0u;
            }) ||
        std::any_of(
            result.domain.volumeRegions().begin(),
            result.domain.volumeRegions().end(),
            [](const auto& region) {
              return region.parent_corner_topology_key == 0u;
            });
    if (globalAnyBool(local_missing_source_topology, comm)) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Generated active-domain geometry is missing its epoch-free parent-corner topology descriptor.");
    }
    const auto [source_revision_it, source_revision_inserted] =
        report.evaluated_state_source_revisions.emplace(
            result.interface_marker, result.value_revision);
    if ((!source_revision_inserted &&
         source_revision_it->second != result.value_revision) ||
        result.value_revision == 0u) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Generated active-domain geometry "
          "did not produce a unique nonzero evaluated-state source revision "
          "for its interface marker.");
    }
    validateEquationLevelCutVolumeConsumer(
        sim, *sim.fe_system, request, result.interface_marker);

    // The lifecycle retains ghost-cell rules in result.domain/result.summary
    // for distributed assembly.  Only the owned view may enter global
    // physical and topology totals.
    const auto summary = result.owned_summary;
    const auto active_summary = summarizeActiveSideRegions(
        result.domain,
        request.active_side,
        mesh_access);
    const auto raw_active_volume =
        request.active_side == LevelSetActiveSide::Negative
            ? summary.negative_volume_measure
            : summary.positive_volume_measure;
    const auto active_volume = active_summary.active_volume;
    const auto global_raw_active_volume = static_cast<svmp::FE::Real>(
        globalSumDouble(static_cast<double>(raw_active_volume), comm));
    const auto global_active_volume = static_cast<svmp::FE::Real>(
        globalSumDouble(static_cast<double>(active_volume), comm));
    if (!(global_active_volume > svmp::FE::Real{0.0})) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Active-domain cut context marker=" +
          std::to_string(result.interface_marker) + " field='" +
          request.level_set_field_name + "' domain_id='" + request.domain_id +
          "' active_side=" + activeSideName(request.active_side) +
          " isovalue=" + std::to_string(request.isovalue) +
          (result.domain.hasExactMaterialGeometry()
               ? " has zero represented active material volume."
               : " has zero retained active volume after generated cut-volume pruning."));
    }
    const auto topology_key = cutContextTopologyKey(result.domain);
    const auto& domain_request = result.domain.request();
    report.value_revision = result.value_revision;
    const auto global_interface_fragments =
        globalSumSize(summary.fragment_count, comm);
    const auto global_active_interface_fragments =
        globalSumSize(summary.active_fragment_count, comm);
    const auto global_interface_quadrature_points =
        globalSumSize(summary.quadrature_point_count, comm);
    const auto global_domain_volume_quadrature_points =
        globalSumSize(summary.volume_quadrature_point_count, comm);
    const auto global_domain_total_quadrature_points =
        globalSumSize(summary.total_quadrature_point_count, comm);
    const auto global_active_volume_regions =
        globalSumSize(active_summary.active_volume_regions, comm);
    const auto global_raw_active_volume_regions =
        globalSumSize(summary.active_volume_region_count, comm);
    const auto global_pruned_volume_regions =
        globalSumSize(active_summary.pruned_volume_regions, comm);
    const auto global_pruned_volume = static_cast<svmp::FE::Real>(
        globalSumDouble(static_cast<double>(active_summary.pruned_volume), comm));
    const auto global_negative_volume = static_cast<svmp::FE::Real>(
        globalSumDouble(static_cast<double>(summary.negative_volume_measure), comm));
    const auto global_positive_volume = static_cast<svmp::FE::Real>(
        globalSumDouble(static_cast<double>(summary.positive_volume_measure), comm));
    const auto global_cell_count =
        globalSumSize(result.owned_cell_count, comm);
    const auto global_corner_linearized_cells =
        globalSumSize(result.owned_corner_linearized_cell_count, comm);
    const auto global_implicit_cut_fallback_cells =
        globalSumSize(result.owned_implicit_cut_fallback_cell_count, comm);
    logCornerLinearizedCutWarningOnce(
        request, result, global_corner_linearized_cells, global_cell_count);
    const auto global_backend_volume_quadrature_points =
        globalSumSize(result.owned_backend_volume_quadrature_point_count, comm);
    const auto global_backend_interface_quadrature_points =
        globalSumSize(result.owned_backend_interface_quadrature_point_count,
                      comm);
    const auto global_backend_elapsed_seconds =
        globalSumDouble(result.backend_elapsed_seconds, comm);
    const auto global_generated_cell_cache_hits =
        globalSumSize(result.cell_cache_hits, comm);
    const auto global_generated_cell_cache_misses =
        globalSumSize(result.cell_cache_misses, comm);
    const auto global_generated_cell_cache_unchanged_dof_hits =
        globalSumSize(result.cell_cache_unchanged_dof_hits, comm);
    const auto global_generated_cell_refresh_candidates =
        globalSumSize(result.cell_refresh_candidate_count, comm);
    const auto global_generated_cell_directly_affected =
        globalSumSize(result.directly_affected_cell_count, comm);
    const auto global_generated_cell_affected_neighborhood =
        globalSumSize(result.affected_cell_neighborhood_count, comm);
    const auto global_generated_domain_cache_hits =
        globalSumSize(result.domain_cache_hits, comm);
    const auto global_linear_full_cell_fast_path_cells =
        globalSumSize(result.owned_linear_full_cell_fast_path_count, comm);
    std::array<std::size_t, 5> global_selected_backend_counts{};
    for (std::size_t i = 0; i < global_selected_backend_counts.size(); ++i) {
      global_selected_backend_counts[i] = globalSumSize(
          result.owned_selected_implicit_cut_quadrature_backend_counts[i],
          comm);
    }
    const auto local_backend_qualification_counts =
        localImplicitCutBackendQualificationCounts(
            mesh_access,
            options.implicit_cut_quadrature_backend,
            options.implicit_cut_fallback_policy);
    std::array<std::size_t, 3> global_backend_qualification_counts{};
    for (std::size_t i = 0; i < global_backend_qualification_counts.size(); ++i) {
      global_backend_qualification_counts[i] =
          globalSumSize(local_backend_qualification_counts[i], comm);
    }
    report.interface_fragments += global_interface_fragments;
    report.domain_interface_quadrature_point_count +=
        global_interface_quadrature_points;
    report.domain_volume_quadrature_point_count +=
        global_domain_volume_quadrature_points;
    report.domain_total_quadrature_point_count +=
        global_domain_total_quadrature_points;
    report.cell_count += global_cell_count;
    report.corner_linearized_cell_count += global_corner_linearized_cells;
    report.active_volume_regions += global_active_volume_regions;
    report.backend_volume_quadrature_point_count +=
        global_backend_volume_quadrature_points;
    report.backend_interface_quadrature_point_count +=
        global_backend_interface_quadrature_points;
    report.backend_elapsed_seconds += global_backend_elapsed_seconds;
    report.generated_cell_cache_hits += global_generated_cell_cache_hits;
    report.generated_cell_cache_misses += global_generated_cell_cache_misses;
    report.generated_cell_cache_unchanged_dof_hits +=
        global_generated_cell_cache_unchanged_dof_hits;
    report.generated_cell_refresh_candidates +=
        global_generated_cell_refresh_candidates;
    report.generated_cell_directly_affected +=
        global_generated_cell_directly_affected;
    report.generated_cell_affected_neighborhood +=
        global_generated_cell_affected_neighborhood;
    report.generated_domain_cache_hits += global_generated_domain_cache_hits;
    report.linear_full_cell_fast_path_count +=
        global_linear_full_cell_fast_path_cells;
    report.negative_volume += global_negative_volume;
    report.positive_volume += global_positive_volume;
    const auto generated_pruned_count_before =
        context->generatedPrunedVolumeRuleCount();
    const auto generated_pruned_volume_before =
        context->generatedPrunedVolumeMeasure();
    const auto active_volume_side = cutIntegrationSide(request.active_side);
    const auto inactive_volume_side =
        oppositeCutIntegrationSide(active_volume_side);
    const auto retained_volume_sides =
        request.volume_retention ==
                ActiveCutVolumeRetention::ActiveAndInactive
            ? std::optional<svmp::FE::geometry::CutIntegrationSide>{}
            : std::optional<svmp::FE::geometry::CutIntegrationSide>{
                  active_volume_side};
    // volumeQuadratureRules() yields one volume rule per active region, so
    // count the regions instead of materializing every rule.
    const auto available_volume_rule_count =
        [&result](svmp::FE::geometry::CutIntegrationSide side) {
          return static_cast<std::size_t>(std::count_if(
              result.domain.volumeRegions().begin(),
              result.domain.volumeRegions().end(),
              [side](const auto& region) {
                return region.active() && region.side == side;
              }));
        };
    const auto local_negative_available_cut_volume_rules =
        available_volume_rule_count(
            svmp::FE::geometry::CutIntegrationSide::Negative);
    const auto local_positive_available_cut_volume_rules =
        available_volume_rule_count(
            svmp::FE::geometry::CutIntegrationSide::Positive);
    std::size_t local_boundary_intersection_fragments = 0u;
    std::size_t local_active_boundary_intersection_fragments = 0u;
    std::size_t local_skipped_boundary_intersection_fragments = 0u;
    std::size_t local_boundary_intersection_qpoints = 0u;
    svmp::FE::Real local_boundary_intersection_measure{0.0};
    // Boundary-face ownership is rank-local.  Every rank must nevertheless
    // enter the per-marker reductions below in the same order, including
    // ranks with no local faces for a marker.  The intersection builder
    // returns an empty domain for that case.
    const auto boundary_markers =
        communicatorWideBoundaryMarkers(mesh_access, comm);
    // Geometry other than LinearCorner restricts the level set itself to the
    // boundary faces and gives contact points the pointwise gradient
    // normal; each call copies the evaluator (it caches one cell).
    std::shared_ptr<const svmp::FE::level_set::LevelSetCellEvaluator>
        boundary_cell_evaluator;
    if (!material &&
        request.geometry_mode != svmp::FE::level_set::GeneratedInterfaceGeometryMode::LinearCorner) {
        boundary_cell_evaluator = std::make_shared<svmp::FE::level_set::LevelSetCellEvaluator>(
            svmp::FE::level_set::makeLevelSetCellEvaluator(*sim.fe_system, domain_request.source.field_id,
                                                           fe_solution));
    }
    std::vector<svmp::FE::interfaces::
                    GeneratedInterfaceBoundaryIntersectionDomain>
        snapshot_contact_domains;
    std::vector<svmp::FE::interfaces::GeneratedActiveBoundaryDomain>
        snapshot_active_boundary_domains;
    snapshot_contact_domains.reserve(boundary_markers.size());
    snapshot_active_boundary_domains.reserve(2u * boundary_markers.size());
    for (const int boundary_marker : boundary_markers) {
      svmp::FE::interfaces::
          GeneratedInterfaceBoundaryIntersectionRequest intersection_request;
      intersection_request.source = domain_request.source;
      intersection_request.generated_domain_id = request.domain_id;
      intersection_request.isovalue = domain_request.isovalue;
      intersection_request.interface_marker = result.interface_marker;
      intersection_request.boundary_marker = boundary_marker;
      intersection_request.tolerance = domain_request.tolerance;
      intersection_request.coefficient_classification_policy =
          domain_request.coefficient_classification_policy;
      intersection_request.quadrature_order = domain_request.resolvedInterfaceQuadratureOrder();
      intersection_request.frame = domain_request.frame;
      intersection_request.mesh_geometry_revision =
          domain_request.mesh_geometry_revision;
      intersection_request.mesh_topology_revision =
          domain_request.mesh_topology_revision;
      intersection_request.ownership_revision =
          domain_request.ownership_revision;
      intersection_request.quadrature_policy_key =
          domain_request.quadrature_policy_key;
      intersection_request.source_value_revision = result.value_revision;

      svmp::FE::interfaces::GeneratedInterfaceBoundaryIntersectionScalarField
          contact_field;
      if (boundary_cell_evaluator) {
        contact_field.reference_gradient_in_cell =
            [boundary_cell_evaluator](svmp::FE::MeshIndex cell,
                                      const std::array<svmp::FE::Real, 3>& xi) {
              auto evaluator = *boundary_cell_evaluator;
              return evaluator.evaluate(cell, xi).reference_gradient;
            };
      }
      auto intersection_domain =
          boundary_cell_evaluator
              ? svmp::FE::interfaces::
                    buildGeneratedInterfaceBoundaryIntersectionDomain(
                        std::move(intersection_request), result.domain,
                        mesh_access, contact_field)
              : svmp::FE::interfaces::
                    buildGeneratedInterfaceBoundaryIntersectionDomain(
                        std::move(intersection_request), result.domain,
                        mesh_access);
      const auto intersection_provenance =
          svmp::FE::interfaces::
              validateGeneratedInterfaceBoundaryProvenance(
                  intersection_domain, result.domain);
      // Keep ghost contact rules in the local context, but reduce only the
      // owning parent cell's contribution to global validation/measure data.
      const auto intersection_summary =
          ownedBoundaryIntersectionSummary(intersection_domain, mesh_access);
      local_boundary_intersection_fragments +=
          intersection_summary.fragment_count;
      local_active_boundary_intersection_fragments +=
          intersection_summary.active_fragment_count;
      local_skipped_boundary_intersection_fragments +=
          intersection_summary.skipped_fragment_count;
      local_boundary_intersection_qpoints +=
          intersection_summary.quadrature_point_count;
      local_boundary_intersection_measure +=
          intersection_summary.measure;
      const auto global_marker_fragments =
          globalSumSize(intersection_summary.fragment_count, comm);
      const auto global_marker_active_fragments =
          globalSumSize(intersection_summary.active_fragment_count, comm);
      const auto global_marker_skipped_fragments =
          globalSumSize(intersection_summary.skipped_fragment_count, comm);
      // Contacts of zero length (a 3D interface touching a wall face at a
      // point) are kept as skipped records but do not reject the refresh.
      const auto global_marker_rejected_fragments =
          global_marker_skipped_fragments -
          globalSumSize(intersection_summary.vanishing_measure_count, comm);
      const auto global_marker_qpoints =
          globalSumSize(intersection_summary.quadrature_point_count, comm);
      const auto global_marker_measure =
          static_cast<svmp::FE::Real>(globalSumDouble(
              static_cast<double>(intersection_summary.measure), comm));
      if (svmp::FE::rank_log::oopDiagnosticsEnabled(svmp::FE::LogLevel::DEBUG)) {
          svmp::FE::logRecord(
              svmp::FE::LogRecord("LevelSetGeometryService", "generated interface-boundary intersection")
                  .diagnostic("generated_interface_boundary_intersection_marker")
                  .value("marker", intersection_domain.marker())
                  .value("interface_marker", result.interface_marker)
                  .value("boundary_marker", boundary_marker)
                  .quoted("field", request.level_set_field_name)
                  .quoted("domain_id", request.domain_id)
                  .quoted("source", domain_request.source.identifier())
                  .value("fragments", global_marker_fragments)
                  .value("active_fragments", global_marker_active_fragments)
                  .value("skipped_fragments", global_marker_skipped_fragments)
                  .value("qpoints", global_marker_qpoints)
                  .value("measure", global_marker_measure)
                  .value("source_surface_fragments", intersection_provenance.source_surface_fragment_count)
                  .value("referenced_source_surface_fragments", intersection_provenance.referenced_source_surface_fragment_count)
                  .value("orphan_contact_fragments", intersection_provenance.orphan_contact_fragment_count)
                  .value("stale_revision_count", intersection_provenance.stale_revision_count)
                  .value("max_level_set_residual", intersection_provenance.max_level_set_residual)
                  .rootOnly());
      }
      const bool contact_marker_is_consumed =
          sim.fe_system->isGeneratedEmbeddedInterfaceMarkerRegistered(
              intersection_domain.marker());
      if (global_marker_rejected_fragments > 0u) {
        throw std::runtime_error(
            std::string("[svMultiPhysics::Application] Generated "
                        "interface-boundary intersection validation rejected "
                        "a degenerate contact fragment") +
            " marker=" + std::to_string(intersection_domain.marker()) +
            " interface_marker=" + std::to_string(result.interface_marker) +
            " boundary_marker=" + std::to_string(boundary_marker) +
            " field='" + request.level_set_field_name + "'" +
            " domain_id='" + request.domain_id + "'" +
            " fragments=" + std::to_string(global_marker_fragments) +
            " active_fragments=" +
            std::to_string(global_marker_active_fragments) +
            " skipped_fragments=" +
            std::to_string(global_marker_skipped_fragments) +
            " qpoints=" + std::to_string(global_marker_qpoints) +
            " contact_marker_consumed=" +
            (contact_marker_is_consumed ? "true" : "false"));
      }
      const auto make_active_boundary_request =
          [&](svmp::FE::geometry::CutIntegrationSide side) {
            svmp::FE::interfaces::GeneratedActiveBoundaryRequest active_request;
            active_request.source = domain_request.source;
            active_request.generated_domain_id = request.domain_id;
            active_request.isovalue = domain_request.isovalue;
            active_request.interface_marker = result.interface_marker;
            active_request.boundary_marker = boundary_marker;
            active_request.side = side;
            active_request.tolerance = domain_request.tolerance;
            active_request.coefficient_classification_policy =
                domain_request.coefficient_classification_policy;
            active_request.quadrature_order = domain_request.resolvedInterfaceQuadratureOrder();
            active_request.frame = domain_request.frame;
            active_request.mesh_geometry_revision =
                domain_request.mesh_geometry_revision;
            active_request.mesh_topology_revision =
                domain_request.mesh_topology_revision;
            active_request.ownership_revision =
                domain_request.ownership_revision;
            active_request.quadrature_policy_key =
                domain_request.quadrature_policy_key;
            active_request.source_value_revision = result.value_revision;
            return active_request;
          };
      auto negative_boundary_request = make_active_boundary_request(
          svmp::FE::geometry::CutIntegrationSide::Negative);
      auto positive_boundary_request = make_active_boundary_request(
          svmp::FE::geometry::CutIntegrationSide::Positive);
      if (!sim.primary_mesh ||
            !sim.primary_mesh->has_field(
                svmp::EntityKind::Vertex,
                request.level_set_field_name)) {
          throw std::runtime_error(
              "[svMultiPhysics::Application] Sharp active-boundary construction requires the synchronized scalar level-set mesh field '" +
              request.level_set_field_name + "'.");
        }
        const auto level_set_handle = sim.primary_mesh->field_handle(
            svmp::EntityKind::Vertex, request.level_set_field_name);
        if (sim.primary_mesh->field_type(level_set_handle) !=
                svmp::FieldScalarType::Float64 ||
            sim.primary_mesh->field_components(level_set_handle) < 1u) {
          throw std::runtime_error(
              "[svMultiPhysics::Application] Sharp active-boundary construction requires a scalar Float64 level-set mesh field.");
        }
        const auto* level_set_values = static_cast<const double*>(
            sim.primary_mesh->field_data(level_set_handle));
        const auto level_set_components =
            sim.primary_mesh->field_components(level_set_handle);
        const auto level_set_entities =
            sim.primary_mesh->field_entity_count(level_set_handle);
        if (level_set_values == nullptr) {
          throw std::runtime_error(
              "[svMultiPhysics::Application] Sharp active-boundary construction found an empty level-set mesh field.");
        }
        svmp::FE::interfaces::GeneratedActiveBoundaryScalarField scalar_field;
        scalar_field.value_at_node =
            [level_set_values,
             level_set_components,
             level_set_entities](svmp::FE::GlobalIndex node) {
              if (node < 0 ||
                  static_cast<std::size_t>(node) >= level_set_entities) {
                throw std::out_of_range(
                    "sharp active-boundary node is outside the synchronized level-set field");
              }
              return static_cast<svmp::FE::Real>(
                  level_set_values[static_cast<std::size_t>(node) *
                                   level_set_components]);
            };
        if (boundary_cell_evaluator) {
          scalar_field.value_in_cell =
              [boundary_cell_evaluator](svmp::FE::MeshIndex cell,
                                        const std::array<svmp::FE::Real, 3>& xi) {
                auto evaluator = *boundary_cell_evaluator;
                return evaluator.evaluate(cell, xi).value;
              };
        }
        // Faces are built on the geometry threads; the self-check builds
        // the domains again on one thread and requires identical results.
        const int active_boundary_threads = svmp::FE::geometryThreadCount(
            sim.fe_system->assemblyThreadCount());
        const bool active_boundary_self_check =
            active_boundary_threads > 1 &&
            svmp::FE::geometryThreadsSelfCheckEnabled();
        std::optional<svmp::FE::interfaces::GeneratedActiveBoundaryRequest>
            negative_reference_request;
        std::optional<svmp::FE::interfaces::GeneratedActiveBoundaryRequest>
            positive_reference_request;
        if (active_boundary_self_check) {
          negative_reference_request = negative_boundary_request;
          positive_reference_request = positive_boundary_request;
        }
        auto negative_boundary =
            svmp::FE::interfaces::buildGeneratedActiveBoundaryDomain(
                std::move(negative_boundary_request),
                result.domain,
                intersection_domain,
                mesh_access,
                scalar_field,
                active_boundary_threads);
        auto positive_boundary =
            svmp::FE::interfaces::buildGeneratedActiveBoundaryDomain(
                std::move(positive_boundary_request),
                result.domain,
                intersection_domain,
                mesh_access,
                scalar_field,
                active_boundary_threads);
        if (active_boundary_self_check) {
          const auto negative_reference =
              svmp::FE::interfaces::buildGeneratedActiveBoundaryDomain(
                  std::move(*negative_reference_request), result.domain,
                  intersection_domain, mesh_access, scalar_field, 1);
          const auto positive_reference =
              svmp::FE::interfaces::buildGeneratedActiveBoundaryDomain(
                  std::move(*positive_reference_request), result.domain,
                  intersection_domain, mesh_access, scalar_field, 1);
          auto difference =
              svmp::FE::interfaces::compareGeneratedActiveBoundaryDomains(
                  negative_boundary, negative_reference);
          if (difference.empty()) {
            difference =
                svmp::FE::interfaces::compareGeneratedActiveBoundaryDomains(
                    positive_boundary, positive_reference);
          }
          const bool local_failure = !difference.empty();
          if (globalAnyBool(local_failure, comm)) {
            throw std::runtime_error(
                "[svMultiPhysics::Application] Geometry-thread self-check "
                "(SVMP_GEOMETRY_THREADS_SELF_CHECK): the active boundary built "
                "on " + std::to_string(active_boundary_threads) +
                " threads differs from the one-thread build (rank " +
                std::to_string(comm.rank()) + "): " +
                (difference.empty() ? "differs on another rank" : difference));
          }
          svmp::FE::logRecord(
              svmp::FE::LogRecord("LevelSetGeometryService", "geometry-thread self-check")
                  .diagnostic("geometry_threads_self_check")
                  .text("stage", "active_boundary")
                  .value("threads", active_boundary_threads)
                  .value("fragments", negative_boundary.fragments().size() + positive_boundary.fragments().size())
                  .rootOnly());
        }
        const auto partition =
            svmp::FE::interfaces::validateGeneratedActiveBoundaryPartition(
                negative_boundary,
                positive_boundary,
                result.domain,
                intersection_domain,
                mesh_access);
        if (svmp::FE::rank_log::oopDiagnosticsEnabled(svmp::FE::LogLevel::DEBUG)) {
            svmp::FE::logRecord(
                svmp::FE::LogRecord("LevelSetGeometryService", "generated sharp active boundary")
                    .diagnostic("generated_active_boundary_partition")
                    .value("interface_marker", result.interface_marker)
                    .value("boundary_marker", boundary_marker)
                    .value("negative_marker", negative_boundary.marker())
                    .value("positive_marker", positive_boundary.marker())
                    .value("boundary_faces", partition.boundary_face_count)
                    .value("cut_boundary_faces", partition.cut_boundary_face_count)
                    .value("contact_fragments", partition.source_contact_fragment_count)
                    .value("referenced_contact_fragments", partition.referenced_contact_fragment_count)
                    .value("orphan_source_references", partition.orphan_source_reference_count)
                    .value("stale_revision_count", partition.stale_revision_count)
                    .value("reference_parent_measure", partition.total_boundary_measure)
                    .value("reference_negative_measure", partition.negative_boundary_measure)
                    .value("reference_positive_measure", partition.positive_boundary_measure)
                    .value("max_reference_partition_error", partition.max_partition_error)
                    .rootOnly());
        }
        snapshot_active_boundary_domains.push_back(
            std::move(negative_boundary));
        snapshot_active_boundary_domains.push_back(
            std::move(positive_boundary));
        snapshot_contact_domains.push_back(std::move(intersection_domain));
    }
    interfaces::LevelSetGeometryScalarEvaluator snapshot_scalar_evaluator;
    if (material) {
      snapshot_scalar_evaluator = material->evaluator;
    } else {
      if (domain_request.source.kind != interfaces::CutInterfaceSourceKind::Field ||
          domain_request.source.field_id == INVALID_FIELD_ID) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Authoritative level-set geometry snapshots currently require a registered scalar level-set field source.");
      }
      snapshot_scalar_evaluator = nodalSnapshotEvaluator(
          std::make_shared<LevelSetCellEvaluator>(makeLevelSetCellEvaluator(
              *sim.fe_system, domain_request.source.field_id, fe_solution)));
    }
    const int snapshot_threads = svmp::FE::geometryThreadCount(
        sim.fe_system->assemblyThreadCount());
    svmp::FE::interfaces::LevelSetGeometrySnapshotPolicy snapshot_policy;
    snapshot_policy.tolerance = domain_request.tolerance;
    snapshot_policy.minimum_retained_volume_fraction =
        svmp::FE::assembly::CutIntegrationContext::
            minGeneratedCutVolumeFraction();
    snapshot_policy.minimum_achieved_quadrature_order = 0;
    snapshot_policy.require_complete_exterior_boundary_partition = true;
    // One-sided geometry: the interface and contact rules of a parent cell
    // whose active volume is pruned are pruned with it.
    snapshot_policy.interface_retention_side = retained_volume_sides;
    if (snapshotMayStoreFullCellsClassificationOnly(sim)) {
      snapshot_policy.classification_only_full_cell_side =
          inactive_volume_side;
      snapshot_policy.classification_only_full_cells_on_both_sides =
          mesh_access.dimension() == 3;
    }
    svmp::FE::interfaces::LevelSetGeometrySnapshotReuseCache*
        snapshot_reuse_cache = nullptr;
    if (incrementalRebuildEnabled()) {
      auto& slot =
          sim.level_set_geometry_snapshot_reuse_caches[request.domain_id];
      if (!slot) {
        slot = std::make_unique<
            svmp::FE::interfaces::LevelSetGeometrySnapshotReuseCache>();
      }
      snapshot_reuse_cache = slot.get();
    }
    std::shared_ptr<const svmp::FE::interfaces::LevelSetGeometrySnapshot>
        reference_geometry_snapshot;
    if (incrementalRebuildSelfCheckEnabled()) {
      // Every rank takes this branch (the setting is read from the
      // environment), so the reference build's collectives stay matched.
      reference_geometry_snapshot =
          svmp::FE::interfaces::buildLevelSetGeometrySnapshot(
              result.domain,
              snapshot_contact_domains,
              snapshot_active_boundary_domains,
              mesh_access,
              snapshot_policy,
              snapshot_scalar_evaluator,
              request.domain_id,
              snapshotOwnershipCollective(comm),
              nullptr,
              /*threads=*/1);
    }
    auto geometry_snapshot =
        svmp::FE::interfaces::buildLevelSetGeometrySnapshot(
            result.domain,
            std::move(snapshot_contact_domains),
            std::move(snapshot_active_boundary_domains),
            mesh_access,
            snapshot_policy,
            std::move(snapshot_scalar_evaluator),
            request.domain_id,
            snapshotOwnershipCollective(comm),
            snapshot_reuse_cache,
            snapshot_threads);
    if (reference_geometry_snapshot) {
      const auto difference =
          svmp::FE::interfaces::compareLevelSetGeometrySnapshots(
              *geometry_snapshot, *reference_geometry_snapshot);
      if (globalAnyBool(!difference.empty(), comm)) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Incremental rebuild self-check: "
            "the reused level-set geometry snapshot differs from a full "
            "rebuild (domain_id='" +
            request.domain_id + "' rank=" + std::to_string(comm.rank()) +
            "): " + (difference.empty() ? "differs on another rank"
                                        : difference));
      }
      svmp::FE::logRecord(
          svmp::FE::LogRecord("LevelSetGeometryService", "incremental rebuild self-check")
              .diagnostic("incremental_rebuild_self_check")
              .text("stage", "snapshot")
              .quoted("domain_id", request.domain_id)
              .text("identical", "1")
              .value("reused_full_cell_records", globalSumSize(snapshot_reuse_cache->lastBuild().full_cell_records_reused, comm))
              .value("rules", globalSumSize(geometry_snapshot->rules().size(), comm))
              .rootOnly());
      reference_geometry_snapshot.reset();
    }
    if (!sim.level_set_geometry_snapshot_cache) {
      sim.level_set_geometry_snapshot_cache = std::make_unique<
          svmp::FE::interfaces::LevelSetGeometrySnapshotCache>();
    }
    const auto snapshot_revision_key =
        geometry_snapshot->revision().snapshot_revision_key;
    // A retried trajectory may have identical receiving geometry and a new
    // departure chart. Keep the snapshot tied to its own material producer.
    if (auto cached = sim.level_set_geometry_snapshot_cache->find(snapshot_revision_key);
        cached && (!material || material->matchesTrajectoryDomain(cached->interfaceDomain()))) {
      geometry_snapshot = std::move(cached);
    } else {
      sim.level_set_geometry_snapshot_cache->insert(geometry_snapshot);
    }
    // The cache statistics feed only the diagnostic line below.
    const auto geometry_cache_statistics =
        svmp::FE::rank_log::oopDiagnosticsEnabled(svmp::FE::LogLevel::DEBUG)
            ? sim.level_set_geometry_snapshot_cache->statistics()
            : svmp::FE::interfaces::LevelSetGeometrySnapshotCacheStatistics{};
    const auto& geometry_ledger = geometry_snapshot->ledger();
    if (svmp::FE::rank_log::oopDiagnosticsEnabled(svmp::FE::LogLevel::DEBUG)) {
        svmp::FE::logRecord(
            svmp::FE::LogRecord("LevelSetGeometryService", sim.record_labels.snapshot_heading)
                .diagnostic(sim.record_labels.snapshot_diagnostic)
                .quoted("domain_id", request.domain_id)
                .value("interface_marker", result.interface_marker)
                .value("snapshot_revision", geometry_snapshot->revision().snapshot_revision_key)
                .value("snapshot_resident_bytes", geometry_snapshot->residentBytes())
                .value("cache_live_snapshots", geometry_cache_statistics.live_snapshot_count)
                .value("cache_live_resident_bytes", geometry_cache_statistics.live_resident_bytes)
                .value("cache_peak_live_snapshots", geometry_cache_statistics.peak_live_snapshot_count)
                .value("cache_peak_live_resident_bytes", geometry_cache_statistics.peak_live_resident_bytes)
                .value("cache_hits", geometry_cache_statistics.hit_count)
                .value("cache_misses", geometry_cache_statistics.miss_count)
                .value("cache_expired_evictions", geometry_cache_statistics.expired_eviction_count)
                .value("source_value_revision", geometry_snapshot->revision().source_value_revision)
                .value("rules", geometry_ledger.rule_count)
                .value("retained_rules", geometry_ledger.retained_rule_count)
                .value("pruned_rules", geometry_ledger.pruned_rule_count)
                .value("qpoints", geometry_ledger.quadrature_point_count)
                .value("owned_rules", geometry_ledger.owned_rule_count)
                .value("global_owned_rules", geometry_ledger.global_owned_rule_count)
                .value("invalid_global_identities", geometry_ledger.invalid_global_identity_count)
                .value("duplicate_rule_identities", geometry_ledger.duplicate_rule_identity_count)
                .value("contact_fragments", geometry_ledger.contact_fragment_count)
                .value("orphan_contact_fragments", geometry_ledger.orphan_contact_fragment_count)
                .value("stale_revisions", geometry_ledger.stale_revision_count)
                .value("invalid_phase_points", geometry_ledger.invalid_phase_point_count)
                .value("represented_phase_points", geometry_ledger.represented_phase_point_count)
                .value("represented_phase_disagreements", geometry_ledger.represented_phase_disagreement_count)
                .value("max_root_residual", geometry_ledger.maximum_root_residual)
                .value("max_normal_angle_error", geometry_ledger.maximum_normal_angular_error)
                .value("max_represented_phase_disagreement", geometry_ledger.maximum_represented_phase_disagreement)
                .value("max_constant_moment_error", geometry_ledger.maximum_constant_moment_error)
                .value("certified_rules", geometry_ledger.certified_rule_count)
                .value("parent_cell_moment_certificates", geometry_ledger.parent_cell_moment_certificate_count)
                .value("centroid_moment_certificates", geometry_ledger.centroid_moment_certificate_count)
                .value("piecewise_affine_moment_certificates", geometry_ledger.piecewise_affine_moment_certificate_count)
                .value("backend_reference_moment_certificates", geometry_ledger.backend_reference_moment_certificate_count)
                .value("stored_generated_moment_certificates", geometry_ledger.stored_generated_moment_certificate_count)
                .value("validated_rule_polynomial_moments", geometry_ledger.validated_rule_polynomial_moment_count)
                .value("validated_polynomial_moments", geometry_ledger.validated_polynomial_moment_count)
                .value("max_polynomial_moment_error", geometry_ledger.maximum_polynomial_moment_error)
                .value("max_polynomial_moment_scaled_error", geometry_ledger.maximum_polynomial_moment_scaled_error)
                .value("max_volume_partition_error", geometry_ledger.maximum_volume_partition_error)
                .value("max_boundary_partition_error", geometry_ledger.maximum_boundary_partition_error)
                .value("negative_reference_volume", geometry_ledger.retained_negative_reference_volume)
                .value("positive_reference_volume", geometry_ledger.retained_positive_reference_volume)
                .value("negative_physical_volume", geometry_ledger.retained_negative_physical_volume)
                .value("positive_physical_volume", geometry_ledger.retained_positive_physical_volume)
                .value("resident_bytes", geometry_snapshot->residentBytes())
                .value("reuse_context_matched", (snapshot_reuse_cache != nullptr && snapshot_reuse_cache->lastBuild().context_matched ? 1 : 0))
                .value("reused_full_cell_records", (snapshot_reuse_cache != nullptr ? snapshot_reuse_cache->lastBuild().full_cell_records_reused : 0u))
                .value("built_full_cell_records", (snapshot_reuse_cache != nullptr ? snapshot_reuse_cache->lastBuild().full_cell_records_built : 0u))
                .rootOnly());
    }
    if (cutGeometryMemoryReportEnabled()) {
      logCutGeometryMemory(
          "after_snapshot_build", [&](svmp::FE::LogRecord& record) {
            svmp::FE::assembly::memory_report::addSnapshot(
                record,
                "snapshot",
                svmp::FE::assembly::memory_report::snapshotStorage(
                    *geometry_snapshot));
          });
    }
    topology_bindings.push_back(
        ActiveCutTopologySnapshotBinding{
            .request = &request,
            .snapshot = geometry_snapshot.get(),
        });
    if (!material &&
        request.geometry_mode != svmp::FE::level_set::GeneratedInterfaceGeometryMode::LinearCorner) {
        std::exception_ptr local_structure_failure;
        try {
            cell_structure_keys.push_back(cutStructureCellKeys(*sim.fe_system, result.domain,
                                                               domain_request.source.field_id, fe_solution));
            topology_bindings.back().cell_structure_keys = &cell_structure_keys.back();
        } catch (...) {
            local_structure_failure = std::current_exception();
        }
        requireCollectivePhasePreparation(local_structure_failure, comm, "active_cut_structure_keys");
    }
    // The context keeps only the classification of the inactive full-cell rules
    // too when no cut-volume kernel integrates over the inactive side.
    const auto classification_only_context_side =
        snapshot_policy.classification_only_full_cell_side.has_value() &&
                sim.fe_system->cutVolumeKernelCount(
                    result.interface_marker, inactive_volume_side) == 0u
            ? snapshot_policy.classification_only_full_cell_side
            : std::optional<svmp::FE::geometry::CutIntegrationSide>{};
    context->addLevelSetGeometrySnapshot(
        geometry_snapshot,
        retained_volume_sides,
        classification_only_context_side);
    logCutGeometryMemory("after_context_import");
    const auto global_boundary_intersection_fragments =
        globalSumSize(local_boundary_intersection_fragments, comm);
    const auto global_active_boundary_intersection_fragments =
        globalSumSize(local_active_boundary_intersection_fragments, comm);
    const auto global_skipped_boundary_intersection_fragments =
        globalSumSize(local_skipped_boundary_intersection_fragments, comm);
    const auto global_boundary_intersection_qpoints =
        globalSumSize(local_boundary_intersection_qpoints, comm);
    const auto global_boundary_intersection_measure =
        static_cast<svmp::FE::Real>(globalSumDouble(
            static_cast<double>(local_boundary_intersection_measure), comm));
    const auto active_measure_summary =
        collectCutVolumeMeasures(
            mesh_access,
            context->generatedVolumeRulesForMarkerAndSide(
                result.interface_marker,
                active_volume_side),
            context.get());
    const auto inactive_measure_summary =
        collectCutVolumeMeasures(
            mesh_access,
            context->generatedVolumeRulesForMarkerAndSide(
                result.interface_marker,
                inactive_volume_side),
            context.get());
    const auto global_active_physical_volume =
        static_cast<svmp::FE::Real>(globalSumDouble(
            static_cast<double>(active_measure_summary.physical_measure),
            comm));
    const auto global_active_physical_volume_rules =
        globalSumSize(active_measure_summary.physical_rule_count, comm);
    const auto global_active_skipped_physical_volume_rules =
        globalSumSize(active_measure_summary.skipped_physical_rule_count, comm);
    const auto global_inactive_physical_volume =
        static_cast<svmp::FE::Real>(globalSumDouble(
            static_cast<double>(inactive_measure_summary.physical_measure),
            comm));
    const auto global_inactive_physical_volume_rules =
        globalSumSize(inactive_measure_summary.physical_rule_count, comm);
    const auto global_inactive_skipped_physical_volume_rules =
        globalSumSize(inactive_measure_summary.skipped_physical_rule_count, comm);
    const auto global_negative_physical_volume =
        static_cast<svmp::FE::Real>(globalSumDouble(
            static_cast<double>(
                geometry_ledger.owned_unpruned_negative_physical_volume),
            comm));
    const auto global_positive_physical_volume =
        static_cast<svmp::FE::Real>(globalSumDouble(
            static_cast<double>(
                geometry_ledger.owned_unpruned_positive_physical_volume),
            comm));
    constexpr std::size_t global_negative_skipped_physical_volume_rules = 0u;
    constexpr std::size_t global_positive_skipped_physical_volume_rules = 0u;
    const auto global_snapshot_negative_physical_volume =
        static_cast<svmp::FE::Real>(globalSumDouble(
            static_cast<double>(
                geometry_ledger.owned_retained_negative_physical_volume),
            comm));
    const auto global_snapshot_positive_physical_volume =
        static_cast<svmp::FE::Real>(globalSumDouble(
            static_cast<double>(
                geometry_ledger.owned_retained_positive_physical_volume),
            comm));
    const auto global_snapshot_active_physical_volume =
        active_volume_side ==
                svmp::FE::geometry::CutIntegrationSide::Negative
            ? global_snapshot_negative_physical_volume
            : global_snapshot_positive_physical_volume;
    const auto global_snapshot_inactive_physical_volume =
        inactive_volume_side ==
                svmp::FE::geometry::CutIntegrationSide::Negative
            ? global_snapshot_negative_physical_volume
            : global_snapshot_positive_physical_volume;
    const auto active_constant_one_error = std::abs(
        global_snapshot_active_physical_volume -
        global_active_physical_volume);
    const auto inactive_constant_one_error = std::abs(
        global_snapshot_inactive_physical_volume -
        global_inactive_physical_volume);
    const auto constant_one_tolerance =
        svmp::FE::Real{1024.0} *
            std::numeric_limits<svmp::FE::Real>::epsilon() *
            std::max({svmp::FE::Real{1.0},
                      std::abs(global_snapshot_negative_physical_volume),
                      std::abs(global_snapshot_positive_physical_volume)}) +
        snapshot_policy.tolerance;
    const bool retains_inactive_volume = !retained_volume_sides.has_value();
    if (global_active_skipped_physical_volume_rules != 0u ||
        active_constant_one_error > constant_one_tolerance ||
        (retains_inactive_volume &&
         (global_inactive_skipped_physical_volume_rules != 0u ||
          inactive_constant_one_error > constant_one_tolerance))) {
      throw std::runtime_error(
          "Authoritative level-set snapshot and constant-one cut-volume assembly measures disagree.");
    }
    report.negative_physical_volume += global_negative_physical_volume;
    report.positive_physical_volume += global_positive_physical_volume;
    const auto local_active_available_cut_volume_rules =
        active_volume_side == svmp::FE::geometry::CutIntegrationSide::Negative
            ? local_negative_available_cut_volume_rules
            : local_positive_available_cut_volume_rules;
    const auto local_inactive_available_cut_volume_rules =
        inactive_volume_side == svmp::FE::geometry::CutIntegrationSide::Negative
            ? local_negative_available_cut_volume_rules
            : local_positive_available_cut_volume_rules;
    const auto local_active_retained_cut_volume_rules =
        active_measure_summary.rule_count;
    const auto local_inactive_retained_cut_volume_rules =
        inactive_measure_summary.rule_count;
    const auto global_active_available_cut_volume_rules =
        globalSumSize(local_active_available_cut_volume_rules, comm);
    const auto global_inactive_available_cut_volume_rules =
        globalSumSize(local_inactive_available_cut_volume_rules, comm);
    const auto global_active_retained_cut_volume_rules =
        globalSumSize(local_active_retained_cut_volume_rules, comm);
    const auto global_inactive_retained_cut_volume_rules =
        globalSumSize(local_inactive_retained_cut_volume_rules, comm);
    const auto active_cut_volume_consumer_count =
        sim.fe_system->cutVolumeKernelCount(
            result.interface_marker, active_volume_side);
    const auto inactive_cut_volume_consumer_count =
        sim.fe_system->cutVolumeKernelCount(
            result.interface_marker, inactive_volume_side);
    const auto requireRetainedCutVolumeRules =
        [&](const char* logical_side,
            svmp::FE::geometry::CutIntegrationSide side,
            std::size_t consumer_count,
            std::size_t available_rule_count,
            std::size_t retained_rule_count) {
          if (consumer_count == 0u || available_rule_count == 0u ||
              retained_rule_count > 0u) {
            return;
          }
          throw std::runtime_error(
              std::string("[svMultiPhysics::Application] Generated cut-volume "
                          "consumer has no retained quadrature rules") +
              " marker=" + std::to_string(result.interface_marker) +
              " field='" + request.level_set_field_name + "'" +
              " domain_id='" + request.domain_id + "'" +
              " active_side=" + activeSideName(request.active_side) +
              " logical_side=" + logical_side +
              " cut_volume_side=" + cutIntegrationSideName(side) +
              " retained_volume_sides=" +
              retainedVolumeSidesName(request.volume_retention) +
              " cut_volume_consumer_count=" +
              std::to_string(consumer_count) +
              " available_cut_volume_rule_count=" +
              std::to_string(available_rule_count) +
              " retained_cut_volume_rule_count=" +
              std::to_string(retained_rule_count));
        };
    requireRetainedCutVolumeRules(
        "active",
        active_volume_side,
        active_cut_volume_consumer_count,
        global_active_available_cut_volume_rules,
        global_active_retained_cut_volume_rules);
    requireRetainedCutVolumeRules(
        "inactive",
        inactive_volume_side,
        inactive_cut_volume_consumer_count,
        global_inactive_available_cut_volume_rules,
        global_inactive_retained_cut_volume_rules);
    const auto local_generated_pruned_volume_rules =
        context->generatedPrunedVolumeRuleCount() -
        generated_pruned_count_before;
    const auto local_generated_pruned_volume =
        context->generatedPrunedVolumeMeasure() -
        generated_pruned_volume_before;
    const auto global_generated_pruned_volume_rules =
        globalSumSize(local_generated_pruned_volume_rules, comm);
    const auto global_generated_pruned_volume = static_cast<svmp::FE::Real>(
        globalSumDouble(static_cast<double>(local_generated_pruned_volume), comm));
    if (request.volume_retention ==
        ActiveCutVolumeRetention::ActiveAndInactive) {
      const auto inactive_side =
          request.active_side == LevelSetActiveSide::Negative
              ? LevelSetActiveSide::Positive
              : LevelSetActiveSide::Negative;
      (void)addGeneratedCutAdjacentFacetSet(
          *context, result.domain, mesh_access, inactive_side);
    }
    const auto facet_set_handle = addGeneratedCutAdjacentFacetSet(
        *context, result.domain, mesh_access, request.active_side);
    const auto facet_scale_summary =
        summarizeCutAdjacentFacetScales(facet_set_handle);
    const auto global_cut_adjacent_facets =
        globalSumSize(facet_set_handle.facets.size(), comm);
    const auto global_cut_adjacent_metadata =
        globalSumSize(facet_scale_summary.metadata_count, comm);
    report.cut_adjacent_facets += global_cut_adjacent_facets;
    const auto global_nonempty_active_cells =
        globalSumSize(active_summary.nonempty_active_cells, comm);
    const auto global_cut_cells =
        globalSumSize(active_summary.cut_cell_count, comm);
    const auto global_full_active_cells =
        globalSumSize(active_summary.full_active_cell_count, comm);
    const auto global_inactive_cells =
        globalSumSize(active_summary.inactive_cell_count, comm);
    const auto global_active_quadrature_points =
        globalSumSize(active_summary.active_quadrature_points, comm);
    report.active_cut_cells += global_cut_cells;
    report.active_quadrature_points += global_active_quadrature_points;
    const auto global_empty_quadrature_regions =
        globalSumSize(active_summary.empty_quadrature_regions, comm);
    const auto global_nonfinite_measure_regions =
        globalSumSize(active_summary.nonfinite_measure_regions, comm);
    const auto global_negative_measure_regions =
        globalSumSize(active_summary.negative_measure_regions, comm);
    const auto local_min_volume_fraction =
        active_summary.active_volume_regions > 0u
            ? static_cast<double>(active_summary.min_volume_fraction)
            : std::numeric_limits<double>::infinity();
    const auto global_min_volume_fraction_raw =
        globalMinDouble(local_min_volume_fraction, comm);
    const auto global_min_volume_fraction =
        std::isfinite(global_min_volume_fraction_raw)
            ? static_cast<svmp::FE::Real>(global_min_volume_fraction_raw)
            : svmp::FE::Real{0.0};
    const auto local_max_volume_fraction =
        active_summary.active_volume_regions > 0u
            ? static_cast<double>(active_summary.max_volume_fraction)
            : -std::numeric_limits<double>::infinity();
    const auto global_max_volume_fraction_raw =
        globalMaxDouble(local_max_volume_fraction, comm);
    const auto global_max_volume_fraction =
        std::isfinite(global_max_volume_fraction_raw)
            ? static_cast<svmp::FE::Real>(global_max_volume_fraction_raw)
            : svmp::FE::Real{0.0};
    const auto global_zero_scale_count =
        globalSumSize(facet_scale_summary.zero_scale_count, comm);
    const auto global_nonfinite_scale_count =
        globalSumSize(facet_scale_summary.nonfinite_scale_count, comm);
    const auto global_capped_scale_count =
        globalSumSize(facet_scale_summary.capped_scale_count, comm);
    const auto local_min_scale =
        facet_scale_summary.metadata_count > 0u
            ? static_cast<double>(facet_scale_summary.min_scale)
            : std::numeric_limits<double>::infinity();
    const auto global_min_scale_raw = globalMinDouble(local_min_scale, comm);
    const auto global_min_scale =
        std::isfinite(global_min_scale_raw)
            ? static_cast<svmp::FE::Real>(global_min_scale_raw)
            : svmp::FE::Real{0.0};
    const auto local_max_scale =
        facet_scale_summary.metadata_count > 0u
            ? static_cast<double>(facet_scale_summary.max_scale)
            : -std::numeric_limits<double>::infinity();
    const auto global_max_scale_raw = globalMaxDouble(local_max_scale, comm);
    const auto global_max_scale =
        std::isfinite(global_max_scale_raw)
            ? static_cast<svmp::FE::Real>(global_max_scale_raw)
            : svmp::FE::Real{0.0};
    const auto local_scale_sum =
        static_cast<double>(facet_scale_summary.mean_scale) *
        static_cast<double>(facet_scale_summary.metadata_count);
    const auto global_scale_sum = globalSumDouble(local_scale_sum, comm);
    const auto global_mean_scale =
        global_cut_adjacent_metadata > 0u
            ? static_cast<svmp::FE::Real>(
                  global_scale_sum /
                  static_cast<double>(global_cut_adjacent_metadata))
            : svmp::FE::Real{0.0};
    const auto memory = svmp::FE::readProcessMemoryUsage();
    report.process_vm_kb = memory.vm_kb;
    report.process_rss_kb = memory.rss_kb;
    report.basis_cache_entries = svmp::FE::basis::BasisCache::instance().size();
    const bool high_order_geometry =
        options.geometry_mode ==
        svmp::FE::level_set::GeneratedInterfaceGeometryMode::HighOrderImplicit;
    const bool refreshed_frozen_tangent =
        options.geometry_tangent_policy ==
        svmp::FE::level_set::GeometryTangentPolicy::RefreshedFrozenQuadrature;
    const bool high_order_refreshed_frozen_tangent =
        high_order_geometry && refreshed_frozen_tangent;
    svmp::FE::logRecord(
        svmp::FE::LogRecord("LevelSetGeometryService", "active-domain cut context")
            .diagnostic("cut_context_rebuild")
            .value("provenance", (provenance != nullptr ? provenance : "unknown"))
            .value("solution_source", (solution_source != nullptr ? solution_source : "unknown"))
            .value("marker", result.interface_marker)
            .quoted("field", request.level_set_field_name)
            .quoted("domain_id", request.domain_id)
            .value("active_side", activeSideName(request.active_side))
            .value("retained_volume_sides", retainedVolumeSidesName(request.volume_retention))
            .text("interface_contract", "one_sided_embedded")
            .value("generated_interface_boundary_intersection_fragments", global_boundary_intersection_fragments)
            .value("generated_interface_boundary_intersection_active_fragments", global_active_boundary_intersection_fragments)
            .value("generated_interface_boundary_intersection_skipped_fragments", global_skipped_boundary_intersection_fragments)
            .value("generated_interface_boundary_intersection_qpoints", global_boundary_intersection_qpoints)
            .value("generated_interface_boundary_intersection_measure", global_boundary_intersection_measure)
            .value("generated_interface_geometry", material ? "PlanarMaterial" : svmp::FE::level_set::generatedInterfaceGeometryModeName(options.geometry_mode))
            .value("implicit_cut_quadrature_backend", material ? "PlanarMaterial" : svmp::FE::level_set::implicitCutQuadratureBackendName(options.implicit_cut_quadrature_backend))
            .value("selected_implicit_cut_quadrature_backend_counts", material ? "PlanarMaterial:" + std::to_string(global_cell_count) : formatImplicitCutBackendCounts(global_selected_backend_counts))
            .value("implicit_cut_backend_qualification_counts", formatImplicitCutBackendQualificationCounts(global_backend_qualification_counts))
            .value("required_implicit_cut_backend_qualification", (options.require_production_qualified_implicit_cut_backend ? "ProductionQualified" : "none"))
            .value("implicit_cut_backend_seconds", backend_timing.local)
            .value("implicit_cut_backend_seconds_min", backend_timing.min)
            .value("implicit_cut_backend_seconds_mean", backend_timing.mean)
            .value("implicit_cut_backend_seconds_max", backend_timing.max)
            .value("implicit_cut_backend_internal_seconds", result.backend_elapsed_seconds)
            .value("implicit_cut_backend_internal_seconds_total", global_backend_elapsed_seconds)
            .text("generated_cell_work_scope", "summed_rank_local_including_ghost_cells")
            .value("generated_cell_cache_hits", global_generated_cell_cache_hits)
            .value("generated_cell_cache_misses", global_generated_cell_cache_misses)
            .value("generated_cell_cache_unchanged_dof_hits", global_generated_cell_cache_unchanged_dof_hits)
            .value("generated_cell_refresh_candidates", global_generated_cell_refresh_candidates)
            .value("generated_cell_directly_affected", global_generated_cell_directly_affected)
            .value("generated_cell_affected_neighborhood", global_generated_cell_affected_neighborhood)
            .value("generated_cell_affected_neighborhood_layers", result.affected_cell_neighborhood_layers)
            .value("generated_domain_cache_hits", global_generated_domain_cache_hits)
            .value("linear_full_cell_fast_path_cells", global_linear_full_cell_fast_path_cells)
            .value("implicit_cut_fallback_policy", svmp::FE::level_set::implicitCutFallbackPolicyName(options.implicit_cut_fallback_policy))
            .value("geometry_tangent_policy", svmp::FE::level_set::geometryTangentPolicyName(options.geometry_tangent_policy))
            .value("geometry_tangent_warning", (high_order_refreshed_frozen_tangent ? "quadrature_sensitivities_omitted" : "none"))
            .value("implicit_cut_root_tolerance", options.implicit_cut_root_tolerance)
            .value("implicit_cut_root_coordinate_tolerance", options.implicit_cut_root_coordinate_tolerance)
            .value("implicit_cut_root_max_iterations", options.implicit_cut_root_max_iterations)
            .value("implicit_cut_max_subdivision_depth", options.implicit_cut_max_subdivision_depth)
            .value("affected_cell_neighborhood_layers", options.affected_cell_neighborhood_layers)
            .value("generated_cut_ghost_layers", kept_ghost_cut_layers)
            .value("withheld_ghost_cut_fragments", global_withheld_ghost_cut_fragments)
            .value("withheld_ghost_cut_regions", global_withheld_ghost_cut_regions)
            .value("aligned_zero_interface_parent_side", cutIntegrationSideName(options.aligned_zero_interface_parent_side))
            .value("quadrature_order", options.quadrature_order)
            .value("interface_quadrature_order", options.interface_quadrature_order)
            .value("volume_quadrature_order", options.volume_quadrature_order)
            .value("achieved_interface_quadrature_order", result.achieved_interface_quadrature_order)
            .value("achieved_volume_quadrature_order", result.achieved_volume_quadrature_order)
            .value("implicit_cut_fallback_cells", global_implicit_cut_fallback_cells)
            .value("backend_volume_quadrature_point_count", global_backend_volume_quadrature_points)
            .value("backend_interface_quadrature_point_count", global_backend_interface_quadrature_points)
            .value("backend_total_quadrature_point_count", (global_backend_volume_quadrature_points + global_backend_interface_quadrature_points))
            .value("allow_corner_linearized_geometry", (request.allow_corner_linearized_geometry ? "true" : "false"))
            .value("isovalue", request.isovalue)
            .value("cut_context_revision", result.value_revision)
            .value("cut_context_topology_key", topology_key)
            .value("active_cut_request_policy_key", report.request_policy_key)
            .value("quadrature_policy_key", domain_request.quadrature_policy_key)
            .value("source_layout_revision", domain_request.source.layout_revision)
            .value("source_value_revision", domain_request.source.value_revision)
            .value("mesh_geometry_revision", domain_request.mesh_geometry_revision)
            .value("mesh_topology_revision", domain_request.mesh_topology_revision)
            .value("ownership_revision", domain_request.ownership_revision)
            .value("cell_count", global_cell_count)
            .value("corner_linearized_cells", global_corner_linearized_cells)
            .value("active_side_volume", global_active_volume)
            .text("active_side_volume_frame", "reference")
            .value("active_side_volume_local", active_volume)
            .value("active_side_physical_volume", global_active_physical_volume)
            .value("snapshot_active_side_physical_volume", global_snapshot_active_physical_volume)
            .value("active_constant_one_measure_error", active_constant_one_error)
            .value("constant_one_measure_tolerance", constant_one_tolerance)
            .value("active_side_physical_rule_count", global_active_physical_volume_rules)
            .value("active_side_skipped_physical_rule_count", global_active_skipped_physical_volume_rules)
            .value("active_side_available_cut_volume_rule_count", global_active_available_cut_volume_rules)
            .value("active_side_retained_cut_volume_rule_count", global_active_retained_cut_volume_rules)
            .value("active_side_cut_volume_consumer_count", active_cut_volume_consumer_count)
            .value("inactive_side_physical_volume", global_inactive_physical_volume)
            .value("snapshot_inactive_side_physical_volume", global_snapshot_inactive_physical_volume)
            .value("inactive_constant_one_measure_error", inactive_constant_one_error)
            .value("inactive_side_physical_rule_count", global_inactive_physical_volume_rules)
            .value("inactive_side_skipped_physical_rule_count", global_inactive_skipped_physical_volume_rules)
            .value("inactive_side_available_cut_volume_rule_count", global_inactive_available_cut_volume_rules)
            .value("inactive_side_retained_cut_volume_rule_count", global_inactive_retained_cut_volume_rules)
            .value("inactive_side_cut_volume_consumer_count", inactive_cut_volume_consumer_count)
            .value("active_side_raw_volume", global_raw_active_volume)
            .value("active_side_raw_volume_local", raw_active_volume)
            .value("interface_fragments", global_interface_fragments)
            .value("active_interface_fragments", global_active_interface_fragments)
            .value("interface_rule_count", global_active_interface_fragments)
            .value("interface_quadrature_point_count", global_interface_quadrature_points)
            .value("domain_interface_quadrature_point_count", global_interface_quadrature_points)
            .value("domain_volume_quadrature_point_count", global_domain_volume_quadrature_points)
            .value("domain_total_quadrature_point_count", global_domain_total_quadrature_points)
            .value("active_volume_regions", global_active_volume_regions)
            .value("active_volume_rule_count", global_active_volume_regions)
            .value("active_raw_volume_regions", global_raw_active_volume_regions)
            .value("active_pruned_volume_regions", global_pruned_volume_regions)
            .value("active_pruned_volume", global_pruned_volume)
            .value("generated_volume_prune_min_fraction",
                   result.domain.hasExactMaterialGeometry()
                       ? svmp::FE::Real{0}
                       : snapshot_policy.minimum_retained_volume_fraction)
            .text("generated_pruned_volume_scope", "summed_rank_local_including_ghost_cells")
            .value("generated_pruned_volume_rules", global_generated_pruned_volume_rules)
            .value("generated_pruned_volume", global_generated_pruned_volume)
            .value(sim.record_labels.nonempty_active_cells, global_nonempty_active_cells)
            .value("active_cut_cells", global_cut_cells)
            .value(sim.record_labels.full_active_cells, global_full_active_cells)
            .value(sim.record_labels.inactive_cells, global_inactive_cells)
            .value("active_quadrature_points", global_active_quadrature_points)
            .value("active_volume_quadrature_point_count", global_active_quadrature_points)
            .value("active_empty_quadrature_regions", global_empty_quadrature_regions)
            .value("active_nonfinite_measure_regions", global_nonfinite_measure_regions)
            .value("active_negative_measure_regions", global_negative_measure_regions)
            .value("active_min_volume_fraction", global_min_volume_fraction)
            .value("active_max_volume_fraction", global_max_volume_fraction)
            .text("cut_adjacent_scope", "summed_rank_local_including_ghost_cells")
            .value("cut_adjacent_facets", global_cut_adjacent_facets)
            .value("cut_adjacent_metadata", global_cut_adjacent_metadata)
            .value("cut_adjacent_zero_scale", global_zero_scale_count)
            .value("cut_adjacent_nonfinite_scale", global_nonfinite_scale_count)
            .value("cut_adjacent_capped_scale", global_capped_scale_count)
            .value("cut_adjacent_min_scale", global_min_scale)
            .value("cut_adjacent_max_scale", global_max_scale)
            .value("cut_adjacent_mean_scale", global_mean_scale)
            .value("process_vm_kb", memory.vm_kb)
            .value("process_rss_kb", memory.rss_kb)
            .value("basis_cache_entries", svmp::FE::basis::BasisCache::instance().size())
            .value("negative_volume", global_negative_volume)
            .value("negative_reference_volume", global_negative_volume)
            .value("negative_physical_volume", global_negative_physical_volume)
            .value("negative_skipped_physical_rule_count", global_negative_skipped_physical_volume_rules)
            .value("negative_volume_local", summary.negative_volume_measure)
            .value("positive_volume", global_positive_volume)
            .value("positive_reference_volume", global_positive_volume)
            .value("positive_physical_volume", global_positive_physical_volume)
            .value("positive_skipped_physical_rule_count", global_positive_skipped_physical_volume_rules)
            .value("positive_volume_local", summary.positive_volume_measure)
            .rootOnly());
  }

  report.topology_key =
      activeCutContextTopologyFingerprint(topology_bindings, comm);
  if (cutGeometryMemoryReportEnabled()) {
    logCutGeometryMemory(
        "before_install", [&](svmp::FE::LogRecord& record) {
          record.integer(
              "fe_context_transaction_active",
              sim.fe_system->cutIntegrationContextTransactionActive() ? 1 : 0);
          addCutGeometryLifecycleMemory(record, lifecycle);
          addCutGeometryContextMemory(record, "new", context.get());
          addCutGeometryContextMemory(
              record, "installed", sim.fe_system->cutIntegrationContext());
        });
  }
  report.installed_context = context;
  installActiveCutContext(*sim.fe_system, std::move(context));
  logCutGeometryMemory("after_constraint_rebuild");
  svmp::FE::logRecord(
      svmp::FE::LogRecord("LevelSetGeometryService", sim.record_labels.support_refresh_heading)
          .diagnostic(sim.record_labels.support_refresh_diagnostic)
          .value("provenance", (provenance != nullptr ? provenance : "unknown"))
          .value("solution_source", (solution_source != nullptr ? solution_source : "unknown"))
          .value("synchronized_level_set_fields", synchronized_level_set_fields)
          .text("support_source", "retained_cut_context")
          .value("constraints", sim.fe_system->constraints().numConstraints())
          .rootOnly());
  return report;
}

namespace {

bool activeCutContextMatchesRefreshCache(
    const svmp::FE::systems::FESystem& system,
    const ActiveCutContextRefreshCache& cache,
    const svmp::FE::systems::CollectiveCommunicator& comm,
    std::string_view phase)
{
  bool local_matches = false;
  std::exception_ptr local_validation_failure;
  try {
    const auto* context = system.cutIntegrationContext();
    if (context != nullptr &&
        context->levelSetGeometrySnapshotsMatchCurrentMeshRevision(
            system.meshAccess()) &&
        cache.topology_key.has_value() &&
        *cache.topology_key != 0u &&
        !cache.evaluated_state_source_revisions.empty()) {
      local_matches = true;
      for (const auto& [marker, source_revision] :
           cache.evaluated_state_source_revisions) {
        if (source_revision == 0u ||
            !context->hasLevelSetGeometrySnapshotForMarker(marker) ||
            !context->hasExpectedGeneratedSourceValueRevision(marker) ||
            context->expectedGeneratedSourceValueRevision(marker) !=
                source_revision) {
          local_matches = false;
          break;
        }
      }
    }
  } catch (...) {
    local_validation_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_validation_failure, comm, phase);
  return !globalAnyBool(!local_matches, comm);
}

} // namespace

void observeActiveCutContextRefresh(
    const ActiveCutContextRefreshCache& cache,
    const ActiveCutContextRefreshReport& report,
    const char* provenance)
{
  if (cache.observer) {
    cache.observer(
        report,
        provenance != nullptr ? std::string_view{provenance}
                              : std::string_view{"unknown"});
  }
}

namespace {

const char* activeCutRefreshSignatureKindName(
    ActiveCutContextRefreshSignature::SolutionSignatureKind kind) noexcept
{
  switch (kind) {
    case ActiveCutContextRefreshSignature::SolutionSignatureKind::
        LevelSetFieldByteHash:
      return "level_set_field_byte_hash";
    case ActiveCutContextRefreshSignature::SolutionSignatureKind::
        VectorValueRevision:
      return "vector_value_revision";
  }
  return "unknown";
}

// Content key of the level-set field DOF layouts read by the generated cut
// geometry: field identity, monolithic offset, DOF count and the cell and
// vertex DOF maps. Unlike FESystem::dofLayoutRevision(), it does not change
// when setup() redistributes an identical layout.
std::uint64_t activeCutLevelSetDofLayoutKey(
    const svmp::FE::systems::FESystem& system,
    const std::vector<ActiveCutVolumeRequest>& requests)
{
  const auto mix = [](std::uint64_t& h, std::uint64_t value) noexcept {
    mixCutContextHash(h, avalancheCutTopologyFingerprint(value));
  };
  std::set<std::string> field_names;
  for (const auto& request : requests) {
    field_names.insert(request.level_set_field_name);
  }
  std::uint64_t h = kCutContextHashOffset;
  mix(h, static_cast<std::uint64_t>(field_names.size()));
  for (const auto& field_name : field_names) {
    mixCutContextHash(h, field_name);
    const auto field = system.findFieldByName(field_name);
    mix(h, static_cast<std::uint64_t>(field));
    if (field == svmp::FE::INVALID_FIELD_ID) {
      continue;
    }
    const auto& dofs = system.fieldDofHandler(field);
    mix(h, static_cast<std::uint64_t>(system.fieldDofOffset(field)));
    mix(h, static_cast<std::uint64_t>(dofs.getNumDofs()));
    const auto n_cells = dofs.getDofMap().getNumCells();
    mix(h, static_cast<std::uint64_t>(n_cells));
    for (svmp::FE::GlobalIndex cell = 0; cell < n_cells; ++cell) {
      const auto cell_dofs = dofs.getCellDofs(cell);
      mix(h, static_cast<std::uint64_t>(cell_dofs.size()));
      for (const auto dof : cell_dofs) {
        mix(h, static_cast<std::uint64_t>(dof));
      }
    }
    const auto* entity_map = dofs.getEntityDofMap();
    mix(h, entity_map != nullptr ? 1u : 0u);
    if (entity_map == nullptr) {
      continue;
    }
    const auto n_vertices = entity_map->numVertices();
    mix(h, static_cast<std::uint64_t>(n_vertices));
    for (svmp::FE::GlobalIndex vertex = 0; vertex < n_vertices; ++vertex) {
      const auto vertex_dofs = entity_map->getVertexDofs(vertex);
      mix(h, static_cast<std::uint64_t>(vertex_dofs.size()));
      for (const auto dof : vertex_dofs) {
        mix(h, static_cast<std::uint64_t>(dof));
      }
    }
  }
  return h;
}

void populateActiveCutContextRefreshDependencies(
    ActiveCutContextRefreshSignature& signature,
    const svmp::FE::systems::FESystem& system,
    const std::vector<ActiveCutVolumeRequest>& requests)
{
  const auto& mesh = system.meshAccess();
  signature.mesh_geometry_revision = mesh.geometryRevision();
  signature.mesh_topology_revision = mesh.topologyRevision();
  signature.mesh_ownership_revision = mesh.ownershipRevision();
  signature.mesh_numbering_revision = mesh.numberingRevision();
  signature.mesh_field_layout_revision = mesh.fieldLayoutRevision();
  signature.mesh_label_revision = mesh.labelRevision();
  signature.mesh_active_configuration_epoch =
      mesh.activeConfigurationEpoch();
  signature.mesh_coordinate_configuration_key =
      mesh.coordinateConfigurationKey();
  signature.system_space_revision = system.spaceRevision();
  signature.system_dof_layout_revision = system.dofLayoutRevision();
  signature.system_block_layout_revision = system.blockLayoutRevision();
  signature.level_set_dof_layout_key =
      activeCutLevelSetDofLayoutKey(system, requests);
}

void logActiveCutContextRefreshSkipped(
    const ActiveCutContextRefreshSignature& signature,
    const char* provenance,
    const char* solution_source,
    const char* skip_reason)
{
  svmp::FE::logRecord(
      svmp::FE::LogRecord("LevelSetGeometryService", "cut-context refresh skipped")
          .diagnostic("cut_context_refresh_skip")
          .value("provenance", (provenance != nullptr ? provenance : "unknown"))
          .value("solution_source", (solution_source != nullptr ? solution_source : "unknown"))
          .value("skip_reason", (skip_reason != nullptr ? skip_reason : "unknown"))
          .value("active_cut_request_policy_key", signature.request_policy_key)
          .value("signature_kind", activeCutRefreshSignatureKindName(signature.solution_signature_kind))
          .value("solution_hash", signature.solution_hash)
          .value("solution_size", signature.solution_size)
          .value("mesh_geometry_revision", signature.mesh_geometry_revision)
          .value("mesh_topology_revision", signature.mesh_topology_revision)
          .value("ownership_revision", signature.mesh_ownership_revision)
          .value("mesh_numbering_revision", signature.mesh_numbering_revision)
          .value("mesh_field_layout_revision", signature.mesh_field_layout_revision)
          .value("mesh_label_revision", signature.mesh_label_revision)
          .value("mesh_active_configuration_epoch", signature.mesh_active_configuration_epoch)
          .value("mesh_coordinate_configuration_key", signature.mesh_coordinate_configuration_key)
          .value("system_space_revision", signature.system_space_revision)
          .value("system_dof_layout_revision", signature.system_dof_layout_revision)
          .value("system_block_layout_revision", signature.system_block_layout_revision)
          .value("level_set_dof_layout_key", signature.level_set_dof_layout_key)
          .rootOnly());
}

// Diagnostic only: why a cached refresh could not keep the installed context
// (the first differing signature component, or a cache/context mismatch).
const char* activeCutRefreshMissReason(
    const std::optional<ActiveCutContextRefreshSignature>& signature,
    const ActiveCutContextRefreshCache& cache,
    bool context_matches_cache) noexcept
{
  if (!signature.has_value()) {
    return "signature_unavailable";
  }
  if (!cache.last_signature.has_value()) {
    return "cache_empty";
  }
  const auto& a = *signature;
  const auto& b = *cache.last_signature;
  if (a.request_policy_key != b.request_policy_key) {
    return "request_policy_key";
  }
  if (a.solution_signature_kind != b.solution_signature_kind) {
    return "signature_kind";
  }
  if (a.solution_size != b.solution_size) {
    return "solution_size";
  }
  if (a.solution_hash != b.solution_hash) {
    return "level_set_field_hash";
  }
  if (a.level_set_dof_layout_key != b.level_set_dof_layout_key) {
    return "level_set_dof_layout_key";
  }
  if (a.mesh_geometry_revision != b.mesh_geometry_revision ||
      a.mesh_topology_revision != b.mesh_topology_revision ||
      a.mesh_ownership_revision != b.mesh_ownership_revision ||
      a.mesh_numbering_revision != b.mesh_numbering_revision) {
    return "mesh_geometry_topology_revision";
  }
  if (a.mesh_field_layout_revision != b.mesh_field_layout_revision) {
    return "mesh_field_layout_revision";
  }
  if (a.mesh_label_revision != b.mesh_label_revision ||
      a.mesh_active_configuration_epoch !=
          b.mesh_active_configuration_epoch ||
      a.mesh_coordinate_configuration_key !=
          b.mesh_coordinate_configuration_key) {
    return "mesh_label_or_configuration";
  }
  if (a.system_space_revision != b.system_space_revision) {
    return "system_space_revision";
  }
  if (!(a == b)) {
    return "system_layout_revision";
  }
  if (!context_matches_cache) {
    return "installed_context_not_cached";
  }
  return "cache_disabled";
}

void logActiveCutContextRefreshMiss(
    const char* provenance,
    const char* solution_source,
    const char* reason)
{
  if (svmp::FE::rank_log::oopDiagnosticsEnabled(svmp::FE::LogLevel::DEBUG)) {
      svmp::FE::logRecord(
          svmp::FE::LogRecord("LevelSetGeometryService", "cut-context refresh miss")
              .diagnostic("cut_context_refresh_miss")
              .value("provenance", (provenance != nullptr ? provenance : "unknown"))
              .value("solution_source", (solution_source != nullptr ? solution_source : "unknown"))
              .value("reason", (reason != nullptr ? reason : "unknown"))
              .rootOnly());
  }
}

bool activeCutLevelSetFieldLayoutIsAvailable(
    const svmp::FE::systems::FESystem& system,
    const std::vector<ActiveCutVolumeRequest>& requests,
    std::size_t solution_size)
{
  std::set<std::string> field_names;
  for (const auto& request : requests) {
    field_names.insert(request.level_set_field_name);
  }
  if (field_names.empty()) {
    return false;
  }

  for (const auto& field_name : field_names) {
    const auto field = system.findFieldByName(field_name);
    if (field == svmp::FE::INVALID_FIELD_ID) {
      return false;
    }
    const auto field_offset = system.fieldDofOffset(field);
    const auto n_field_dofs = system.fieldDofHandler(field).getNumDofs();
    const bool prescribed = system.fieldRecord(field).source_kind == systems::FieldSourceKind::PrescribedData;
    if (prescribed && system.prescribedFieldCoefficients(field).size() != static_cast<std::size_t>(n_field_dofs)) return false;
    if (!prescribed && (field_offset < 0 ||
        n_field_dofs < 0 ||
        static_cast<std::size_t>(field_offset + n_field_dofs) >
            solution_size)) {
      return false;
    }
  }
  return true;
}

// Hashes the FE-ordered values of the requested level-set fields.
// read(offset, count) returns the solution entries [offset, offset + count)
// in FE order.
template <class ReadFieldValues>
std::optional<std::uint64_t> hashActiveCutLevelSetFieldBytes(
    const svmp::FE::systems::FESystem& system,
    const std::vector<ActiveCutVolumeRequest>& requests,
    std::size_t solution_size,
    ReadFieldValues&& read)
{
  std::set<std::string> field_names;
  for (const auto& request : requests) {
    field_names.insert(request.level_set_field_name);
  }
  if (field_names.empty()) {
    return std::nullopt;
  }

  std::uint64_t h = kCutContextHashOffset;
  mixCutContextHash(h, static_cast<std::uint64_t>(field_names.size()));
  for (const auto& field_name : field_names) {
    const auto field = system.findFieldByName(field_name);
    if (field == svmp::FE::INVALID_FIELD_ID) {
      return std::nullopt;
    }
    const auto field_offset = system.fieldDofOffset(field);
    const auto n_field_dofs = system.fieldDofHandler(field).getNumDofs();
    const bool prescribed = system.fieldRecord(field).source_kind == systems::FieldSourceKind::PrescribedData;
    if (n_field_dofs < 0 || (!prescribed && (field_offset < 0 ||
        static_cast<std::size_t>(field_offset + n_field_dofs) > solution_size))) return std::nullopt;
    mixCutContextHash(h, field_name);
    mixCutContextHash(h, static_cast<std::uint64_t>(field));
    mixCutContextHash(h, static_cast<std::uint64_t>(field_offset));
    mixCutContextHash(h, static_cast<std::uint64_t>(n_field_dofs));
    const auto values = prescribed ? system.prescribedFieldCoefficients(field) : read(field_offset, n_field_dofs);
    if (values.size() != static_cast<std::size_t>(n_field_dofs)) return std::nullopt;
    for (const auto value : values) {
      const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
      for (std::size_t i = 0; i < sizeof(value); ++i) {
        mixCutContextHash(h, static_cast<std::uint64_t>(bytes[i]));
      }
    }
  }
  return h;
}

} // namespace

std::optional<ActiveCutContextRefreshSignature> activeCutContextRefreshSignature(
    const LevelSetGeometryHost& sim,
    const std::vector<ActiveCutVolumeRequest>& requests,
    std::span<const svmp::FE::Real> fe_solution)
{
  if (!sim.fe_system || requests.empty()) {
    return std::nullopt;
  }
  const auto solution_hash = hashActiveCutLevelSetFieldBytes(
      *sim.fe_system, requests, fe_solution.size(),
      [&](svmp::FE::GlobalIndex offset, svmp::FE::GlobalIndex count) {
        return fe_solution.subspan(static_cast<std::size_t>(offset),
                                   static_cast<std::size_t>(count));
      });
  if (!solution_hash.has_value()) {
    return std::nullopt;
  }
  ActiveCutContextRefreshSignature signature;
  signature.request_policy_key = activeCutVolumeRequestPolicyKey(requests);
  populateActiveCutContextRefreshDependencies(
      signature, *sim.fe_system, requests);
  signature.solution_signature_kind =
      ActiveCutContextRefreshSignature::SolutionSignatureKind::
          LevelSetFieldByteHash;
  signature.solution_size = fe_solution.size();
  signature.solution_hash = *solution_hash;
  return signature;
}

std::optional<ActiveCutContextRefreshSignature> activeCutContextRefreshSignature(
    const LevelSetGeometryHost& sim,
    const std::vector<ActiveCutVolumeRequest>& requests,
    const svmp::FE::backends::GenericVector& fe_solution)
{
  if (!sim.fe_system || requests.empty()) {
    return std::nullopt;
  }
  const auto raw_solution_size = fe_solution.size();
  if (raw_solution_size < 0) {
    return std::nullopt;
  }
  const auto solution_size = static_cast<std::size_t>(raw_solution_size);
  try {
    if (fe_solution.localSpan().size() == solution_size) {
      // Every entry is local. Backend storage may be permuted and
      // node-interleaved (FSILS), so the level-set values are read by FE
      // index rather than at FE offsets of localSpan().
      auto view = const_cast<svmp::FE::backends::GenericVector&>(fe_solution)
                      .createGhostedReadView();
      std::vector<svmp::FE::GlobalIndex> rows;
      std::vector<svmp::FE::Real> field_values;
      const auto solution_hash = hashActiveCutLevelSetFieldBytes(
          *sim.fe_system, requests, solution_size,
          [&](svmp::FE::GlobalIndex offset, svmp::FE::GlobalIndex count) {
            rows.resize(static_cast<std::size_t>(count));
            std::iota(rows.begin(), rows.end(), offset);
            field_values.resize(rows.size());
            view->getVectorEntries(rows, field_values);
            return std::span<const svmp::FE::Real>(field_values);
          });
      if (solution_hash.has_value()) {
        ActiveCutContextRefreshSignature signature;
        signature.request_policy_key =
            activeCutVolumeRequestPolicyKey(requests);
        populateActiveCutContextRefreshDependencies(
            signature, *sim.fe_system, requests);
        signature.solution_signature_kind =
            ActiveCutContextRefreshSignature::SolutionSignatureKind::
                LevelSetFieldByteHash;
        signature.solution_size = solution_size;
        signature.solution_hash = *solution_hash;
        return signature;
      }
    }
  } catch (...) {
  }

  if (!activeCutLevelSetFieldLayoutIsAvailable(
          *sim.fe_system,
          requests,
          solution_size)) {
    return std::nullopt;
  }

  ActiveCutContextRefreshSignature signature;
  signature.request_policy_key = activeCutVolumeRequestPolicyKey(requests);
  populateActiveCutContextRefreshDependencies(
      signature, *sim.fe_system, requests);
  signature.solution_signature_kind =
      ActiveCutContextRefreshSignature::SolutionSignatureKind::
          VectorValueRevision;
  signature.solution_size = solution_size;
  // A revision counts the writes to one vector, so it identifies values
  // only together with that vector.
  std::uint64_t revision_key = kCutContextHashOffset;
  mixCutContextHash(revision_key, static_cast<std::uint64_t>(
                                      reinterpret_cast<std::uintptr_t>(&fe_solution)));
  mixCutContextHash(revision_key, fe_solution.valueRevision());
  for (const auto& request : requests) {
    const auto field = sim.fe_system->findFieldByName(request.level_set_field_name);
    if (sim.fe_system->fieldRecord(field).source_kind == systems::FieldSourceKind::PrescribedData)
      mixCutContextHash(revision_key, sim.fe_system->prescribedFieldRevision(field));
  }
  signature.solution_hash = revision_key;
  return signature;
}

namespace {

// Moves the installed context into the reinstall slot of an open reinstall
// window (see ActiveCutContextRefreshCache::reinstall_window_open), replacing
// any previously retained context. Called just before a rebuild replaces the
// installed context. The context is retained only when the cache describes
// it on every rank; the decision is collective.
void retainInstalledActiveCutContextForReinstall(
    const LevelSetGeometryHost& sim,
    ActiveCutContextRefreshCache& cache)
{
  cache.reinstall_candidate.reset();
  if (!cache.reinstall_window_open || !sim.fe_system) {
    return;
  }
  auto context = cache.last_context.lock();
  const bool local_retainable =
      context != nullptr && cache.last_signature.has_value() &&
      context.get() == sim.fe_system->cutIntegrationContext() &&
      !cache.evaluated_state_source_revisions.empty() &&
      cache.topology_key.has_value() && *cache.topology_key != 0u;
  if (globalAnyBool(!local_retainable,
                    systems::activeCollectiveCommunicator(*sim.fe_system))) {
    return;
  }
  ActiveCutContextRefreshCache::RetainedContext retained;
  retained.signature = *cache.last_signature;
  retained.context = std::move(context);
  retained.evaluated_state_source_revisions =
      cache.evaluated_state_source_revisions;
  retained.topology_key = cache.topology_key;
  cache.reinstall_candidate = std::move(retained);
}

// Reinstalls the context retained in an open reinstall window when the
// requested state provably has the same generated-geometry input: an equal
// content signature (level-set bytes, level-set DOF layout content, mesh
// revisions other than the field-layout revision, request policy) and a
// retained context whose snapshots and source revisions are still current.
// As in reinstallRetainedActiveCutContextForRestoredState, the mesh vertex
// field is rewritten from the requested state and the constraints are
// rebuilt exactly as after a rebuild of the same geometry. The installed
// context, when the cache describes it, becomes the new reinstall candidate.
// Every decision is collective. Returns nullopt when the caller must rebuild.
std::optional<ActiveCutContextRefreshReport>
reinstallActiveCutContextCandidate(
    const LevelSetGeometryHost& sim,
    const std::vector<ActiveCutVolumeRequest>& requests,
    std::uint64_t request_policy_key,
    std::span<const svmp::FE::Real> fe_solution,
    const std::optional<ActiveCutContextRefreshSignature>& signature,
    ActiveCutContextRefreshCache& cache,
    const char* provenance,
    const char* solution_source)
{
  if (!sim.fe_system || requests.empty()) {
    return std::nullopt;
  }
  const auto comm = systems::activeCollectiveCommunicator(*sim.fe_system);
  const bool local_available =
      cache.reinstall_window_open &&
      cache.reinstall_candidate.has_value() &&
      cache.reinstall_candidate->context != nullptr &&
      signature.has_value() &&
      !parseBoolEnv("SVMP_DISABLE_ACTIVE_CUT_REFRESH_CACHE", false);
  if (globalAnyBool(!local_available, comm)) {
    return std::nullopt;
  }

  bool local_matches = false;
  std::exception_ptr local_match_failure;
  try {
    const auto& candidate = *cache.reinstall_candidate;
    // Every rebuild that changes the level set rewrites its mesh vertex
    // field and so advances the mesh field-layout revision. That revision is
    // not a geometry input, and the reinstall below rewrites the field from
    // the requested state exactly as a rebuild would, so it is excluded.
    auto comparable = candidate.signature;
    comparable.mesh_field_layout_revision =
        signature->mesh_field_layout_revision;
    if (*signature == comparable && candidate.topology_key.has_value() &&
        *candidate.topology_key != 0u &&
        !candidate.evaluated_state_source_revisions.empty() &&
        candidate.context->levelSetGeometrySnapshotsMatchCurrentMeshRevision(
            sim.fe_system->meshAccess())) {
      local_matches = true;
      for (const auto& [marker, source_revision] :
           candidate.evaluated_state_source_revisions) {
        if (source_revision == 0u ||
            !candidate.context->hasLevelSetGeometrySnapshotForMarker(
                marker) ||
            !candidate.context->hasExpectedGeneratedSourceValueRevision(
                marker) ||
            candidate.context->expectedGeneratedSourceValueRevision(
                marker) != source_revision) {
          local_matches = false;
          break;
        }
      }
    }
  } catch (...) {
    local_match_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_match_failure,
      comm,
      "active_cut_reinstall_candidate_before_reuse_consensus");
  if (globalAnyBool(!local_matches, comm)) {
    return std::nullopt;
  }

  auto reinstalled = std::move(*cache.reinstall_candidate);
  cache.reinstall_candidate.reset();
  // The context being replaced becomes the next candidate, so that the
  // geometry can be swapped back without a rebuild.
  retainInstalledActiveCutContextForReinstall(sim, cache);

  std::size_t synchronized_level_set_fields{0u};
  std::exception_ptr local_sync_failure;
  try {
    synchronized_level_set_fields =
        syncActiveLevelSetVertexFieldsFromSolution(sim, requests, fe_solution);
  } catch (...) {
    local_sync_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_sync_failure,
      comm,
      "active_cut_reinstall_source_sync");
  installActiveCutContext(*sim.fe_system, reinstalled.context);
  svmp::FE::logRecord(
      svmp::FE::LogRecord("LevelSetGeometryService", sim.record_labels.support_refresh_heading)
          .diagnostic(sim.record_labels.support_refresh_diagnostic)
          .value("provenance", (provenance != nullptr ? provenance : "unknown"))
          .value("solution_source", (solution_source != nullptr ? solution_source : "unknown"))
          .value("synchronized_level_set_fields", synchronized_level_set_fields)
          .text("support_source", "retained_cut_context")
          .value("constraints", sim.fe_system->constraints().numConstraints())
          .rootOnly());
  svmp::FE::logRecord(
      svmp::FE::LogRecord("LevelSetGeometryService", "cut context reinstalled")
          .diagnostic("cut_context_reinstall")
          .value("provenance", (provenance != nullptr ? provenance : "unknown"))
          .value("solution_source", (solution_source != nullptr ? solution_source : "unknown"))
          .value("solution_hash", reinstalled.signature.solution_hash)
          .value("level_set_dof_layout_key", reinstalled.signature.level_set_dof_layout_key)
          .value("cut_context_topology_key", *reinstalled.topology_key)
          .value("active_cut_request_policy_key", request_policy_key)
          .rootOnly());

  // As after a rebuild, the cache records the signature of the state after
  // the mesh field was rewritten.
  std::optional<ActiveCutContextRefreshSignature> refreshed_signature;
  try {
    refreshed_signature =
        activeCutContextRefreshSignature(sim, requests, fe_solution);
  } catch (...) {
    refreshed_signature.reset();
  }
  cache.last_signature =
      refreshed_signature.has_value() ? *refreshed_signature : *signature;
  cache.last_vector_signature.reset();
  cache.evaluated_state_source_revisions =
      reinstalled.evaluated_state_source_revisions;
  cache.topology_key = reinstalled.topology_key;
  cache.last_context = reinstalled.context;

  ActiveCutContextRefreshReport report{};
  report.refreshed = true;
  report.request_policy_key = request_policy_key;
  report.topology_key = *reinstalled.topology_key;
  report.evaluated_state_source_revisions =
      reinstalled.evaluated_state_source_revisions;
  report.value_revision =
      reinstalled.evaluated_state_source_revisions.rbegin()->second;
  report.installed_context = reinstalled.context;
  return report;
}

// Keeps the installed context when the requested state differs from the one
// that generated it only in the mesh field-layout revision. That revision
// advances whenever any mesh field is rewritten (in parallel runs it advances
// between the accepted step and the next step without a level-set change),
// but it is not a geometry input: a refresh first rewrites the level-set
// vertex field from the requested state and generates the geometry from that
// state. The level-set bytes, the level-set DOF layout, the other mesh
// revisions and the request policy must be equal, and the installed context
// must match the cache's snapshot source revisions. As after a rebuild of the
// same geometry, the vertex field is rewritten, the context is installed
// again (running the context-update callbacks) and the constraint state is
// rebuilt. Every decision is collective. Returns nullopt when the caller
// must rebuild.
std::optional<ActiveCutContextRefreshReport>
resyncInstalledActiveCutContext(
    const LevelSetGeometryHost& sim,
    const std::vector<ActiveCutVolumeRequest>& requests,
    std::uint64_t request_policy_key,
    std::span<const svmp::FE::Real> fe_solution,
    const std::optional<ActiveCutContextRefreshSignature>& signature,
    ActiveCutContextRefreshCache& cache,
    bool context_matches_cache,
    const char* provenance,
    const char* solution_source)
{
  if (!sim.fe_system || requests.empty()) {
    return std::nullopt;
  }
  const auto comm = systems::activeCollectiveCommunicator(*sim.fe_system);
  auto context = cache.last_context.lock();
  bool local_resyncable = false;
  if (context_matches_cache && signature.has_value() &&
      cache.last_signature.has_value() && context != nullptr &&
      context.get() == sim.fe_system->cutIntegrationContext() &&
      cache.topology_key.has_value() && *cache.topology_key != 0u &&
      !cache.evaluated_state_source_revisions.empty() &&
      !parseBoolEnv("SVMP_DISABLE_ACTIVE_CUT_REFRESH_CACHE", false) &&
      !parseBoolEnv("SVMP_DISABLE_CUT_CONTEXT_RESYNC", false)) {
    auto comparable = *cache.last_signature;
    comparable.mesh_field_layout_revision =
        signature->mesh_field_layout_revision;
    local_resyncable = *signature == comparable;
  }
  if (globalAnyBool(!local_resyncable, comm)) {
    return std::nullopt;
  }

  std::size_t synchronized_level_set_fields{0u};
  std::exception_ptr local_sync_failure;
  try {
    synchronized_level_set_fields =
        syncActiveLevelSetVertexFieldsFromSolution(sim, requests, fe_solution);
  } catch (...) {
    local_sync_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_sync_failure,
      comm,
      "active_cut_resync_source_sync");
  installActiveCutContext(*sim.fe_system, context);
  svmp::FE::logRecord(
      svmp::FE::LogRecord("LevelSetGeometryService", sim.record_labels.support_refresh_heading)
          .diagnostic(sim.record_labels.support_refresh_diagnostic)
          .value("provenance", (provenance != nullptr ? provenance : "unknown"))
          .value("solution_source", (solution_source != nullptr ? solution_source : "unknown"))
          .value("synchronized_level_set_fields", synchronized_level_set_fields)
          .text("support_source", "retained_cut_context")
          .value("constraints", sim.fe_system->constraints().numConstraints())
          .rootOnly());
  svmp::FE::logRecord(
      svmp::FE::LogRecord("LevelSetGeometryService", "cut context kept after a mesh field change")
          .diagnostic("cut_context_resync")
          .value("provenance", (provenance != nullptr ? provenance : "unknown"))
          .value("solution_source", (solution_source != nullptr ? solution_source : "unknown"))
          .value("solution_hash", signature->solution_hash)
          .value("cut_context_topology_key", *cache.topology_key)
          .value("active_cut_request_policy_key", request_policy_key)
          .rootOnly());

  // As after a rebuild, the cache records the signature of the state after
  // the mesh field was rewritten.
  std::optional<ActiveCutContextRefreshSignature> refreshed_signature;
  try {
    refreshed_signature =
        activeCutContextRefreshSignature(sim, requests, fe_solution);
  } catch (...) {
    refreshed_signature.reset();
  }
  cache.last_signature =
      refreshed_signature.has_value() ? *refreshed_signature : *signature;
  cache.last_vector_signature.reset();

  ActiveCutContextRefreshReport report{};
  report.refreshed = true;
  report.request_policy_key = request_policy_key;
  report.topology_key = *cache.topology_key;
  report.evaluated_state_source_revisions =
      cache.evaluated_state_source_revisions;
  report.value_revision =
      cache.evaluated_state_source_revisions.rbegin()->second;
  report.installed_context = context;
  return report;
}

} // namespace

ActiveCutContextRefreshReport refreshActiveCutIntegrationContextFromSolutionCached(
    const LevelSetGeometryHost& sim,
    const std::vector<ActiveCutVolumeRequest>& active_cut_requests,
    std::span<const svmp::FE::Real> fe_solution,
    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
    ActiveCutContextRefreshCache& cache,
    const char* provenance,
    const char* solution_source)
{
  const auto& requests = active_cut_requests;
  ActiveCutContextRefreshReport skipped_report{};
  if (!sim.fe_system) {
    if (!requests.empty()) {
      throw std::runtime_error(
          "Cached active-cut refresh has configured requests but no FE system; communicator consensus is unavailable.");
    }
    return skipped_report;
  }
  skipped_report.request_policy_key =
      requireActiveCutRequestConsensus(*sim.fe_system, requests);
  if (requests.empty()) {
    return skipped_report;
  }
  const auto comm = systems::activeCollectiveCommunicator(*sim.fe_system);
  const auto signature =
      activeCutContextRefreshSignature(sim, requests, fe_solution);
  const bool disable_refresh_cache =
      parseBoolEnv("SVMP_DISABLE_ACTIVE_CUT_REFRESH_CACHE", false);
  const bool context_matches_cache = activeCutContextMatchesRefreshCache(
      *sim.fe_system,
      cache,
      comm,
      "active_cut_span_context_before_cache_consensus");
  const bool local_can_skip =
      !disable_refresh_cache &&
      signature.has_value() &&
      cache.last_signature.has_value() &&
      *signature == *cache.last_signature &&
      context_matches_cache;
  if (!globalAnyBool(!local_can_skip, comm)) {
    skipped_report.evaluated_state_source_revisions =
        cache.evaluated_state_source_revisions;
    skipped_report.topology_key =
        cache.topology_key.value_or(0u);
    skipped_report.reused_installed_context = true;
    logActiveCutContextRefreshSkipped(
        *signature,
        provenance,
        solution_source,
        "level_set_field_hash_unchanged");
    observeActiveCutContextRefresh(cache, skipped_report, provenance);
    return skipped_report;
  }

  logActiveCutContextRefreshMiss(
      provenance,
      solution_source,
      activeCutRefreshMissReason(signature, cache, context_matches_cache));
  if (auto resynced = resyncInstalledActiveCutContext(
          sim,
          requests,
          skipped_report.request_policy_key,
          fe_solution,
          signature,
          cache,
          context_matches_cache,
          provenance,
          solution_source)) {
    observeActiveCutContextRefresh(cache, *resynced, provenance);
    return *resynced;
  }
  if (auto reinstalled = reinstallActiveCutContextCandidate(
          sim,
          requests,
          skipped_report.request_policy_key,
          fe_solution,
          signature,
          cache,
          provenance,
          solution_source)) {
    observeActiveCutContextRefresh(cache, *reinstalled, provenance);
    return *reinstalled;
  }
  retainInstalledActiveCutContextForReinstall(sim, cache);
  auto report = refreshActiveCutIntegrationContextFromSolution(
      sim,
      active_cut_requests,
      fe_solution,
      lifecycle,
      provenance,
      solution_source,
      true);
  if (report.refreshed) {
    const auto refreshed_signature =
        activeCutContextRefreshSignature(sim, requests, fe_solution);
    if (refreshed_signature.has_value()) {
      cache.last_signature = *refreshed_signature;
    } else if (signature.has_value()) {
      cache.last_signature = *signature;
    }
    cache.last_vector_signature.reset();
    cache.evaluated_state_source_revisions =
        report.evaluated_state_source_revisions;
    cache.topology_key = report.topology_key;
    cache.last_context = report.installed_context;
  }
  observeActiveCutContextRefresh(cache, report, provenance);
  return report;
}

namespace {

ActiveCutContextRefreshReport refreshActiveCutIntegrationContextCachedFromVector(
    const LevelSetGeometryHost& sim,
    const std::vector<ActiveCutVolumeRequest>& active_cut_requests,
    svmp::FE::backends::GenericVector& solution,
    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
    ActiveCutContextRefreshCache& cache,
    const char* provenance,
    const char* solution_source)
{
  const auto& requests = active_cut_requests;
  ActiveCutContextRefreshReport skipped_report{};
  if (!sim.fe_system) {
    if (!requests.empty()) {
      throw std::runtime_error(
          "Cached active-cut vector refresh has configured requests but no FE system; communicator consensus is unavailable.");
    }
    return skipped_report;
  }
  skipped_report.request_policy_key =
      requireActiveCutRequestConsensus(*sim.fe_system, requests);
  if (requests.empty()) {
    return skipped_report;
  }
  const auto comm = systems::activeCollectiveCommunicator(*sim.fe_system);
  std::optional<ActiveCutContextRefreshSignature> vector_signature;
  std::exception_ptr local_vector_signature_failure;
  try {
    vector_signature =
        activeCutContextRefreshSignature(sim, requests, solution);
  } catch (...) {
    local_vector_signature_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_vector_signature_failure,
      comm,
      "active_cut_vector_signature_before_cache_consensus");
  const bool disable_refresh_cache =
      parseBoolEnv("SVMP_DISABLE_ACTIVE_CUT_REFRESH_CACHE", false);
  const bool context_matches_cache = activeCutContextMatchesRefreshCache(
      *sim.fe_system,
      cache,
      comm,
      "active_cut_vector_context_before_cache_consensus");
  const bool local_vector_can_skip =
      !disable_refresh_cache &&
      vector_signature.has_value() &&
      cache.last_vector_signature.has_value() &&
      *vector_signature == *cache.last_vector_signature &&
      context_matches_cache;
  if (!globalAnyBool(!local_vector_can_skip, comm)) {
    skipped_report.evaluated_state_source_revisions =
        cache.evaluated_state_source_revisions;
    skipped_report.topology_key =
        cache.topology_key.value_or(0u);
    skipped_report.reused_installed_context = true;
    const char* skip_reason =
        vector_signature->solution_signature_kind ==
                ActiveCutContextRefreshSignature::SolutionSignatureKind::
                    LevelSetFieldByteHash
            ? "level_set_field_hash_unchanged"
            : "vector_value_revision_unchanged";
    logActiveCutContextRefreshSkipped(
        *vector_signature,
        provenance,
        solution_source,
        skip_reason);
    observeActiveCutContextRefresh(cache, skipped_report, provenance);
    return skipped_report;
  }

  std::vector<svmp::FE::Real> fe_solution;
  std::optional<ActiveCutContextRefreshSignature> signature;
  std::exception_ptr local_gather_failure;
  try {
    fe_solution = gatherFeOrderedSolution(solution, comm);
    signature = activeCutContextRefreshSignature(
        sim,
        requests,
        std::span<const svmp::FE::Real>(
            fe_solution.data(), fe_solution.size()));
  } catch (...) {
    local_gather_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_gather_failure,
      comm,
      "active_cut_vector_gather_before_field_hash_consensus");
  const bool local_fe_can_skip =
      !disable_refresh_cache &&
      signature.has_value() &&
      cache.last_signature.has_value() &&
      *signature == *cache.last_signature &&
      context_matches_cache;
  if (!globalAnyBool(!local_fe_can_skip, comm)) {
    skipped_report.evaluated_state_source_revisions =
        cache.evaluated_state_source_revisions;
    skipped_report.topology_key =
        cache.topology_key.value_or(0u);
    skipped_report.reused_installed_context = true;
    if (vector_signature.has_value()) {
      cache.last_vector_signature = *vector_signature;
    }
    logActiveCutContextRefreshSkipped(
        *signature,
        provenance,
        solution_source,
        "level_set_field_hash_unchanged");
    observeActiveCutContextRefresh(cache, skipped_report, provenance);
    return skipped_report;
  }

  logActiveCutContextRefreshMiss(
      provenance,
      solution_source,
      activeCutRefreshMissReason(signature, cache, context_matches_cache));
  if (auto resynced = resyncInstalledActiveCutContext(
          sim,
          requests,
          skipped_report.request_policy_key,
          std::span<const svmp::FE::Real>(
              fe_solution.data(), fe_solution.size()),
          signature,
          cache,
          context_matches_cache,
          provenance,
          solution_source)) {
    const auto refreshed_vector_signature =
        activeCutContextRefreshSignature(sim, requests, solution);
    if (refreshed_vector_signature.has_value()) {
      cache.last_vector_signature = *refreshed_vector_signature;
    } else if (vector_signature.has_value()) {
      cache.last_vector_signature = *vector_signature;
    }
    observeActiveCutContextRefresh(cache, *resynced, provenance);
    return *resynced;
  }
  if (auto reinstalled = reinstallActiveCutContextCandidate(
          sim,
          requests,
          skipped_report.request_policy_key,
          std::span<const svmp::FE::Real>(
              fe_solution.data(), fe_solution.size()),
          signature,
          cache,
          provenance,
          solution_source)) {
    const auto refreshed_vector_signature =
        activeCutContextRefreshSignature(sim, requests, solution);
    if (refreshed_vector_signature.has_value()) {
      cache.last_vector_signature = *refreshed_vector_signature;
    } else if (vector_signature.has_value()) {
      cache.last_vector_signature = *vector_signature;
    }
    observeActiveCutContextRefresh(cache, *reinstalled, provenance);
    return *reinstalled;
  }
  retainInstalledActiveCutContextForReinstall(sim, cache);
  auto report = refreshActiveCutIntegrationContextFromSolution(
      sim,
      active_cut_requests,
      std::span<const svmp::FE::Real>(fe_solution.data(), fe_solution.size()),
      lifecycle,
      provenance,
      solution_source,
      true);
  if (report.refreshed) {
    const auto refreshed_signature = activeCutContextRefreshSignature(
        sim,
        requests,
        std::span<const svmp::FE::Real>(fe_solution.data(), fe_solution.size()));
    if (refreshed_signature.has_value()) {
      cache.last_signature = *refreshed_signature;
    } else if (signature.has_value()) {
      cache.last_signature = *signature;
    }
    const auto refreshed_vector_signature =
        activeCutContextRefreshSignature(sim, requests, solution);
    if (refreshed_vector_signature.has_value()) {
      cache.last_vector_signature = *refreshed_vector_signature;
    } else if (vector_signature.has_value()) {
      cache.last_vector_signature = *vector_signature;
    }
    cache.evaluated_state_source_revisions =
        report.evaluated_state_source_revisions;
    cache.topology_key = report.topology_key;
    cache.last_context = report.installed_context;
  }
  observeActiveCutContextRefresh(cache, report, provenance);
  return report;
}

} // namespace

ActiveCutContextRefreshReport refreshActiveCutIntegrationContextCached(
    const LevelSetGeometryHost& sim,
    const std::vector<ActiveCutVolumeRequest>& active_cut_requests,
    svmp::FE::backends::GenericVector& solution,
    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
    ActiveCutContextRefreshCache& cache,
    const char* provenance)
{
  return refreshActiveCutIntegrationContextCachedFromVector(
      sim,
      active_cut_requests,
      solution,
      lifecycle,
      cache,
      provenance,
      "fe_vector");
}

ActiveCutContextRefreshReport refreshActiveCutIntegrationContextCached(
    const LevelSetGeometryHost& sim,
    const std::vector<ActiveCutVolumeRequest>& active_cut_requests,
    const svmp::FE::systems::SystemStateView& state,
    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
    ActiveCutContextRefreshCache& cache,
    const char* provenance)
{
  if (!sim.fe_system) {
    return {};
  }
  const char* solution_source =
      state.u_vector != nullptr ? "state_vector_fe_ordered"
                                : "state_span_assumed_fe_ordered";
  if (state.u_vector != nullptr) {
    auto* solution =
        const_cast<svmp::FE::backends::GenericVector*>(state.u_vector);
    return refreshActiveCutIntegrationContextCachedFromVector(
        sim,
        active_cut_requests,
        *solution,
        lifecycle,
        cache,
        provenance,
        solution_source);
  }
  const auto fe_solution = gatherFeOrderedSolution(
      state, systems::activeCollectiveCommunicator(*sim.fe_system));
  return refreshActiveCutIntegrationContextFromSolutionCached(
      sim,
      active_cut_requests,
      std::span<const svmp::FE::Real>(fe_solution.data(), fe_solution.size()),
      lifecycle,
      cache,
      provenance,
      solution_source);
}

void armActiveCutRestoreRetention(
    ActiveCutContextRefreshCache& cache) noexcept
{
  cache.retained_restore_context.reset();
  cache.restore_pin_state =
      ActiveCutContextRefreshCache::RestorePinState::Armed;
  cache.closeReinstallWindow();
}

void releaseActiveCutRestoreRetention(
    ActiveCutContextRefreshCache& cache) noexcept
{
  cache.retained_restore_context.reset();
  cache.restore_pin_state =
      ActiveCutContextRefreshCache::RestorePinState::Idle;
  cache.closeReinstallWindow();
}

// Called after every outer fixed-point refresh. Between
// armActiveCutRestoreRetention() (before_physics_solve) and the second outer
// pass of the attempt, it retains the installed context, so that at the end
// of the entry synchronization the cache holds the geometry of the canonical
// entry state, which RestoredOuterFixedPointState rolls back to. Only with
// SVMP_RETAIN_RESTORED_CUT_CONTEXT=1 (see ActiveCutContextRefreshCache).
void retainActiveCutContextAtAttemptEntry(
    const LevelSetGeometryHost& sim,
    ActiveCutContextRefreshCache& cache,
    bool outer_fixed_point_state,
    bool projected_outer_fixed_point_state)
{
  using PinState = ActiveCutContextRefreshCache::RestorePinState;
  if (!parseBoolEnv("SVMP_RETAIN_RESTORED_CUT_CONTEXT", false)) {
    cache.retained_restore_context.reset();
    cache.restore_pin_state = PinState::Idle;
    return;
  }
  if (outer_fixed_point_state) {
    if (cache.restore_pin_state == PinState::Armed) {
      cache.restore_pin_state = PinState::Pinning;
    } else if (cache.restore_pin_state == PinState::Pinning) {
      // A later outer pass: the entry geometry is already retained.
      cache.restore_pin_state = PinState::Idle;
      return;
    }
  }
  if (cache.restore_pin_state != PinState::Pinning ||
      (!outer_fixed_point_state && !projected_outer_fixed_point_state)) {
    return;
  }
  auto context = cache.last_context.lock();
  if (!sim.fe_system || !context || !cache.last_signature.has_value() ||
      context.get() != sim.fe_system->cutIntegrationContext() ||
      cache.evaluated_state_source_revisions.empty() ||
      !cache.topology_key.has_value() || *cache.topology_key == 0u) {
    cache.retained_restore_context.reset();
    return;
  }
  ActiveCutContextRefreshCache::RetainedContext retained;
  retained.signature = *cache.last_signature;
  retained.context = std::move(context);
  retained.evaluated_state_source_revisions =
      cache.evaluated_state_source_revisions;
  retained.topology_key = cache.topology_key;
  cache.retained_restore_context = std::move(retained);
}

// Reinstalls the retained entry geometry for a restored state when the
// restored state provably has the same generated-geometry input: an equal
// content signature (level-set bytes, level-set DOF layout content, mesh
// revisions and request policy) and a retained context whose snapshots and
// source revisions are still current. The installed context is replaced and
// the constraints are rebuilt exactly as after a refresh that rebuilds the
// same geometry. Every decision is collective. Returns nullopt when the
// caller must refresh normally (which also covers an installed context that
// already has this content).
std::optional<ActiveCutContextRefreshReport>
reinstallRetainedActiveCutContextForRestoredState(
    const LevelSetGeometryHost& sim,
    const std::vector<ActiveCutVolumeRequest>& active_cut_requests,
    const svmp::FE::systems::SystemStateView& state,
    ActiveCutContextRefreshCache& cache,
    const char* provenance)
{
  if (!sim.fe_system) {
    return std::nullopt;
  }
  const auto& requests = active_cut_requests;
  const auto request_policy_key =
      requireActiveCutRequestConsensus(*sim.fe_system, requests);
  if (requests.empty()) {
    return std::nullopt;
  }
  const auto comm = systems::activeCollectiveCommunicator(*sim.fe_system);
  const bool local_available =
      cache.retained_restore_context.has_value() &&
      cache.retained_restore_context->context != nullptr &&
      !parseBoolEnv("SVMP_DISABLE_ACTIVE_CUT_REFRESH_CACHE", false) &&
      parseBoolEnv("SVMP_RETAIN_RESTORED_CUT_CONTEXT", false);
  if (globalAnyBool(!local_available, comm)) {
    return std::nullopt;
  }

  std::vector<svmp::FE::Real> fe_solution;
  std::optional<ActiveCutContextRefreshSignature> signature;
  bool local_retained_matches = false;
  std::exception_ptr local_signature_failure;
  try {
    fe_solution = gatherFeOrderedSolution(state, comm);
    signature = activeCutContextRefreshSignature(
        sim,
        requests,
        std::span<const svmp::FE::Real>(
            fe_solution.data(), fe_solution.size()));
    const auto& retained = *cache.retained_restore_context;
    // Every rebuild that changes the level set rewrites its mesh vertex
    // field and so advances the mesh field-layout revision. That revision is
    // not a geometry input, and the reinstall below rewrites the field from
    // the restored state exactly as a rebuild would, so it is excluded here.
    std::optional<ActiveCutContextRefreshSignature> comparable;
    if (signature.has_value()) {
      comparable = retained.signature;
      comparable->mesh_field_layout_revision =
          signature->mesh_field_layout_revision;
    }
    if (comparable.has_value() && *signature == *comparable &&
        retained.topology_key.has_value() &&
        *retained.topology_key != 0u &&
        !retained.evaluated_state_source_revisions.empty() &&
        retained.context->levelSetGeometrySnapshotsMatchCurrentMeshRevision(
            sim.fe_system->meshAccess())) {
      local_retained_matches = true;
      for (const auto& [marker, source_revision] :
           retained.evaluated_state_source_revisions) {
        if (source_revision == 0u ||
            !retained.context->hasLevelSetGeometrySnapshotForMarker(
                marker) ||
            !retained.context->hasExpectedGeneratedSourceValueRevision(
                marker) ||
            retained.context->expectedGeneratedSourceValueRevision(
                marker) != source_revision) {
          local_retained_matches = false;
          break;
        }
      }
    }
  } catch (...) {
    local_signature_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_signature_failure,
      comm,
      "restored_active_cut_signature_before_reuse_consensus");
  const bool installed_context_matches =
      activeCutContextMatchesRefreshCache(
          *sim.fe_system,
          cache,
          comm,
          "restored_active_cut_installed_context_before_reuse_consensus") &&
      signature.has_value() && cache.last_signature.has_value() &&
      *signature == *cache.last_signature;
  if (!globalAnyBool(!installed_context_matches, comm) ||
      globalAnyBool(!local_retained_matches, comm)) {
    return std::nullopt;
  }

  const auto retained = *cache.retained_restore_context;
  std::size_t synchronized_level_set_fields{0u};
  std::exception_ptr local_sync_failure;
  try {
    synchronized_level_set_fields =
        syncActiveLevelSetVertexFieldsFromSolution(
            sim,
            requests,
            std::span<const svmp::FE::Real>(
                fe_solution.data(), fe_solution.size()));
  } catch (...) {
    local_sync_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_sync_failure,
      comm,
      "restored_active_cut_source_sync_before_reinstall");
  installActiveCutContext(*sim.fe_system, retained.context);
  const char* solution_source =
      state.u_vector != nullptr ? "state_vector_fe_ordered"
                                : "state_span_assumed_fe_ordered";
  svmp::FE::logRecord(
      svmp::FE::LogRecord("LevelSetGeometryService", sim.record_labels.support_refresh_heading)
          .diagnostic(sim.record_labels.support_refresh_diagnostic)
          .value("provenance", (provenance != nullptr ? provenance : "unknown"))
          .value("solution_source", solution_source)
          .value("synchronized_level_set_fields", synchronized_level_set_fields)
          .text("support_source", "retained_cut_context")
          .value("constraints", sim.fe_system->constraints().numConstraints())
          .rootOnly());
  svmp::FE::LogRecord reuse_line("LevelSetGeometryService", "restored-state cut context reused");
  reuse_line.diagnostic("cut_context_restored_reuse")
      .value("provenance", (provenance != nullptr ? provenance : "unknown"))
      .value("solution_source", solution_source)
      .value("solution_hash", retained.signature.solution_hash)
      .value("level_set_dof_layout_key", retained.signature.level_set_dof_layout_key)
      .value("cut_context_topology_key", *retained.topology_key)
      .value("active_cut_request_policy_key", request_policy_key)
      .rootOnly();
  for (const auto& [marker, source_revision] :
       retained.evaluated_state_source_revisions) {
    reuse_line.child("cut_context_restored_reuse_marker", {})
        .value("marker", marker)
        .value("source_value_revision", source_revision);
  }
  svmp::FE::logRecord(reuse_line);

  // As after a rebuild, the cache records the signature of the state after
  // the mesh field was rewritten.
  std::optional<ActiveCutContextRefreshSignature> refreshed_signature;
  try {
    refreshed_signature = activeCutContextRefreshSignature(
        sim,
        requests,
        std::span<const svmp::FE::Real>(
            fe_solution.data(), fe_solution.size()));
  } catch (...) {
    refreshed_signature.reset();
  }
  cache.last_signature =
      refreshed_signature.has_value() ? *refreshed_signature : *signature;
  cache.last_vector_signature.reset();
  cache.evaluated_state_source_revisions =
      retained.evaluated_state_source_revisions;
  cache.topology_key = retained.topology_key;
  cache.last_context = retained.context;

  ActiveCutContextRefreshReport report{};
  report.refreshed = true;
  report.request_policy_key = request_policy_key;
  report.topology_key = *retained.topology_key;
  report.evaluated_state_source_revisions =
      retained.evaluated_state_source_revisions;
  report.value_revision =
      retained.evaluated_state_source_revisions.rbegin()->second;
  report.installed_context = retained.context;
  observeActiveCutContextRefresh(cache, report, provenance);
  return report;
}

namespace {

PrescribedFieldCoefficientCheckpoint
capturePrescribedFieldCoefficients(
    const svmp::FE::systems::FESystem& system,
    std::span<const svmp::FE::FieldId> fields)
{
  PrescribedFieldCoefficientCheckpoint checkpoint;
  std::set<svmp::FE::FieldId> visited;
  for (const auto field : fields) {
    if (field == svmp::FE::INVALID_FIELD_ID ||
        !visited.insert(field).second) {
      if (field == svmp::FE::INVALID_FIELD_ID) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Cannot checkpoint an invalid prescribed field.");
      }
      continue;
    }
    const auto& record = system.fieldRecord(field);
    if (record.source_kind !=
        svmp::FE::systems::FieldSourceKind::PrescribedData) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Geometry transaction field '" +
          record.name + "' is not prescribed data.");
    }
    const auto coefficients =
        system.prescribedFieldCoefficients(field);
    PrescribedFieldCoefficientCheckpoint::Field saved;
    saved.id = field;
    saved.had_coefficients = !coefficients.empty();
    saved.coefficients.assign(
        coefficients.begin(), coefficients.end());
    checkpoint.fields.push_back(std::move(saved));
  }
  return checkpoint;
}

void restorePrescribedFieldCoefficients(
    svmp::FE::systems::FESystem& system,
    const PrescribedFieldCoefficientCheckpoint& checkpoint)
{
  for (const auto& field : checkpoint.fields) {
    if (field.had_coefficients) {
      system.setPrescribedFieldCoefficients(
          field.id,
          std::span<const svmp::FE::Real>(
              field.coefficients.data(), field.coefficients.size()));
    } else {
      system.clearPrescribedFieldCoefficients(field.id);
    }
  }
}

} // namespace

// LevelSetGeometryTransaction (LevelSetMaintenanceGeometryTransaction in the
// driver), with the member functions defined out of the class.

LevelSetGeometryTransaction::LevelSetGeometryTransaction(
    LevelSetGeometryHost sim,
    svmp::FE::level_set::LevelSetGeneratedInterfaceLifecycle& lifecycle,
    ActiveCutContextRefreshCache& refresh_cache,
    const std::vector<ActiveCutVolumeRequest>& requests,
    std::span<const svmp::FE::FieldId> prescribed_fields)
    : sim_(sim),
      lifecycle_(lifecycle),
      refresh_cache_(refresh_cache),
      requests_(requests)
{
  if (!sim_.fe_system) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set maintenance geometry transaction requires an FE system.");
  }
  const auto comm = systems::activeCollectiveCommunicator(*sim_.fe_system);
  std::exception_ptr local_checkpoint_failure;
  try {
    refresh_cache_backup_ = refresh_cache;
    mesh_field_checkpoint_ =
        captureActiveLevelSetMeshFields(sim, requests);
    prescribed_field_checkpoint_ =
        capturePrescribedFieldCoefficients(
            *sim_.fe_system, prescribed_fields);
  } catch (...) {
    local_checkpoint_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_checkpoint_failure,
      comm,
      "level_set_geometry_transaction_checkpoint");

  std::exception_ptr local_system_preflight_failure;
  try {
    if (!sim_.fe_system->isSetup()) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set maintenance geometry transaction requires a setup FE system.");
    }
    if (sim_.fe_system->cutIntegrationContextTransactionActive()) {
      throw std::logic_error(
          "[svMultiPhysics::Application] Cut-integration-context transaction is already active.");
    }
  } catch (...) {
    local_system_preflight_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_system_preflight_failure,
      comm,
      "level_set_geometry_transaction_system_preflight");

  std::exception_ptr local_lifecycle_failure;
  try {
    lifecycle_.beginTransaction();
    lifecycle_transaction_active_ = true;
  } catch (...) {
    local_lifecycle_failure = std::current_exception();
  }
  if (globalAnyBool(local_lifecycle_failure != nullptr, comm)) {
    std::exception_ptr local_cleanup_failure;
    if (lifecycle_transaction_active_) {
      try {
        lifecycle_.rollbackTransaction();
        lifecycle_transaction_active_ = false;
      } catch (...) {
        local_cleanup_failure = std::current_exception();
      }
    }
    const bool cleanup_failed =
        globalAnyBool(local_cleanup_failure != nullptr, comm);
    if (local_lifecycle_failure) {
      std::rethrow_exception(local_lifecycle_failure);
    }
    if (local_cleanup_failure) {
      std::rethrow_exception(local_cleanup_failure);
    }
    throw std::runtime_error(
        cleanup_failed
            ? "[svMultiPhysics::Application] Another active FE rank failed "
              "level-set geometry lifecycle begin and cleanup did not "
              "complete on every rank."
            : "[svMultiPhysics::Application] Another active FE rank failed "
              "level-set geometry lifecycle begin.");
  }

  std::exception_ptr local_system_failure;
  try {
    // FESystem coordinates its own rank-local backup preparation before it
    // publishes the transaction backup.
    sim_.fe_system->beginCutIntegrationContextTransaction();
    system_transaction_active_ = true;
  } catch (...) {
    local_system_failure = std::current_exception();
  }
  if (globalAnyBool(local_system_failure != nullptr, comm)) {
    std::exception_ptr local_cleanup_failure;
    try {
      lifecycle_.rollbackTransaction();
      lifecycle_transaction_active_ = false;
    } catch (...) {
      local_cleanup_failure = std::current_exception();
    }
    const bool cleanup_failed =
        globalAnyBool(local_cleanup_failure != nullptr, comm);
    if (local_system_failure) {
      std::rethrow_exception(local_system_failure);
    }
    if (local_cleanup_failure) {
      std::rethrow_exception(local_cleanup_failure);
    }
    throw std::runtime_error(
        cleanup_failed
            ? "[svMultiPhysics::Application] Another active FE rank failed "
              "cut-context transaction begin and lifecycle cleanup did not "
              "complete on every rank."
            : "[svMultiPhysics::Application] Another active FE rank failed "
              "cut-context transaction begin.");
  }
  active_ = true;
}

LevelSetGeometryTransaction::~LevelSetGeometryTransaction()
{
  if (!active_) {
    return;
  }
  try {
    rollback();
  } catch (...) {
  }
}

ActiveCutContextRefreshReport LevelSetGeometryTransaction::refresh(
    const std::vector<ActiveCutVolumeRequest>& active_cut_requests,
    std::span<const svmp::FE::Real> candidate,
    bool force_rebuild)
{
  if (!active_) {
    throw std::logic_error(
        "level-set maintenance geometry transaction is not active");
  }
  if (force_rebuild) {
    refresh_cache_.last_signature.reset();
    refresh_cache_.last_vector_signature.reset();
  }
  return refreshActiveCutIntegrationContextFromSolutionCached(
      sim_,
      active_cut_requests,
      candidate,
      lifecycle_,
      refresh_cache_,
      "accepted_step_maintenance_candidate",
      "staged_fe_solution");
}

ActiveCutContextRefreshReport LevelSetGeometryTransaction::refreshCandidate(
    std::span<const svmp::FE::Real> candidate,
    bool force_rebuild)
{
  return refresh(requests_, candidate, force_rebuild);
}

ConservativePhaseGeometryRefresh LevelSetGeometryTransaction::refresh(
    std::span<const svmp::FE::Real> candidate)
{
  return ConservativePhaseGeometryRefresh{
      .refreshed = refreshCandidate(candidate).refreshed,
  };
}

const std::vector<ActiveCutVolumeRequest>&
LevelSetGeometryTransaction::requests() const noexcept
{
  return requests_;
}

bool LevelSetGeometryTransaction::active() const noexcept
{
  return active_;
}

bool LevelSetGeometryTransaction::publicationStarted() const noexcept
{
  return publication_started_;
}

CurrentCandidateProducerLinkageResult
LevelSetGeometryTransaction::currentCandidateProducerLinkage(
    const std::vector<ActiveCutVolumeRequest>& active_cut_requests,
    std::span<const svmp::FE::Real> candidate,
    const ActiveCutContextRefreshReport& refresh_report) const
{
  const auto comm = systems::activeCollectiveCommunicator(*sim_.fe_system);
  const auto unavailable = [](const char* diagnostic) {
    return CurrentCandidateProducerLinkageResult{
        .success = false,
        .diagnostic = diagnostic,
    };
  };
  if (globalAnyBool(
          !active_ || !system_transaction_active_ ||
              !lifecycle_transaction_active_ || publication_started_ ||
              !sim_.fe_system->isSetup() ||
              !sim_.fe_system->cutIntegrationContextTransactionActive() ||
              !lifecycle_.transactionActive(),
          comm)) {
    return unavailable(
        "current_candidate_producer_linkage_transaction_inactive");
  }

  std::vector<ActiveCutVolumeRequest> requests;
  std::optional<ActiveCutContextRefreshSignature> signature;
  std::exception_ptr local_preparation_failure;
  try {
    requests = active_cut_requests;
    signature = activeCutContextRefreshSignature(
        sim_, requests, candidate);
  } catch (...) {
    local_preparation_failure = std::current_exception();
  }
  if (globalAnyBool(local_preparation_failure != nullptr, comm)) {
    return unavailable(
        "current_candidate_producer_linkage_preparation_failed");
  }
  if (globalAnyBool(requests.empty(), comm)) {
    return unavailable(
        "current_candidate_producer_linkage_active_requests_unavailable");
  }
  if (globalAnyBool(!signature.has_value(), comm)) {
    return unavailable(
        "current_candidate_producer_linkage_span_signature_unavailable");
  }
  if (globalAnyBool(!refresh_cache_.last_signature.has_value(), comm)) {
    return unavailable(
        "current_candidate_producer_linkage_cache_signature_unavailable");
  }
  if (globalAnyBool(
          *signature != *refresh_cache_.last_signature, comm)) {
    return unavailable(
        "current_candidate_producer_linkage_span_signature_mismatch");
  }
  bool context_matches_cache = false;
  std::exception_ptr local_context_failure;
  try {
    context_matches_cache = activeCutContextMatchesRefreshCache(
        *sim_.fe_system,
        refresh_cache_,
        comm,
        "current_candidate_producer_linkage_context_preparation");
  } catch (...) {
    local_context_failure = std::current_exception();
  }
  if (globalAnyBool(local_context_failure != nullptr, comm)) {
    return unavailable(
        "current_candidate_producer_linkage_context_preparation_failed");
  }
  if (!context_matches_cache) {
    return unavailable(
        "current_candidate_producer_linkage_context_cache_mismatch");
  }
  if (globalAnyBool(
          refresh_report.request_policy_key == 0u ||
              refresh_report.request_policy_key !=
                  signature->request_policy_key,
          comm)) {
    return unavailable(
        "current_candidate_producer_linkage_report_policy_mismatch");
  }
  if (globalAnyBool(
          !refresh_cache_.topology_key.has_value() ||
              refresh_report.topology_key == 0u ||
              refresh_report.topology_key !=
                  *refresh_cache_.topology_key,
          comm)) {
    return unavailable(
        "current_candidate_producer_linkage_report_topology_mismatch");
  }
  if (globalAnyBool(
          refresh_report.evaluated_state_source_revisions.empty() ||
              refresh_report.evaluated_state_source_revisions !=
                  refresh_cache_.evaluated_state_source_revisions,
          comm)) {
    return unavailable(
        "current_candidate_producer_linkage_report_source_mapping_mismatch");
  }

  bool local_marker_mapping_matches = true;
  std::exception_ptr local_marker_failure;
  try {
    const auto* context = sim_.fe_system->cutIntegrationContext();
    local_marker_mapping_matches = context != nullptr;
    for (const auto& request : requests) {
      const auto marker =
          resolvedActiveCutVolumeInterfaceMarker(
              *sim_.fe_system, request);
      if (!marker.has_value()) {
        local_marker_mapping_matches = false;
        continue;
      }
      const auto source =
          refresh_report.evaluated_state_source_revisions.find(*marker);
      if (source ==
              refresh_report.evaluated_state_source_revisions.end() ||
          source->second == 0u || context == nullptr ||
          !context->hasLevelSetGeometrySnapshotForMarker(*marker) ||
          !context->hasExpectedGeneratedSourceValueRevision(*marker) ||
          context->expectedGeneratedSourceValueRevision(*marker) !=
              source->second) {
        local_marker_mapping_matches = false;
      }
    }
  } catch (...) {
    local_marker_failure = std::current_exception();
  }
  if (globalAnyBool(local_marker_failure != nullptr, comm)) {
    return unavailable(
        "current_candidate_producer_linkage_marker_mapping_preparation_failed");
  }
  if (globalAnyBool(!local_marker_mapping_matches, comm)) {
    return unavailable(
        "current_candidate_producer_linkage_marker_source_mapping_mismatch");
  }
  return CurrentCandidateProducerLinkageResult{
      .success = true,
      .diagnostic = "current_candidate_producer_linkage_available",
  };
}

void LevelSetGeometryTransaction::commit()
{
  if (!active_ || !system_transaction_active_ ||
      !lifecycle_transaction_active_) {
    throw std::logic_error(
        "level-set maintenance geometry transaction is not active");
  }
  publication_started_ = true;
  sim_.fe_system->commitCutIntegrationContextTransaction();
  system_transaction_active_ = false;
  lifecycle_.commitTransaction();
  lifecycle_transaction_active_ = false;
  active_ = false;
}

void LevelSetGeometryTransaction::rollback()
{
  if (publication_started_) {
    throw std::logic_error(
        "level-set maintenance geometry transaction cannot claim "
        "rollback after geometry publication has started");
  }
  if (!active_) {
    return;
  }
  std::exception_ptr first_failure;
  bool mesh_fields_restored = false;
  bool prescribed_fields_restored = false;
  bool refresh_cache_restored = false;
  const auto attempt = [&](auto&& action) {
    try {
      action();
    } catch (...) {
      if (!first_failure) {
        first_failure = std::current_exception();
      }
    }
  };
  if (system_transaction_active_) {
    attempt([&] {
      sim_.fe_system->rollbackCutIntegrationContextTransaction();
      system_transaction_active_ = false;
    });
  }
  if (lifecycle_transaction_active_) {
    attempt([&] {
      lifecycle_.rollbackTransaction();
      lifecycle_transaction_active_ = false;
    });
  }
  // Transactional context callbacks can update mesh and prescribed fields
  // while restoring their own state. Restore those dependent checkpoints
  // after the context and lifecycle on every attempt, including a retry
  // after one of the upstream rollback operations failed.
  attempt([&] {
    restoreActiveLevelSetMeshFields(sim_, mesh_field_checkpoint_);
    mesh_fields_restored = true;
  });
  attempt([&] {
    restorePrescribedFieldCoefficients(
        *sim_.fe_system, prescribed_field_checkpoint_);
    prescribed_fields_restored = true;
  });
  attempt([&] {
    refresh_cache_ = refresh_cache_backup_;
    refresh_cache_restored = true;
  });
  active_ =
      system_transaction_active_ ||
      lifecycle_transaction_active_ ||
      !mesh_fields_restored ||
      !prescribed_fields_restored ||
      !refresh_cache_restored;
  if (first_failure) {
    std::rethrow_exception(first_failure);
  }
}

// ---------------------------------------------------------------------------
// LevelSetGeometryService
// ---------------------------------------------------------------------------

LevelSetGeometryService::LevelSetGeometryService(
    LevelSetGeometryHost host,
    std::vector<ActiveCutVolumeRequest> requests)
    : host_(host),
      requests_(std::move(requests))
{
}

void LevelSetGeometryService::trackTopology()
{
  refresh_cache_.observer =
      [this](const ActiveCutContextRefreshReport& report,
             std::string_view provenance) {
        topology_tracker_.observe(report, provenance);
      };
}

void LevelSetGeometryService::setMaterialSource(const std::string& domain_id,
                                                std::shared_ptr<const interfaces::PlanarMaterialCut> source)
{
  if (!host_.fe_system)
    throw std::invalid_argument("carried material requires a registered FE system");
  const auto comm = systems::activeCollectiveCommunicator(*host_.fe_system);
  std::shared_ptr<const interfaces::PlanarMaterialCut>* slot = nullptr;
  std::array<std::uint64_t, 3> selection{};
  std::exception_ptr failure;
  try {
    const auto it = std::find_if(requests_.begin(), requests_.end(),
                                 [&](const auto& r) { return r.domain_id == domain_id; });
    if (it == requests_.end())
      throw std::invalid_argument("unknown carried material domain '" + domain_id + "'");
    selection[0] = static_cast<std::uint64_t>(it - requests_.begin());
    if (source) {
      const auto& req = source->domain.request();
      if (req.generated_domain_id != domain_id || req.source.value_revision == 0 ||
          req.implicit_quadrature_backend != "PlanarMaterial")
        throw std::invalid_argument("invalid carried material source for '" + domain_id + "'");
      selection[1] = static_cast<std::uint64_t>(req.interface_marker);
      selection[2] = req.source.value_revision;
    }
    slot = &lifecycle_.materialSourceSlot(domain_id);
    if (*slot && source && *slot != source && (*slot)->domain.request().source.value_revision == selection[2])
      throw std::invalid_argument("a changed carried material cut requires a new source value revision");
  } catch (...) {
    failure = std::current_exception();
  }
  requireCollectivePhasePreparation(failure, comm, "select carried material domain");
  if (!systems::collectiveCanonicalWordsAgree(selection, comm, "select carried material domain"))
    throw std::invalid_argument("ranks selected different carried material domains or revisions");
  if (globalAnyBool(*slot != source, comm)) {
    *slot = std::move(source);
    refresh_cache_.invalidateGeneratedState();
  }
}

namespace
{
std::shared_ptr<const interfaces::PlanarMaterialCut>
collectMaterialCut(interfaces::CutInterfaceDomainRequest request, const assembly::IMeshAccess& mesh,
                   std::span<const interfaces::PlanarMaterialTriangle> images,
                   const systems::CollectiveCommunicator& comm)
{
  auto cut = systems::buildDistributedPlanarMaterialCut(std::move(request), mesh, images, comm);
  std::shared_ptr<const interfaces::PlanarMaterialCut> source;
  std::exception_ptr failure;
  try {
    source = std::make_shared<interfaces::PlanarMaterialCut>(std::move(cut));
  } catch (...) {
    failure = std::current_exception();
  }
  requireCollectivePhasePreparation(failure, comm, "retain incoming material");
  return source;
}
} // namespace

std::shared_ptr<const interfaces::PlanarMaterialCut>
LevelSetGeometryService::captureMaterialSource(const std::string& domain_id) const
{
  if (!host_.fe_system)
    throw std::invalid_argument("capturing material requires a registered FE system");
  const auto comm = systems::activeCollectiveCommunicator(*host_.fe_system);
  const auto& mesh = host_.fe_system->meshAccess();
  const auto source = lifecycle_.materialSource(domain_id);
  const interfaces::LevelSetInterfaceDomain* installed = nullptr;
  std::vector<interfaces::PlanarMaterialTriangle> seed;
  std::array<std::uint64_t, 3> identity{};
  std::exception_ptr failure;
  try {
    const auto* context = host_.fe_system->cutIntegrationContext();
    if (!context)
      throw std::invalid_argument("refresh the cut geometry before capturing material");
    context->assertAllLevelSetGeometrySnapshotsCurrent(mesh);
    for (const auto& snapshot : context->levelSetGeometrySnapshots()) {
      if (!snapshot || snapshot->interfaceDomain().request().generated_domain_id != domain_id)
        continue;
      if (installed)
        throw std::invalid_argument("ambiguous material domain in the installed cut context");
      installed = &snapshot->interfaceDomain();
    }
    if (!installed)
      throw std::invalid_argument("no installed material domain '" + domain_id + "'");
    const auto& req = installed->request();
    if ((req.implicit_quadrature_backend == "PlanarMaterial") != bool(source) ||
        (source && source->domain.request().source.value_revision != req.source.value_revision))
      throw std::invalid_argument("refresh the staged material before capturing it");
    identity = {static_cast<std::uint64_t>(req.interface_marker), req.source.value_revision,
                source ? 1u : 0u};
    if (!source) {
      seed = interfaces::mapPlanarMaterialVertices(*installed, mesh,
                                                   [](const auto&, const auto&, const auto& x) { return x; });
    }
  } catch (...) {
    failure = std::current_exception();
  }
  requireCollectivePhasePreparation(failure, comm, "capture accepted material");
  if (!systems::collectiveCanonicalWordsAgree(identity, comm, "capture accepted material identity"))
    throw std::invalid_argument("ranks selected different accepted material sources");
  if (source)
    return source;
  return collectMaterialCut(installed->request(), mesh, seed, comm);
}

std::shared_ptr<const interfaces::PlanarMaterialCut> LevelSetGeometryService::stageMaterialDisplacement(
    const interfaces::PlanarMaterialCut& accepted,
    const interfaces::PlanarMaterialP1Displacement& displacement)
{
  if (!host_.fe_system)
    throw std::invalid_argument("staging material requires a registered FE system");
  const auto comm = systems::activeCollectiveCommunicator(*host_.fe_system);
  const auto& mesh = host_.fe_system->meshAccess();
  std::vector<interfaces::PlanarMaterialTriangle> moved;
  std::exception_ptr failure;
  try {
    moved = accepted.mapP1Displacement(mesh, displacement);
  } catch (...) {
    failure = std::current_exception();
  }
  requireCollectivePhasePreparation(failure, comm, "trace accepted material displacement");
  return stageMaterialImages(accepted, moved);
}

std::shared_ptr<const interfaces::PlanarMaterialCut> LevelSetGeometryService::stageMaterialImages(
    const interfaces::PlanarMaterialCut& accepted, std::span<const interfaces::PlanarMaterialTriangle> moved)
{
  if (!host_.fe_system)
    throw std::invalid_argument("staging material requires a registered FE system");
  const auto comm = systems::activeCollectiveCommunicator(*host_.fe_system);
  const auto& mesh = host_.fe_system->meshAccess();
  interfaces::CutInterfaceDomainRequest request;
  std::exception_ptr failure;
  try {
    request = accepted.domain.request();
    const auto current = lifecycle_.materialSource(request.generated_domain_id);
    auto& revision = request.source.value_revision;
    revision = std::max(revision, lifecycle_.valueRevision());
    if (current)
      revision = std::max(revision, current->domain.request().source.value_revision);
    if (revision == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("carried material exhausted its value revisions");
    ++revision;
    std::set<std::pair<GlobalIndex, std::uint64_t>> expected, supplied;
    for (const auto& region : accepted.domain.volumeRegions()) {
      if (region.side == geometry::CutIntegrationSide::Negative && region.active() && mesh.isOwnedCell(region.parent_cell))
        expected.emplace(region.parent_cell_global_id, region.stable_id);
    }
    for (const auto& triangle : moved)
      supplied.emplace(triangle.source_parent_global_id, triangle.source_region);
    if (supplied != expected)
      throw std::invalid_argument("material images must cover the source owner's active regions");
  } catch (...) {
    failure = std::current_exception();
  }
  requireCollectivePhasePreparation(failure, comm, "prepare regional material images");
  const std::array<std::uint64_t, 4> identity{static_cast<std::uint64_t>(request.interface_marker),
                                              accepted.domain.request().source.value_revision,
                                              request.source.value_revision, request.quadrature_policy_key};
  if (!systems::collectiveCanonicalWordsAgree(identity, comm, "trace accepted material identity"))
    throw std::invalid_argument("ranks proposed different source or trial material revisions");
  const auto source = collectMaterialCut(std::move(request), mesh, moved, comm);
  setMaterialSource(source->domain.request().generated_domain_id, source);
  return source;
}

ActiveCutContextRefreshReport LevelSetGeometryService::refreshCached(
    svmp::FE::backends::GenericVector& solution,
    const char* provenance)
{
  return refreshActiveCutIntegrationContextCached(
      host_, requests_, solution, lifecycle_, refresh_cache_, provenance);
}

ActiveCutContextRefreshReport LevelSetGeometryService::refreshCached(
    const svmp::FE::systems::SystemStateView& state,
    const char* provenance)
{
  return refreshActiveCutIntegrationContextCached(
      host_, requests_, state, lifecycle_, refresh_cache_, provenance);
}

std::optional<ActiveCutContextRefreshReport>
LevelSetGeometryService::reinstallForRestoredState(
    const svmp::FE::systems::SystemStateView& state,
    const char* provenance)
{
  return reinstallRetainedActiveCutContextForRestoredState(
      host_, requests_, state, refresh_cache_, provenance);
}

void LevelSetGeometryService::retainAtAttemptEntry(
    bool outer_fixed_point_state,
    bool projected_outer_fixed_point_state)
{
  retainActiveCutContextAtAttemptEntry(
      host_,
      refresh_cache_,
      outer_fixed_point_state,
      projected_outer_fixed_point_state);
}

std::unique_ptr<LevelSetGeometryTransaction>
LevelSetGeometryService::beginTransaction(
    std::span<const svmp::FE::FieldId> prescribed_fields)
{
  return std::make_unique<LevelSetGeometryTransaction>(
      host_, lifecycle_, refresh_cache_, requests_, prescribed_fields);
}

// ---------------------------------------------------------------------------
// LevelSetGeometryParticipant
// ---------------------------------------------------------------------------
//
// The bodies are the cut-context part of the generated-state synchronization
// and the cut-topology epoch hooks of ApplicationDriver's runSteadyState and
// runTransient, moved with the statements and log text unchanged.

LevelSetGeometryParticipant::LevelSetGeometryParticipant(
    std::shared_ptr<LevelSetGeometryService> service,
    Options options)
    : service_(std::move(service)), options_(options)
{
  if (!service_) {
    throw std::invalid_argument(
        "LevelSetGeometryParticipant: null geometry service");
  }
}

void LevelSetGeometryParticipant::prepare(
    const svmp::FE::timestepping::GeneratedStateSync& sync)
{
  using StateSyncPoint =
      svmp::FE::timestepping::NewtonOptions::StateSynchronizationPoint;
  if (options_.externally_staged) return;
  auto& cache = service_->refreshCache();
  if (options_.solve == svmp::FE::timestepping::GeneratedStateSolve::Steady) {
    if (sync.point == StateSyncPoint::RestoredOuterFixedPointState) {
      cache.last_signature.reset();
      cache.last_vector_signature.reset();
    }
    return;
  }
  if (sync.restoring_generated_state) {
    // A restore changes the source vector. Value-revision counters are
    // per vector, so only a content signature may prove that the
    // installed (or the retained entry) geometry is still current.
    cache.last_vector_signature.reset();
    cache.closeReinstallWindow();
  }
  if (sync.point == StateSyncPoint::EndpointCandidateState &&
      options_.reinstall_after_stage_endpoint) {
    // The final candidate gate evaluates the attempt's stage points: it
    // refreshes the stage geometry, which the last outer pass generated
    // from the same level set, and then the endpoint again.
    // Keep the context replaced by the endpoint rebuild so that both
    // refreshes can reinstall geometry instead of rebuilding it.
    cache.reinstall_candidate.reset();
    cache.reinstall_window_open = true;
  }
}

void LevelSetGeometryParticipant::synchronize(
    const svmp::FE::systems::SystemStateView& state,
    svmp::FE::timestepping::GeneratedStateSync& sync)
{
  using StateSyncPoint =
      svmp::FE::timestepping::NewtonOptions::StateSynchronizationPoint;
  if (options_.externally_staged) {
    sync.evaluated_state_source_revisions = service_->refreshCache().evaluated_state_source_revisions;
    return;
  }
  const auto point = sync.point;
  const char* const point_name =
      svmp::FE::timestepping::generatedStateSyncPointName(point);
  if (options_.solve == svmp::FE::timestepping::GeneratedStateSolve::Steady) {
    const auto report = service_->refreshCached(state, point_name);
    logCutTopologyChange(
        report, point, service_->lastLoggedTopologyKey(), "steady");
    sync.evaluated_state_source_revisions =
        report.evaluated_state_source_revisions;
    return;
  }
  std::optional<ActiveCutContextRefreshReport> restored_report;
  if (sync.restoring_generated_state) {
    restored_report = service_->reinstallForRestoredState(state, point_name);
  }
  const auto report =
      restored_report.has_value()
          ? *restored_report
          : service_->refreshCached(state, point_name);
  service_->retainAtAttemptEntry(
      point == StateSyncPoint::OuterFixedPointState,
      point == StateSyncPoint::ProjectedOuterFixedPointState);
  if (report.refreshed &&
      report.request_policy_key != options_.expected_request_policy_key) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Active cut request policy changed during transient Newton synchronization.");
  }
  logCutTopologyChange(
      report, point, service_->lastLoggedTopologyKey(), "transient");
  sync.evaluated_state_source_revisions =
      report.evaluated_state_source_revisions;
}

void LevelSetGeometryParticipant::invalidate()
{
  service_->refreshCache().invalidateGeneratedState();
}

svmp::FE::timestepping::GeneratedStateDescriptor levelSetGeometryDescriptor(
    const svmp::FE::systems::FESystem* system,
    const std::vector<ActiveCutVolumeRequest>& requests,
    svmp::FE::timestepping::GeneratedStatePurpose purpose)
{
  namespace ts = svmp::FE::timestepping;
  ts::GeneratedStateDescriptor descriptor;
  descriptor.enablement = ts::OuterEnablement::RequiredWhenPresent;
  descriptor.present = !requests.empty();
  if (!descriptor.present || system == nullptr) {
    return descriptor;
  }
  const bool projects = ts::generatedStatePurposeProjects(purpose);
  std::vector<int> markers;
  const auto add_marker = [&markers](int marker) {
    if (marker >= 0 &&
        std::find(markers.begin(), markers.end(), marker) == markers.end()) {
      markers.push_back(marker);
    }
  };
  for (const auto& request : requests) {
    const auto field = system->findFieldByName(request.level_set_field_name);
    if (field != svmp::FE::INVALID_FIELD_ID) {
      const ts::GeneratedResource phi{.kind = ts::ResourceKind::Field,
                                      .field = field};
      descriptor.reads.push_back(
          {.what = phi, .version = ts::StateVersion::CurrentTrial});
      if (projects) {
        descriptor.reads.push_back(
            {.what = phi, .version = ts::StateVersion::ProjectedStage});
      }
    }
    try {
      if (const auto marker =
              resolvedActiveCutVolumeInterfaceMarker(*system, request)) {
        add_marker(*marker);
      }
    } catch (...) {
      // An unresolved marker declares no domain; the refresh reports it.
    }
  }
  // The generated interfaces, contact lines, active boundaries and volumes
  // of the installed context.
  if (const auto* context = system->cutIntegrationContext()) {
    for (const auto marker : context->generatedInterfaceMarkers()) {
      add_marker(marker);
    }
    for (const auto marker : context->generatedVolumeMarkers()) {
      add_marker(marker);
    }
  }
  std::vector<ts::WritePhase> phases{ts::WritePhase::ConstraintConstruction};
  if (projects) {
    phases.push_back(ts::WritePhase::ProjectedRefresh);
  }
  for (const auto phase : phases) {
    for (const auto marker : markers) {
      descriptor.writes.push_back(
          {.what = {.kind = ts::ResourceKind::GeneratedDomain,
                    .marker = marker},
           .phase = phase,
           .residual_defining = true,
           .requires_fresh_residual = true});
    }
    descriptor.writes.push_back(
        {.what = {.kind = ts::ResourceKind::AffineConstraints},
         .phase = phase,
         .residual_defining = true,
         .requires_fresh_residual = true});
  }
  return descriptor;
}

svmp::FE::timestepping::GeneratedStateDescriptor
LevelSetGeometryParticipant::describe(
    svmp::FE::timestepping::GeneratedStatePurpose purpose) const
{
  return levelSetGeometryDescriptor(service_->host().fe_system,
                                    service_->requests(), purpose);
}

bool LevelSetGeometryParticipant::providesEpochs() const noexcept
{
  return options_.solve ==
             svmp::FE::timestepping::GeneratedStateSolve::Transient &&
         options_.track_topology;
}

bool LevelSetGeometryParticipant::epochDiscontinuity(
    svmp::FE::timestepping::NewtonOptions::StateSynchronizationPoint point)
    const
{
  using TransientStateSyncPoint =
      svmp::FE::timestepping::NewtonOptions::StateSynchronizationPoint;
  const auto* cut_topology_attempt_tracker = &service_->topologyTracker();
  return point ==
             TransientStateSyncPoint::OuterFixedPointState &&
         cut_topology_attempt_tracker->attemptActive() &&
         cut_topology_attempt_tracker->attemptTainted();
}

void LevelSetGeometryParticipant::acknowledgeEpochDiscontinuity(
    svmp::FE::timestepping::NewtonOptions::StateSynchronizationPoint point)
{
  using TransientStateSyncPoint =
      svmp::FE::timestepping::NewtonOptions::StateSynchronizationPoint;
  auto* cut_topology_attempt_tracker = &service_->topologyTracker();
  if (point !=
      TransientStateSyncPoint::OuterFixedPointState) {
    throw std::logic_error(
        "[svMultiPhysics::Application] A transient cut-topology restart was acknowledged outside an outer fixed-point refresh.");
  }
  const auto previous_attempt_key =
      cut_topology_attempt_tracker->attemptTopologyKey()
          .value_or(0u);
  cut_topology_attempt_tracker->acknowledgeNonlinearRestart();
  svmp::FE::logRecord(
      svmp::FE::LogRecord("LevelSetGeometryService", "transient cut-topology nonlinear restart")
          .diagnostic("cut_topology_nonlinear_restart")
          .value("committed_topology_key", cut_topology_attempt_tracker->acceptedTopologyKey().value_or(0u))
          .value("previous_attempt_topology_key", previous_attempt_key)
          .value("restarted_attempt_topology_key", cut_topology_attempt_tracker->attemptTopologyKey().value_or(0u))
          .value("first_mismatched_topology_key", cut_topology_attempt_tracker->firstMismatchedTopologyKey().value_or(0u))
          .text("action", "continue_on_refreshed_epoch")
          .rootOnly());
}

bool LevelSetGeometryParticipant::epochRevisited(
    svmp::FE::timestepping::NewtonOptions::StateSynchronizationPoint point)
    const
{
  using TransientStateSyncPoint =
      svmp::FE::timestepping::NewtonOptions::StateSynchronizationPoint;
  const auto* cut_topology_attempt_tracker = &service_->topologyTracker();
  return point ==
             TransientStateSyncPoint::OuterFixedPointState &&
         cut_topology_attempt_tracker->revisitPending();
}

void LevelSetGeometryParticipant::acknowledgeFrozenEpoch()
{
  auto* cut_topology_attempt_tracker = &service_->topologyTracker();
  cut_topology_attempt_tracker->acknowledgeFrozenEpoch();
  svmp::FE::logRecord(
      svmp::FE::LogRecord("LevelSetGeometryService", "transient cut-topology cycle")
          .diagnostic("cut_topology_cycle")
          .value("committed_topology_key", cut_topology_attempt_tracker->acceptedTopologyKey().value_or(0u))
          .value("frozen_attempt_topology_key", cut_topology_attempt_tracker->attemptTopologyKey().value_or(0u))
          .text("action", "accept_on_frozen_epoch")
          .rootOnly());
}

// ---------------------------------------------------------------------------
// LevelSetGeometryStepParticipant
// ---------------------------------------------------------------------------
//
// The statements are the cut-geometry statements of the TimeLoop callbacks
// of ApplicationDriver's runTransient, unchanged and in their order.  The
// retention, attempt-entry refresh and baseline check were the first
// statements of the before-physics-solve callback and the release the first
// of the accepted callback; the attempt completion was the last statement of
// the commit callback.  The attempt begin (step start) and discard
// (candidate discarded) move ahead of caller statements that neither refresh
// the cut geometry nor read the tracker, and the discard stays ahead of the
// caller's rollback refresh.

LevelSetGeometryStepParticipant::LevelSetGeometryStepParticipant(
    std::shared_ptr<LevelSetGeometryService> service,
    Part part,
    Options options)
    : service_(std::move(service)), part_(part), options_(options)
{
  if (!service_) {
    throw std::invalid_argument(
        "LevelSetGeometryStepParticipant: null geometry service");
  }
}

std::shared_ptr<LevelSetGeometryStepParticipant>
LevelSetGeometryStepParticipant::addTo(
    svmp::FE::timestepping::StepParticipantList& list,
    std::shared_ptr<LevelSetGeometryService> service,
    Options options)
{
  auto entry = std::make_shared<LevelSetGeometryStepParticipant>(
      service, Part::Entry, options);
  auto exit = std::make_shared<LevelSetGeometryStepParticipant>(
      std::move(service), Part::Exit, options);
  list.add(entry, svmp::FE::timestepping::StepParticipantOrder::BeforeBase);
  list.add(std::move(exit),
           svmp::FE::timestepping::StepParticipantOrder::AfterBase);
  return entry;
}

svmp::FE::timestepping::StepHook LevelSetGeometryStepParticipant::hooks()
    const noexcept
{
  using svmp::FE::timestepping::StepHook;
  if (part_ == Part::Entry) {
    return (options_.track_topology ? StepHook::StepStart : StepHook::None) |
           StepHook::BeforePhysicsSolve | StepHook::Accepted;
  }
  return StepHook::CandidateDiscarded |
         (options_.track_topology ? StepHook::CommitReady : StepHook::None);
}

void LevelSetGeometryStepParticipant::onStepStart(
    const svmp::FE::timestepping::TimeHistory& /*history*/)
{
  if (options_.track_topology) {
    service_->topologyTracker().beginAttempt();
  }
}

bool LevelSetGeometryStepParticipant::onBeforePhysicsSolve(
    svmp::FE::timestepping::TimeHistory& history,
    double /*solve_time*/,
    double /*dt*/)
{
  armActiveCutRestoreRetention(service_->refreshCache());
  attempt_entry_report_ =
      service_->refreshCached(history.u(), "before_physics_solve");
  if (options_.track_topology) {
    service_->topologyTracker().requireAcceptedBaseline();
  }
  return true;
}

void LevelSetGeometryStepParticipant::onStepCandidateDiscarded(
    svmp::FE::timestepping::TimeHistory& /*history*/)
{
  service_->refreshCache().closeReinstallWindow();
  if (options_.track_topology) {
    service_->topologyTracker().discardAttempt();
  }
}

void LevelSetGeometryStepParticipant::onStepCommitReady(
    svmp::FE::timestepping::TimeHistory& /*history*/)
{
  if (options_.track_topology) {
    service_->topologyTracker().completeAttempt(
        service_->refreshCache().topology_key);
  }
}

void LevelSetGeometryStepParticipant::onStepAccepted(
    svmp::FE::timestepping::TimeHistory& /*history*/)
{
  releaseActiveCutRestoreRetention(service_->refreshCache());
}

// ---------------------------------------------------------------------------
// CutGeometry
// ---------------------------------------------------------------------------

struct CutGeometry::State {
  svmp::FE::systems::FESystem* system{nullptr};
  svmp::Mesh* mesh{nullptr};
  ActiveCutVolumeRequest request{};
  std::shared_ptr<CutGeometryRequirements> requirements{};
  std::unique_ptr<svmp::FE::interfaces::LevelSetGeometrySnapshotCache>
      snapshot_cache{};
  std::map<std::string,
           std::unique_ptr<
               svmp::FE::interfaces::LevelSetGeometrySnapshotReuseCache>>
      reuse_caches{};
  std::shared_ptr<LevelSetGeometryService> service{};
};

CutGeometry::CutGeometry(LevelSetGeometry geometry,
                         std::shared_ptr<State> state)
    : geometry_(std::move(geometry)), state_(std::move(state))
{
}

ActiveCutVolumeRequest CutGeometry::request() const
{
  // The side the handles handed out is the active side; both sides, or
  // aggregation, keep both cut volumes.
  const auto& required = *state_->requirements;
  auto request = state_->request;
  request.active_side = required.positive_side && !required.negative_side
                            ? LevelSetActiveSide::Positive
                            : LevelSetActiveSide::Negative;
  if (required.retain_both_sides ||
      (required.negative_side && required.positive_side)) {
    request.volume_retention = ActiveCutVolumeRetention::ActiveAndInactive;
  }
  return request;
}

ActiveCutContextRefreshReport CutGeometry::refresh(
    const svmp::FE::systems::SystemStateView& state)
{
  auto& s = *state_;
  const auto current = request();
  if (!s.service) {
    s.service = std::make_shared<LevelSetGeometryService>(
        LevelSetGeometryHost{
            .fe_system = s.system,
            .primary_mesh = s.mesh,
            .level_set_geometry_snapshot_cache = s.snapshot_cache,
            .level_set_geometry_snapshot_reuse_caches = s.reuse_caches},
        std::vector<ActiveCutVolumeRequest>{current});
  } else if (s.service->requests().front().volume_retention !=
                 current.volume_retention ||
             s.service->requests().front().active_side !=
                 current.active_side) {
    throw std::logic_error(
        "cutGeometry: a side of domain '" + current.domain_id +
        "' was required after its first cut; take the sides and declare "
        "the constraints before the first refresh");
  }
  const auto field = geometry_.levelSetField();
  const auto& record = s.system->fieldRecord(field);
  if (record.source_kind !=
      svmp::FE::systems::FieldSourceKind::PrescribedData) {
    return s.service->refreshCached(state, "cut_geometry");
  }
  // A prescribed level set is not in the state: the geometry reads it from an
  // FE-ordered vector that holds its coefficients at its offset (the cut
  // reads no other field of the vector).
  const auto coefficients = s.system->prescribedFieldCoefficients(field);
  const auto offset =
      static_cast<std::size_t>(s.system->fieldDofOffset(field));
  std::vector<svmp::FE::Real> source(offset + coefficients.size(),
                                     svmp::FE::Real{0.0});
  std::copy(coefficients.begin(), coefficients.end(),
            source.begin() + static_cast<std::ptrdiff_t>(offset));
  return refreshActiveCutIntegrationContextFromSolutionCached(
      s.service->host(),
      s.service->requests(),
      std::span<const svmp::FE::Real>(source.data(), source.size()),
      s.service->lifecycle(),
      s.service->refreshCache(),
      "cut_geometry",
      "prescribed_level_set");
}

std::shared_ptr<LevelSetGeometryService> CutGeometry::service() const
{
  return state_->service;
}

CutGeometry cutGeometry(svmp::FE::systems::FESystem& system,
                        svmp::Mesh& mesh,
                        LevelSetGeometryDeclaration declaration,
                        CutGeometryPolicy policy)
{
  if (system.mesh() != &mesh) {
    throw std::invalid_argument(
        "cutGeometry: the mesh is not the mesh of the FE system");
  }
  auto state = std::make_shared<CutGeometry::State>();
  state->system = &system;
  state->mesh = &mesh;
  state->requirements = std::make_shared<CutGeometryRequirements>(
      CutGeometryRequirements{.retain_both_sides = policy.retain_both_sides});
  const auto requested_marker = declaration.interface_marker;
  auto geometry = LevelSetGeometry::bind(system, std::move(declaration))
                      .withRequirements(state->requirements);
  const auto& name = system.fieldRecord(geometry.levelSetField()).name;
  if (!mesh.has_field(svmp::EntityKind::Vertex, name)) {
    (void)mesh.attach_field(svmp::EntityKind::Vertex, name,
                            svmp::FieldScalarType::Float64, 1u);
  }

  auto& request = state->request;
  request.level_set_field_name = name;
  request.domain_id = geometry.domainId();
  request.isovalue = static_cast<double>(geometry.isovalue());
  request.requested_interface_marker = requested_marker;
  request.quadrature_order = policy.quadrature_order;
  request.interface_quadrature_order = policy.interface_quadrature_order;
  request.volume_quadrature_order = policy.volume_quadrature_order;
  request.geometry_mode = policy.geometry_mode;
  request.implicit_cut_backend = policy.implicit_cut_backend;
  request.implicit_cut_fallback_policy = policy.implicit_cut_fallback_policy;
  if (policy.implicit_cut_max_subdivision_depth) {
    request.implicit_cut_max_subdivision_depth =
        *policy.implicit_cut_max_subdivision_depth;
  }
  return CutGeometry(std::move(geometry), std::move(state));
}

// ---------------------------------------------------------------------------
// The step of a carried material region (planar family)
// ---------------------------------------------------------------------------

svmp::FE::systems::PlanarMaterialHistorySlots
planarMaterialHistorySlots(const svmp::FE::timestepping::TimeHistory& history)
{
  svmp::FE::systems::PlanarMaterialHistorySlots slots{
      .rates = history.hasUDotState(),
      .clock = {.step_index = history.stepIndex(),
                .time = history.time(),
                .dt = history.dt(),
                .dt_prev = history.dtPrev(),
                .dt_history = {history.dtHistory().begin(), history.dtHistory().end()}}};
  history.forEachSlot([&](svmp::FE::timestepping::TimeHistorySlot,
                          const svmp::FE::backends::GenericVector& vector) {
    slots.vectors.push_back(&vector);
  });
  return slots;
}

svmp::FE::timestepping::TimeHistory restorePlanarMaterialHistory(
    const svmp::FE::systems::PlanarMaterialSlotSnapshot& snapshot,
    const svmp::FE::dofs::PlanarMaterialP1Layout& source_layout,
    const svmp::FE::dofs::PlanarMaterialP1Layout& target_layout,
    const interfaces::PlanarMaterialCut& arriving,
    const svmp::FE::systems::FESystem& receiving_system,
    const svmp::FE::backends::BackendFactory& receiving_factory,
    int quadrature_order,
    const svmp::FE::systems::PlanarMaterialSourceWeight& weight)
{
  namespace ts = svmp::FE::timestepping;
  ts::TimeHistory receiving;
  svmp::FE::systems::restorePlanarMaterialSlots(
      snapshot, source_layout, target_layout, arriving, receiving_system, receiving_factory,
      [&](const svmp::FE::systems::PlanarMaterialHistoryClock& clock, bool rates) {
        receiving = ts::TimeHistory::allocate(receiving_factory, receiving_system.dofHandler().getNumDofs(),
                                              static_cast<int>(clock.dt_history.size()), rates);
        receiving.setTime(clock.time);
        receiving.setStepIndex(clock.step_index);
        receiving.setDt(clock.dt);
        receiving.setDtHistory(clock.dt_history);
        receiving.setPrevDt(clock.dt_prev);
        std::vector<svmp::FE::backends::GenericVector*> slots;
        receiving.forEachSlot([&](ts::TimeHistorySlot, svmp::FE::backends::GenericVector& vector) {
          slots.push_back(&vector);
        });
        return slots;
      },
      quadrature_order, weight);
  return receiving;
}

/// A contact a proposed interval localizes, with the text of the conflict that proposed it.
struct PlanarMaterialStepParticipant::Step {
  std::uint64_t step{0};
  bool controlled{false};
  bool measure_components{false};
  int localizations{0};
  struct Localized {
    interfaces::PlanarMaterialContact event{};
    std::string description{};
  };
  std::optional<Localized> localized{};
};

struct PlanarMaterialStepParticipant::Interval {
  const svmp::FE::systems::PlanarMaterialRegion* region{nullptr};
  svmp::FE::Real start_time{};
  svmp::FE::Real dt{};
  svmp::FE::Real end_time{};
  svmp::FE::systems::OperatorStageMeasurementMetadata level{};
  svmp::FE::timestepping::StagePath path{};
  std::shared_ptr<const interfaces::PlanarMaterialCut> source{};
  std::optional<svmp::FE::dofs::PlanarMaterialP1Layout> source_layout{};
  std::optional<std::vector<svmp::FE::GlobalIndex>> components{};
  std::optional<svmp::FE::systems::PlanarMaterialSlotSnapshot> saved{};
  std::size_t transport{};
  svmp::FE::systems::PlanarMaterialSourceWeight weight{};
  std::vector<interfaces::PlanarMaterialTriangle> images{};
  std::vector<interfaces::PlanarTriangleCoordinates> initial_rates{};
  std::vector<interfaces::PlanarTriangleCoordinates> trial_rates{};
  // Refined sources keep their exact time maps: a later solve must not rebuild a thin child from rounded vertex
  // values.
  std::optional<std::vector<interfaces::PlanarMaterialTriangle>> refined_trial{};
  std::optional<interfaces::PlanarMaterialContact> endpoint_contact{};
  interfaces::PlanarMaterialContact retained_contact{};
  svmp::FE::Real defect{0};
  svmp::FE::Real vertex_correction{0};
};

struct PlanarMaterialStepParticipant::Attempt {
  int solve{1};
  std::unique_ptr<LevelSetGeometryTransaction> transaction{};
  std::vector<interfaces::PlanarMaterialTriangle> trial{};
  std::shared_ptr<const interfaces::PlanarMaterialCut> arriving{};
  svmp::FE::systems::PlanarMaterialStage stage{};
  bool endpoint_install_started{false};
  std::shared_ptr<const interfaces::PlanarMaterialCut> endpoint_cut{};
  std::shared_ptr<const svmp::FE::dofs::PlanarMaterialP1Layout> endpoint_layout{};
  std::vector<interfaces::PlanarMaterialTriangle> endpoint_motion{};
  /// The solved stage field on the stage layout: the refit's field and the first leg's measured values.
  std::vector<svmp::FE::Real> stage_field{};
  svmp::FE::systems::PlanarMaterialP1Correction refined_update{};
  bool fit_facets{false};
  std::vector<svmp::FE::systems::PlanarMaterialFieldBalance> balances{};
};

struct PlanarMaterialStepParticipant::Impl {
  using Self = PlanarMaterialStepParticipant;

  /// A conflict of the material at a trial image or a contact: its text and the contact it saw.
  struct Conflict : std::runtime_error {
    using std::runtime_error::runtime_error;
    std::optional<interfaces::PlanarMaterialContact> contact{};
  };

  static svmp::FE::systems::FESystem& system(Self& self) { return *self.service_->host().fe_system; }

  static svmp::FE::systems::CollectiveCommunicator comm(Self& self)
  {
    return svmp::FE::systems::activeCollectiveCommunicator(system(self));
  }

  /// The algebra the host creates for the installed layout.
  static svmp::FE::timestepping::AttemptAlgebra makeAlgebra(Self& self)
  {
    svmp::FE::timestepping::AttemptAlgebra algebra;
    svmp::FE::systems::runCollectivePreparation(comm(self), "prepare native solver for regional field layout", [&] {
      algebra = self.host_.make_algebra();
      if (!algebra.factory || !algebra.linear) {
        throw std::invalid_argument(std::string(self.interval_->region->texts.step.missing_algebra));
      }
    });
    return algebra;
  }

  /// Installs the frozen map @p cut, refreshed from @p previous, with its material layout.
  static svmp::FE::systems::PlanarMaterialStage install(Self& self, const interfaces::PlanarMaterialCut& cut,
                                                        svmp::FE::Real elapsed,
                                                        const svmp::FE::timestepping::TimeHistory& previous)
  {
    auto& fe = system(self);
    svmp::FE::systems::runCollectivePreparation(comm(self), "refresh material geometry",
                                               [&] { self.host_.refresh_geometry(previous); });
    auto stage = svmp::FE::systems::preparePlanarMaterialStage(fe, cut, elapsed, elapsed);
    fe.setCutIntegrationContext(stage.context);
    fe.rebindCutFieldLayout();
    return stage;
  }

  /// Checks the incoming trajectories for a contact, then stages their images; a contact at the endpoint of the
  /// last leg is kept for the support check.
  static std::shared_ptr<const interfaces::PlanarMaterialCut>
  stageImages(Self& self, const interfaces::PlanarMaterialCut& from,
              std::span<const interfaces::PlanarMaterialTriangle> trial, svmp::FE::Real begin, svmp::FE::Real end,
              std::span<const interfaces::PlanarMaterialSourceId> origins = {})
  {
    auto& iv = *self.interval_;
    const auto c = comm(self);
    const auto event = svmp::FE::systems::firstDistributedPlanarMaterialContact(
        trial, iv.start_time, begin, end, c,
        [&](auto parent, auto source_region) {
          if (!iv.components) iv.components = iv.source_layout->componentRows();
          return iv.components->at(static_cast<std::size_t>(iv.source_layout->ownerVolumeRows(parent, source_region)[0]));
        },
        origins);
    if (event) {
      if (event->positive_span && event->at_leg_end && end == iv.dt && event->time[0] == iv.end_time &&
          event->time[1] == iv.end_time) {
        iv.endpoint_contact = event;
      } else {
        Conflict conflict(event->description());
        conflict.contact = event;
        throw conflict;
      }
    }
    try {
      return self.service_->stageMaterialImages(from, trial);
    } catch (const interfaces::PlanarMaterialImageConflict& conflict) {
      throw Conflict(conflict.what());
    }
  }

  /// A contact kept at the endpoint must share a positive trace on the installed support.
  static void verifyContactSupport(Self& self, const interfaces::PlanarMaterialCut& cut,
                                   const svmp::FE::dofs::PlanarMaterialP1Layout& layout)
  {
    auto& iv = *self.interval_;
    if (!iv.endpoint_contact) return;
    interfaces::PlanarMaterialContact failed;
    if (svmp::FE::systems::planarMaterialContactSharesSupport(
            *iv.endpoint_contact, cut, layout, system(self).meshAccess(), comm(self), &failed,
            self.step_->localized ? &iv.retained_contact : nullptr)) {
      return;
    }
    std::ostringstream message;
    message << std::setprecision(std::numeric_limits<svmp::FE::Real>::max_digits10)
            << "unresolved material contact between " << failed.sources[0].description() << " and "
            << failed.sources[1].description() << " at time " << iv.end_time
            << iv.region->texts.step.unshared_trace << failed.bounds[0] << ", " << failed.bounds[1] << ", "
            << failed.bounds[2] << ", " << failed.bounds[3] << "]";
    throw Conflict(message.str());
  }

  /// The refusal of an interval whose last solve cannot be corrected: the controller decides, a run without one
  /// throws, or ends with the proposal's description when one is active.
  static svmp::FE::timestepping::AttemptRefusal unresolved(Self& self, std::string message)
  {
    namespace ts = svmp::FE::timestepping;
    if (!self.step_->controlled && self.step_->localized) {
      return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Stop,
                                .observed_as = ts::StepRejectReason::ErrorTooLarge,
                                .message = self.step_->localized->description + ": " + message};
    }
    return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Reject,
                              .observed_as = ts::StepRejectReason::ErrorTooLarge,
                              .message = std::move(message)};
  }

  /// The refusal of a material conflict: a contact localized inside the step is proposed as the step's interval
  /// (at most max_corrections times in a step); otherwise the controller decides, and a run without one ends.
  static svmp::FE::timestepping::AttemptRefusal conflicted(Self& self, const Conflict& conflict)
  {
    namespace ts = svmp::FE::timestepping;
    auto& iv = *self.interval_;
    if (conflict.contact) {
      const auto& e = *conflict.contact;
      const svmp::FE::Real localized = e.step_elapsed[0];
      if (e.positive_span && localized == e.step_elapsed[1] && e.time[0] == e.time[1] && localized > 0 &&
          localized < iv.dt && e.time[0] > iv.start_time && iv.start_time + localized == e.time[0]) {
        if (++self.step_->localizations > self.options_.max_corrections) {
          return ts::AttemptRefusal{
              .kind = ts::AttemptRefusalKind::Stop,
              .observed_as = ts::StepRejectReason::CutTopologyChanged,
              .message = std::string("could not converge the physical contact clock: ") + conflict.what()};
        }
        self.step_->localized = Step::Localized{e, conflict.what()};
        return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Propose,
                                  .observed_as = ts::StepRejectReason::CutTopologyChanged,
                                  .message = conflict.what(),
                                  .proposed_interval = localized};
      }
    }
    return ts::AttemptRefusal{.kind = self.step_->controlled ? ts::AttemptRefusalKind::Reject
                                                             : ts::AttemptRefusalKind::Stop,
                              .observed_as = ts::StepRejectReason::CutTopologyChanged,
                              .message = conflict.what()};
  }

  /// A continued map that folds before the endpoint: the trial is refitted as a folded stage map is, against the
  /// solved stage, and the interval corrected (observed as an inadmissible endpoint support); with no correction
  /// left or no admissible refit, the interval cannot be corrected.
  static svmp::FE::timestepping::AttemptRefusal
  foldedContinuation(Self& self, std::span<const interfaces::PlanarMaterialSourceId> folded)
  {
    namespace ts = svmp::FE::timestepping;
    namespace sys = svmp::FE::systems;
    auto& iv = *self.interval_;
    auto& a = *self.attempt_;
    const std::string message = "continued material map folds before the endpoint";
    if (a.solve < self.options_.max_corrections) {
      auto fit = sys::refitFoldedContinuation(a.trial, *a.arriving, *a.stage.layout, system(self).meshAccess(),
                                              a.stage_field, iv.path.elapsed, folded, comm(self));
      if (fit.status == sys::PlanarMaterialTrajectoryRefit::Status::Updated) {
        iv.refined_trial = std::move(fit.trajectories);
        return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Correct,
                                  .observed_as = ts::StepRejectReason::CutTopologyChanged,
                                  .message = message};
      }
    }
    return unresolved(self, message);
  }

  /// A proposed interval's endpoint must realize the contact that proposed it.
  static std::optional<svmp::FE::timestepping::AttemptRefusal> unrealizedContact(Self& self)
  {
    auto& iv = *self.interval_;
    if (!self.step_->localized) return std::nullopt;
    const auto& required = *self.step_->localized;
    bool same = false;
    svmp::FE::systems::runCollectivePreparation(
        comm(self), "match the localized material span on the corrected endpoint", [&] {
          same = iv.endpoint_contact && iv.endpoint_contact->coversMaterialEvent(required.event) &&
                 iv.retained_contact.intersectsEachMaterialSpan(required.event);
        });
    if (same) return std::nullopt;
    auto message = "the corrected endpoint did not realize " + required.description;
    if (iv.endpoint_contact) message += ". The corrected event was " + iv.endpoint_contact->description();
    return conflicted(self, Conflict(message));
  }

  /// Reinstalls the stage support after a partial or presented endpoint install.
  static void restoreStage(Self& self)
  {
    if (!self.attempt_ || !self.attempt_->endpoint_install_started) return;
    auto& a = *self.attempt_;
    auto& fe = system(self);
    self.service_->setMaterialSource(self.interval_->region->generated_domain_id, a.arriving);
    fe.setCutIntegrationContext(a.stage.context);
    fe.rebindCutFieldLayout();
    a.endpoint_install_started = false;
  }

  /// Publishes the support the host keeps: the geometry is committed and the accepted support recorded.
  static void adopt(Self& self)
  {
    auto& a = *self.attempt_;
    auto& iv = *self.interval_;
    a.transaction->commit();
    const bool transferred = static_cast<bool>(a.endpoint_layout);
    self.accepted_ = AcceptedSupport{
        .cut = transferred ? a.endpoint_cut : a.arriving,
        .layout = transferred ? a.endpoint_layout : a.stage.layout,
        .map_elapsed = transferred ? iv.dt - iv.path.elapsed : iv.path.elapsed,
        .solves = a.solve,
        .trajectory_defect = iv.defect,
        .position_correction = iv.vertex_correction};
  }

  /// Discards the stage support: the geometry rolls back to the support installed before it.
  static void discard(Self& self)
  {
    if (self.attempt_ && self.attempt_->transaction) self.attempt_->transaction->rollback();
  }
};

PlanarMaterialStepParticipant::PlanarMaterialStepParticipant(std::shared_ptr<LevelSetGeometryService> service,
                                                             Host host, Options options)
    : service_(std::move(service)), host_(std::move(host)), options_(options)
{
  if (!service_) throw std::invalid_argument("PlanarMaterialStepParticipant: null geometry service");
}

PlanarMaterialStepParticipant::~PlanarMaterialStepParticipant() = default;

std::shared_ptr<PlanarMaterialStepParticipant> PlanarMaterialStepParticipant::addTo(
    svmp::FE::timestepping::StepParticipantList& list, std::shared_ptr<LevelSetGeometryService> service, Host host,
    Options options)
{
  auto participant = std::make_shared<PlanarMaterialStepParticipant>(std::move(service), std::move(host), options);
  list.add(participant, svmp::FE::timestepping::StepParticipantOrder::BeforeBase);
  return participant;
}

svmp::FE::timestepping::StepHook PlanarMaterialStepParticipant::hooks() const noexcept
{
  using svmp::FE::timestepping::StepHook;
  return StepHook::AttemptSupport | StepHook::StageCorrection | StepHook::EndpointSupport |
         StepHook::CandidateStage | StepHook::CommitReady | StepHook::Completed;
}

svmp::FE::timestepping::AttemptSupportDecision
PlanarMaterialStepParticipant::onAttemptSupport(const svmp::FE::timestepping::AttemptSupportRequest& request)
{
  namespace ts = svmp::FE::timestepping;
  namespace sys = svmp::FE::systems;
  using svmp::FE::Real;
  auto& fe = Impl::system(*this);
  const auto& mesh = fe.meshAccess();
  const auto c = Impl::comm(*this);
  const auto& committed = request.committed;
  attempt_.reset();
  if (!step_ || step_->step != request.level.prospective_accepted_step) {
    step_ = std::make_unique<Step>();
    step_->step = request.level.prospective_accepted_step;
    step_->measure_components = sys::collectiveAnyTrue(static_cast<bool>(host_.on_component_balance), c);
  }
  step_->controlled = request.controlled;
  // The step's proposal ends when the time loop no longer holds one.
  if (!request.proposed_interval) step_->localized.reset();

  if (request.correction == 0 || !interval_) {
    // A new interval: the region's step policy, the clock check, the accepted source and its trajectory
    // prediction from the accepted transport field.  A correction keeps them.
    interval_.reset();
    auto iv = std::make_unique<Interval>();
    const auto* region = fe.findAttachment<sys::PlanarMaterialRegion>();
    iv->region = region;
    iv->start_time = committed.time();
    iv->dt = request.level.dt;
    iv->end_time = request.level.step_end_time;
    iv->level = request.level;
    const Real dt = iv->dt;
    const Real tolerance = options_.displacement_tolerance;
    sys::runCollectivePreparation(
        c, region ? region->texts.step.preparation_label : std::string_view("prepare the carried material step"),
        [&] {
          if (!region) throw std::invalid_argument("the carried material step requires the system's material region");
          if (!host_.make_algebra || !host_.refresh_geometry || options_.max_corrections <= 0 ||
              !std::isfinite(dt) || dt <= 0 || !std::isfinite(tolerance) || tolerance < 0 ||
              !std::isfinite(committed.time() + dt) || !(committed.time() + dt > committed.time()) ||
              !request.level.capabilities.observation_available) {
            throw std::invalid_argument(std::string(region->texts.step.invalid_step));
          }
          iv->path = ts::operatorStagePath(request.level);
        });
    const auto& texts = region->texts.step;
    // The step policy words: the request level's record name and capability row, the correction bound, the
    // request step, the stage's elapsed time, the displacement tolerance and the transfer weight.
    WordDigest scheme_words(kWordsShortBasis);
    scheme_words.append(std::string_view(request.level.scheme_name));
    const auto& row = request.level.capabilities;
    for (const bool bit : {row.observation_available, row.endpoint_stage, row.exact_capture_required,
                           row.endpoint_work_eligible}) {
      scheme_words.append(static_cast<std::uint64_t>(bit));
    }
    const std::array<std::uint64_t, 6> policy{
        scheme_words.value(), static_cast<std::uint64_t>(options_.max_corrections), std::bit_cast<std::uint64_t>(dt),
        std::bit_cast<std::uint64_t>(iv->path.elapsed), std::bit_cast<std::uint64_t>(tolerance),
        std::bit_cast<std::uint64_t>(region->transfer_weight)};
    if (!sys::collectiveCanonicalWordsAgree(policy, c, texts.policy_label)) {
      throw std::invalid_argument(std::string(texts.policy_disagreement));
    }
    // An interval its clock does not resolve is refused before it opens.
    if (iv->start_time + request.clock_tolerance >= iv->end_time ||
        iv->end_time - iv->start_time <= request.clock_tolerance) {
      std::ostringstream message;
      message << std::setprecision(std::numeric_limits<Real>::max_digits10) << texts.unresolved_clock
              << iv->start_time << " to " << iv->end_time;
      return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Stop,
                                .observed_as = std::nullopt,
                                .message = step_->localized ? step_->localized->description + ": " + message.str()
                                                            : message.str()};
    }
    iv->source = service_->captureMaterialSource(region->generated_domain_id);
    iv->source_layout.emplace(svmp::FE::dofs::buildPlanarMaterialP1Layout(*iv->source, mesh, c));
    iv->saved.emplace(sys::capturePlanarMaterialSlots(fe, planarMaterialHistorySlots(committed), *region,
                                                      *iv->source_layout, *iv->source));
    // The transport field's place in the region's list.
    iv->transport = static_cast<std::size_t>(
        std::find_if(region->fields.begin(), region->fields.end(),
                     [&](const auto& field) { return field.field == region->transport_field; }) -
        region->fields.begin());
    iv->weight = [weight = region->transfer_weight](auto, auto, const auto&) { return weight; };
    iv->images = sys::conformingPlanarMaterialSources(*iv->source, mesh, c);
    sys::runCollectivePreparation(c, texts.prediction_label, [&] {
      iv->initial_rates.reserve(iv->images.size());
      for (const auto& image : iv->images) {
        const auto& rows = iv->source_layout->volumeRows(image.source_parent_global_id, image.source_region);
        interfaces::PlanarTriangleCoordinates values{};
        for (std::size_t j = 0; j < 3; ++j)
          for (svmp::FE::LocalIndex d = 0; d < 2; ++d) values[j][d] = iv->saved->value(iv->transport, rows[j], d);
        iv->initial_rates.push_back(image.sourceP1VertexValues(values));
      }
    });
    iv->trial_rates = iv->initial_rates;
    interval_ = std::move(iv);
  }

  auto& iv = *interval_;
  auto attempt = std::make_unique<Attempt>();
  attempt->solve = request.correction + 1;
  iv.endpoint_contact.reset();
  attempt->transaction = service_->beginTransaction();
  attempt_ = std::move(attempt);
  auto& a = *attempt_;
  try {
    sys::runCollectivePreparation(c, "trace corrected material vertices", [&] {
      if (iv.refined_trial) {
        a.trial = std::move(*iv.refined_trial);
        return;
      }
      a.trial.reserve(iv.images.size());
      for (std::size_t i = 0; i < iv.images.size(); ++i) {
        if (iv.path.kind == ts::StagePathKind::LinearFromStart) {
          a.trial.push_back(
              iv.images[i].withLinearRateInTime(iv.path.elapsed, iv.initial_rates[i], iv.trial_rates[i]));
        } else {
          auto displacement = iv.trial_rates[i];
          for (auto& vertex : displacement)
            for (Real& component : vertex) component *= iv.path.elapsed;
          a.trial.push_back(iv.images[i].withVertexDisplacements(displacement));
        }
      }
    });
    a.arriving = Impl::stageImages(*this, *iv.source, a.trial, 0, iv.path.elapsed);
    a.stage = Impl::install(*this, *a.arriving, iv.path.elapsed, committed);
    Impl::verifyContactSupport(*this, *a.arriving, *a.stage.layout);
    auto algebra = Impl::makeAlgebra(*this);
    auto history = restorePlanarMaterialHistory(*iv.saved, *iv.source_layout, *a.stage.layout, *a.arriving, fe,
                                                *algebra.factory, 3, iv.weight);
    return ts::AttemptSupport{.algebra = std::move(algebra),
                              .history = std::move(history),
                              .discard = [this] { Impl::discard(*this); },
                              .adopt = [this] { Impl::adopt(*this); }};
  } catch (const Impl::Conflict& conflict) {
    a.transaction->rollback();
    return Impl::conflicted(*this, conflict);
  } catch (...) {
    a.transaction->rollback();
    throw;
  }
}

void PlanarMaterialStepParticipant::onCandidateStage(
    const svmp::FE::timestepping::CandidateStageObservation& observation)
{
  namespace sys = svmp::FE::systems;
  using svmp::FE::Real;
  if (!attempt_ || !interval_) return;
  auto& fe = Impl::system(*this);
  const auto& mesh = fe.meshAccess();
  const auto c = Impl::comm(*this);
  auto& iv = *interval_;
  auto& a = *attempt_;
  // The hook reads the stage state only.
  if (!svmp::FE::timestepping::candidateStageStateReady(observation, fe.dofHandler().getNumDofs())) {
    throw std::invalid_argument("the carried material stage requires a ready stage observation");
  }
  const Real tolerance = options_.displacement_tolerance;
  const auto coefficients = [&](const std::vector<Real>& field, const auto& cut_region) {
    const auto& rows = a.stage.layout->volumeRows(mesh.getCellGlobalId(cut_region.parent_cell), cut_region.stable_id);
    interfaces::PlanarTriangleCoordinates values{};
    for (std::size_t j = 0; j < 3; ++j)
      for (std::size_t d = 0; d < 2; ++d) values[j][d] = field.at(2 * static_cast<std::size_t>(rows[j]) + d);
    return values;
  };
  auto field = sys::restrictedFieldComponentValues(fe, observation.state_vector, iv.region->transport_field,
                                                   *a.stage.layout, c);
  std::vector<Real> values;
  if (iv.refined_trial) {
    a.refined_update = sys::correctPlanarMaterialP1Trajectories(a.trial, *a.arriving, *a.stage.layout, mesh, field,
                                                               iv.path.elapsed, c,
                                                               sys::PlanarMaterialFoldDetail::SourceIds);
  } else {
    values = sys::samplePlanarMaterialP1Vertices(a.trial, *a.arriving, *a.stage.layout, mesh, field, 2, c);
  }
  Real local_defect = 0, value_change = a.refined_update.maximum_rate_change;
  sys::runCollectivePreparation(c, "measure material kinematic defect", [&] {
    local_defect = iv.dt * a.arriving->maximumP1TrajectoryRateMismatch(
                               iv.path.elapsed, [&](const auto& cut_region) { return coefficients(field, cut_region); });
    if (iv.refined_trial) return;
    for (std::size_t i = 0; i < iv.images.size(); ++i) {
      for (std::size_t k = 0; k < 3; ++k) {
        auto& vertex = iv.trial_rates[i][k];
        const Real ux = values.at((3 * i + k) * 2), uy = values.at((3 * i + k) * 2 + 1);
        value_change = std::max(value_change, std::hypot(ux - vertex[0], uy - vertex[1]));
        vertex = {ux, uy, 0};
      }
    }
  });
  iv.defect = sys::collectiveMaxDouble(local_defect, c);
  value_change = sys::collectiveMaxDouble(value_change, c);
  iv.vertex_correction = iv.path.stage_weight * value_change;
  // Before adding a new mode, measure the ordinary corner residual in the same units as the full supremum defect.
  using CorrectionStatus = sys::PlanarMaterialCorrectionStatus;
  a.fit_facets = iv.defect > tolerance && iv.dt * value_change <= tolerance &&
                 a.refined_update.status != CorrectionStatus::MissingTrace && a.solve < options_.max_corrections;
  a.stage_field = std::move(field);
}

std::optional<svmp::FE::timestepping::AttemptRefusal>
PlanarMaterialStepParticipant::onStageCorrection(const svmp::FE::timestepping::TimeHistory& /*history*/,
                                                 const svmp::FE::timestepping::NewtonReport& /*report*/)
{
  namespace ts = svmp::FE::timestepping;
  namespace sys = svmp::FE::systems;
  if (!attempt_ || !interval_) return std::nullopt;
  auto& fe = Impl::system(*this);
  const auto c = Impl::comm(*this);
  auto& iv = *interval_;
  auto& a = *attempt_;
  const auto tolerance = options_.displacement_tolerance;
  using CorrectionStatus = sys::PlanarMaterialCorrectionStatus;
  if (a.refined_update.status != CorrectionStatus::MissingTrace &&
      std::max(iv.defect, iv.vertex_correction) <= tolerance) {
    return std::nullopt;
  }
  // The trajectory is corrected against the solved stage: the demanded knots and the refit are functions of the
  // trial, the arriving cut and the mesh, made before the support is discarded.
  std::vector<std::uint64_t> demand;
  if (a.fit_facets) {
    std::vector<std::uint64_t> local;
    sys::runCollectivePreparation(c, "locate unresolved receiving facets", [&] {
      local = a.arriving->trajectoryCorrectionKnots(iv.path.elapsed, tolerance / iv.dt, [&](const auto& cut_region) {
        const auto& rows =
            a.stage.layout->volumeRows(fe.meshAccess().getCellGlobalId(cut_region.parent_cell), cut_region.stable_id);
        interfaces::PlanarTriangleCoordinates values{};
        for (std::size_t j = 0; j < 3; ++j)
          for (std::size_t d = 0; d < 2; ++d) values[j][d] = a.stage_field.at(2 * static_cast<std::size_t>(rows[j]) + d);
        return values;
      });
    });
    demand = sys::collectiveGatherWords(local, c, "exchange material refinement knots");
  }
  auto* vertex_update = iv.refined_trial && a.solve < options_.max_corrections ? &a.refined_update : nullptr;
  using RefitStatus = sys::PlanarMaterialTrajectoryRefit::Status;
  auto fit = sys::refitPlanarMaterialTrajectories(a.trial, *a.arriving, *a.stage.layout, fe.meshAccess(),
                                                  a.stage_field, iv.path.elapsed, std::move(demand),
                                                  vertex_update, c);
  if (fit.status == RefitStatus::Rejected) {
    return Impl::unresolved(*this, std::string(iv.region->texts.step.unmapped_correction));
  }
  if (fit.status == RefitStatus::Updated) iv.refined_trial = std::move(fit.trajectories);
  if (a.solve < options_.max_corrections) {
    return ts::AttemptRefusal{.kind = ts::AttemptRefusalKind::Correct,
                              .observed_as = ts::StepRejectReason::ErrorTooLarge,
                              .message = "material trajectory correction"};
  }
  return Impl::unresolved(*this, "material interface did not converge within " +
                                     std::to_string(options_.max_corrections) +
                                     " geometry iterations, displacement defect " + std::to_string(iv.defect));
}

svmp::FE::timestepping::EndpointSupportDecision PlanarMaterialStepParticipant::onEndpointSupport(
    svmp::FE::timestepping::TimeHistory& pending, const svmp::FE::systems::OperatorStageMeasurementMetadata& /*level*/)
{
  namespace ts = svmp::FE::timestepping;
  namespace sys = svmp::FE::systems;
  if (!attempt_ || !interval_) return std::monostate{};
  auto& fe = Impl::system(*this);
  const auto c = Impl::comm(*this);
  auto& iv = *interval_;
  auto& a = *attempt_;
  if (iv.path.elapsed == iv.dt) {
    // The stage is the endpoint; a proposed interval's endpoint must still realize its contact.
    if (auto refusal = Impl::unrealizedContact(*this)) return std::move(*refusal);
    return std::monostate{};
  }
  auto endpoint_slots = std::make_shared<sys::PlanarMaterialSlotSnapshot>(
      sys::capturePlanarMaterialSlots(fe, planarMaterialHistorySlots(pending), *iv.region, *a.stage.layout,
                                      *a.arriving, sys::PlanarMaterialSourceSlot::CandidateEndpoint));
  // The candidate still belongs to the stage support until the endpoint geometry, algebra and projection all
  // succeed.
  try {
    std::vector<interfaces::PlanarMaterialTriangle> continuation;
    std::vector<interfaces::PlanarMaterialSourceId> origins, folded;
    sys::runCollectivePreparation(c, "continue converged material to the endpoint", [&] {
      continuation = a.arriving->continueTrajectory(fe.meshAccess(), iv.path.elapsed, iv.dt, &origins, &folded);
    });
    if (sys::collectiveAnyTrue(!folded.empty(), c)) return Impl::foldedContinuation(*this, folded);
    a.endpoint_install_started = true;
    auto cut = Impl::stageImages(*this, *a.arriving, continuation, iv.path.elapsed, iv.dt, origins);
    if (step_->measure_components) a.endpoint_motion = std::move(continuation);
    auto endpoint = Impl::install(*this, *cut, iv.dt - iv.path.elapsed, pending);
    Impl::verifyContactSupport(*this, *cut, *endpoint.layout);
    ts::EndpointSupportPlan plan;
    plan.discard = [this] { Impl::restoreStage(*this); };
    plan.transfer = [this, cut, layout = endpoint.layout, endpoint_slots]() -> ts::AttemptSupport {
      auto& endpoint_iv = *interval_;
      auto& endpoint_a = *attempt_;
      try {
        auto algebra = Impl::makeAlgebra(*this);
        auto history = restorePlanarMaterialHistory(*endpoint_slots, *endpoint_a.stage.layout, *layout, *cut,
                                                    Impl::system(*this), *algebra.factory, 3, endpoint_iv.weight);
        endpoint_a.endpoint_cut = cut;
        endpoint_a.endpoint_layout = layout;
        return ts::AttemptSupport{.algebra = std::move(algebra),
                                  .history = std::move(history),
                                  .discard = [this] { Impl::restoreStage(*this); },
                                  .adopt = [this] { Impl::adopt(*this); }};
      } catch (...) {
        Impl::restoreStage(*this);
        throw;
      }
    };
    plan.confirm = [this]() { return Impl::unrealizedContact(*this); };
    return plan;
  } catch (const Impl::Conflict& conflict) {
    Impl::restoreStage(*this);
    return Impl::conflicted(*this, conflict);
  } catch (...) {
    Impl::restoreStage(*this);
    throw;
  }
}

void PlanarMaterialStepParticipant::onStepCommitReady(svmp::FE::timestepping::TimeHistory& history)
{
  namespace sys = svmp::FE::systems;
  if (!attempt_ || !interval_ || !step_->measure_components) return;
  auto& fe = Impl::system(*this);
  const auto& mesh = fe.meshAccess();
  const auto c = Impl::comm(*this);
  auto& iv = *interval_;
  auto& a = *attempt_;
  // The history is the presented endpoint support when one was transferred, else the stage candidate.
  const bool transferred = static_cast<bool>(a.endpoint_layout);
  const auto& end_layout = transferred ? *a.endpoint_layout : *a.stage.layout;
  const auto endpoint = sys::restrictedFieldComponentValues(fe, &history.u(), iv.region->transport_field, end_layout, c);
  const auto& first = transferred ? a.stage_field : endpoint;
  const auto from_source = [&](auto row, auto d) { return iv.saved->value(iv.transport, row, d); };
  const auto from_first = [&](auto row, auto d) { return first.at(2 * static_cast<std::size_t>(row) + d); };
  const auto first_end = iv.path.elapsed == iv.dt ? iv.end_time : iv.start_time + iv.path.elapsed;
  a.balances.clear();
  a.balances.push_back(sys::measurePlanarMaterialFieldBalance(
      *iv.source, *iv.source_layout, *a.arriving, *a.stage.layout, a.trial, mesh, mesh, iv.start_time, first_end,
      iv.path.elapsed, {2, iv.region->transfer_weight, from_source, from_first}, iv.region->texts.balance, c,
      iv.images));
  if (transferred) {
    const auto at_end = [&](auto row, auto d) { return endpoint.at(2 * static_cast<std::size_t>(row) + d); };
    a.balances.push_back(sys::measurePlanarMaterialFieldBalance(
        *a.arriving, *a.stage.layout, *a.endpoint_cut, *a.endpoint_layout, a.endpoint_motion, mesh, mesh, first_end,
        iv.end_time, iv.dt - iv.path.elapsed, {2, iv.region->transfer_weight, from_first, at_end},
        iv.region->texts.balance, c));
  }
}

void PlanarMaterialStepParticipant::onStepCompleted(const svmp::FE::timestepping::TimeHistory& history,
                                                    const svmp::FE::timestepping::StepResume& resume)
{
  if (!step_ || !accepted_.cut) return;
  if (step_->measure_components) {
    svmp::FE::systems::runCollectivePreparation(Impl::comm(*this), "publish accepted material component balance", [&] {
      if (host_.on_component_balance) {
        host_.on_component_balance(history.stepIndex(),
                                   attempt_ ? std::span<const svmp::FE::systems::PlanarMaterialFieldBalance>(
                                                  attempt_->balances)
                                            : std::span<const svmp::FE::systems::PlanarMaterialFieldBalance>());
      }
    });
  }
  if (host_.on_accepted) host_.on_accepted(*accepted_.cut, *accepted_.layout, accepted_.map_elapsed, resume.next_dt);
}

} // namespace level_set
} // namespace FE
} // namespace svmp
