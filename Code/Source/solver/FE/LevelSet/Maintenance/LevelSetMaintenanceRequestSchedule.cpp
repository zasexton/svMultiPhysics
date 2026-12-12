/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h"

#include "Assembly/CutIntegrationContext.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "LevelSet/LevelSetGeometry.h"
#include "LevelSet/LevelSetOptions.h"
#include "Systems/FESystem.h"
#include "Systems/SystemCollectives.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace svmp {
namespace FE {
namespace level_set {

namespace {

void appendMaintenanceScheduleActiveCutRequest(
    std::vector<std::uint64_t>& words,
    const std::optional<ActiveCutVolumeRequest>& request)
{
  appendCanonicalBool(words, request.has_value());
  if (!request.has_value()) {
    return;
  }
  appendCanonicalString(
      words, request->level_set_field_name);
  appendCanonicalString(words, request->domain_id);
  appendCanonicalString(words, request->equation_type);
  appendCanonicalSignExtended(words, request->origin);
  appendCanonicalSignExtended(
      words, request->requested_interface_marker);
  appendCanonicalReal(words, request->isovalue);
  appendCanonicalFixedOptional(
      words, request->quadrature_order, 0);
  appendCanonicalFixedOptional(
      words, request->interface_quadrature_order, 0);
  appendCanonicalFixedOptional(
      words, request->volume_quadrature_order, 0);
  appendCanonicalSignExtended(words, request->geometry_mode);
  appendCanonicalSignExtended(
      words, request->implicit_cut_backend);
  appendCanonicalSignExtended(
      words, request->implicit_cut_fallback_policy);
  appendCanonicalSignExtended(
      words, request->geometry_tangent_policy);
  appendCanonicalBool(
      words, request->geometry_tangent_policy_explicit);
  appendCanonicalReal(
      words, request->implicit_cut_root_tolerance);
  appendCanonicalReal(
      words, request->implicit_cut_root_coordinate_tolerance);
  appendCanonicalSignExtended(
      words, request->implicit_cut_root_max_iterations);
  appendCanonicalSignExtended(
      words, request->implicit_cut_max_subdivision_depth);
  appendCanonicalSignExtended(
      words, request->affected_cell_neighborhood_layers);
  appendCanonicalSignExtended(words, request->active_side);
  appendCanonicalSignExtended(words, request->volume_retention);
  appendCanonicalBool(
      words, request->allow_corner_linearized_geometry);
  appendCanonicalBool(
      words,
      request->require_production_qualified_implicit_cut_backend);
}

void appendCanonicalLevelSetGeometryRevision(
    std::vector<std::uint64_t>& words,
    const svmp::FE::interfaces::LevelSetGeometryRevision& revision)
{
  appendCanonicalString(words, revision.source_id);
  appendCanonicalString(words, revision.domain_id);
  appendCanonicalSignExtended(words, revision.interface_marker);
  appendCanonicalReal(words, revision.isovalue);
  appendCanonicalWord(
      words, revision.source_layout_revision);
  appendCanonicalWord(
      words, revision.source_value_revision);
  appendCanonicalWord(
      words, revision.mesh_geometry_revision);
  appendCanonicalWord(
      words, revision.mesh_topology_revision);
  appendCanonicalWord(
      words, revision.ownership_revision);
  appendCanonicalWord(
      words, revision.numbering_revision);
  appendCanonicalWord(
      words, revision.quadrature_policy_key);
  appendCanonicalWord(
      words, revision.snapshot_revision_key);
}

} // namespace

void appendMaintenanceScheduleGraphMetadata(
    std::vector<std::uint64_t>& words,
    const std::optional<
        svmp::FE::level_set::LevelSetP1PhaseTransportGraph>& graph)
{
  appendCanonicalBool(words, graph.has_value());
  if (!graph.has_value()) {
    return;
  }
  appendCanonicalBool(
      words, static_cast<bool>(graph->collective_state));
  appendCanonicalBool(words, graph->success);
  appendCanonicalBool(
      words, graph->partition_of_unity_satisfied);
  appendCanonicalBool(
      words, graph->gradient_partition_satisfied);
  appendCanonicalBool(
      words, graph->positive_control_volumes_satisfied);
  appendCanonicalBool(
      words, graph->gradient_row_sum_satisfied);
  appendCanonicalBool(
      words, graph->measure_closure_satisfied);
  appendCanonicalBool(
      words, graph->edge_ownership_satisfied);
  appendCanonicalBool(words, graph->distributed);
  appendCanonicalBool(
      words, graph->replicated_sparse_graph);
  appendCanonicalSignExtended(words, graph->dimension);
  appendCanonicalSignExtended(words, graph->parallel_size);
  appendCanonicalSignExtended(
      words, graph->maximum_quadrature_order);
  appendCanonicalWord(
      words, static_cast<std::uint64_t>(graph->cells));
  appendCanonicalWord(
      words, static_cast<std::uint64_t>(graph->nodes));
  appendCanonicalWord(
      words,
      static_cast<std::uint64_t>(
          graph->lumped_control_volume.size()));
  appendCanonicalWord(
      words,
      static_cast<std::uint64_t>(
          graph->diagonal_gradient.size()));
  appendCanonicalWord(
      words,
      static_cast<std::uint64_t>(
          graph->boundary_column_sum.size()));
  appendCanonicalWord(
      words, static_cast<std::uint64_t>(graph->edges.size()));
  // The graph caches rank-local mesh event counters so each partition can
  // decide when its own graph is stale.  Equally valid partitions can advance
  // those counters a different number of times, so they are not replicated
  // request semantics and must not participate in exact schedule consensus.
  // The graph's replicated shape, invariant flags, and FE DOF-layout identity
  // above/below remain part of the collective preflight.
  appendCanonicalWord(words, graph->dof_layout_revision);
}

std::uint64_t levelSetMaintenanceRequestActionBits(
    const LevelSetMaintenanceConfiguration& configuration,
    int completed_step)
{
  const bool accepted_kinematic_due =
      !configuration.transport.conservative_phase.enabled &&
      svmp::FE::level_set::shouldApplyLevelSetKinematicReconciliation(
          configuration.transport.kinematic_reconciliation,
          completed_step);
  const bool accepted_patch_bounds_due =
      !configuration.transport.conservative_phase.enabled &&
      svmp::FE::level_set::shouldApplyLevelSetSignDefinitePatchBounds(
          configuration.transport.sign_definite_patch_bounds,
          completed_step);
  const bool accepted_redistancing_due =
      !configuration.transport.conservative_phase.enabled &&
      svmp::FE::level_set::shouldApplyLevelSetInterfacePreservingRedistancing(
          configuration.transport.interface_preserving_redistancing,
          completed_step);
  const bool artifact_due =
      configuration.transport.conservative_phase.enabled &&
      configuration.transport.conservative_phase.write_flux_artifacts &&
      configuration.transport.conservative_phase.flux_artifact_cadence_steps > 0 &&
      completed_step >= 0 &&
      static_cast<std::uint64_t>(completed_step) %
              static_cast<std::uint64_t>(
                  configuration.transport.conservative_phase
                      .flux_artifact_cadence_steps) ==
          0u;
  const bool functional_due =
      configuration.transport.conservative_phase.enabled ||
      accepted_kinematic_due ||
      accepted_patch_bounds_due ||
      accepted_redistancing_due;
  std::uint64_t bits = 0u;
  bits |= configuration.transport.conservative_phase.enabled ? (1ull << 0u) : 0u;
  // Bit 1 described the retired bound-preserving limiter and bit 2 the
  // retired conservative-phase reinitialization.
  bits |=
      configuration.transport.advection.source ==
              svmp::FE::level_set::LevelSetAdvectionSource::
                  ConstantVector
          ? (1ull << 3u)
          : (1ull << 4u);
  // Bit 5 described the retired projection reinitialization and bits 6 and
  // 7 the retired global volume correction.
  bits |= functional_due ? (1ull << 8u) : 0u;
  bits |= artifact_due ? (1ull << 9u) : 0u;
  bits |= configuration.transport.conservative_phase.reconcile_geometry
              ? (1ull << 10u)
              : 0u;
  // Bit 11 is reserved for the application's maintenance stage.
  bits |= accepted_kinematic_due ? (1ull << 12u) : 0u;
  bits |= accepted_patch_bounds_due ? (1ull << 13u) : 0u;
  bits |= accepted_redistancing_due ? (1ull << 14u) : 0u;
  return bits;
}

void appendLevelSetMaintenanceScheduleHeader(
    std::vector<std::uint64_t>& words,
    LevelSetMaintenanceScheduleStage stage,
    int completed_step,
    std::size_t request_count,
    std::uint64_t aggregate_action_bits)
{
  appendCanonicalWord(words, 4u);
  appendCanonicalSignExtended(words, stage);
  appendCanonicalSignExtended(words, completed_step);
  appendCanonicalWord(
      words, static_cast<std::uint64_t>(request_count));
  appendCanonicalWord(words, aggregate_action_bits);
}

bool appendLevelSetMaintenanceConfigurationScheduleWords(
    std::vector<std::uint64_t>& words,
    const LevelSetMaintenanceConfiguration& configuration)
{
  appendCanonicalString(
      words, configuration.transport.level_set.field_name);
  appendCanonicalReal(words, configuration.isovalue);
  appendCanonicalSignExtended(words, configuration.transport.transport_form);

  appendCanonicalString(
      words, configuration.transport.advection.field_name);
  appendCanonicalSignExtended(words, configuration.transport.advection.source);
  appendCanonicalBool(
      words, configuration.transport.advection.auto_register_field);
  appendCanonicalBool(
      words, static_cast<bool>(configuration.transport.advection.space));
  const bool supported = !configuration.transport.advection.space;
  for (const auto value : configuration.transport.advection.constant_value) {
    appendCanonicalReal(
        words, static_cast<double>(value));
  }
  appendCanonicalString(
      words,
      configuration.transport.advection
          .algebraic_extension_source_field_name);
  appendCanonicalSignExtended(
      words, configuration.transport.advection.material_interface_marker);

  appendCanonicalBool(
      words, configuration.transport.conservative_phase.enabled);
  appendCanonicalString(
      words,
      configuration.transport.conservative_phase.phase_indicator.field_name);
  appendCanonicalSignExtended(
      words,
      configuration.transport.conservative_phase.phase_indicator.source);
  appendCanonicalBool(
      words,
      configuration.transport.conservative_phase.phase_indicator
          .auto_register_field);
  appendCanonicalSignExtended(
      words, configuration.transport.conservative_phase.active_side);
  appendCanonicalReal(
      words, configuration.transport.conservative_phase.invariant_tolerance);
  appendCanonicalReal(
      words,
      configuration.transport.conservative_phase.component_activity_tolerance);
  appendCanonicalReal(
      words, configuration.transport.conservative_phase.maximum_courant);
  appendCanonicalBool(
      words,
      configuration.transport.conservative_phase.enforce_courant_limit);
  appendCanonicalBool(
      words,
      configuration.transport.conservative_phase.require_constant_preservation);
  appendCanonicalReal(
      words,
      configuration.transport.conservative_phase.phase_integral_relative_tolerance);
  appendCanonicalBool(
      words, configuration.transport.conservative_phase.write_flux_artifacts);
  appendCanonicalSignExtended(
      words,
      configuration.transport.conservative_phase
          .flux_artifact_cadence_steps);
  appendCanonicalBool(
      words,
      configuration.transport.conservative_phase
          .track_nonprimary_components);
  appendCanonicalSignExtended(
      words,
      configuration.transport.conservative_phase.boundary_flux_policy);
  appendCanonicalWord(
      words,
      static_cast<std::uint64_t>(
          configuration.transport.conservative_phase.fixed_flux_regions.size()));
  for (const auto& region :
       configuration.transport.conservative_phase.fixed_flux_regions) {
    appendCanonicalString(words, region.name);
    appendCanonicalString(words, region.kind);
    for (const auto value : region.minimum) {
      appendCanonicalReal(words, value);
    }
    for (const auto value : region.maximum) {
      appendCanonicalReal(words, value);
    }
  }
  appendCanonicalReal(
      words,
      configuration.transport.conservative_phase
          .impermeable_normal_velocity_tolerance);
  appendCanonicalBool(
      words,
      configuration.transport.conservative_phase
          .pointwise_impermeable_velocity_tolerance_explicitly_requested);
  appendCanonicalBool(
      words, configuration.transport.conservative_phase.reconcile_geometry);
  appendCanonicalReal(
      words,
      configuration.transport.conservative_phase.geometry_measure_tolerance);
  appendCanonicalSignExtended(
      words,
      configuration.transport.conservative_phase
          .geometry_correction_max_iterations);
  appendCanonicalReal(
      words,
      configuration.transport.conservative_phase
          .maximum_geometry_displacement_fraction);

  appendCanonicalWord(
      words,
      static_cast<std::uint64_t>(
          configuration.open_boundaries.size()));
  for (const auto& boundary : configuration.open_boundaries) {
    appendCanonicalString(
        words, boundary.face_name);
    appendCanonicalBool(words, boundary.incoming);
    appendCanonicalFixedOptional(
        words, boundary.literal_incoming_value, Real{0.0});
  }

  appendCanonicalBool(
      words,
      configuration.transport.kinematic_reconciliation.enabled);
  if (const auto& handoff = configuration.transport.kinematic_reconciliation.component_handoff;
      handoff.enabled) {
    // Appended only when enabled so that existing schedules keep their words.
    appendCanonicalBool(words, true);
    appendCanonicalReal(words, handoff.maximum_measure_factor);
    appendCanonicalReal(words, handoff.maximum_diameter_factor);
    appendCanonicalReal(words, handoff.maximum_recipient_distance_factor);
  }
  appendCanonicalBool(
      words,
      configuration.transport.sign_definite_patch_bounds.enabled);
  if (configuration.transport.interface_preserving_redistancing.enabled) {
    // Appended only when enabled so that existing schedules keep their words.
    appendCanonicalBool(words, true);
  }
  appendMaintenanceScheduleActiveCutRequest(
      words, configuration.volume_cut_request);
  return supported;
}

void appendCanonicalLevelSetMaintenanceScheduleSection(
    std::vector<std::uint64_t>& words,
    const CanonicalLevelSetMaintenanceSchedule& schedule)
{
  // A distinct section tag and length make the enclosing commit-state
  // serialization unambiguous even when the request schema grows.
  appendCanonicalWord(
      words, 0x4c534d5343484544ull);
  appendCanonicalBool(words, schedule.supported);
  appendCanonicalWord(
      words,
      static_cast<std::uint64_t>(schedule.words.size()));
  words.insert(
      words.end(),
      schedule.words.begin(),
      schedule.words.end());
}

CanonicalLevelSetMaintenanceGeometryState
canonicalLevelSetMaintenanceGeometryState(
    const systems::FESystem* system,
    std::span<const LevelSetMaintenanceRequest> requests)
{
  CanonicalLevelSetMaintenanceGeometryState state;
  auto& words = state.words;
  appendCanonicalWord(words, 1u);
  appendCanonicalBool(
      words, system != nullptr);
  if (system == nullptr) {
    state.supported = false;
    return state;
  }

  const auto operator_revision =
      system->operatorRevisionSnapshot();
  appendCanonicalBool(words, operator_revision.valid);
  // Raw operator mesh event counters are partition-local: equally valid
  // partitions can process different numbers of local geometry, topology,
  // ownership, or numbering events.  The full authoritative snapshot
  // revisions serialized below carry the communicator-replicated mesh
  // geometry/topology/ownership/numbering identities instead.
  appendCanonicalWord(
      words, operator_revision.fe_layout.space);
  appendCanonicalWord(
      words, operator_revision.fe_layout.dof_layout);
  appendCanonicalWord(
      words, operator_revision.fe_layout.constraint_layout);
  appendCanonicalWord(
      words, operator_revision.fe_layout.block_layout);
  appendCanonicalWord(
      words, operator_revision.system_layout_key);
  appendCanonicalSignExtended(
      words, operator_revision.geometry_state);
  appendCanonicalSignExtended(
      words, operator_revision.geometry_use);

  const auto* context =
      system->cutIntegrationContext();
  appendCanonicalBool(words, context != nullptr);
  appendCanonicalWord(
      words, static_cast<std::uint64_t>(requests.size()));
  for (const auto& request : requests) {
    appendCanonicalBool(
        words, request.configuration->volume_cut_request.has_value());
    if (!request.configuration->volume_cut_request.has_value()) {
      continue;
    }

    const auto marker =
        resolvedActiveCutVolumeInterfaceMarker(
            *system, *request.configuration->volume_cut_request);
    appendCanonicalBool(words, marker.has_value());
    appendCanonicalSignExtended(
        words, marker.value_or(-1));
    if (!marker.has_value() || context == nullptr) {
      state.supported = false;
      appendCanonicalBool(words, false);
      appendCanonicalBool(words, false);
      appendCanonicalBool(words, false);
      continue;
    }

    const bool has_snapshot_binding =
        context->hasLevelSetGeometrySnapshotForMarker(*marker);
    appendCanonicalBool(
        words, has_snapshot_binding);
    const auto bound_snapshot_revision =
        has_snapshot_binding
            ? context->levelSetGeometrySnapshotRevisionForMarker(
                  *marker)
            : 0u;
    appendCanonicalWord(
        words, bound_snapshot_revision);

    const bool has_expected_source_revision =
        context->hasExpectedGeneratedSourceValueRevision(*marker);
    appendCanonicalBool(
        words, has_expected_source_revision);
    appendCanonicalWord(
        words,
        has_expected_source_revision
            ? context->expectedGeneratedSourceValueRevision(*marker)
            : 0u);

    const auto& snapshots =
        context->levelSetGeometrySnapshots();
    const auto found = std::find_if(
        snapshots.begin(), snapshots.end(),
        [&](const auto& snapshot) {
          return snapshot &&
                 snapshot->revision().interface_marker == *marker &&
                 snapshot->revision().snapshot_revision_key ==
                     bound_snapshot_revision;
        });
    const bool has_bound_snapshot =
        has_snapshot_binding && found != snapshots.end();
    appendCanonicalBool(
        words, has_bound_snapshot);
    if (has_bound_snapshot) {
      appendCanonicalLevelSetGeometryRevision(
          words, (*found)->revision());
    } else {
      state.supported = false;
    }
  }

  using GeometrySnapshot =
      svmp::FE::interfaces::LevelSetGeometrySnapshot;
  std::vector<const GeometrySnapshot*> ordered_snapshots;
  if (context != nullptr) {
    const auto& snapshots =
        context->levelSetGeometrySnapshots();
    ordered_snapshots.reserve(snapshots.size());
    for (const auto& snapshot : snapshots) {
      ordered_snapshots.push_back(snapshot.get());
    }
    std::sort(
        ordered_snapshots.begin(), ordered_snapshots.end(),
        [](const GeometrySnapshot* left,
           const GeometrySnapshot* right) {
          if (left == nullptr || right == nullptr) {
            return left == nullptr && right != nullptr;
          }
          const auto& lhs = left->revision();
          const auto& rhs = right->revision();
          return std::tuple{
                     lhs.interface_marker,
                     lhs.source_id,
                     lhs.domain_id,
                     std::bit_cast<std::uint64_t>(
                         static_cast<double>(lhs.isovalue)),
                     lhs.source_layout_revision,
                     lhs.source_value_revision,
                     lhs.snapshot_revision_key} <
                 std::tuple{
                     rhs.interface_marker,
                     rhs.source_id,
                     rhs.domain_id,
                     std::bit_cast<std::uint64_t>(
                         static_cast<double>(rhs.isovalue)),
                     rhs.source_layout_revision,
                     rhs.source_value_revision,
                     rhs.snapshot_revision_key};
        });
  }
  appendCanonicalWord(
      words,
      static_cast<std::uint64_t>(
          ordered_snapshots.size()));
  for (const auto* snapshot : ordered_snapshots) {
    appendCanonicalBool(
        words, snapshot != nullptr);
    if (snapshot == nullptr) {
      state.supported = false;
      continue;
    }
    appendCanonicalLevelSetGeometryRevision(
        words, snapshot->revision());
  }
  return state;
}

void appendCanonicalLevelSetMaintenanceGeometrySection(
    std::vector<std::uint64_t>& words,
    const CanonicalLevelSetMaintenanceGeometryState& geometry)
{
  appendCanonicalWord(
      words, 0x4c534d47454f4d31ull);
  appendCanonicalBool(words, geometry.supported);
  appendCanonicalWord(
      words,
      static_cast<std::uint64_t>(geometry.words.size()));
  words.insert(
      words.end(),
      geometry.words.begin(),
      geometry.words.end());
}

void requireCollectiveLevelSetMaintenanceRequestSchedule(
    const CanonicalLevelSetMaintenanceSchedule& schedule,
    const systems::CollectiveCommunicator& comm)
{
  const bool identical =
      collectiveLevelSetMaintenanceCanonicalWordsAgree(
          schedule.words, comm);
  if (!identical) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Ordered level-set maintenance "
        "request schedule differs across the FE communicator.");
  }
  if (!schedule.supported) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Maintenance request schedule "
        "preflight does not support an embedded velocity FunctionSpace; "
        "production requests must resolve velocity fields through the FE "
        "system.");
  }
}

std::uint64_t levelSetMaintenanceAlgebraicRevision(
    std::span<const Real> state) noexcept
{
  return systems::stateRevision(state);
}

std::uint64_t collectiveLevelSetMaintenanceAlgebraicRevision(
    std::span<const Real> state,
    const systems::CollectiveCommunicator& comm)
{
  return systems::collectiveStateRevision(
      state, comm, kMaintenanceAlgebraicRevisionDivergenceText);
}

} // namespace level_set
} // namespace FE
} // namespace svmp
