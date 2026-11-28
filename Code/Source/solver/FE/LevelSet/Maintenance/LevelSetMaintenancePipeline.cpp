/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/Maintenance/LevelSetMaintenancePipeline.h"

#include "Backends/Interfaces/GenericVector.h"
#include "Core/LogRecord.h"
#include "Core/RankLog.h"
#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"
#include "LevelSet/LevelSetGeometry.h"
#include "LevelSet/LevelSetInterfacePreservingRedistancing.h"
#include "LevelSet/LevelSetInterfacePreservingRedistancing3D.h"
#include "LevelSet/LevelSetKinematicReconciliation.h"
#include "LevelSet/LevelSetSignDefinitePatchBounds.h"
#include "LevelSet/LevelSetTransport.h"
#include "Systems/FESystem.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemState.h"
#include "TimeStepping/FieldRepairPublication.h"
#include "TimeStepping/TimeHistory.h"
#include "Core/EnvironmentNames.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if FE_HAS_MPI
#include <mpi.h>
#endif

namespace svmp {
namespace FE {
namespace level_set {

namespace {

// The moved bodies keep the names of the driver's communicator helpers.
// Each name forwards to the FE/Systems collective that the driver's helper
// of the same name calls, so every rank issues the same MPI calls in the
// same order as before the move.
using svmp::FE::systems::requireCollectivePhasePreparation;

svmp::FE::systems::CollectiveCommunicator activeFESystemCommunicator(
    const svmp::FE::systems::FESystem& system)
{
#if FE_HAS_MPI
  return svmp::FE::systems::CollectiveCommunicator(
      system.activeMpiCommunicator());
#else
  (void)system;
  return {};
#endif
}

bool globalAnyBool(
    bool local, const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveAnyTrue(local, comm);
}

double globalMinDouble(
    double local, const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveMinDouble(local, comm);
}

std::pair<std::uint64_t, std::uint64_t> globalMinMaxUint64(
    std::uint64_t local,
    const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveMinMaxUint64(local, comm);
}

double globalMaxAbsDifference(
    std::span<const svmp::FE::Real> left,
    std::span<const svmp::FE::Real> right,
    const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::collectiveMaxAbsDifference(left, right, comm);
}

std::vector<svmp::FE::Real> gatherFeOrderedSolution(
    svmp::FE::backends::GenericVector& solution,
    const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::captureFeOrderedVectorCollectively(
      solution, comm);
}

std::vector<svmp::FE::Real> capturePostacceptMaintenanceVectorCollectively(
    svmp::FE::backends::GenericVector& solution,
    const svmp::FE::systems::CollectiveCommunicator& comm)
{
  return svmp::FE::systems::captureFeOrderedVectorCollectively(
      solution, comm);
}

// Publication of maintained-field repairs:
// FE/TimeStepping/FieldRepairPublication.
using svmp::FE::timestepping::StagedPostacceptMaintenanceHistoryPublication;
using svmp::FE::timestepping::makeCommonRepresentationMaintainedFieldPublication;
using svmp::FE::timestepping::makeStagedPostacceptMaintenanceHistoryPublication;
using svmp::FE::timestepping::publishStagedPostacceptMaintenanceHistoryCollectively;
using svmp::FE::timestepping::stageMaintainedFieldPostAcceptPublication;

} // namespace

// Moved from Application/Core/ApplicationDriver.cpp with bodies, messages and
// collective order unchanged.

svmp::FE::level_set::LevelSetVolumeOptions levelSetVolumeOptionsForMaintenance(
    const LevelSetMaintenanceConfiguration& configuration)
{
  return volumeOptionsForCutMaintenance(
      configuration.volume_cut_request,
      configuration.transport.level_set.field_name,
      configuration.isovalue);
}

std::vector<svmp::FE::Real> levelSetTransportVelocityCoefficients(
    const svmp::FE::systems::FESystem& system,
    svmp::FE::FieldId velocity_field,
    std::span<const svmp::FE::Real> fe_solution)
{
  const auto count = static_cast<std::size_t>(
      system.fieldDofHandler(velocity_field).getNumDofs());
  const auto& record = system.fieldRecord(velocity_field);
  if (record.source_kind ==
      svmp::FE::systems::FieldSourceKind::PrescribedData) {
    const auto coefficients =
        system.prescribedFieldCoefficients(velocity_field);
    if (coefficients.size() != count) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set kinematic reconciliation "
          "found no complete coefficients for prescribed transport velocity '" +
          record.name + "'.");
    }
    return {coefficients.begin(), coefficients.end()};
  }
  const auto raw_offset = system.fieldDofOffset(velocity_field);
  if (!system.fieldParticipatesInUnknownVector(velocity_field) ||
      raw_offset < 0 ||
      static_cast<std::size_t>(raw_offset) > fe_solution.size() ||
      count > fe_solution.size() - static_cast<std::size_t>(raw_offset)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set kinematic reconciliation "
        "could not read transport velocity '" + record.name +
        "' from the solution vector.");
  }
  const auto begin =
      fe_solution.begin() + static_cast<std::ptrdiff_t>(raw_offset);
  return {begin, begin + static_cast<std::ptrdiff_t>(count)};
}

LevelSetKinematicBaseline makeLevelSetKinematicBaseline(
    const svmp::FE::systems::FESystem& system,
    const LevelSetMaintenanceConfiguration& configuration,
    std::span<const svmp::FE::Real> fe_solution,
    int step)
{
  const auto& transport = configuration.transport;
  const bool with_velocity = transport.kinematic_reconciliation.enabled;
  if (transport.conservative_phase.enabled ||
      (with_velocity &&
       (transport.velocity.source ==
            svmp::FE::level_set::LevelSetVelocitySource::ConstantVector ||
        transport.velocity.source ==
            svmp::FE::level_set::LevelSetVelocitySource::
                MaterialInterfacePhasePair))) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set kinematic reconciliation "
        "for field '" + transport.level_set.field_name +
        "' requires a nodal transport-velocity field and no conservative "
        "phase transport.");
  }
  LevelSetKinematicBaseline baseline;
  baseline.level_set_field =
      system.findFieldByName(transport.level_set.field_name);
  baseline.velocity_field =
      with_velocity ? system.findFieldByName(transport.velocity.field_name)
                    : svmp::FE::INVALID_FIELD_ID;
  if (baseline.level_set_field == svmp::FE::INVALID_FIELD_ID ||
      (with_velocity &&
       baseline.velocity_field == svmp::FE::INVALID_FIELD_ID)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set kinematic reconciliation "
        "could not find field '" + transport.level_set.field_name +
        "' or its transport velocity '" + transport.velocity.field_name +
        "'.");
  }
  const auto offset = static_cast<std::size_t>(
      system.fieldDofOffset(baseline.level_set_field));
  const auto count = static_cast<std::size_t>(
      system.fieldDofHandler(baseline.level_set_field).getNumDofs());
  if (offset > fe_solution.size() || count > fe_solution.size() - offset) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set kinematic reconciliation "
        "field slice exceeds the solution vector.");
  }
  const auto begin = fe_solution.begin() + static_cast<std::ptrdiff_t>(offset);
  baseline.level_set.assign(begin, begin + static_cast<std::ptrdiff_t>(count));
  if (with_velocity) {
    baseline.velocity = levelSetTransportVelocityCoefficients(
        system, baseline.velocity_field, fe_solution);
  }
  baseline.step = step;
  return baseline;
}

LevelSetRedistancingTrigger resolveLevelSetRedistancingTrigger()
{
  const char* text = environment::value("SVMP_REDISTANCING_TRIGGER_CELLS");
  if (text == nullptr || text[0] == '\0') {
    return LevelSetRedistancingTrigger{.interface_motion_cells = 1.0};
  }
  const double value = std::strtod(text, nullptr);
  if (!(value > 0.0) || !std::isfinite(value)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] SVMP_REDISTANCING_TRIGGER_CELLS must be positive.");
  }
  return LevelSetRedistancingTrigger{.interface_motion_cells = value};
}

namespace {

using RepresentationCheck = std::function<bool(MaintenanceSubstage, std::span<const Real>)>;

// Active-side level-set coefficients at the vertices whose DOFs small-cut
// aggregation pinned on a feature without a root, for the cut-volume marker
// of this field. Identical on every rank (collective).
std::vector<std::size_t> rootlessFeatureCoefficients(
    const systems::FESystem& system, const LevelSetMaintenanceConfiguration& configuration,
    FieldId field, std::span<const Real> level_set, Real isovalue)
{
  std::vector<std::size_t> local;
  std::exception_ptr failure;
  try {
    const auto marker = configuration.volume_cut_request
                            ? resolvedActiveCutVolumeInterfaceMarker(system, *configuration.volume_cut_request)
                            : std::nullopt;
    const auto* phi_map = system.fieldDofHandler(field).getEntityDofMap();
    if (marker && phi_map) {
      for (const auto& pins : system.rootlessIslandPins()) {
        if (pins.interface_marker != *marker) continue;
        const auto* map = system.fieldDofHandler(pins.field).getEntityDofMap();
        if (map == nullptr) continue;
        const auto offset = system.fieldDofOffset(pins.field);
        std::set<GlobalIndex> pinned;
        for (const auto& feature : pins.features) {
          for (const auto dof : feature.pinned_dofs) pinned.insert(dof - offset);
        }
        const bool negative_active = pins.active_side == geometry::CutIntegrationSide::Negative;
        for (GlobalIndex v = 0; v < map->numVertices(); ++v) {
          const auto dofs = map->getVertexDofs(v);
          if (std::none_of(dofs.begin(), dofs.end(), [&](GlobalIndex dof) { return pinned.contains(dof); })) {
            continue;
          }
          const auto phi = phi_map->getVertexDofs(v);
          if (phi.size() != 1u || phi.front() < 0 || static_cast<std::size_t>(phi.front()) >= level_set.size()) {
            continue;
          }
          const auto i = static_cast<std::size_t>(phi.front());
          const Real value = level_set[i] - isovalue;
          if (negative_active ? value < 0 : value > 0) local.push_back(i);
        }
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  const auto comm = activeFESystemCommunicator(system);
  requireCollectivePhasePreparation(failure, comm, "rootless_feature_coefficients");
  return systems::collectiveIndexUnion(std::move(local), level_set.size(), comm, "rootless feature coefficients");
}

// One physical correction for both the reversible gate and accepted publication.
LevelSetKinematicReconciliationResult solveKinematicCandidate(
    const systems::FESystem& system, const LevelSetMaintenanceConfiguration& configuration,
    FieldId field, int prospective_step, Real dt, std::span<const Real> fe_solution,
    std::span<const LevelSetKinematicBaseline> baselines, std::vector<Real>& reconciled)
{
  const auto baseline = std::find_if(baselines.begin(), baselines.end(),
      [field](const auto& candidate) { return candidate.level_set_field == field; });
  std::span<const Real> transported;
  std::vector<Real> velocity;
  LevelSetVolumeOptions volume_options;
  std::exception_ptr preparation_failure;
  try {
    if (!system.hasMeshAccess()) {
      throw std::runtime_error("Level-set kinematic reconciliation requires a mesh.");
    }
    if (field == INVALID_FIELD_ID || baseline == baselines.end() ||
        baseline->step != prospective_step - 1) {
      throw std::runtime_error("Level-set kinematic reconciliation for field '" +
          configuration.transport.level_set.field_name + "' has no accepted baseline from the previous step.");
    }
    const auto offset = static_cast<std::size_t>(system.fieldDofOffset(field));
    const auto count = static_cast<std::size_t>(system.fieldDofHandler(field).getNumDofs());
    if (offset > fe_solution.size() || count > fe_solution.size() - offset) {
      throw std::runtime_error("Level-set kinematic reconciliation field slice exceeds the solution vector.");
    }
    transported = fe_solution.subspan(offset, count);
    velocity = levelSetTransportVelocityCoefficients(system, baseline->velocity_field, fe_solution);
    volume_options = levelSetVolumeOptionsForMaintenance(configuration);
  } catch (...) {
    preparation_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(preparation_failure, activeFESystemCommunicator(system),
                                    "kinematic_candidate_inputs");
  // Under exact transport a node whose whole patch lies in one phase cannot
  // cross the isovalue. A Galerkin step can make it cross and create a
  // spurious interface, which the sign-definite patch bounds of the accepted
  // step then remove again (LevelSetSignDefinitePatchBounds.h). That
  // interface has no previous flux, and its crossing node may move only
  // halfway back, so its volume cannot be reconciled with the cut topology
  // kept. When the bounds apply, reconcile the candidate without it, so that
  // the gate, the reconciliation and the bounds agree on the endpoint.
  std::vector<Real> without_spurious_crossings;
  std::size_t spurious_crossings = 0u;
  const bool inflow = std::any_of(configuration.open_boundaries.begin(), configuration.open_boundaries.end(),
                                  [](const auto& open) { return open.inflow; });
  if (!inflow && shouldApplyLevelSetSignDefinitePatchBounds(configuration.transport.sign_definite_patch_bounds,
                                                            prospective_step)) {
    const LevelSetPatchBoundTransport bound_transport{
        .velocity_dofs = &system.fieldDofHandler(baseline->velocity_field),
        .previous_velocity = baseline->velocity.size() == velocity.size()
                                 ? std::span<const Real>(baseline->velocity)
                                 : std::span<const Real>(velocity),
        .transported_velocity = velocity,
        .dt = dt,
    };
    std::vector<Real> bounded;
    const auto bounds = boundLevelSetOnSignDefinitePatches(
        system.meshAccess(), system.fieldDofHandler(field), volume_options.isovalue, volume_options.tolerance,
        baseline->level_set, transported, bounded,
        configuration.transport.velocity.source == LevelSetVelocitySource::ConstantVector ? nullptr
                                                                                            : &bound_transport);
    if (bounds.success && bounds.sign_changes_prevented > 0u) {
      const auto side = [&](Real value) {
        const Real s = value - volume_options.isovalue;
        return s < -volume_options.tolerance ? -1 : (s > volume_options.tolerance ? 1 : 0);
      };
      without_spurious_crossings.assign(transported.begin(), transported.end());
      for (std::size_t i = 0; i < bounded.size(); ++i) {
        if (side(bounded[i]) != side(transported[i])) {
          without_spurious_crossings[i] = bounded[i];
          ++spurious_crossings;
        }
      }
      transported = without_spurious_crossings;
    }
  }
  const auto& handoff = configuration.transport.kinematic_reconciliation.component_handoff;
  std::vector<std::size_t> removable;
  if (handoff.enabled && handoff.remove_rootless_features) {
    removable = rootlessFeatureCoefficients(system, configuration, field, transported, volume_options.isovalue);
  }
  auto result = reconcileLevelSetWithKinematicFlux(system.meshAccess(), system.fieldDofHandler(field),
      system.fieldDofHandler(baseline->velocity_field), volume_options.isovalue, volume_options.tolerance,
      dt, baseline->level_set, transported, baseline->velocity, velocity, reconciled,
      system.fieldRecord(baseline->velocity_field).space.get(), handoff.enabled ? &handoff : nullptr, removable);
  result.spurious_crossings_removed = spurious_crossings;
  if (result.success && spurious_crossings > 0u) {
    result.applied = true;
  }
  return result;
}

// Stage 1, kinematic reconciliation of the transport step.
LevelSetKinematicReconciliationResult reconcileMaintainedLevelSetStep(
    const LevelSetMaintenanceHost& host,
    svmp::FE::timestepping::TimeHistory& history,
    const LevelSetMaintenanceRequest& request,
    svmp::FE::FieldId field,
    int completed_step,
    std::span<const LevelSetKinematicBaseline> kinematic_baselines,
    const LevelSetMaintenanceStageObserver& observe_stage,
    std::vector<svmp::FE::Real>& fe_solution,
    bool& changed,
    std::set<svmp::FE::FieldId>& modified_level_set_fields,
    std::vector<svmp::FE::LogRecord>& staged_commit_logs)
{
  const auto before_reconciliation = fe_solution;
  const auto offset = host.fe_system->fieldDofOffset(field);
  std::vector<Real> reconciled;
  const auto result = solveKinematicCandidate(*host.fe_system, *request.configuration, field,
      completed_step, history.dt(), fe_solution, kinematic_baselines, reconciled);
  if (!result.success) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set kinematic reconciliation "
        "failed for field '" +
        request.configuration->transport.level_set.field_name + "': " +
        result.diagnostic);
  }
  if (result.applied) {
    std::copy(reconciled.begin(), reconciled.end(),
              fe_solution.begin() + static_cast<std::ptrdiff_t>(offset));
    changed = true;
    modified_level_set_fields.insert(field);
    if (observe_stage) {
      observe_stage(
          MaintenanceSubstage::
              GeometryReconciliation,
          before_reconciliation,
          fe_solution);
    }
  }
  svmp::FE::LogRecord record("LevelSetMaintenancePipeline", "kinematic reconciliation");
  record.diagnostic("level_set_kinematic_reconciliation")
      .rootOnly()
      .quoted("field", request.configuration->transport.level_set.field_name)
      .value("step", completed_step)
      .value("dt", history.dt())
      .boolean("applied", result.applied)
      .boolean("converged", result.converged)
      .value("iterations", result.iterations)
      .value("previous_interface_cells", result.previous_interface_cells)
      .value("current_interface_cells", result.current_interface_cells)
      .value("corrected_dofs", result.corrected_dofs)
      .value("sign_preserving_redistributed_dofs", result.sign_preserving_redistributed_dofs)
      .value("sign_preserving_skipped_dofs", result.sign_preserving_skipped_dofs)
      .value("degeneracy_frozen_dofs", result.degeneracy_frozen_dofs)
      .value("wall_trace_dofs", result.wall_trace_dofs)
      .value("wall_trace_unresolved_dofs", result.wall_trace_unresolved_dofs)
      .value("wall_trace_limited_dofs", result.wall_trace_limited_dofs)
      .value("wall_trace_released_dofs", result.wall_trace_released_dofs)
      .value("previous_negative_volume", result.previous_negative_volume)
      .value("transported_negative_volume", result.transported_negative_volume)
      .value("reconciled_negative_volume", result.reconciled_negative_volume)
      .value("previous_interface_flux", result.previous_interface_flux)
      .value("transported_interface_flux", result.transported_interface_flux)
      .value("current_interface_flux", result.current_interface_flux)
      .value("kinematic_volume_change", result.kinematic_volume_change)
      .value("transported_volume_error", result.transported_volume_error)
      .value("reconciled_volume_error", result.reconciled_volume_error)
      .value("volume_balance_tolerance", result.volume_tolerance)
      .value("max_abs_correction", result.max_abs_correction);
  if (request.configuration->transport.sign_definite_patch_bounds.enabled) {
    record.value("spurious_crossings_removed", result.spurious_crossings_removed);
  }
  if (request.configuration->transport.kinematic_reconciliation.component_handoff.enabled) {
    record.value("removed_feature_dofs", result.removed_feature_dofs)
        .value("handed_off_components", result.handed_off_components)
        .value("handed_off_volume", result.handed_off_volume)
        .value("handed_off_absolute_volume", result.handed_off_absolute_volume);
  }
  record.quoted("status", result.diagnostic);
  staged_commit_logs.push_back(std::move(record));
  return result;
}

// Stage 2, sign-definite patch bounds.
void boundMaintainedLevelSetPatches(
    const LevelSetMaintenanceHost& host,
    double history_dt,
    const LevelSetMaintenanceRequest& request,
    svmp::FE::FieldId field,
    int completed_step,
    std::span<const LevelSetKinematicBaseline> kinematic_baselines,
    const RepresentationCheck& permits_representation,
    const LevelSetMaintenanceStageObserver& observe_stage,
    std::vector<svmp::FE::Real>& fe_solution,
    bool& changed,
    std::set<svmp::FE::FieldId>& modified_level_set_fields,
    std::vector<svmp::FE::LogRecord>& staged_commit_logs)
{
  // Restore the one-ring maximum principle of exact transport on nodes
  // whose patch lies in one phase.  It changes no cut cell, so it does
  // not interact with the reconciliation above, which only moves nodes
  // of cut cells.
  const auto baseline = std::find_if(
      kinematic_baselines.begin(),
      kinematic_baselines.end(),
      [field](const auto& candidate) {
        return candidate.level_set_field == field;
      });
  if (baseline == kinematic_baselines.end() ||
      baseline->step != completed_step - 1) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set sign-definite patch "
        "bounds for field '" +
        request.configuration->transport.level_set.field_name +
        "' have no accepted baseline from the previous step.");
  }
  // Where characteristics enter through an inflow boundary the value of
  // a boundary node comes from outside its patch.
  for (const auto& open : request.configuration->open_boundaries) {
    if (open.inflow) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set sign-definite patch "
          "bounds for field '" +
          request.configuration->transport.level_set.field_name +
          "' require impermeable or outflow boundaries; face '" +
          open.face_name + "' is a level-set inflow boundary.");
    }
  }
  const auto before_bounds = fe_solution;
  const auto offset =
      static_cast<std::size_t>(host.fe_system->fieldDofOffset(field));
  const auto count = static_cast<std::size_t>(
      host.fe_system->fieldDofHandler(field).getNumDofs());
  if (offset > fe_solution.size() || count > fe_solution.size() - offset) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set sign-definite patch "
        "bounds field slice exceeds the solution vector.");
  }
  const std::span<const svmp::FE::Real> candidate(
      fe_solution.data() + offset, count);
  const auto volume_options = levelSetVolumeOptionsForMaintenance(*request.configuration);
  // The bound holds only where the characteristic foot stays in the patch;
  // a nodal transport velocity of the step tells where.
  const auto velocity_field = host.fe_system->findFieldByName(
      request.configuration->transport.velocity.field_name);
  std::optional<svmp::FE::level_set::LevelSetPatchBoundTransport> transport;
  std::vector<svmp::FE::Real> transported_velocity;
  if (velocity_field != svmp::FE::INVALID_FIELD_ID &&
      request.configuration->transport.velocity.source !=
          svmp::FE::level_set::LevelSetVelocitySource::ConstantVector) {
    transported_velocity = levelSetTransportVelocityCoefficients(
        *host.fe_system, velocity_field, fe_solution);
    transport = svmp::FE::level_set::LevelSetPatchBoundTransport{
        .velocity_dofs = &host.fe_system->fieldDofHandler(velocity_field),
        .previous_velocity = baseline->velocity.size() == transported_velocity.size()
                                 ? std::span<const svmp::FE::Real>(baseline->velocity)
                                 : std::span<const svmp::FE::Real>(transported_velocity),
        .transported_velocity = transported_velocity,
        .dt = static_cast<svmp::FE::Real>(history_dt),
    };
  }
  std::vector<svmp::FE::Real> bounded;
  const auto result =
      svmp::FE::level_set::boundLevelSetOnSignDefinitePatches(
          host.fe_system->meshAccess(),
          host.fe_system->fieldDofHandler(field),
          volume_options.isovalue,
          volume_options.tolerance,
          baseline->level_set,
          candidate,
          bounded,
          transport ? &*transport : nullptr);
  if (!result.success) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set sign-definite patch "
        "bounds failed for field '" +
        request.configuration->transport.level_set.field_name + "': " +
        result.diagnostic);
  }
  if (result.applied) {
    // This declared bound is required. Failure to meet both the physical
    // balance and the bound rejects the enclosing maintenance transaction.
    (void)permits_representation(MaintenanceSubstage::Limiting, bounded);
    std::copy(bounded.begin(), bounded.end(),
              fe_solution.begin() + static_cast<std::ptrdiff_t>(offset));
    changed = true;
    modified_level_set_fields.insert(field);
    if (observe_stage) {
      observe_stage(
          MaintenanceSubstage::Limiting,
          before_bounds,
          fe_solution);
    }
  }
  svmp::FE::LogRecord record("LevelSetMaintenancePipeline", "sign-definite patch bounds");
  record.diagnostic("level_set_sign_definite_patch_bounds")
      .rootOnly()
      .quoted("field", request.configuration->transport.level_set.field_name)
      .value("step", completed_step)
      .boolean("applied", result.applied)
      .value("sign_definite_dofs", result.sign_definite_dofs)
      .value("bounded_dofs", result.bounded_dofs)
      .value("sign_changes_prevented", result.sign_changes_prevented)
      .value("max_abs_correction", result.max_abs_correction)
      .quoted("status", result.diagnostic);
  staged_commit_logs.push_back(std::move(record));
}

// Stage 3, interface-preserving redistancing when its trigger fires; it
// advances the request's trigger state.
void redistanceMaintainedLevelSet(
    const LevelSetMaintenanceHost& host,
    svmp::FE::timestepping::TimeHistory& history,
    LevelSetMaintenanceRequest& request,
    svmp::FE::FieldId field,
    int completed_step,
    const LevelSetMaintenanceStageObserver& observe_stage,
    std::vector<svmp::FE::Real>& fe_solution,
    bool& changed,
    std::set<svmp::FE::FieldId>& modified_level_set_fields,
    std::map<svmp::FE::FieldId, std::vector<svmp::FE::Real>>& representation_slopes,
    std::vector<svmp::FE::LogRecord>& staged_commit_logs)
{
  // Interface-preserving redistancing (opt-in): after the transport has
  // been reconciled and bounded, replace the level set by the signed
  // distance to its own zero polygon (polygon ends on the boundary are
  // continued by rays, which keeps the discrete contact angle), then
  // restore the lumped interface position node by node with the
  // kinematic reconciliation at zero velocity.  It runs after the patch
  // bounds because they clamp sign-definite nodes into the previous
  // (distorted) patch ranges and would undo the new values.
  const auto offset =
      static_cast<std::size_t>(host.fe_system->fieldDofOffset(field));
  const auto count = static_cast<std::size_t>(
      host.fe_system->fieldDofHandler(field).getNumDofs());
  if (offset > fe_solution.size() || count > fe_solution.size() - offset) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set interface-preserving "
        "redistancing field slice exceeds the solution vector.");
  }
  const auto velocity_field = host.fe_system->findFieldByName(
      request.configuration->transport.velocity.field_name);
  if (request.configuration->transport.velocity.source ==
          svmp::FE::level_set::LevelSetVelocitySource::ConstantVector ||
      velocity_field == svmp::FE::INVALID_FIELD_ID) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set interface-preserving "
        "redistancing for field '" +
        request.configuration->transport.level_set.field_name +
        "' requires a nodal transport-velocity field (its layout carries "
        "the zero-velocity interface restoration).");
  }
  const auto before_redistancing = fe_solution;
  const std::vector<svmp::FE::Real> input(
      fe_solution.begin() + static_cast<std::ptrdiff_t>(offset),
      fe_solution.begin() + static_cast<std::ptrdiff_t>(offset + count));
  const auto volume_options = levelSetVolumeOptionsForMaintenance(*request.configuration);
  const auto& mesh_access = host.fe_system->meshAccess();
  const auto& phi_dofs = host.fe_system->fieldDofHandler(field);
  // Displacement trigger: redistance once the interface may have moved
  // one cell since the last redistancing (accumulated max |w| dt over
  // the vertices of cut cells against the smallest cut-cell edge).  The
  // distortion that the redistancing removes builds up with interface
  // motion, so the call count does not depend on the time step, and an
  // interface at rest is left alone.  The one-cell threshold is fixed
  // for every case; SVMP_REDISTANCING_TRIGGER_CELLS changes it to test the
  // sensitivity (a run that sets it is not a reference run).
  const auto transport_velocity = levelSetTransportVelocityCoefficients(
      *host.fe_system, velocity_field, fe_solution);
  // Tetra4 meshes use the zero-surface variants (exact distance to the
  // P1 zero surface, continued across the boundary at the open edges);
  // Triangle3 meshes the zero-polygon ones.
  const bool three_dimensional = mesh_access.dimension() == 3;
  const auto motion =
      three_dimensional
          ? svmp::FE::level_set::levelSetInterfaceMotionScale3D(
                mesh_access, phi_dofs, host.fe_system->fieldDofHandler(velocity_field),
                volume_options.isovalue, input, transport_velocity,
                host.fe_system->fieldRecord(velocity_field).space.get())
          : svmp::FE::level_set::levelSetInterfaceMotionScale(
                mesh_access, phi_dofs, host.fe_system->fieldDofHandler(velocity_field),
                volume_options.isovalue, input, transport_velocity,
                host.fe_system->fieldRecord(velocity_field).space.get());
  if (!motion.success) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Level-set interface-preserving "
        "redistancing could not measure the interface motion of field '" +
        request.configuration->transport.level_set.field_name + "': " +
        motion.diagnostic);
  }
  static const double trigger_cells =
      resolveLevelSetRedistancingTrigger().interface_motion_cells;
  auto& accumulated = request.runtime.redistancing_accumulated_displacement;
  accumulated += motion.max_speed * static_cast<svmp::FE::Real>(history.dt());
  const svmp::FE::Real threshold =
      static_cast<svmp::FE::Real>(trigger_cells) * motion.min_edge;
  const bool trigger_fired = motion.min_edge > svmp::FE::Real{0.0} &&
                             accumulated >= threshold;
  if (trigger_fired) {
    std::vector<svmp::FE::Real> redistanced;
    const auto redistance =
        three_dimensional
            ? svmp::FE::level_set::redistanceLevelSetToZeroSurface(
                  mesh_access, phi_dofs, volume_options.isovalue, input,
                  redistanced)
            : svmp::FE::level_set::redistanceLevelSetToZeroPolygon(
                  mesh_access, phi_dofs, volume_options.isovalue, input,
                  redistanced);
    if (!redistance.success) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set interface-preserving "
          "redistancing failed for field '" +
          request.configuration->transport.level_set.field_name + "': " +
          redistance.diagnostic);
    }
    const auto change_raw =
        three_dimensional
            ? svmp::FE::level_set::measureLevelSetZeroSurfaceChange(
                  mesh_access, phi_dofs, volume_options.isovalue, input,
                  redistanced)
            : svmp::FE::level_set::measureLevelSetZeroPolygonChange(
                  mesh_access, phi_dofs, volume_options.isovalue, input,
                  redistanced);
    std::vector<svmp::FE::Real> restored = redistanced;
    svmp::FE::level_set::LevelSetKinematicReconciliationResult restoration{};
    std::size_t restoration_passes = 0u;
    std::size_t reverted_dofs = 0u;
    bool restoration_failed = false;
    if (redistance.applied) {
      auto zero_velocity = levelSetTransportVelocityCoefficients(
          *host.fe_system, velocity_field, fe_solution);
      std::fill(zero_velocity.begin(), zero_velocity.end(),
                svmp::FE::Real{0.0});
      // A DOF that the restoration must freeze (its correction would change
      // the degeneracy class of a cut) would keep an uncorrected share of
      // the interface motion.  Such DOFs keep their input value instead and
      // the restoration is repeated; every pass reverts at least one more
      // DOF, so the loop ends.
      for (;;) {
        ++restoration_passes;
        restoration = svmp::FE::level_set::reconcileLevelSetWithKinematicFlux(
            mesh_access,
            phi_dofs,
            host.fe_system->fieldDofHandler(velocity_field),
            volume_options.isovalue,
            volume_options.tolerance,
            static_cast<svmp::FE::Real>(history.dt()),
            input,
            redistanced,
            zero_velocity,
            zero_velocity,
            restored, host.fe_system->fieldRecord(velocity_field).space.get());
        bool reverted = false;
        // Revert the whole cells around a frozen DOF: their other DOFs
        // would otherwise keep raw redistanced values whose interface
        // motion the restoration can no longer take back.
        const auto revert_set =
            restoration.degeneracy_frozen_dof_indices.empty()
                ? std::vector<std::size_t>{}
                : three_dimensional
                      ? svmp::FE::level_set::levelSetDofCellClosure3D(
                            mesh_access, phi_dofs,
                            restoration.degeneracy_frozen_dof_indices)
                      : svmp::FE::level_set::levelSetDofCellClosure(
                            mesh_access, phi_dofs,
                            restoration.degeneracy_frozen_dof_indices);
        for (const auto i : revert_set) {
          if (i < redistanced.size() && redistanced[i] != input[i]) {
            redistanced[i] = input[i];
            ++reverted_dofs;
            reverted = true;
          }
        }
        if (!reverted) {
          // A restoration that cannot close leaves the accepted field as it
          // is, like a candidate that fails its own tolerances below.
          restoration_failed = !restoration.success;
          if (restoration_failed) {
            restored = input;
          }
          break;
        }
      }
    }
    const auto change =
        three_dimensional
            ? svmp::FE::level_set::measureLevelSetZeroSurfaceChange(
                  mesh_access, phi_dofs, volume_options.isovalue, input, restored)
            : svmp::FE::level_set::measureLevelSetZeroPolygonChange(
                  mesh_access, phi_dofs, volume_options.isovalue, input, restored);
    const auto volume_before = svmp::FE::level_set::computeLevelSetCutCellVolume(
        mesh_access, phi_dofs, volume_options, input);
    const auto volume_after = svmp::FE::level_set::computeLevelSetCutCellVolume(
        mesh_access, phi_dofs, volume_options, restored);
    if (!change.success || !change_raw.success || !volume_before.success ||
        !volume_after.success) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set interface-preserving "
          "redistancing could not measure its interface change for field '" +
          request.configuration->transport.level_set.field_name + "': " +
          change.diagnostic + " " + change_raw.diagnostic);
    }
    // A change of representation is judged by its own tolerances: the
    // restored volume equals the input volume within the restoration's
    // tolerance, and no crossing or contact point ends farther from the input
    // interface than the raw redistancing put it.  The physical flux of the
    // accepted step is not a test of it: any moved crossing changes that flux.
    const bool representation_changed = redistance.applied && restored != input;
    const bool keeps_volume =
        std::abs(volume_after.negative_volume - volume_before.negative_volume) <=
        restoration.volume_tolerance;
    const bool keeps_interface =
        change.max_crossing_shift <= change_raw.max_crossing_shift &&
        change.max_open_end_shift <= change_raw.max_open_end_shift;
    bool applied = representation_changed && keeps_volume && keeps_interface;
    std::optional<std::string> geometry_rejection;
    if (applied) {
      auto field_begin = fe_solution.begin() + static_cast<std::ptrdiff_t>(offset);
      std::copy(restored.begin(), restored.end(), field_begin);
      if (observe_stage) {
        try {
          observe_stage(MaintenanceSubstage::Reinitialization,
                        before_redistancing, fe_solution);
        } catch (const RedistancingGeometryRejected& rejection) {
          // The observer restored the certified preceding geometry and did
          // not record work for the declined representation.
          std::copy(input.begin(), input.end(), field_begin);
          geometry_rejection = rejection.what();
          applied = false;
        }
      }
      if (applied) {
        representation_slopes[field] = svmp::FE::level_set::levelSetRepresentationSlope(
            mesh_access, phi_dofs, input, restored);
        changed = true;
        modified_level_set_fields.insert(field);
      }
    }
    svmp::FE::LogRecord record("LevelSetMaintenancePipeline", "interface-preserving redistancing");
    record.diagnostic("level_set_interface_preserving_redistancing")
        .rootOnly()
        .quoted("field", request.configuration->transport.level_set.field_name)
        .value("step", completed_step)
        .boolean("applied", applied)
        .boolean("volume_kept", keeps_volume)
        .boolean("interface_kept", keeps_interface)
        .value("restoration_volume_tolerance", restoration.volume_tolerance)
        .value("segments", redistance.interface_segments)
        .value("open_ends", redistance.open_ends)
        .value("redistanced_dofs", redistance.redistanced_dofs)
        .value("max_abs_change", redistance.max_abs_change)
        .value("raw_max_crossing_shift", change_raw.max_crossing_shift)
        .value("raw_max_open_end_shift", change_raw.max_open_end_shift)
        .boolean("restoration_failed", restoration_failed)
        .boolean("restoration_converged", restoration.converged)
        .value("restoration_iterations", restoration.iterations)
        .value("restoration_corrected_dofs", restoration.corrected_dofs)
        .value("restoration_frozen_dofs", restoration.degeneracy_frozen_dofs)
        .value("restoration_skipped_dofs", restoration.sign_preserving_skipped_dofs)
        .value("restoration_passes", restoration_passes)
        .value("reverted_dofs", reverted_dofs)
        .value("max_crossing_shift", change.max_crossing_shift)
        .value("max_open_end_shift", change.max_open_end_shift)
        .value("cells_with_changed_cut", change.cells_with_changed_cut)
        .value("open_ends_before", change.open_ends_first)
        .value("open_ends_after", change.open_ends_second)
        .value("negative_volume_before", volume_before.negative_volume)
        .value("negative_volume_after", volume_after.negative_volume)
        .value("trigger_call", request.runtime.redistancing_calls +
                               request.runtime.redistancing_skips + 1)
        .value("accumulated_displacement_over_h", accumulated / motion.min_edge)
        .value("trigger_cells", trigger_cells)
        .value("time", history.time())
        .quoted("status", redistance.diagnostic)
        .quoted("restoration_status", restoration.diagnostic);
    if (geometry_rejection) {
      record.boolean("geometry_admissible", false).quoted("geometry_rejection", *geometry_rejection);
    }
    staged_commit_logs.push_back(std::move(record));
    if ((representation_changed && !applied) || restoration_failed) {
      ++request.runtime.redistancing_skips;
      if (restoration_failed) {
        ++request.runtime.redistancing_restoration_failures;
      }
      return;  // keep the accumulated motion for the next try
    }
    accumulated = svmp::FE::Real{0.0};
    ++request.runtime.redistancing_calls;
  }
}

// Stage 4, publication: one common delta of every maintained field on
// every stored state of the accepted history.
void publishMaintainedLevelSetChanges(
    const LevelSetMaintenanceHost& host,
    svmp::FE::timestepping::TimeHistory& history,
    const std::vector<svmp::FE::Real>& fe_solution,
    const std::vector<svmp::FE::Real>& accepted_solution_before_maintenance,
    const std::set<svmp::FE::FieldId>& modified_level_set_fields,
    const std::map<svmp::FE::FieldId, std::vector<svmp::FE::Real>>& representation_slopes,
    std::vector<svmp::FE::LogRecord>& staged_commit_logs,
    bool* rate_publication_started)
{
  // Publish each maintained field through one explicit field mapping: a
  // common delta on every stored state.  An additive correction keeps the
  // increments and the rate.  A redistanced field changes representation,
  // phi -> psi(phi): its increments and its rate are scaled by psi'(phi), so
  // the next stage continues the same motion in the new representation.
  const auto comm = activeFESystemCommunicator(*host.fe_system);
  std::optional<StagedPostacceptMaintenanceHistoryPublication>
      staged_history_publication;
  std::size_t synchronized_dofs = 0u;
  const auto local_history_depth = history.historyDepth();
  if (globalAnyBool(local_history_depth <= 0, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Postaccept maintenance publication "
        "requires a positive history depth on every FE communicator rank.");
  }
  const auto [minimum_history_depth, maximum_history_depth] =
      globalMinMaxUint64(
          static_cast<std::uint64_t>(local_history_depth), comm);
  if (minimum_history_depth != maximum_history_depth) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Postaccept maintenance history "
        "depth differs across the FE communicator.");
  }
  std::vector<svmp::FE::backends::GenericVector*> publication_targets;
  std::vector<std::vector<svmp::FE::Real>> synchronized_history;
  std::exception_ptr local_staging_failure;
  try {
    publication_targets.resize(
        static_cast<std::size_t>(local_history_depth) + 1u);
    publication_targets.front() = &history.u();
    synchronized_history.resize(
        static_cast<std::size_t>(local_history_depth));
    for (int k = 1; k <= local_history_depth; ++k) {
      publication_targets[static_cast<std::size_t>(k)] =
          &history.uPrevK(k);
    }
  } catch (...) {
    local_staging_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_staging_failure,
      comm,
      "postaccept_maintenance_history_capture_schedule");

  std::vector<svmp::FE::Real> current_solution =
      capturePostacceptMaintenanceVectorCollectively(
          *publication_targets.front(), comm);
  for (int k = 1; k <= local_history_depth; ++k) {
    auto captured = capturePostacceptMaintenanceVectorCollectively(
        *publication_targets[static_cast<std::size_t>(k)], comm);
    synchronized_history[static_cast<std::size_t>(k - 1)].swap(captured);
  }
  const bool transforms_rate = !representation_slopes.empty() && history.hasUDotState();
  std::optional<std::vector<svmp::FE::Real>> current_rate;
  if (transforms_rate) {
    current_rate = capturePostacceptMaintenanceVectorCollectively(history.uDot(), comm);
  }

  local_staging_failure = nullptr;
  try {
    staged_history_publication.emplace(
        makeStagedPostacceptMaintenanceHistoryPublication(
            std::move(current_solution),
            std::move(synchronized_history),
            std::move(current_rate)));

    for (const auto field : modified_level_set_fields) {
      const auto raw_offset = host.fe_system->fieldDofOffset(field);
      const auto raw_count =
          host.fe_system->fieldDofHandler(field).getNumDofs();
      if (raw_offset < 0 || raw_count <= 0) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Level-set maintenance found an "
            "invalid maintained-field history layout.");
      }
      const auto offset = static_cast<std::size_t>(raw_offset);
      const auto count = static_cast<std::size_t>(raw_count);
      if (offset > fe_solution.size() ||
          count > fe_solution.size() - offset ||
          accepted_solution_before_maintenance.size() !=
              fe_solution.size()) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Level-set maintenance field "
            "slice exceeds the FE history vector.");
      }
      std::vector<svmp::FE::Real> representation_delta(count);
      for (std::size_t i = 0u; i < count; ++i) {
        const auto index = offset + i;
        representation_delta[i] =
            fe_solution[index] -
            accepted_solution_before_maintenance[index];
      }
      const auto slope = representation_slopes.find(field);
      if (slope != representation_slopes.end() && slope->second.size() != count) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Level-set maintenance found a "
            "representation slope outside the maintained field slice.");
      }
      stageMaintainedFieldPostAcceptPublication(
          makeCommonRepresentationMaintainedFieldPublication(
              field, offset, representation_delta,
              slope == representation_slopes.end()
                  ? std::nullopt
                  : std::optional<std::span<const svmp::FE::Real>>(slope->second)),
          *staged_history_publication);
      synchronized_dofs += count;
    }
  } catch (...) {
    local_staging_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_staging_failure,
      comm,
      "postaccept_maintenance_history_publication_staging");
  if (!staged_history_publication.has_value()) {
    throw std::logic_error(
        "[svMultiPhysics::Application] Postaccept maintenance history "
        "publication staging remained unavailable after collective "
        "preparation.");
  }
  const auto current_previous_delta = globalMaxAbsDifference(
      std::span<const svmp::FE::Real>(
          staged_history_publication->current.data(),
          staged_history_publication->current.size()),
      std::span<const svmp::FE::Real>(
          staged_history_publication->history.front().data(),
          staged_history_publication->history.front().size()),
      comm);
  svmp::FE::LogRecord record("LevelSetMaintenancePipeline", "synchronized");
  record.diagnostic("level_set_maintenance_synchronization")
      .rootOnly()
      .value("step", history.stepIndex())
      .text("representation_delta", "all_history_levels")
      .text("temporal_increments",
            representation_slopes.empty() ? "preserved" : "scaled_with_representation")
      .text("rate_state",
            transforms_rate ? "scaled_with_representation" : "unchanged_consistently")
      .integer("rate_synchronized_fields",
               transforms_rate ? static_cast<long long>(representation_slopes.size()) : 0)
      .value("synchronized_fields", modified_level_set_fields.size())
      .value("synchronized_dofs", synchronized_dofs)
      .value("current_previous_max_abs_delta", current_previous_delta)
      .value("history_depth", history.historyDepth());
  staged_commit_logs.push_back(std::move(record));

  // Every size, field-slice, collective, and diagnostic invariant has now
  // passed.  Publish the staged coefficient arrays only after those checks
  // so a rejected candidate leaves every accepted history vector untouched.
  publishStagedPostacceptMaintenanceHistoryCollectively(
      history,
      *staged_history_publication,
      comm,
      rate_publication_started);
  // Unless a representation change staged uDot, uDot and uDDot retain both
  // their values and their backend content revisions.
}

} // namespace

std::optional<std::string> levelSetKinematicCandidateRejection(
    const systems::FESystem& system, const LevelSetMaintenanceConfiguration& configuration,
    int prospective_step, Real dt, std::span<const Real> fe_solution,
    std::span<const LevelSetKinematicBaseline> baselines)
{
  const auto field = system.findFieldByName(configuration.transport.level_set.field_name);
  std::vector<Real> reconciled;
  const auto result = solveKinematicCandidate(system, configuration, field, prospective_step,
                                              dt, fe_solution, baselines, reconciled);
  if (result.success) {
    return std::nullopt;
  }
  if (result.retryable_failure) {
    return result.diagnostic;
  }
  throw std::runtime_error("Level-set kinematic reconciliation failed for field '" +
                           configuration.transport.level_set.field_name + "': " + result.diagnostic);
}

bool applyLevelSetMaintenance(
    const LevelSetMaintenanceHost& host,
    svmp::FE::timestepping::TimeHistory& history,
    std::vector<LevelSetMaintenanceRequest>& requests,
    const LevelSetMaintenanceCandidateValidator& validate_candidate,
    const LevelSetMaintenanceStageObserver& observe_stage,
    std::vector<svmp::FE::LogRecord>* deferred_commit_logs,
    bool* rate_publication_started,
    std::span<const LevelSetKinematicBaseline> kinematic_baselines)
{
  if (rate_publication_started != nullptr) {
    *rate_publication_started = false;
  }
  if (!host.fe_system || requests.empty()) {
    return false;
  }

  // Treat maintenance across every configured level-set field as one
  // transaction.  A later request can fail after an earlier correction has
  // been computed, but no accounting/target state may advance unless every
  // request succeeds and the common FE history update is complete.
  auto staged_requests = requests;
  std::vector<svmp::FE::LogRecord> staged_commit_logs;
  std::map<svmp::FE::FieldId, std::vector<svmp::FE::Real>> representation_slopes;
  bool changed = false;
  const auto comm = activeFESystemCommunicator(*host.fe_system);
  auto fe_solution = gatherFeOrderedSolution(history.u(), comm);
  const auto accepted_solution_before_maintenance = fe_solution;
  std::set<svmp::FE::FieldId> modified_level_set_fields;
  for (auto& request : staged_requests) {
    // Conservative requests are maintained inside their prospective step
    // transaction.  Maintaining them again here after acceptance would expose
    // an intermediate geometry and apply a second representation change
    // outside the phase-mass reconciliation contract.
    if (request.configuration->transport.conservative_phase.enabled) {
      continue;
    }
    const int completed_step = history.stepIndex();
    const bool do_kinematic =
        svmp::FE::level_set::shouldApplyLevelSetKinematicReconciliation(
            request.configuration->transport.kinematic_reconciliation,
            completed_step);
    const bool do_patch_bounds =
        svmp::FE::level_set::shouldApplyLevelSetSignDefinitePatchBounds(
            request.configuration->transport.sign_definite_patch_bounds,
            completed_step);
    const bool do_redistancing =
        svmp::FE::level_set::shouldApplyLevelSetInterfacePreservingRedistancing(
            request.configuration->transport.interface_preserving_redistancing,
            completed_step);
    if (!do_kinematic && !do_patch_bounds && !do_redistancing) {
      continue;
    }

    const auto field =
        host.fe_system->findFieldByName(request.configuration->transport.level_set.field_name);
    if (globalMinDouble(
            field != svmp::FE::INVALID_FIELD_ID ? 1.0 : 0.0,
            activeFESystemCommunicator(*host.fe_system)) != 1.0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Level-set maintenance could not find field '" +
          request.configuration->transport.level_set.field_name + "'.");
    }

    std::optional<LevelSetKinematicReconciliationResult> transport;
    if (do_kinematic) {
      transport = reconcileMaintainedLevelSetStep(
          host, history, request, field, completed_step, kinematic_baselines,
          observe_stage, fe_solution, changed, modified_level_set_fields,
          staged_commit_logs);
    }

    if (!do_patch_bounds && !do_redistancing) {
      continue;
    }
    // The required patch bounds must keep the physical kinematic balance of
    // the accepted step.
    const RepresentationCheck permits_representation =
        [&](MaintenanceSubstage, std::span<const Real> candidate) {
          if (!transport) {
            return true;
          }
          const auto& system = *host.fe_system;
          const auto velocity_field = system.findFieldByName(request.configuration->transport.velocity.field_name);
          const auto velocity = levelSetTransportVelocityCoefficients(system, velocity_field, fe_solution);
          const auto options = levelSetVolumeOptionsForMaintenance(*request.configuration);
          const auto measured = measureLevelSetKinematicEndpoint(
              system.meshAccess(), system.fieldDofHandler(field), system.fieldDofHandler(velocity_field),
              *system.fieldRecord(velocity_field).space, options.isovalue, options.tolerance, candidate, velocity);
          if (!measured.success) {
            throw std::runtime_error("Cannot measure the physical kinematic endpoint after maintenance: " +
                                     measured.diagnostic);
          }
          const auto target = Real{0.5} * history.dt() * (transport->previous_interface_flux + measured.interface_flux);
          const auto defect = (measured.negative_volume - transport->previous_negative_volume) - target;
          const bool accepted = std::abs(defect) <= transport->volume_tolerance;
          if (!accepted) {
            std::ostringstream message;
            message.precision(std::numeric_limits<Real>::max_digits10);
            message << "Required level-set patch bounds violate the physical kinematic balance of '"
                    << request.configuration->transport.level_set.field_name << "', sharp volume defect="
                    << defect << ", tolerance=" << transport->volume_tolerance;
            throw std::runtime_error(message.str());
          }
          LogRecord record("LevelSetMaintenancePipeline", "representation kinematic balance");
          record.diagnostic("level_set_representation_kinematic_balance").rootOnly()
              .quoted("field", request.configuration->transport.level_set.field_name)
              .value("step", completed_step).text("stage", "patch_bounds")
              .boolean("accepted", accepted).value("negative_volume", measured.negative_volume)
              .value("interface_flux", measured.interface_flux).value("kinematic_volume_change", target)
              .value("volume_error", defect).value("volume_balance_tolerance", transport->volume_tolerance);
          staged_commit_logs.push_back(std::move(record));
          return accepted;
        };

    if (do_patch_bounds) {
      boundMaintainedLevelSetPatches(
          host, history.dt(), request, field, completed_step, kinematic_baselines,
          permits_representation, observe_stage, fe_solution, changed, modified_level_set_fields,
          staged_commit_logs);
    }

    if (do_redistancing) {
      redistanceMaintainedLevelSet(
          host, history, request, field, completed_step, observe_stage,
          fe_solution, changed, modified_level_set_fields, representation_slopes,
          staged_commit_logs);
    }
  }

  if (changed && validate_candidate) {
    validate_candidate(fe_solution);
  }

  if (changed) {
    publishMaintainedLevelSetChanges(
        host,
        history,
        fe_solution,
        accepted_solution_before_maintenance,
        modified_level_set_fields,
        representation_slopes,
        staged_commit_logs,
        rate_publication_started);
  }
  requests = std::move(staged_requests);
  if (deferred_commit_logs != nullptr) {
    *deferred_commit_logs = std::move(staged_commit_logs);
  } else {
    svmp::FE::logRecords(staged_commit_logs);
  }
  return changed;
}

} // namespace level_set
} // namespace FE
} // namespace svmp
