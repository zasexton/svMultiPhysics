/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Physics/Formulations/NavierStokes/FreeSurface/SnapshotFunctionals.h"

#include "Physics/Formulations/NavierStokes/FreeSurface/ContactLineStageObservables.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"
#include "FE/LevelSet/Maintenance/LevelSetWallAwareMaintenance.h"
#include <map>
#include <set>

#include "FE/Assembly/CutIntegrationContext.h"
#include "FE/Interfaces/LevelSetGeometrySnapshot.h"
#include "FE/Interfaces/SnapshotFieldEvaluator.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/FunctionalFormEvaluator.h"
#include "FE/Systems/FunctionalForms.h"
#include "FE/Systems/SnapshotFieldAccess.h"
#include "FE/TimeStepping/StepIntegration.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace svmp::Physics::formulations::navier_stokes::free_surface {

using namespace svmp::FE;
using namespace svmp::FE::interfaces;


namespace {

using svmp::FE::systems::collectiveAnyTrue;
using svmp::FE::systems::collectiveMaxDouble;
using svmp::FE::systems::collectiveMinDouble;
using svmp::FE::systems::collectiveMinMaxUint64;
using svmp::FE::systems::requireCollectivePhasePreparation;
using svmp::FE::systems::snapshotFieldAccess;

/**
 * The wall-slip dissipation of each wall of an accepted contact stage as the
 * declared wall functional "wall.<b>.wall_slip_dissipation" of its interface
 * (D49 E3, contact-line switch), evaluated at the stage solution on the
 * stage's snapshot with the exact reduction; the totals stay sums of the
 * walls.  The line friction stays pointwise until a deck with a nonzero
 * friction calibrates its form.  Without a declared wall-slip functional the
 * stage keeps its pointwise values.  Collective.
 */
void applyDeclaredStageWallSlipDissipation(
    const svmp::FE::systems::FESystem& system,
    const svmp::FE::level_set::FunctionalGroupDeclaration& declaration,
    const LevelSetGeometrySnapshot& snapshot,
    std::span<const svmp::FE::Real> stage_solution,
    const svmp::FE::systems::OperatorStageMeasurementMetadata& stage_level,
    FreeSurfaceDynamicContactState& state,
    std::vector<std::pair<std::string, svmp::FE::Real>>& declared_functional_masses,
    svmp::FE::Real step_length,
    const svmp::FE::systems::CollectiveCommunicator& comm)
{
  std::vector<int> walls;
  walls.reserve(state.walls.size());
  for (const auto& wall : state.walls) {
    walls.push_back(wall.boundary_marker);
  }
  constexpr std::string_view kWallSlip = "wall_slip_dissipation";
  const auto declared = FE::systems::declaredBoundaryFunctionalForms(
      system, declaration.prefix, snapshot, walls, declaration.active_side,
      std::span<const std::string_view>(&kWallSlip, 1u));
  std::vector<svmp::FE::forms::FormExpr> forms;
  forms.reserve(declared.size());
  for (const auto& entry : declared) {
    forms.push_back(entry.form);
  }
  const auto values = svmp::FE::systems::evaluateFunctionalFormsAtLevel(
      system, forms, stage_solution, stage_level, step_length, comm,
      "[svMultiPhysics::Application] The declared contact-stage wall functionals of interface " +
          std::to_string(declaration.interface.interface_marker) +
          " differ across the FE communicator.");
  if (declared.empty()) {
    return;
  }
  for (std::size_t k = 0; k < declared.size(); ++k) {
    for (auto& wall : state.walls) {
      if (wall.boundary_marker == declared[k].boundary) {
        wall.wall_slip_dissipation = values[k].value;
      }
    }
    declared_functional_masses.emplace_back(declared[k].name,
                                            values[k].absolute_mass);
  }
  // As finalizeFreeSurfaceDynamicContactState forms them.
  state.wall_slip_dissipation = svmp::FE::Real{0.0};
  for (const auto& wall : state.walls) {
    state.wall_slip_dissipation += wall.wall_slip_dissipation;
  }
  state.total_dissipation =
      state.line_friction_dissipation + state.wall_slip_dissipation;
}

/// The census value of a contact motion (FE::interfaces::SignCensus).
std::uint64_t contactMotionCensus(FreeSurfaceContactMotion motion) noexcept
{
  switch (motion) {
  case FreeSurfaceContactMotion::Absent:
    break;
  case FreeSurfaceContactMotion::Stationary:
    return static_cast<std::uint64_t>(SignCensus::Zero);
  case FreeSurfaceContactMotion::Advancing:
    return static_cast<std::uint64_t>(SignCensus::Positive);
  case FreeSurfaceContactMotion::Receding:
    return static_cast<std::uint64_t>(SignCensus::Negative);
  case FreeSurfaceContactMotion::Mixed:
    return static_cast<std::uint64_t>(SignCensus::Mixed);
  }
  return static_cast<std::uint64_t>(SignCensus::Absent);
}

} // namespace

/// The accepted contact stage of @p provenance and @p state as the contact-stage
/// catalogue's rows: its totals and one row per wall, each value entered under its
/// channel name and converted once (FE::systems::rowFromValues).
svmp::FE::level_set::AcceptedInterfaceStage acceptedContactStageOf(
    const svmp::FE::systems::AcceptedStageProvenance& provenance,
    const FreeSurfaceDynamicContactState& state,
    std::vector<std::pair<std::string, svmp::FE::Real>> declared_functional_masses)
{
  const auto& catalogue = *post::freeSurfaceContactStageCatalogue();
  svmp::FE::level_set::AcceptedInterfaceStage stage;
  static_cast<svmp::FE::systems::AcceptedStageProvenance&>(stage) = provenance;
  svmp::FE::RecordValues table;
  svmp::FE::systems::setRowValues(
      table, catalogue, std::vector<svmp::FE::RecordValue>(svmp::FE::systems::catalogueRowSize(catalogue)));
  table.set("contact_stage_measure", state.owned_contact_measure)
      .set("contact_stage_wetted_wall_measure", state.owned_wetted_wall_measure)
      .set("contact_stage_line_friction_dissipation", state.line_friction_dissipation)
      .set("contact_stage_wall_slip_dissipation", state.wall_slip_dissipation)
      .set("contact_stage_total_dissipation", state.total_dissipation);
  stage.values = svmp::FE::systems::rowFromValues<svmp::FE::RecordValue>(catalogue, table);
  for (const auto& wall : state.walls) {
    svmp::FE::RecordValues row;
    svmp::FE::systems::setRowValues(
        row, catalogue,
        std::vector<svmp::FE::RecordValue>(svmp::FE::systems::catalogueRowSize(catalogue, true)), {}, "");
    row.set("contact_qpoints", wall.owned_quadrature_point_count)
        .set("contact_advancing_qpoints", wall.owned_advancing_point_count)
        .set("contact_receding_qpoints", wall.owned_receding_point_count)
        .set("contact_stationary_qpoints", wall.owned_stationary_point_count)
        .set("contact_measure", wall.owned_contact_measure)
        .set("contact_dynamic_angle_integral", wall.dynamic_angle_integral)
        .set("contact_dynamic_cosine_integral", wall.dynamic_cosine_integral)
        .set("contact_speed_integral", wall.contact_speed_integral)
        .set("contact_speed_squared_integral", wall.contact_speed_squared_integral)
        .set("contact_constitutive_residual_integral", wall.constitutive_residual_integral)
        .set("contact_absolute_constitutive_residual_integral", wall.absolute_constitutive_residual_integral)
        .set("contact_line_friction_dissipation", wall.line_friction_dissipation)
        .set("contact_wetted_wall_qpoints", wall.owned_wetted_wall_quadrature_point_count)
        .set("contact_wetted_wall_measure", wall.owned_wetted_wall_measure)
        .set("contact_wall_slip_speed_integral", wall.wall_slip_speed_integral)
        .set("contact_wall_slip_speed_squared_integral", wall.wall_slip_speed_squared_integral)
        .set("contact_wall_slip_dissipation", wall.wall_slip_dissipation)
        .set("contact_wall_tangential_velocity_integral", wall.wall_tangential_velocity_integral)
        .set("contact_position_integral", wall.contact_position_integral)
        .set("contact_wall_normal_integral", wall.wall_normal_integral)
        .set("contact_footprint_direction_integral", wall.footprint_direction_integral)
        .set("contact_line_tangent_integral", wall.contact_line_tangent_integral)
        .set("contact_mean_dynamic_angle_radians", wall.mean_dynamic_angle_radians)
        .set("contact_mean_dynamic_cosine", wall.mean_dynamic_cosine)
        .set("contact_mean_speed", wall.mean_contact_speed)
        .set("contact_mean_constitutive_residual", wall.mean_constitutive_residual)
        .set("contact_mean_absolute_constitutive_residual", wall.mean_absolute_constitutive_residual)
        .set("contact_mean_wall_slip_speed", wall.mean_wall_slip_speed)
        .set("contact_mean_wall_tangential_velocity", wall.mean_wall_tangential_velocity)
        .set("contact_mean_position", wall.mean_contact_position)
        .set("contact_mean_wall_normal", wall.mean_wall_normal)
        .set("contact_mean_footprint_direction", wall.mean_footprint_direction)
        .set("contact_mean_contact_line_tangent", wall.mean_contact_line_tangent)
        .set("contact_motion", contactMotionCensus(wall.motion));
    stage.boundaries.push_back(svmp::FE::level_set::GroupBoundaryRow{
        .marker = wall.boundary_marker,
        .values = svmp::FE::systems::rowFromValues<svmp::FE::RecordValue>(catalogue, row, {}, "")});
  }
  stage.declared_functional_masses = std::move(declared_functional_masses);
  return stage;
}

std::vector<svmp::FE::level_set::AcceptedInterfaceStage>
evaluateAcceptedFreeSurfaceContactStages(
    const svmp::FE::systems::FESystem& system,
    std::span<const svmp::FE::level_set::FunctionalGroupDeclaration> declarations,
    const svmp::FE::systems::OperatorStageMeasurementMetadata& stage_level,
    svmp::FE::Real step_length,
    std::uint64_t previous_state_revision, std::uint64_t endpoint_state_revision,
    std::span<const svmp::FE::Real> stage_solution)
{
  const auto comm = svmp::FE::systems::activeCollectiveCommunicator(system);
  const auto dynamic_count = static_cast<std::size_t>(std::count_if(
      declarations.begin(),
      declarations.end(),
      [](const auto& declaration) {
        return svmp::FE::level_set::hasStageBoundary(declaration);
      }));
  std::vector<svmp::FE::level_set::AcceptedInterfaceStage>
      stages;
  std::exception_ptr local_preparation_failure;
  try {
    stages.reserve(dynamic_count);
  } catch (...) {
    local_preparation_failure = std::current_exception();
  }
  requireCollectivePhasePreparation(
      local_preparation_failure,
      comm,
      "accepted_contact_stage_evaluation");
  const double local_dynamic_count =
      static_cast<double>(dynamic_count);
  if (collectiveMinDouble(local_dynamic_count, comm) !=
      collectiveMaxDouble(local_dynamic_count, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Dynamic contact-stage declarations differ across the FE communicator.");
  }
  if (dynamic_count == 0) {
    return {};
  }
  // The stage of the level: finite times and a stage fraction in (0, 1];
  // with integrator parameters, parameters of the issuing integrator's family
  // that agree with the stage fraction and with the step length.
  const auto identities = svmp::FE::systems::operatorStageTimeIdentities(
      stage_level, svmp::FE::Real{512.0});
  const svmp::FE::Real stage_time = stage_level.state_time;
  const bool local_provenance_incomplete =
      !(identities.finite_times && identities.stage_fraction) ||
      !std::isfinite(step_length) || step_length < 0. ||
      previous_state_revision == 0u || endpoint_state_revision == 0u ||
      !svmp::FE::timestepping::timeLevelParametersAgree(stage_level, step_length)
           .all();
  if (collectiveAnyTrue(local_provenance_incomplete, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Accepted contact-stage provenance is incomplete.");
  }
  svmp::FE::systems::requireCoefficientWordConsensus(
      std::array<svmp::FE::Real, 2>{stage_time, step_length}, comm,
      "Contact-stage evaluation clocks differ across the FE communicator.");
  const double local_solution_size =
      static_cast<double>(stage_solution.size());
  if (collectiveMinDouble(local_solution_size, comm) !=
      collectiveMaxDouble(local_solution_size, comm)) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Contact-stage solution layouts differ across the FE communicator.");
  }
  const auto* context = system.cutIntegrationContext();
  if (collectiveMinDouble(context != nullptr ? 1.0 : 0.0, comm) != 1.0) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Accepted contact-stage recording requires an authoritative geometry snapshot on every rank.");
  }

  for (const auto& declaration : declarations) {
    if (!svmp::FE::level_set::hasStageBoundary(declaration)) {
      continue;
    }
    const int interface_marker = declaration.interface.interface_marker;
    const auto velocity_field =
        declaration.fields[post::FreeSurfaceFunctionalSlot::velocity_field].requirement.field;
    // The contact-stage evaluator's coefficients of the declaration.
    const auto parameters = freeSurfaceDiscreteFunctionalParameters(declaration);
    const double local_marker =
        static_cast<double>(interface_marker);
    const double local_velocity_field =
        static_cast<double>(velocity_field);
    const double local_contact_count = static_cast<double>(
        parameters.dynamic_contact_coefficients.size());
    const std::array<double, 3> ordering{
        local_marker, local_velocity_field, local_contact_count};
    const std::string wall_text =
        "[svMultiPhysics::Application] Dynamic contact-stage wall coefficients differ across the FE communicator for marker " +
        std::to_string(interface_marker) + ".";
    svmp::FE::systems::requireCoefficientWordConsensus(
        ordering, comm,
        "[svMultiPhysics::Application] Dynamic contact-stage declaration ordering differs across the FE communicator.");
    for (const auto& coefficient :
         parameters.dynamic_contact_coefficients) {
      const std::array<double, 6> wall{
          static_cast<double>(coefficient.boundary_marker),
          static_cast<double>(
              coefficient.equilibrium_contact_angle_radians),
          static_cast<double>(coefficient.law),
          static_cast<double>(coefficient.mobility),
          static_cast<double>(coefficient.slip_length),
          static_cast<double>(coefficient.dynamic_viscosity)};
      svmp::FE::systems::requireCoefficientWordConsensus(
          wall, comm, wall_text);
    }
    const bool local_marker_available =
        context->hasLevelSetGeometrySnapshotForMarker(
            interface_marker);
    if (collectiveMinDouble(local_marker_available ? 1.0 : 0.0, comm) != 1.0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Accepted contact-stage marker " +
          std::to_string(interface_marker) +
          " is missing an authoritative geometry snapshot on at least one rank.");
    }
    const auto snapshot_revision =
        context->levelSetGeometrySnapshotRevisionForMarker(
            interface_marker);
    const auto [minimum_revision, maximum_revision] =
        collectiveMinMaxUint64(snapshot_revision, comm);
    if (minimum_revision != maximum_revision) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Accepted contact-stage geometry revision differs across the FE communicator for marker " +
          std::to_string(interface_marker) + ".");
    }
    const auto found =
        context->levelSetGeometrySnapshotForRevision(snapshot_revision);
    if (collectiveMinDouble(found != nullptr ? 1.0 : 0.0, comm) !=
        1.0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Accepted contact-stage snapshot storage is incomplete across the FE communicator for marker " +
          std::to_string(interface_marker) + ".");
    }
    bool local_snapshot_current = true;
    try {
      context->assertAllLevelSetGeometrySnapshotsCurrent(
          system.meshAccess());
    } catch (const std::exception&) {
      local_snapshot_current = false;
    }
    if (collectiveMinDouble(local_snapshot_current ? 1.0 : 0.0, comm) != 1.0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Accepted contact-stage snapshot is stale or incomplete on at least one rank for marker " +
          std::to_string(interface_marker) + ".");
    }
    const auto& snapshot = *found;
    std::optional<
        FreeSurfaceDynamicContactState>
        local_state;
    try {
      const auto velocity = makeSnapshotVectorFieldEvaluator(
          snapshotFieldAccess(system, velocity_field),
          stage_solution,
          "[svMultiPhysics::Application] Accepted contact-stage",
          /*allow_scalar_product_fast_path=*/true, "velocity");
      local_state =
          evaluateFreeSurfaceDynamicContactState(
              snapshot, parameters, velocity);
    } catch (const std::exception&) {
      local_state.reset();
    }
    if (collectiveMinDouble(local_state.has_value() ? 1.0 : 0.0, comm) != 1.0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Dynamic contact-stage evaluation failed on at least one rank for marker " +
          std::to_string(interface_marker) + ".");
    }
    auto state = std::move(*local_state);
    const double local_wall_count =
        static_cast<double>(state.walls.size());
    if (collectiveMinDouble(local_wall_count, comm) !=
        collectiveMaxDouble(local_wall_count, comm)) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Dynamic contact-stage wall ordering differs across the FE communicator for marker " +
          std::to_string(interface_marker) + ".");
    }

    reduceFreeSurfaceDynamicContactState(state, comm);
    std::exception_ptr local_completion_failure;
    svmp::FE::systems::AcceptedStageProvenance provenance;
    try {
      finalizeFreeSurfaceDynamicContactState(state);
      provenance = svmp::FE::systems::AcceptedStageProvenance{
          .stage_level = stage_level,
          .previous_state_revision = previous_state_revision,
          .endpoint_state_revision = endpoint_state_revision,
          .stage_state_revision =
              svmp::FE::systems::acceptedStageRevision(
                  previous_state_revision,
                  endpoint_state_revision,
                  snapshot_revision,
                  stage_level,
                  stage_solution),
          .geometry_revision = snapshot.revision(),
      };
    } catch (...) {
      local_completion_failure = std::current_exception();
    }
    requireCollectivePhasePreparation(
        local_completion_failure,
        comm,
        "accepted_contact_stage_evaluation_completion");
    std::vector<std::pair<std::string, svmp::FE::Real>> declared_functional_masses;
    applyDeclaredStageWallSlipDissipation(
        system, declaration, snapshot, stage_solution, stage_level, state, declared_functional_masses,
        step_length, comm);
    stages.push_back(acceptedContactStageOf(provenance, state, std::move(declared_functional_masses)));
  }
  return stages;
}

std::vector<svmp::FE::level_set::LevelSetContactCellConstraint>
captureAcceptedContactStageWallConstraints(
    const svmp::FE::systems::FESystem& system,
    std::span<const svmp::FE::level_set::FunctionalGroupDeclaration>
        declarations,
    std::span<const svmp::FE::level_set::AcceptedInterfaceStage>
        accepted_contact_stages)
{
  std::vector<svmp::FE::level_set::LevelSetContactCellConstraint> captured;
  const auto comm = svmp::FE::systems::activeCollectiveCommunicator(system);
  const auto* context = system.cutIntegrationContext();
  if (collectiveMinDouble(context != nullptr ? 1.0 : 0.0, comm) != 1.0) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Accepted contact-stage constraint capture requires an authoritative geometry snapshot on every rank.");
  }
  bool local_snapshots_current = true;
  try {
    context->assertAllLevelSetGeometrySnapshotsCurrent(
        system.meshAccess());
  } catch (const std::exception&) {
    local_snapshots_current = false;
  }
  if (collectiveMinDouble(local_snapshots_current ? 1.0 : 0.0, comm) != 1.0) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Accepted contact-stage constraint capture rejected a stale authoritative geometry snapshot.");
  }
  std::map<
      int,
      const svmp::FE::level_set::AcceptedInterfaceStage*>
      stage_by_interface;
  bool local_stage_map_valid = true;
  for (const auto& stage : accepted_contact_stages) {
    const int marker = stage.geometry_revision.interface_marker;
    local_stage_map_valid =
        marker >= 0 && stage_by_interface.emplace(marker, &stage).second &&
        local_stage_map_valid;
  }
  if (collectiveMinDouble(local_stage_map_valid ? 1.0 : 0.0, comm) != 1.0) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Accepted contact-stage constraint capture requires unique nonnegative interface markers.");
  }

  for (const auto& declaration : declarations) {
    const bool has_dynamic_contact_law = std::any_of(
        declaration.boundaries.begin(),
        declaration.boundaries.end(),
        [](const auto& boundary) {
          return static_cast<FreeSurfaceContactLaw>(boundary.tags) ==
                 FreeSurfaceContactLaw::DynamicRenE;
        });
    if (!has_dynamic_contact_law) {
      continue;
    }
    const auto stage_it = stage_by_interface.find(declaration.interface.interface_marker);
    const bool local_stage_available = stage_it != stage_by_interface.end();
    if (collectiveMinDouble(local_stage_available ? 1.0 : 0.0, comm) != 1.0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Accepted contact-stage constraint capture is missing interface marker " +
          std::to_string(declaration.interface.interface_marker) + ".");
    }
    const auto& stage = *stage_it->second;
    const auto found = context->levelSetGeometrySnapshotForRevision(
        stage.geometry_revision.snapshot_revision_key);
    if (collectiveMinDouble(found != nullptr ? 1.0 : 0.0, comm) !=
        1.0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Accepted contact-stage constraint capture cannot retain the stage geometry for interface marker " +
          std::to_string(declaration.interface.interface_marker) + ".");
    }
    const auto& snapshot = *found;
    const bool local_revision_valid =
        stage.geometry_revision.complete() &&
        snapshot.revision().snapshot_revision_key ==
            stage.geometry_revision.snapshot_revision_key &&
        snapshot.revision().interface_marker == declaration.interface.interface_marker;
    if (collectiveMinDouble(local_revision_valid ? 1.0 : 0.0, comm) != 1.0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Accepted contact-stage constraint capture found mismatched stage geometry provenance.");
    }

    std::set<int> dynamic_contact_walls;
    for (const auto& boundary : declaration.boundaries) {
      if (static_cast<FreeSurfaceContactLaw>(boundary.tags) !=
          FreeSurfaceContactLaw::DynamicRenE) {
        continue;
      }
      dynamic_contact_walls.insert(boundary.marker);
    }
    bool local_parent_ids_valid = true;
    bool local_rules_valid = true;
    std::string local_rule_diagnostic;
    std::vector<svmp::FE::level_set::LevelSetContactCellConstraint>
        declaration_constraints;
    forEachOwnedRetainedRule(snapshot, [&](const LevelSetGeometryRuleRecord& record) {
      if (record.role != LevelSetGeometryRuleRole::Contact ||
          dynamic_contact_walls.find(record.physical_boundary_marker) ==
              dynamic_contact_walls.end()) {
        return;
      }
      const auto parent =
          record.reference_rule.provenance.parent_entity_global_id;
      local_parent_ids_valid =
          parent != svmp::FE::INVALID_GLOBAL_INDEX &&
          local_parent_ids_valid;
      if (parent == svmp::FE::INVALID_GLOBAL_INDEX) {
        return;
      }
      try {
        declaration_constraints.push_back(svmp::FE::level_set::makeAcceptedSnapshotContactConstraint(
            record,
            declaration.interface.interface_marker,
            stage.geometry_revision.snapshot_revision_key));
      } catch (const std::exception& error) {
        local_rules_valid = false;
        local_rule_diagnostic = error.what();
      }
    });
    if (collectiveMinDouble(local_parent_ids_valid ? 1.0 : 0.0, comm) != 1.0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Accepted contact-stage constraint capture found a rule without a partition-independent parent identity.");
    }
    if (collectiveMinDouble(local_rules_valid ? 1.0 : 0.0, comm) != 1.0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Accepted contact-stage constraint capture rejected a contact rule with incomplete or stale provenance" +
          (local_rule_diagnostic.empty()
               ? std::string{"."}
               : std::string{": "} + local_rule_diagnostic));
    }
    declaration_constraints = svmp::FE::level_set::canonicalizeAcceptedContactConstraints(
        std::move(declaration_constraints),
        comm,
        "Accepted contact-stage constraint capture");
    captured.insert(captured.end(),
                    declaration_constraints.begin(),
                    declaration_constraints.end());
  }
  return captured;
}

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
