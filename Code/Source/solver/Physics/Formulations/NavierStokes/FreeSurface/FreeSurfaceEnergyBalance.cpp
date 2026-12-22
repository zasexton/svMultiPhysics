/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Physics/Formulations/NavierStokes/FreeSurface/FreeSurfaceEnergyBalance.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

#include "FE/Core/LogRecord.h"
#include "FE/Core/WordDigest.h"
#include "FE/Core/RankLog.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp::Physics::formulations::navier_stokes::free_surface {

using namespace svmp::FE::level_set;

using svmp::FE::systems::EnergyBalanceAttemptMetadata;
using svmp::FE::systems::EnergyBalanceCatalogue;
using svmp::FE::systems::EnergyChannelApplicability;
using svmp::FE::systems::EnergyChannelKind;
using svmp::FE::systems::EnergyChannelSource;
using svmp::FE::systems::OperatorStageMeasurementMetadata;

const EnergyBalanceCatalogue& freeSurfaceEnergyBalanceCatalogue()
{
  static const EnergyBalanceCatalogue catalogue(
      "free-surface energy", post::freeSurfaceEnergyChannels());
  return catalogue;
}

std::span<const std::string> freeSurfaceResidualWorkChannelNames()
{
  static const std::vector<std::string> names = [] {
    std::vector<std::string> channels;
    for (const auto& channel :
         post::freeSurfaceResidualWorkRecord().channels) {
      channels.push_back(channel.name);
    }
    return channels;
  }();
  return names;
}

FreeSurfaceResidualWorkChannels
evaluateFreeSurfaceResidualWorkChannels(
    std::span<const svmp::FE::systems::ResidualWorkPairing> pairings,
    double dt)
{
  const auto works = svmp::FE::systems::evaluateResidualStepWork(
      pairings,
      freeSurfaceResidualWorkChannelNames(),
      dt,
      "free-surface residual work");
  return FreeSurfaceResidualWorkChannels{
      .convection = works[0],
      .pressure_continuity = works[1],
      .nonconservative_body_force = works[2],
      .weak_boundary = works[3],
      .vms_pspg = works[4],
      .cut_stabilization = works[5],
      .ghost_penalty = works[6],
  };
}

svmp::FE::RecordValues
evaluateLevelSetMaintenancePhysicalEndpointChannels(
    const FE::level_set::MaintenanceStepAccount&
        account,
    std::optional<double> preceding_gravitational_energy,
    std::optional<double> preceding_surface_wall_energy)
{
  auto values = FE::level_set::maintenanceStepAccountValues(*post::maintenanceLedgerSchema(), account);
  values.set("preceding_gravitational_energy", preceding_gravitational_energy)
      .set("preceding_surface_wall_energy", preceding_surface_wall_energy);
  std::vector<std::string> residual_works;
  for (const auto& name : freeSurfaceResidualWorkChannelNames()) {
    residual_works.push_back(name + "_work");
    values.setAbsent(residual_works.back());
  }
  values.setNames("residual_work", std::move(residual_works));
  if (const auto failure = svmp::FE::systems::firstChannelCheckFailure(
          post::maintenancePhysicalEndpointInputs(), {}, values,
          "Physical endpoint energy channels require a complete post-Transport endpoint, positive duration, and finite preceding energies.")) {
    throw std::invalid_argument(std::string(*failure));
  }
  svmp::FE::systems::deriveChannels(
      post::maintenancePhysicalEndpointChannels(), values);
  if (const auto failure = svmp::FE::systems::firstChannelCheckFailure(
          post::maintenancePhysicalEndpointChannels(), {}, values,
          "Physical endpoint energy-channel evaluation is not finite or has negative dissipation.")) {
    throw std::overflow_error(std::string(*failure));
  }
  return values;
}

void logLevelSetMaintenancePhysicalEndpointChannels(
    const FE::level_set::MaintenanceStepAccount&
        account,
    svmp::FE::RecordValues channels,
    std::uint64_t preceding_accepted_step,
    double preceding_accepted_time,
    std::uint64_t preceding_state_revision,
    std::uint64_t preceding_snapshot_set_revision,
    std::uint64_t preceding_mesh_topology_set_revision,
    std::uint64_t preceding_cut_topology_set_revision,
    std::optional<std::uint64_t>
        preceding_extension_map_revision,
    std::size_t preceding_functional_count,
    double preceding_surface_wall_energy,
    std::optional<double> preceding_gravitational_energy,
    std::optional<int> active_volume_owner_interface_marker)
{
  if (!account.post_transport.has_value()) {
    throw std::logic_error(
        "[svMultiPhysics::Application] Physical endpoint channel logging requires a post-Transport endpoint.");
  }
  // Map entry R2.139; rank 0 prints it.
  channels.set("preceding_accepted_step", preceding_accepted_step)
      .set("preceding_accepted_time", preceding_accepted_time)
      .set("preceding_state_revision", preceding_state_revision)
      .set("preceding_snapshot_set_revision", preceding_snapshot_set_revision)
      .set("preceding_mesh_topology_set_revision", preceding_mesh_topology_set_revision)
      .set("preceding_cut_topology_set_revision", preceding_cut_topology_set_revision)
      .set("preceding_extension_map_revision", preceding_extension_map_revision)
      .set("preceding_functional_count", preceding_functional_count)
      .set("preceding_surface_wall_energy", preceding_surface_wall_energy)
      .set("preceding_gravitational_energy", preceding_gravitational_energy)
      .set("active_volume_owner_interface_marker", active_volume_owner_interface_marker);
  svmp::FE::logRecord(svmp::FE::renderRecord(
      levelSetMaintenancePhysicalEndpointChannelsRecordLayout(), channels, true));
}

FreeSurfaceAcceptedEnergyGroup summarizeAcceptedFreeSurfaceEnergyGroup(
    std::span<const svmp::FE::level_set::FunctionalGroupRecord> records)
{
  using Channel = post::FreeSurfaceFunctionalChannel;
  using StageChannel = post::FreeSurfaceContactStageChannel;
  if (records.empty()) {
    throw std::invalid_argument(
        "A free-surface energy endpoint requires one nonempty accepted functional group.");
  }
  // The real at @p position of @p row, or null when the row holds none there.
  const auto real = [](const std::vector<svmp::FE::RecordValue>& row, std::size_t position) -> const svmp::FE::Real* {
    return position < row.size() ? std::get_if<svmp::FE::Real>(&row[position]) : nullptr;
  };
  const auto declared = [](const svmp::FE::level_set::FunctionalGroupRecord& record, std::uint32_t bit) {
    return (record.declaration.switches & bit) != 0u;
  };
  FreeSurfaceAcceptedEnergyGroup group;
  static_cast<svmp::FE::systems::EnergyBalanceEndpoint&>(group) = {
      .accepted_step = records.front().stamp.step,
      .accepted_time = static_cast<double>(
          records.front().stamp.time),
      .dt = static_cast<double>(records.front().stamp.dt),
      .pre_maintenance_endpoint_state_revision =
          records.front().pre_maintenance_state_revision,
      .state_revision = records.front().state_revision,
      .extension_map_revision =
          records.front().extension_map_revision,
  };
  std::vector<std::pair<std::uint64_t, std::uint64_t>> snapshot_set;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> mesh_topology_set;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> cut_topology_set;
  snapshot_set.reserve(records.size());
  mesh_topology_set.reserve(records.size());
  cut_topology_set.reserve(records.size());
  bool surface_power_complete = true;
  bool pressure_power_complete = true;
  bool contact_dissipation_complete = true;
  double surface_power = 0.0;
  double pressure_power = 0.0;
  double navier_slip_dissipation = 0.0;
  double line_friction_dissipation = 0.0;
  std::size_t active_volume_owner_count = 0u;
  for (const auto& record : records) {
    const auto* surface_energy = real(record.values, Channel::liquid_gas_surface_energy);
    const auto* young_energy = real(record.values, Channel::young_wall_energy);
    if (record.stamp.step != group.accepted_step ||
        static_cast<double>(record.stamp.time) !=
            group.accepted_time ||
        static_cast<double>(record.stamp.dt) != group.dt ||
        record.pre_maintenance_state_revision !=
            group.pre_maintenance_endpoint_state_revision ||
        record.state_revision != group.state_revision ||
        record.extension_map_revision !=
            group.extension_map_revision ||
        record.geometry_revision.snapshot_revision_key == 0u ||
        record.cut_topology_revision == 0u ||
        surface_energy == nullptr || young_energy == nullptr ||
        !std::isfinite(*surface_energy) ||
        !std::isfinite(*young_energy)) {
      throw std::invalid_argument(
          "Accepted free-surface energy endpoint records have inconsistent metadata, provenance, or stored energy.");
    }
    group.liquid_gas_surface_energy += static_cast<double>(
        *surface_energy);
    group.solid_liquid_wall_energy += static_cast<double>(
        *young_energy);
    group.geometry_pruning_occurred =
        group.geometry_pruning_occurred ||
        record.geometry_pruning_occurred;
    const auto set_key =
        static_cast<std::uint64_t>(record.declaration.interface.interface_marker);
    snapshot_set.emplace_back(
        set_key, record.geometry_revision.snapshot_revision_key);
    mesh_topology_set.emplace_back(
        set_key, record.geometry_revision.mesh_topology_revision);
    cut_topology_set.emplace_back(set_key, record.cut_topology_revision);

    if (declared(record, post::endpoint_functional_power_switch)) {
      const auto* surface_rate = real(record.values, Channel::endpoint_liquid_gas_surface_energy_power);
      const auto* young_rate = real(record.values, Channel::endpoint_young_wall_energy_power);
      if (surface_rate == nullptr || young_rate == nullptr) {
        surface_power_complete = false;
      } else {
        surface_power += static_cast<double>(
            *surface_rate + *young_rate);
      }
    } else {
      surface_power_complete = false;
    }
    if (declared(record, post::external_pressure_power_switch)) {
      const auto* exterior = real(record.values, Channel::exterior_pressure_power);
      if (exterior == nullptr) {
        pressure_power_complete = false;
      } else {
        pressure_power += static_cast<double>(*exterior);
      }
    } else {
      pressure_power_complete = false;
    }

    const bool contact_applicable =
        svmp::FE::level_set::hasStageBoundary(record.declaration);
    group.contact_dissipation_applicable =
        group.contact_dissipation_applicable || contact_applicable;
    if (contact_applicable) {
      const auto* slip =
          record.stages.empty() ? nullptr
                                : real(record.stages.back().values, StageChannel::contact_stage_wall_slip_dissipation);
      const auto* friction =
          record.stages.empty()
              ? nullptr
              : real(record.stages.back().values, StageChannel::contact_stage_line_friction_dissipation);
      if (slip == nullptr || friction == nullptr) {
        contact_dissipation_complete = false;
      } else {
        navier_slip_dissipation += static_cast<double>(*slip);
        line_friction_dissipation += static_cast<double>(*friction);
      }
    }

    if (declared(record, post::active_volume_energy_switch)) {
      ++active_volume_owner_count;
      const auto* kinetic = real(record.values, Channel::kinetic_energy);
      const auto* gravitational = real(record.values, Channel::gravitational_energy);
      const auto* gravitational_power = real(record.values, Channel::gravitational_potential_power);
      if (kinetic == nullptr || gravitational == nullptr || gravitational_power == nullptr) {
        throw std::invalid_argument(
            "The accepted free-surface active-volume owner did not publish stored energy.");
      }
      group.kinetic_energy = static_cast<double>(*kinetic);
      group.gravitational_energy = static_cast<double>(*gravitational);
      group.gravitational_potential_power = static_cast<double>(*gravitational_power);
      if (const auto* dissipation = real(record.values, Channel::bulk_viscous_dissipation_rate);
          dissipation != nullptr) {
        group.bulk_viscous_dissipation_rate =
            static_cast<double>(*dissipation);
      }
      const auto* before = real(record.values, Channel::endpoint_difference_kinetic_before_on_endpoint_domain);
      const auto* loss = real(record.values, Channel::endpoint_difference_time_discretization_loss);
      if (before != nullptr && loss != nullptr) {
        group.backward_euler_kinetic_work = FreeSurfaceBackwardEulerKineticWorkState{
            .kinetic_energy_before_on_endpoint_domain = *before, .time_discretization_loss = *loss};
      } else {
        group.backward_euler_kinetic_work.reset();
      }
    }
  }
  if (active_volume_owner_count != 1u) {
    throw std::invalid_argument(
        "A complete one-phase free-surface energy endpoint requires exactly one active-volume owner.");
  }
  const std::array<double, 9> finite_sums{{
      group.kinetic_energy,
      group.gravitational_energy,
      group.gravitational_potential_power,
      group.liquid_gas_surface_energy,
      group.solid_liquid_wall_energy,
      surface_power,
      pressure_power,
      navier_slip_dissipation,
      line_friction_dissipation,
  }};
  if (!std::all_of(
          finite_sums.begin(), finite_sums.end(), [](double value) {
            return std::isfinite(value);
          }) ||
      group.kinetic_energy < 0.0 ||
      group.liquid_gas_surface_energy < 0.0 ||
      navier_slip_dissipation < 0.0 ||
      line_friction_dissipation < 0.0 ||
      (group.bulk_viscous_dissipation_rate.has_value() &&
       (!std::isfinite(*group.bulk_viscous_dissipation_rate) ||
        *group.bulk_viscous_dissipation_rate < 0.0))) {
    throw std::invalid_argument(
        "The accepted free-surface energy endpoint contains a nonfinite or inadmissible value.");
  }
  group.snapshot_set_revision = svmp::FE::revisionSetDigest(snapshot_set);
  group.mesh_topology_set_revision =
      svmp::FE::revisionSetDigest(mesh_topology_set);
  group.cut_topology_set_revision =
      svmp::FE::revisionSetDigest(cut_topology_set);
  if (surface_power_complete) {
    group.surface_wall_potential_power = surface_power;
  }
  if (pressure_power_complete) {
    group.external_pressure_power = pressure_power;
  }
  if (!group.contact_dissipation_applicable) {
    group.navier_slip_dissipation_rate = 0.0;
    group.line_friction_dissipation_rate = 0.0;
  } else if (contact_dissipation_complete) {
    group.navier_slip_dissipation_rate =
        navier_slip_dissipation;
    group.line_friction_dissipation_rate =
        line_friction_dissipation;
  }
  return group;
}

namespace {

using RecordRow = std::vector<std::optional<svmp::FE::Real>>;

/// One row of post::freeSurfaceEnergyEndpointRecord(), in its channel order.
std::array<RecordRow, 1> energyEndpointRows(
    const FreeSurfaceAcceptedEnergyGroup& group)
{
  return {RecordRow{
      group.kinetic_energy,
      group.gravitational_energy,
      group.gravitational_potential_power,
      group.liquid_gas_surface_energy,
      group.solid_liquid_wall_energy,
      group.surface_wall_potential_power,
      group.bulk_viscous_dissipation_rate,
      group.external_pressure_power,
      group.navier_slip_dissipation_rate,
      group.line_friction_dissipation_rate,
  }};
}

} // namespace

std::optional<svmp::FE::systems::EnergyBalanceCandidate>
buildFixedTopologyOnePhaseEnergyCandidate(
    svmp::FE::systems::EnergyBalanceCandidateBuilder& build,
    std::uint64_t transaction_id,
    std::uint64_t attempt,
    bool preceding_history_complete,
    const FreeSurfaceAcceptedEnergyGroup& before,
    const FreeSurfaceAcceptedEnergyGroup& after,
    std::uint64_t residual_work_state_revision,
    const OperatorStageMeasurementMetadata& residual_work_level,
    const FreeSurfaceResidualWorkChannels& residual_work,
    std::span<const svmp::FE::systems::ResidualWorkDeclaration>
        residual_declarations,
    const std::optional<svmp::FE::systems::ExternalWorkCoverage>&
        boundary_energy,
    bool numerical_maintenance_absent,
    bool aggregation_present,
    bool aggregation_neutral,
    bool aggregation_rootless)
{
  const double expected_time_before = after.accepted_time - after.dt;
  const double time_scale = std::max(
      {1.0,
       std::abs(expected_time_before),
       std::abs(before.accepted_time),
       std::abs(after.accepted_time),
       std::abs(after.dt)});
  build.require(transaction_id != 0u, "transaction_id")
      .require(attempt != 0u, "attempt_index")
      .require(preceding_history_complete,
               "preceding_complete_energy_history")
      .require(after.accepted_step == before.accepted_step + 1u,
               "consecutive_accepted_steps")
      .require(std::isfinite(after.dt) && after.dt > 0.0,
               "positive_backward_euler_duration")
      .require(
          std::abs(before.accepted_time - expected_time_before) <=
              64.0 * std::numeric_limits<double>::epsilon() *
                  time_scale,
          "consecutive_endpoint_times")
      .require(before.state_revision != 0u && after.state_revision != 0u,
               "nonzero_algebraic_revisions")
      .require(residual_work_state_revision != 0u,
               "accepted_operator_residual_work_stage")
      .require(
          after.pre_maintenance_endpoint_state_revision ==
                  after.state_revision &&
              residual_work_state_revision == after.state_revision,
          "common_unmodified_operator_and_stored_energy_endpoint")
      .require(
          before.mesh_topology_set_revision ==
                  after.mesh_topology_set_revision &&
              before.cut_topology_set_revision ==
                  after.cut_topology_set_revision,
          "fixed_mesh_and_cut_topology")
      .require(
          !before.extension_map_revision.has_value() &&
              !after.extension_map_revision.has_value(),
          "extension_work_classification")
      .require(
          !before.geometry_pruning_occurred &&
              !after.geometry_pruning_occurred,
          "pruning_work_classification")
      .require(numerical_maintenance_absent,
               "zero_numerical_maintenance_substage_coverage")
      .require(!aggregation_rootless,
               "rootless_aggregation_event_classification")
      .require(!aggregation_present || aggregation_neutral,
               "accepted_aggregation_projection_neutrality")
      .require(after.surface_wall_potential_power.has_value(),
               "surface_wall_endpoint_power")
      .require(after.bulk_viscous_dissipation_rate.has_value(),
               "bulk_viscous_endpoint_dissipation")
      .require(after.external_pressure_power.has_value(),
               "prescribed_exterior_pressure_power")
      .require(after.backward_euler_kinetic_work.has_value(),
               "backward_euler_kinetic_identity")
      .require(after.navier_slip_dissipation_rate.has_value(),
               "navier_slip_dissipation_classification")
      .require(after.line_friction_dissipation_rate.has_value(),
               "line_friction_dissipation_classification")
      .require(boundary_energy.has_value(),
               "external_boundary_energy_owner");
  if (boundary_energy.has_value()) {
    build
        .require(
            boundary_energy->applicability("imposed_traction") ==
                EnergyChannelApplicability::NotApplicable,
            "imposed_traction_work_producer")
        .require(
            boundary_energy->applicability("open_boundary_flux") ==
                EnergyChannelApplicability::NotApplicable,
            "open_boundary_energy_flux_producer")
        .require(boundary_energy->fact("homogeneous_velocity_data"),
                 "prescribed_boundary_motion_work")
        .require(boundary_energy->fact("pressure_dirichlet_absent"),
                 "pressure_dirichlet_boundary_flux");
  }
  build.require(residual_declarations.size() == 7u,
                "seven_residual_work_declarations");
  const auto residual_value_present =
      [](const std::optional<double>& value) {
        return value.has_value() && std::isfinite(*value);
      };
  build.require(residual_value_present(residual_work.convection),
                "convection_work")
      .require(
          residual_value_present(residual_work.pressure_continuity),
          "pressure_continuity_work")
      .require(
          residual_value_present(
              residual_work.nonconservative_body_force),
          "nonconservative_body_force_work")
      .require(residual_value_present(residual_work.weak_boundary),
               "weak_boundary_work")
      .require(residual_value_present(residual_work.vms_pspg),
               "vms_pspg_work")
      .require(
          residual_value_present(residual_work.cut_stabilization),
          "cut_stabilization_work")
      .require(residual_value_present(residual_work.ghost_penalty),
               "ghost_penalty_work");

  const auto find_residual = [&](auto channel) {
    return std::find_if(
        residual_declarations.begin(),
        residual_declarations.end(),
        [&](const auto& declaration) {
          return declaration.channel ==
                 residualWorkChannelNames[static_cast<std::size_t>(channel)];
        });
  };
  using Channel = FreeSurfaceResidualWorkChannel;
  for (const auto channel : {
           Channel::Convection,
           Channel::PressureContinuity,
           Channel::NonconservativeBodyForce,
           Channel::WeakBoundary,
           Channel::VmsPspg,
           Channel::CutStabilization,
           Channel::GhostPenalty}) {
    build.require(find_residual(channel) != residual_declarations.end(),
                  "residual_owner_" +
                      std::string(residualWorkChannelNames[static_cast<std::size_t>(channel)]));
  }
  if (!build.complete()) {
    return std::nullopt;
  }

  // The values: each channel with a readout from the record it names
  // (NavierStokesPostProcessing.h); the identity channels stay NaN and the
  // ledger evaluates them from the stored energies and the inputs read.
  using State = svmp::FE::systems::EnergyBalanceRecordState;
  const auto before_rows = energyEndpointRows(before);
  const auto after_rows = energyEndpointRows(after);
  const auto& kinetic_work = *after.backward_euler_kinetic_work;
  const std::array<RecordRow, 1> kinetic_work_rows{RecordRow{
      kinetic_work.kinetic_energy_before_on_endpoint_domain,
      kinetic_work.time_discretization_loss,
  }};
  const std::array<RecordRow, 1> residual_work_rows{RecordRow{
      residual_work.convection,
      residual_work.pressure_continuity,
      residual_work.nonconservative_body_force,
      residual_work.weak_boundary,
      residual_work.vms_pspg,
      residual_work.cut_stabilization,
      residual_work.ghost_penalty,
  }};
  build.read(State::Before, post::freeSurfaceEnergyEndpointRecord(), before_rows)
      .read(State::PhysicalEndpoint, post::freeSurfaceEnergyEndpointRecord(), after_rows)
      .read(State::After, post::freeSurfaceEnergyEndpointRecord(), after_rows)
      .read(State::PhysicalEndpoint, post::freeSurfaceKineticWorkRecord(), kinetic_work_rows)
      .read(State::PhysicalEndpoint, post::freeSurfaceResidualWorkRecord(), residual_work_rows);

  // The sources, and the values of the channels without a readout.
  const auto source = [](EnergyChannelApplicability applicability,
                         std::string owner) {
    return EnergyChannelSource{
        .applicability = applicability,
        .owner = std::move(owner),
    };
  };
  const auto produced = [&](std::string owner) {
    return source(
        EnergyChannelApplicability::Produced,
        std::move(owner));
  };
  const auto inapplicable = [&](std::string owner) {
    return source(
        EnergyChannelApplicability::NotApplicable,
        std::move(owner));
  };
  const auto residual_source = [&](auto channel) {
    const auto declaration = find_residual(channel);
    return source(
        declaration->source.applicability ==
                EnergyChannelApplicability::Produced
            ? EnergyChannelApplicability::Produced
            : EnergyChannelApplicability::NotApplicable,
        declaration->source.owner);
  };
  const auto maintenance_source = [&](std::string owner) {
    return inapplicable(std::move(owner));
  };
  using enum EnergyChannelKind;
  build
      .set(Stored, "kinetic",
           produced("FreeSurfaceGeometrySnapshot.active_volume_energy"))
      .set(Stored, "gravitational",
           produced("FreeSurfaceGeometrySnapshot.active_volume_energy"))
      .set(Stored, "liquid_gas_surface",
           produced("FreeSurfaceGeometrySnapshot.discrete_functional"))
      .set(Stored, "solid_liquid_wall",
           produced("FreeSurfaceGeometrySnapshot.discrete_functional"))
      .set(Stored, "gas_or_compressibility",
           inapplicable(
               "OnePhaseLiquidPrescribedExteriorPressure.gas_energy"),
           0.0)
      .set(DissipationRate, "bulk_viscous",
           produced("FreeSurfaceGeometrySnapshot.active_volume_dissipation"))
      .set(DissipationRate, "navier_slip",
           after.contact_dissipation_applicable
               ? produced(
                     "FreeSurfaceGeometrySnapshot.contact_stage_navier_slip")
               : inapplicable(
                     "FreeSurfaceGeometrySnapshot.contact_stage_navier_slip"))
      .set(DissipationRate, "line_friction",
           after.contact_dissipation_applicable
               ? produced(
                     "FreeSurfaceGeometrySnapshot.contact_stage_line_friction")
               : inapplicable(
                     "FreeSurfaceGeometrySnapshot.contact_stage_line_friction"))
      .set(ExternalWork, "pressure",
           produced("FreeSurfaceGeometrySnapshot.external_pressure_power"))
      .set(ExternalWork, "body_force",
           residual_source(Channel::NonconservativeBodyForce))
      .set(ExternalWork, "imposed_traction",
           inapplicable(boundary_energy->owner + ".imposed_traction"),
           0.0)
      .set(ExternalWork, "open_boundary_flux",
           inapplicable(boundary_energy->owner + ".open_boundary_flux"),
           0.0)
      .set(NumericalWork, "time_discretization",
           produced("FreeSurfaceGeometrySnapshot.backward_euler_kinetic_work"))
      .set(NumericalWork, "kinetic_domain_transport",
           produced("FreeSurfaceGeometrySnapshot.backward_euler_kinetic_work"))
      .set(NumericalWork, "gravitational_transport_coupling",
           produced("FreeSurfaceGeometrySnapshot.active_volume_energy"))
      .set(NumericalWork, "convection",
           residual_source(Channel::Convection))
      .set(NumericalWork, "pressure_continuity",
           residual_source(Channel::PressureContinuity))
      .set(NumericalWork, "surface_transport_coupling",
           produced("FreeSurfaceGeometrySnapshot.endpoint_functional_power"))
      .set(NumericalWork, "weak_boundary",
           residual_source(Channel::WeakBoundary))
      .set(NumericalWork, "vms_pspg", residual_source(Channel::VmsPspg))
      .set(NumericalWork, "cut_stabilization",
           residual_source(Channel::CutStabilization))
      .set(NumericalWork, "ghost_penalty",
           residual_source(Channel::GhostPenalty))
      .set(NumericalWork, "aggregation",
           aggregation_present
               ? produced(
                     "SmallCutAggregationConstraint.accepted_projection_neutrality")
               : inapplicable(
                     "SmallCutAggregationConstraint.accepted_projection"),
           0.0)
      .set(NumericalWork, "extension",
           inapplicable("LevelSetVelocityExtensionMap.direct_energy_work"),
           0.0)
      .set(NumericalWork, "pruning",
           inapplicable("FreeSurfaceGeometrySnapshot.pruning"), 0.0)
      .set(NumericalWork, "limiting",
           maintenance_source("LevelSetMaintenanceWorkLedger.limiting"),
           0.0)
      .set(NumericalWork, "redistancing",
           maintenance_source("LevelSetMaintenanceWorkLedger.redistancing"),
           0.0)
      .set(NumericalWork, "local_reconciliation",
           maintenance_source(
               "LevelSetMaintenanceWorkLedger.local_reconciliation"),
           0.0)
      .set(NumericalWork, "global_correction",
           maintenance_source(
               "LevelSetMaintenanceWorkLedger.global_correction"),
           0.0);

  return build.candidate(EnergyBalanceAttemptMetadata{
      .transaction_id = transaction_id,
      .step = after.accepted_step,
      .attempt = attempt,
      .time_before = before.accepted_time,
      .time_after = after.accepted_time,
      .dt = after.dt,
      .stage_capabilities = residual_work_level.capabilities,
      .physical_evaluation_time = after.accepted_time,
      .physical_evaluation_stage_fraction =
          residual_work_level.stage_fraction,
      .algebraic_state_revision_before =
          before.state_revision,
      .physical_endpoint_algebraic_state_revision =
          after.state_revision,
      .algebraic_state_revision_after =
          after.state_revision,
      .snapshot_set_revision_before =
          before.snapshot_set_revision,
      .physical_endpoint_snapshot_set_revision =
          after.snapshot_set_revision,
      .snapshot_set_revision_after =
          after.snapshot_set_revision,
      .mesh_topology_set_revision_before =
          before.mesh_topology_set_revision,
      .physical_endpoint_mesh_topology_set_revision =
          after.mesh_topology_set_revision,
      .mesh_topology_set_revision_after =
          after.mesh_topology_set_revision,
      .cut_topology_set_revision_before =
          before.cut_topology_set_revision,
      .physical_endpoint_cut_topology_set_revision =
          after.cut_topology_set_revision,
      .cut_topology_set_revision_after =
          after.cut_topology_set_revision,
      .extension_map_revision_before = std::nullopt,
      .physical_endpoint_extension_map_revision =
          std::nullopt,
      .extension_map_revision_after = std::nullopt,
  });
}

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
