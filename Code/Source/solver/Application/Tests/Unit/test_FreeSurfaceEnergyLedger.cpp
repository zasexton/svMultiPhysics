/* Copyright (c) Stanford University, The Regents of the
 * University of California, and others.
 *
 * All Rights Reserved.
 *
 * See License file.
 */

// The free-surface energy ledger: the FE energy-balance ledger
// (FE/Systems/EnergyBalanceLedger.h) over the free-surface channel catalogue
// (Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h).

#include "FE/Systems/EnergyBalanceLedger.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

#include "../Support/FreeSurfaceLifecycleReferenceCapture.h"
#include "FE/Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace lifecycle_capture =
    application_test::free_surface_lifecycle_capture;

using FreeSurfaceEnergyAttemptMetadata =
    svmp::FE::systems::EnergyBalanceAttemptMetadata;
using FreeSurfaceEnergyAttemptStatus =
    svmp::FE::systems::EnergyBalanceAttemptStatus;
using FreeSurfaceEnergyChannelApplicability =
    svmp::FE::systems::EnergyChannelApplicability;
using FreeSurfaceEnergyChannelSource =
    svmp::FE::systems::EnergyChannelSource;
using FreeSurfaceEnergyChannelSources =
    svmp::FE::systems::EnergyBalanceSources;
using FreeSurfaceEnergyRejectionReason =
    svmp::FE::systems::EnergyBalanceRejectionReason;
using FreeSurfaceEnergyStageCapabilities =
    svmp::FE::systems::OperatorStageCapabilities;
using svmp::FE::systems::EnergyChannelKind;
using svmp::FE::timestepping::SchemeKind;
using svmp::FE::timestepping::test::issuedRow;

/// A ledger over the free-surface channel catalogue.
class FreeSurfaceEnergyLedger : public svmp::FE::systems::EnergyBalanceLedger {
public:
  FreeSurfaceEnergyLedger()
      : svmp::FE::systems::EnergyBalanceLedger(
            svmp::Physics::formulations::navier_stokes::post::freeSurfaceEnergyBalanceCatalogue())
  {
  }
};

const svmp::FE::systems::EnergyBalanceCatalogue& catalogue()
{
  return svmp::Physics::formulations::navier_stokes::post::freeSurfaceEnergyBalanceCatalogue();
}

FreeSurfaceEnergyAttemptMetadata metadata(
    std::uint64_t transaction_id,
    std::uint64_t cut_topology_before = 31u,
    std::uint64_t cut_topology_after = 31u)
{
  return FreeSurfaceEnergyAttemptMetadata{
      .transaction_id = transaction_id,
      .step = 4u,
      .attempt = 1u,
      .time_before = 0.75,
      .time_after = 1.0,
      .dt = 0.25,
      .stage_capabilities =
          issuedRow(SchemeKind::BackwardEuler).capabilities,
      .physical_evaluation_time = 1.0,
      .physical_evaluation_stage_fraction = 1.0,
      .evaluation_samples = {{1.0, 1.0, 1.0}},
      .algebraic_state_revision_before = 11u,
      .physical_endpoint_algebraic_state_revision = 12u,
      .algebraic_state_revision_after = 13u,
      .snapshot_set_revision_before = 21u,
      .physical_endpoint_snapshot_set_revision = 22u,
      .snapshot_set_revision_after = 23u,
      .mesh_topology_set_revision_before = 7u,
      .physical_endpoint_mesh_topology_set_revision = 7u,
      .mesh_topology_set_revision_after = 7u,
      .cut_topology_set_revision_before = cut_topology_before,
      .physical_endpoint_cut_topology_set_revision =
          cut_topology_before,
      .cut_topology_set_revision_after = cut_topology_after,
      .extension_map_revision_before = 41u,
      .physical_endpoint_extension_map_revision = 42u,
      .extension_map_revision_after = 43u,
  };
}

FreeSurfaceEnergyAttemptMetadata continuationMetadata(
    std::uint64_t transaction_id)
{
  return FreeSurfaceEnergyAttemptMetadata{
      .transaction_id = transaction_id,
      .step = 5u,
      .attempt = 1u,
      .time_before = 1.0,
      .time_after = 1.25,
      .dt = 0.25,
      .stage_capabilities =
          issuedRow(SchemeKind::BackwardEuler).capabilities,
      .physical_evaluation_time = 1.25,
      .physical_evaluation_stage_fraction = 1.0,
      .evaluation_samples = {{1.25, 1.0, 1.0}},
      .algebraic_state_revision_before = 13u,
      .physical_endpoint_algebraic_state_revision = 14u,
      .algebraic_state_revision_after = 15u,
      .snapshot_set_revision_before = 23u,
      .physical_endpoint_snapshot_set_revision = 24u,
      .snapshot_set_revision_after = 25u,
      .mesh_topology_set_revision_before = 7u,
      .physical_endpoint_mesh_topology_set_revision = 7u,
      .mesh_topology_set_revision_after = 7u,
      .cut_topology_set_revision_before = 31u,
      .physical_endpoint_cut_topology_set_revision = 31u,
      .cut_topology_set_revision_after = 31u,
      .extension_map_revision_before = 43u,
      .physical_endpoint_extension_map_revision = 44u,
      .extension_map_revision_after = 45u,
  };
}

FreeSurfaceEnergyAttemptMetadata metadataForAttempt(
    std::uint64_t transaction_id,
    std::uint64_t attempt)
{
  auto value = metadata(transaction_id);
  value.attempt = attempt;
  return value;
}

FreeSurfaceEnergyAttemptMetadata partialMetadata(
    std::uint64_t transaction_id)
{
  auto partial = metadata(transaction_id);
  partial.stage_capabilities =
      FreeSurfaceEnergyStageCapabilities{};
  partial.physical_evaluation_time =
      std::numeric_limits<double>::quiet_NaN();
  partial.physical_evaluation_stage_fraction =
      std::numeric_limits<double>::quiet_NaN();
  partial.physical_endpoint_algebraic_state_revision = 0u;
  partial.algebraic_state_revision_after = 0u;
  partial.physical_endpoint_snapshot_set_revision = 0u;
  partial.snapshot_set_revision_after = 0u;
  partial.physical_endpoint_mesh_topology_set_revision = 0u;
  partial.mesh_topology_set_revision_after = 0u;
  partial.physical_endpoint_cut_topology_set_revision = 0u;
  partial.cut_topology_set_revision_after = 0u;
  partial.physical_endpoint_extension_map_revision.reset();
  partial.extension_map_revision_after.reset();
  return partial;
}

struct FreeSurfaceStoredEnergy {
  double kinetic{0.0};
  double gravitational{0.0};
  double liquid_gas_surface{0.0};
  double solid_liquid_wall{0.0};
  double gas_or_compressibility{0.0};
};

struct FreeSurfacePhysicalDissipationRate {
  double bulk_viscous{0.0};
  double navier_slip{0.0};
  double line_friction{0.0};
};

struct FreeSurfaceExternalWork {
  double pressure{0.0};
  double body_force{0.0};
  double imposed_traction{0.0};
  double open_boundary_flux{0.0};
};

struct FreeSurfaceNumericalWork {
  double time_discretization{0.0};
  double kinetic_domain_transport{0.0};
  double gravitational_transport_coupling{0.0};
  double convection{0.0};
  double pressure_continuity{0.0};
  double surface_transport_coupling{0.0};
  double weak_boundary{0.0};
  double vms_pspg{0.0};
  double cut_stabilization{0.0};
  double ghost_penalty{0.0};
  double aggregation{0.0};
  double extension{0.0};
  double pruning{0.0};
  double limiting{0.0};
  double redistancing{0.0};
  double local_reconciliation{0.0};
  double global_correction{0.0};
};

FreeSurfaceStoredEnergy storedEnergy(
    double kinetic,
    double gravitational,
    double surface,
    double wall)
{
  return FreeSurfaceStoredEnergy{
      .kinetic = kinetic,
      .gravitational = gravitational,
      .liquid_gas_surface = surface,
      .solid_liquid_wall = wall,
      .gas_or_compressibility = 0.0,
  };
}

FreeSurfacePhysicalDissipationRate dissipation()
{
  return FreeSurfacePhysicalDissipationRate{
      .bulk_viscous = 0.5,
      .navier_slip = 1.0,
      .line_friction = 0.5,
  };
}

FreeSurfaceExternalWork externalWork()
{
  return FreeSurfaceExternalWork{
      .pressure = 0.4,
      .body_force = 0.1,
      .imposed_traction = 0.0,
      .open_boundary_flux = 0.0,
  };
}

FreeSurfaceNumericalWork numericalWork()
{
  return FreeSurfaceNumericalWork{
      .time_discretization = -0.03,
      .kinetic_domain_transport = 0.04,
      .gravitational_transport_coupling = -0.02,
      .convection = 0.01,
      .pressure_continuity = -0.02,
      .surface_transport_coupling = 0.03,
      .weak_boundary = -0.01,
      .vms_pspg = 0.10,
      .cut_stabilization = 0.02,
      .ghost_penalty = 0.01,
      .aggregation = 0.02,
      .extension = 0.03,
      .pruning = 0.04,
      .limiting = 0.05,
      .redistancing = 0.06,
      .local_reconciliation = 0.07,
      .global_correction = 0.08,
  };
}

/// The source of channel @p name of @p kind.
FreeSurfaceEnergyChannelSource& channelSource(
    FreeSurfaceEnergyChannelSources& sources,
    EnergyChannelKind kind,
    std::string_view name)
{
  return sources[svmp::FE::systems::energyChannelKindIndex(kind)]
                [catalogue().position(kind, name)];
}

const FreeSurfaceEnergyChannelSource& channelSource(
    const FreeSurfaceEnergyChannelSources& sources,
    EnergyChannelKind kind,
    std::string_view name)
{
  return sources[svmp::FE::systems::energyChannelKindIndex(kind)]
                [catalogue().position(kind, name)];
}

FreeSurfaceEnergyChannelSources channelSources()
{
  FreeSurfaceEnergyChannelSources sources;
  for (const auto kind : svmp::FE::systems::kEnergyChannelKinds) {
    sources[svmp::FE::systems::energyChannelKindIndex(kind)].resize(
        catalogue().count(kind));
  }
  const auto set = [&](EnergyChannelKind kind,
                       std::string_view name,
                       const char* owner,
                       bool produced = true) {
    channelSource(sources, kind, name) = FreeSurfaceEnergyChannelSource{
        .applicability =
            produced ? FreeSurfaceEnergyChannelApplicability::Produced
                     : FreeSurfaceEnergyChannelApplicability::NotApplicable,
        .owner = owner,
    };
  };
  using enum EnergyChannelKind;
  set(Stored, "kinetic", "test.active_volume");
  set(Stored, "gravitational", "test.active_volume");
  set(Stored, "liquid_gas_surface", "test.snapshot");
  set(Stored, "solid_liquid_wall", "test.snapshot");
  set(Stored, "gas_or_compressibility", "test.one_phase_model", false);
  set(DissipationRate, "bulk_viscous", "test.viscous_form");
  set(DissipationRate, "navier_slip", "test.wall_form");
  set(DissipationRate, "line_friction", "test.contact_form");
  set(ExternalWork, "pressure", "test.pressure_form");
  set(ExternalWork, "body_force", "test.body_force_form");
  set(ExternalWork, "imposed_traction", "test.traction_form");
  set(ExternalWork, "open_boundary_flux", "test.open_boundary_form");
  set(NumericalWork, "time_discretization", "test.backward_euler_form");
  set(NumericalWork, "kinetic_domain_transport", "test.kinetic_domain_transport");
  set(NumericalWork, "gravitational_transport_coupling", "test.gravitational_transport");
  set(NumericalWork, "convection", "test.convection_form");
  set(NumericalWork, "pressure_continuity", "test.pressure_continuity_form");
  set(NumericalWork, "surface_transport_coupling", "test.surface_transport");
  set(NumericalWork, "weak_boundary", "test.weak_boundary_form");
  set(NumericalWork, "vms_pspg", "test.vms_pspg_form");
  set(NumericalWork, "cut_stabilization", "test.cut_stabilization_form");
  set(NumericalWork, "ghost_penalty", "test.ghost_penalty_form");
  set(NumericalWork, "aggregation", "test.aggregation");
  set(NumericalWork, "extension", "test.extension");
  set(NumericalWork, "pruning", "test.pruning");
  set(NumericalWork, "limiting", "test.limiting");
  set(NumericalWork, "redistancing", "test.redistancing");
  set(NumericalWork, "local_reconciliation", "test.local_reconciliation");
  set(NumericalWork, "global_correction", "test.global_correction");
  return sources;
}

std::vector<double> storedValues(const FreeSurfaceStoredEnergy& energy)
{
  return {energy.kinetic,
          energy.gravitational,
          energy.liquid_gas_surface,
          energy.solid_liquid_wall,
          energy.gas_or_compressibility};
}

/**
 * Stages named channel values.  The catalogue's identity channels (external
 * pressure, kinetic domain transport, gravitational and surface transport
 * coupling) are evaluated by the ledger: their inputs are chosen so that the
 * identities give the requested values (up to rounding).
 */
void stage(
    FreeSurfaceEnergyLedger& ledger,
    const FreeSurfaceStoredEnergy& before,
    const FreeSurfaceStoredEnergy& physical_endpoint,
    const FreeSurfaceStoredEnergy& after,
    const FreeSurfacePhysicalDissipationRate& dissipation_rate,
    const FreeSurfaceExternalWork& external_work,
    const FreeSurfaceNumericalWork& numerical_work,
    FreeSurfaceEnergyChannelSources channel_sources)
{
  const double unset = std::numeric_limits<double>::quiet_NaN();
  const double dt = ledger.activeAttempt() != nullptr
                        ? ledger.activeAttempt()->dt
                        : 1.0;
  const auto& n = numerical_work;
  svmp::FE::systems::EnergyBalanceValues values{
      .stored_before = storedValues(before),
      .stored_physical_endpoint = storedValues(physical_endpoint),
      .stored_after = storedValues(after),
      .dissipation_rate = {dissipation_rate.bulk_viscous,
                           dissipation_rate.navier_slip,
                           dissipation_rate.line_friction},
      .external_work = {unset,
                        external_work.body_force,
                        external_work.imposed_traction,
                        external_work.open_boundary_flux},
      .numerical_work = {n.time_discretization, unset, unset,
                         n.convection, n.pressure_continuity, unset,
                         n.weak_boundary, n.vms_pspg, n.cut_stabilization,
                         n.ghost_penalty, n.aggregation, n.extension,
                         n.pruning, n.limiting, n.redistancing,
                         n.local_reconciliation, n.global_correction},
  };
  const std::vector<svmp::FE::systems::EnergyBalanceInput> inputs{
      {.name = "external_pressure_power",
       .value = external_work.pressure / dt},
      {.name = "kinetic_energy_transport_input",
       .value = n.kinetic_domain_transport + before.kinetic},
      {.name = "gravitational_potential_power",
       .value = ((physical_endpoint.gravitational - before.gravitational) -
                 n.gravitational_transport_coupling) /
                dt},
      {.name = "surface_wall_potential_power",
       .value = ((((physical_endpoint.liquid_gas_surface +
                    physical_endpoint.solid_liquid_wall) -
                   before.liquid_gas_surface) -
                  before.solid_liquid_wall) -
                 n.surface_transport_coupling) /
                dt},
  };
  ledger.stageBalance(
      std::move(values), std::move(channel_sources), inputs);
}

void stageWithoutMaintenance(
    FreeSurfaceEnergyLedger& ledger,
    FreeSurfaceStoredEnergy before,
    FreeSurfaceStoredEnergy after,
    FreeSurfacePhysicalDissipationRate dissipation_rate,
    FreeSurfaceExternalWork external_work,
    FreeSurfaceNumericalWork numerical_work,
    FreeSurfaceEnergyChannelSources channel_sources)
{
  stage(ledger,
        before,
        after,
        after,
        dissipation_rate,
        external_work,
        numerical_work,
        std::move(channel_sources));
}

TEST(FreeSurfaceEnergyLedger, ChecksInstalledRootlessPinsOnTheAcceptedState)
{
  namespace fe = svmp::FE;
  namespace ag = svmp::FE::constraints;
  using svmp::FE::constraints::classifyAcceptedAggregationProjection;
  const auto& texts = svmp::Physics::formulations::navier_stokes::post::kAcceptedAggregationProjectionTexts;
  auto report = std::make_shared<ag::SmallCutAggregationProlongationReport>();
  report->rows.push_back({
      .slave_dof = 1,
      .provisional_kind = ag::SmallCutAggregationProvisionalRowKind::RootlessHomogeneousPin,
      .final_kind = ag::SmallCutAggregationFinalRowKind::HomogeneousPin});
  const std::array<std::shared_ptr<const ag::SmallCutAggregationProlongationReport>, 1> reports{report};
  std::array<fe::Real, 3> state{7, 2.5, -11};
  const auto violated = classifyAcceptedAggregationProjection(reports, {}, state, texts);
  EXPECT_TRUE(violated.present);
  EXPECT_TRUE(violated.rootless);
  EXPECT_FALSE(violated.neutral);
  EXPECT_EQ(violated.rooted_row_count, 0u);
  EXPECT_EQ(violated.installed_pin_count, 1u);
  EXPECT_DOUBLE_EQ(violated.maximum_constraint_residual, 2.5);

  state[1] = 0;
  const auto satisfied = classifyAcceptedAggregationProjection(reports, {}, state, texts);
  EXPECT_TRUE(satisfied.present);
  EXPECT_TRUE(satisfied.neutral);
  EXPECT_EQ(satisfied.installed_pin_count, 1u);
  EXPECT_DOUBLE_EQ(satisfied.maximum_constraint_residual, 0);

  report->rows.front().preconstrained_at_apply = true;
  state[1] = 7;
  const auto prescribed = classifyAcceptedAggregationProjection(reports, {}, state, texts);
  EXPECT_FALSE(prescribed.present);
  EXPECT_TRUE(prescribed.neutral);
  EXPECT_EQ(prescribed.installed_pin_count, 0u);
  EXPECT_DOUBLE_EQ(prescribed.maximum_constraint_residual, 0);

  report->rows.front().preconstrained_at_apply = false;
  report->rows.front().final_kind = ag::SmallCutAggregationFinalRowKind::FixedValue;
  report->rows.front().final_inhomogeneity = 7;
  const auto overridden = classifyAcceptedAggregationProjection(reports, {}, state, texts);
  EXPECT_FALSE(overridden.present);
  EXPECT_EQ(overridden.installed_pin_count, 0u);

  report->rows.front().final_kind = ag::SmallCutAggregationFinalRowKind::HomogeneousPin;
  report->rows.front().final_inhomogeneity = 0;
  auto second = std::make_shared<ag::SmallCutAggregationProlongationReport>(*report);
  auto another_pin = second->rows.front();
  another_pin.slave_dof = 2;
  second->rows.push_back(another_pin);
  const std::array<std::shared_ptr<const ag::SmallCutAggregationProlongationReport>, 2> overlapping{report, second};
  const auto combined = classifyAcceptedAggregationProjection(overlapping, {}, state, texts);
  EXPECT_EQ(combined.installed_pin_count, 2u);
  EXPECT_DOUBLE_EQ(combined.maximum_constraint_residual, 11);
}

TEST(FreeSurfaceEnergyLedger,
     CommitsOneCompleteBackwardEulerFixedTopologyBalance)
{
  const auto capture_gate = lifecycle_capture::captureGate();
  FreeSurfaceEnergyLedger ledger;
  ledger.beginAttempt(metadata(1u));
  stage(ledger,
      storedEnergy(2.0, 3.0, 4.0, -1.0),
      storedEnergy(2.4, 3.1, 4.0, -0.9),
      storedEnergy(2.5, 3.2, 3.8, -0.8),
      dissipation(),
      externalWork(),
      numericalWork(),
      channelSources());

  ASSERT_NE(ledger.trialBalance(), nullptr);
  EXPECT_EQ(
      ledger.trialBalance()->status,
      FreeSurfaceEnergyAttemptStatus::Trial);
  EXPECT_NEAR(ledger.trialBalance()->stored_energy_before, 8.0, 1e-14);
  EXPECT_NEAR(
      ledger.trialBalance()
          ->stored_energy_physical_endpoint_before_maintenance,
      8.6,
      1e-14);
  EXPECT_NEAR(ledger.trialBalance()->stored_energy_after, 8.7, 1e-14);
  EXPECT_NEAR(
      ledger.trialBalance()->physical_stored_energy_change,
      0.6,
      1e-14);
  EXPECT_NEAR(
      ledger.trialBalance()->maintenance_stored_energy_change,
      0.1,
      1e-14);
  EXPECT_NEAR(ledger.trialBalance()->stored_energy_change, 0.7, 1e-14);
  EXPECT_NEAR(
      ledger.trialBalance()->integrated_physical_dissipation,
      0.5,
      1e-14);
  EXPECT_NEAR(ledger.trialBalance()->total_external_work, 0.5, 1e-14);
  EXPECT_NEAR(ledger.trialBalance()->total_numerical_work, 0.48, 1e-14);
  EXPECT_NEAR(ledger.trialBalance()->trial_balance_residual, 0.22, 1e-14);
  EXPECT_DOUBLE_EQ(ledger.trialBalance()->accepted_balance_residual, 0.0);
  std::optional<svmp::FE::systems::EnergyBalanceAttempt> captured_trial;
  if (capture_gate.enabled) {
    captured_trial = *ledger.trialBalance();
  }

  ledger.commitAttempt();

  EXPECT_FALSE(ledger.attemptActive());
  EXPECT_EQ(ledger.trialBalance(), nullptr);
  ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);
  EXPECT_EQ(
      ledger.acceptedAttempts().front().status,
      FreeSurfaceEnergyAttemptStatus::Accepted);
  EXPECT_EQ(
      ledger.acceptedAttempts().front().metadata.stage_capabilities,
      issuedRow(SchemeKind::BackwardEuler).capabilities);
  EXPECT_DOUBLE_EQ(
      ledger.acceptedAttempts().front()
          .metadata.physical_evaluation_time,
      ledger.acceptedAttempts().front().metadata.time_after);
  EXPECT_DOUBLE_EQ(
      ledger.acceptedAttempts().front()
          .metadata.physical_evaluation_stage_fraction,
      1.0);
  EXPECT_NEAR(
      ledger.acceptedAttempts().front().accepted_balance_residual,
      0.22,
      1e-14);
  EXPECT_NEAR(
      ledger.acceptedAttempts().front().accepted_stored_energy_change,
      0.7,
      1e-14);
  EXPECT_NEAR(
      ledger.acceptedAttempts().front()
          .accepted_physical_stored_energy_change,
      0.6,
      1e-14);
  EXPECT_NEAR(
      ledger.acceptedAttempts().front()
          .accepted_maintenance_stored_energy_change,
      0.1,
      1e-14);
  EXPECT_NEAR(
      ledger.acceptedAttempts().front()
          .accepted_integrated_physical_dissipation,
      0.5,
      1e-14);
  EXPECT_NEAR(
      ledger.acceptedAttempts().front().accepted_external_work,
      0.5,
      1e-14);
  EXPECT_NEAR(
      ledger.acceptedAttempts().front().accepted_numerical_work,
      0.48,
      1e-14);
  EXPECT_TRUE(ledger.rejectedAttempts().empty());
  if (capture_gate.enabled) {
    lifecycle_capture::publish(
        capture_gate,
        "ApplicationLifecycleSerial/energy_ledger_backward_euler_commit.json",
        "FreeSurfaceEnergyLedger",
        "CommitsOneCompleteBackwardEulerFixedTopologyBalance",
        "synthetic fixed-topology backward-Euler ledger inputs; not a complete simulation energy qualification",
        lifecycle_capture::jsonObject({
            {"fixture_kind",
             lifecycle_capture::jsonString("synthetic_ledger_inputs")},
            {"before_commit", lifecycle_capture::jsonObject({
                {"attempt_active", "true"},
                {"trial_balance", lifecycle_capture::energyAttemptJson(*captured_trial)},
                {"accepted_attempt_count", "0"},
                {"rejected_attempt_count", "0"},
            })},
            {"after_commit", lifecycle_capture::jsonObject({
                {"attempt_active", lifecycle_capture::jsonBool(ledger.attemptActive())},
                {"trial_balance_status", lifecycle_capture::jsonString("absent")},
                {"accepted_attempts", lifecycle_capture::jsonArray({
                    lifecycle_capture::energyAttemptJson(
                        ledger.acceptedAttempts().front())})},
                {"rejected_attempts", "[]"},
            })},
            {"comparison_contract", lifecycle_capture::jsonObject({
                {"balance_absolute_tolerance", lifecycle_capture::jsonReal(1.0e-14)},
                {"accepted_attempt_count", "1"},
                {"rejected_attempt_count", "0"},
            })},
            {"unsupported_route_contract", lifecycle_capture::jsonObject({
                {"generalized_alpha_complete_balance", lifecycle_capture::jsonString("staged on the evaluation samples of the attempt's energy law (StageBalanceRequiresTheEvaluationSamplesOfTheAttempt)")},
                {"qualification_scope", lifecycle_capture::jsonString("synthetic ledger only")},
            })},
        }));
  }
}

TEST(FreeSurfaceEnergyLedger,
     StageBalanceRequiresTheEvaluationSamplesOfTheAttempt)
{
  const auto expect_stage_rejection = [](
      const FreeSurfaceEnergyAttemptMetadata& invalid_metadata) {
    FreeSurfaceEnergyLedger ledger;
    ledger.beginAttempt(invalid_metadata);
    EXPECT_THROW(
        stageWithoutMaintenance(ledger,
            storedEnergy(2.0, 3.0, 4.0, -1.0),
            storedEnergy(2.5, 3.2, 3.8, -0.8),
            dissipation(),
            externalWork(),
            numericalWork(),
            channelSources()),
        std::invalid_argument);
    EXPECT_TRUE(ledger.attemptActive());
    EXPECT_EQ(ledger.trialBalance(), nullptr);
    ledger.rejectUnstagedAttempt(
        FreeSurfaceEnergyRejectionReason::PreacceptRejection);
    ASSERT_EQ(ledger.rejectedAttempts().size(), 1u);
    EXPECT_FALSE(ledger.rejectedAttempts().front().balance_staged);
    EXPECT_EQ(
        ledger.rejectedAttempts().front().metadata.stage_capabilities,
        invalid_metadata.stage_capabilities);
  };

  // The samples decide, not the capability row.
  const auto expect_staged = [](
      const FreeSurfaceEnergyAttemptMetadata& valid_metadata) {
    FreeSurfaceEnergyLedger ledger;
    ledger.beginAttempt(valid_metadata);
    stageWithoutMaintenance(ledger,
        storedEnergy(2.0, 3.0, 4.0, -1.0),
        storedEnergy(2.5, 3.2, 3.8, -0.8),
        dissipation(),
        externalWork(),
        numericalWork(),
        channelSources());
    EXPECT_NE(ledger.trialBalance(), nullptr);
    ledger.rejectAttempt(
        FreeSurfaceEnergyRejectionReason::StepControllerRejection);
    ASSERT_EQ(ledger.rejectedAttempts().size(), 1u);
    EXPECT_TRUE(ledger.rejectedAttempts().front().balance_staged);
  };

  auto unidentified = metadata(1u);
  unidentified.stage_capabilities =
      FreeSurfaceEnergyStageCapabilities{};
  expect_staged(unidentified);

  auto generalized_alpha = metadata(1u);
  generalized_alpha.stage_capabilities =
      issuedRow(SchemeKind::GeneralizedAlpha).capabilities;
  expect_staged(generalized_alpha);

  // An interior sample with its own evaluation fields, and the two samples of
  // a starting step whose last sample is the endpoint.
  const double fraction = 2.0 / 3.0;
  auto interior = metadata(1u);
  interior.evaluation_samples = {{0.75 + 0.25 * fraction, fraction, 1.0}};
  interior.physical_evaluation_time = 0.75 + 0.25 * fraction;
  interior.physical_evaluation_stage_fraction = fraction;
  expect_staged(interior);
  auto starter = metadata(1u);
  starter.evaluation_samples = {{0.75, 0.0, 0.5}, {1.0, 1.0, 0.5}};
  expect_staged(starter);

  auto nonendpoint_backward_euler = metadata(1u);
  nonendpoint_backward_euler.physical_evaluation_stage_fraction = 0.5;
  expect_stage_rejection(nonendpoint_backward_euler);

  auto mismatched_endpoint_time = metadata(1u);
  mismatched_endpoint_time.physical_evaluation_time =
      std::nextafter(mismatched_endpoint_time.time_after, 0.75);
  expect_stage_rejection(mismatched_endpoint_time);
}

TEST(FreeSurfaceEnergyLedger,
     AcceptedHistoryRequiresContinuousEndpointAndOwnerProvenance)
{
  FreeSurfaceEnergyLedger ledger;
  ledger.beginAttempt(metadata(1u));
  stageWithoutMaintenance(ledger,
      storedEnergy(2.0, 3.0, 4.0, -1.0),
      storedEnergy(2.5, 3.2, 3.8, -0.8),
      dissipation(),
      externalWork(),
      numericalWork(),
      channelSources());
  ledger.commitAttempt();

  auto invalid_chain = continuationMetadata(2u);
  invalid_chain.algebraic_state_revision_before = 99u;
  EXPECT_THROW(
      ledger.beginAttempt(invalid_chain),
      std::invalid_argument);
  EXPECT_FALSE(ledger.attemptActive());

  auto invalid_time_chain = continuationMetadata(2u);
  invalid_time_chain.time_before =
      std::nextafter(invalid_time_chain.time_before, 2.0);
  invalid_time_chain.time_after =
      invalid_time_chain.time_before + invalid_time_chain.dt;
  EXPECT_DOUBLE_EQ(
      invalid_time_chain.time_after - invalid_time_chain.time_before,
      invalid_time_chain.dt);
  EXPECT_THROW(
      ledger.beginAttempt(invalid_time_chain),
      std::invalid_argument);
  EXPECT_FALSE(ledger.attemptActive());

  ledger.beginAttempt(continuationMetadata(2u));
  auto changed_owner = channelSources();
  channelSource(changed_owner, EnergyChannelKind::NumericalWork, "extension")
      .owner = "test.changed_extension_owner";
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          storedEnergy(2.6, 3.1, 3.7, -0.7),
          dissipation(),
          externalWork(),
          numericalWork(),
          changed_owner),
      std::invalid_argument);
  EXPECT_EQ(ledger.trialBalance(), nullptr);

  auto changed_start = storedEnergy(2.5, 3.2, 3.8, -0.8);
  changed_start.kinetic =
      std::nextafter(changed_start.kinetic, 3.0);
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          changed_start,
          storedEnergy(2.6, 3.1, 3.7, -0.7),
          dissipation(),
          externalWork(),
          numericalWork(),
          channelSources()),
      std::invalid_argument);
  EXPECT_EQ(ledger.trialBalance(), nullptr);

  stageWithoutMaintenance(ledger,
      storedEnergy(2.5, 3.2, 3.8, -0.8),
      storedEnergy(2.6, 3.1, 3.7, -0.7),
      dissipation(),
      externalWork(),
      numericalWork(),
      channelSources());
  ledger.commitAttempt();
  ASSERT_EQ(ledger.acceptedAttempts().size(), 2u);
  EXPECT_EQ(
      ledger.acceptedAttempts().back()
          .metadata.algebraic_state_revision_before,
      ledger.acceptedAttempts().front()
          .metadata.algebraic_state_revision_after);
  EXPECT_DOUBLE_EQ(
      ledger.acceptedAttempts().front()
          .metadata.physical_evaluation_time,
      ledger.acceptedAttempts().back().metadata.time_before);
  EXPECT_EQ(
      ledger.acceptedAttempts().back().metadata.stage_capabilities,
      issuedRow(SchemeKind::BackwardEuler).capabilities);
}

TEST(FreeSurfaceEnergyLedger,
     RejectedHistoryAlsoLocksChannelOwnerProvenance)
{
  FreeSurfaceEnergyLedger ledger;
  ledger.beginAttempt(metadata(1u));
  stageWithoutMaintenance(ledger,
      storedEnergy(2.0, 3.0, 4.0, -1.0),
      storedEnergy(2.5, 3.2, 3.8, -0.8),
      dissipation(),
      externalWork(),
      numericalWork(),
      channelSources());
  ledger.rejectAttempt(
      FreeSurfaceEnergyRejectionReason::StepControllerRejection);

  ledger.beginAttempt(metadataForAttempt(2u, 2u));
  ledger.rejectUnstagedAttempt(
      FreeSurfaceEnergyRejectionReason::NonlinearSolveFailure);

  ledger.beginAttempt(metadataForAttempt(3u, 3u));
  auto changed_owner = channelSources();
  channelSource(changed_owner,
                EnergyChannelKind::NumericalWork,
                "kinetic_domain_transport")
      .owner = "test.changed_kinetic_domain_transport_owner";
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          storedEnergy(2.0, 3.0, 4.0, -1.0),
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          dissipation(),
          externalWork(),
          numericalWork(),
          changed_owner),
      std::invalid_argument);
  EXPECT_EQ(ledger.trialBalance(), nullptr);

  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          storedEnergy(2.1, 3.0, 4.0, -1.0),
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          dissipation(),
          externalWork(),
          numericalWork(),
          channelSources()),
      std::invalid_argument);
  EXPECT_EQ(ledger.trialBalance(), nullptr);

  stageWithoutMaintenance(ledger,
      storedEnergy(2.0, 3.0, 4.0, -1.0),
      storedEnergy(2.5, 3.2, 3.8, -0.8),
      dissipation(),
      externalWork(),
      numericalWork(),
      channelSources());
  ledger.rejectAttempt(
      FreeSurfaceEnergyRejectionReason::StepControllerRejection);
  ASSERT_EQ(ledger.rejectedAttempts().size(), 3u);
  EXPECT_FALSE(ledger.rejectedAttempts()[1].balance_staged);
}

TEST(FreeSurfaceEnergyLedger,
     RejectedRetryMayChangeDurationButMustRestageItsEvaluationSamples)
{
  FreeSurfaceEnergyLedger ledger;
  ledger.beginAttempt(metadata(1u));
  stageWithoutMaintenance(ledger,
      storedEnergy(2.0, 3.0, 4.0, -1.0),
      storedEnergy(2.5, 3.2, 3.8, -0.8),
      dissipation(),
      externalWork(),
      numericalWork(),
      channelSources());
  ledger.rejectAttempt(
      FreeSurfaceEnergyRejectionReason::StepControllerRejection);

  auto generalized_alpha_retry = metadataForAttempt(2u, 2u);
  generalized_alpha_retry.time_after = 0.875;
  generalized_alpha_retry.dt = 0.125;
  generalized_alpha_retry.stage_capabilities =
      issuedRow(SchemeKind::GeneralizedAlpha).capabilities;
  generalized_alpha_retry.physical_evaluation_time = 0.875;
  generalized_alpha_retry.physical_evaluation_stage_fraction = 1.0;
  generalized_alpha_retry.evaluation_samples = {{0.875, 1.0, 1.0}};
  ledger.beginAttempt(generalized_alpha_retry);
  stageWithoutMaintenance(ledger,
      storedEnergy(2.0, 3.0, 4.0, -1.0),
      storedEnergy(2.5, 3.2, 3.8, -0.8),
      dissipation(),
      externalWork(),
      numericalWork(),
      channelSources());
  ledger.rejectAttempt(
      FreeSurfaceEnergyRejectionReason::StepControllerRejection);

  auto backward_euler_retry = metadataForAttempt(3u, 3u);
  backward_euler_retry.time_after = 0.8125;
  backward_euler_retry.dt = 0.0625;
  backward_euler_retry.physical_evaluation_time = 0.8125;
  backward_euler_retry.evaluation_samples = {{0.8125, 1.0, 1.0}};
  ledger.beginAttempt(backward_euler_retry);
  stageWithoutMaintenance(ledger,
      storedEnergy(2.0, 3.0, 4.0, -1.0),
      storedEnergy(2.5, 3.2, 3.8, -0.8),
      dissipation(),
      externalWork(),
      numericalWork(),
      channelSources());
  ledger.commitAttempt();

  ASSERT_EQ(ledger.rejectedAttempts().size(), 2u);
  EXPECT_EQ(
      ledger.rejectedAttempts().back().metadata.stage_capabilities,
      issuedRow(SchemeKind::GeneralizedAlpha).capabilities);
  EXPECT_TRUE(ledger.rejectedAttempts().back().balance_staged);
  ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);
  const auto& accepted = ledger.acceptedAttempts().front().metadata;
  EXPECT_EQ(accepted.attempt, 3u);
  EXPECT_EQ(
      accepted.stage_capabilities,
      issuedRow(SchemeKind::BackwardEuler).capabilities);
  EXPECT_DOUBLE_EQ(accepted.dt, 0.0625);
  EXPECT_DOUBLE_EQ(accepted.physical_evaluation_time, accepted.time_after);
  EXPECT_DOUBLE_EQ(accepted.physical_evaluation_stage_fraction, 1.0);
}

TEST(FreeSurfaceEnergyLedger,
     UnstagedRejectionPreservesReasonWithoutInventingBalanceValues)
{
  const auto capture_gate = lifecycle_capture::captureGate();
  FreeSurfaceEnergyLedger ledger;
  ledger.beginAttempt(partialMetadata(1u));

  EXPECT_THROW(
      ledger.rejectUnstagedAttempt(
          FreeSurfaceEnergyRejectionReason::None),
      std::invalid_argument);
  EXPECT_TRUE(ledger.attemptActive());
  ledger.rejectUnstagedAttempt(
      FreeSurfaceEnergyRejectionReason::NonlinearSolveFailure);

  EXPECT_FALSE(ledger.attemptActive());
  EXPECT_EQ(ledger.trialBalance(), nullptr);
  EXPECT_TRUE(ledger.acceptedAttempts().empty());
  ASSERT_EQ(ledger.rejectedAttempts().size(), 1u);
  const auto& rejected = ledger.rejectedAttempts().front();
  EXPECT_EQ(
      rejected.status,
      FreeSurfaceEnergyAttemptStatus::Rejected);
  EXPECT_EQ(
      rejected.rejection_reason,
      FreeSurfaceEnergyRejectionReason::NonlinearSolveFailure);
  EXPECT_FALSE(rejected.balance_staged);
  EXPECT_TRUE(std::isnan(rejected.stored_energy_before));
  EXPECT_TRUE(std::isnan(rejected.trial_balance_residual));
  EXPECT_DOUBLE_EQ(rejected.accepted_stored_energy_change, 0.0);
  EXPECT_DOUBLE_EQ(
      rejected.accepted_physical_stored_energy_change,
      0.0);
  EXPECT_DOUBLE_EQ(
      rejected.accepted_maintenance_stored_energy_change,
      0.0);
  EXPECT_DOUBLE_EQ(
      rejected.accepted_integrated_physical_dissipation,
      0.0);
  EXPECT_DOUBLE_EQ(rejected.accepted_external_work, 0.0);
  EXPECT_DOUBLE_EQ(rejected.accepted_numerical_work, 0.0);
  EXPECT_DOUBLE_EQ(rejected.accepted_balance_residual, 0.0);

  auto topology_change = metadataForAttempt(2u, 2u);
  topology_change.physical_endpoint_cut_topology_set_revision = 32u;
  ledger.beginAttempt(topology_change);
  EXPECT_THROW(
      ledger.rejectUnstagedAttempt(
          FreeSurfaceEnergyRejectionReason::PreacceptRejection),
      std::invalid_argument);
  ledger.rejectUnstagedAttempt(
      FreeSurfaceEnergyRejectionReason::TopologyChange);
  ASSERT_EQ(ledger.rejectedAttempts().size(), 2u);
  EXPECT_EQ(
      ledger.rejectedAttempts().back().rejection_reason,
      FreeSurfaceEnergyRejectionReason::TopologyChange);
  if (capture_gate.enabled) {
    std::vector<std::string> rejected_attempts;
    rejected_attempts.reserve(ledger.rejectedAttempts().size());
    for (const auto& attempt : ledger.rejectedAttempts()) {
      rejected_attempts.push_back(
          lifecycle_capture::energyAttemptJson(attempt));
    }
    lifecycle_capture::publish(
        capture_gate,
        "ApplicationLifecycleSerial/energy_ledger_unstaged_rejection.json",
        "FreeSurfaceEnergyLedger",
        "UnstagedRejectionPreservesReasonWithoutInventingBalanceValues",
        "synthetic unstaged rejection ledger inputs; unavailable balance values remain distinct from exact-zero accepted contributions",
        lifecycle_capture::jsonObject({
            {"fixture_kind",
             lifecycle_capture::jsonString("synthetic_ledger_inputs")},
            {"after_rejections", lifecycle_capture::jsonObject({
                {"attempt_active", lifecycle_capture::jsonBool(ledger.attemptActive())},
                {"trial_balance_status", lifecycle_capture::jsonString("absent")},
                {"accepted_attempts", "[]"},
                {"rejected_attempts", lifecycle_capture::jsonArray(rejected_attempts)},
            })},
            {"comparison_contract", lifecycle_capture::jsonObject({
                {"accepted_contributions", lifecycle_capture::jsonString("exact_zero")},
                {"unstaged_balance_values", lifecycle_capture::jsonString("explicitly_unavailable")},
                {"rejection_reasons", lifecycle_capture::jsonString("exact")},
                {"rejected_attempt_count", lifecycle_capture::jsonInteger(ledger.rejectedAttempts().size())},
            })},
            {"unsupported_route_contract", lifecycle_capture::jsonObject({
                {"generalized_alpha_complete_balance", lifecycle_capture::jsonString("staged on the evaluation samples of the attempt's energy law (StageBalanceRequiresTheEvaluationSamplesOfTheAttempt)")},
                {"qualification_scope", lifecycle_capture::jsonString("synthetic ledger only")},
            })},
        }));
  }
}

TEST(FreeSurfaceEnergyLedger,
     PartialEndpointProvenanceCannotStageOrClaimTopologyChange)
{
  FreeSurfaceEnergyLedger ledger;
  ledger.beginAttempt(partialMetadata(1u));
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          storedEnergy(2.0, 3.0, 4.0, -1.0),
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          dissipation(),
          externalWork(),
          numericalWork(),
          channelSources()),
      std::invalid_argument);
  EXPECT_EQ(ledger.trialBalance(), nullptr);
  EXPECT_THROW(
      ledger.rejectUnstagedAttempt(
          FreeSurfaceEnergyRejectionReason::TopologyChange),
      std::invalid_argument);
  ledger.rejectUnstagedAttempt(
      FreeSurfaceEnergyRejectionReason::StepControllerRejection);
  ASSERT_EQ(ledger.rejectedAttempts().size(), 1u);
  EXPECT_FALSE(ledger.rejectedAttempts().front().balance_staged);

  FreeSurfaceEnergyLedger partial_extension_ledger;
  auto partial_extension = metadata(1u);
  partial_extension.physical_endpoint_extension_map_revision.reset();
  partial_extension.extension_map_revision_after.reset();
  partial_extension_ledger.beginAttempt(partial_extension);
  EXPECT_THROW(
      stageWithoutMaintenance(partial_extension_ledger,
          storedEnergy(2.0, 3.0, 4.0, -1.0),
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          dissipation(),
          externalWork(),
          numericalWork(),
          channelSources()),
      std::invalid_argument);
  partial_extension_ledger.rejectUnstagedAttempt(
      FreeSurfaceEnergyRejectionReason::PreacceptRejection);
}

TEST(FreeSurfaceEnergyLedger,
     TopologyChangeCannotCommitAndRejectedAttemptContributesZero)
{
  // Retain the registered fixture identity while enforcing the stronger
  // pre-staging fixed-topology boundary.
  FreeSurfaceEnergyLedger ledger;
  auto topology_change = metadata(1u);
  topology_change.physical_endpoint_cut_topology_set_revision = 32u;
  ledger.beginAttempt(topology_change);
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          storedEnergy(2.0, 3.0, 4.0, -1.0),
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          dissipation(),
          externalWork(),
          numericalWork(),
          channelSources()),
      std::invalid_argument);
  EXPECT_TRUE(ledger.attemptActive());
  EXPECT_EQ(ledger.trialBalance(), nullptr);

  EXPECT_THROW(
      ledger.rejectUnstagedAttempt(
          FreeSurfaceEnergyRejectionReason::PreacceptRejection),
      std::invalid_argument);
  ledger.rejectUnstagedAttempt(
      FreeSurfaceEnergyRejectionReason::TopologyChange);

  EXPECT_TRUE(ledger.acceptedAttempts().empty());
  ASSERT_EQ(ledger.rejectedAttempts().size(), 1u);
  const auto& rejected = ledger.rejectedAttempts().front();
  EXPECT_EQ(rejected.status, FreeSurfaceEnergyAttemptStatus::Rejected);
  EXPECT_EQ(
      rejected.rejection_reason,
      FreeSurfaceEnergyRejectionReason::TopologyChange);
  EXPECT_FALSE(rejected.balance_staged);
  EXPECT_TRUE(std::isnan(rejected.trial_balance_residual));
  EXPECT_DOUBLE_EQ(rejected.accepted_balance_residual, 0.0);
  EXPECT_DOUBLE_EQ(rejected.accepted_stored_energy_change, 0.0);
  EXPECT_DOUBLE_EQ(
      rejected.accepted_physical_stored_energy_change,
      0.0);
  EXPECT_DOUBLE_EQ(
      rejected.accepted_maintenance_stored_energy_change,
      0.0);
  EXPECT_DOUBLE_EQ(
      rejected.accepted_integrated_physical_dissipation,
      0.0);
  EXPECT_DOUBLE_EQ(rejected.accepted_external_work, 0.0);
  EXPECT_DOUBLE_EQ(rejected.accepted_numerical_work, 0.0);
}

TEST(FreeSurfaceEnergyLedger,
     MissingChannelsAndNegativeDissipationFailClosed)
{
  FreeSurfaceEnergyLedger ledger;
  ledger.beginAttempt(metadata(1u));

  auto invalid_kinetic =
      storedEnergy(-1.0, 3.0, 4.0, -1.0);
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          invalid_kinetic,
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          dissipation(),
          externalWork(),
          numericalWork(),
          channelSources()),
      std::invalid_argument);
  EXPECT_EQ(ledger.trialBalance(), nullptr);

  auto invalid_surface =
      storedEnergy(2.0, 3.0, -1.0, -1.0);
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          invalid_surface,
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          dissipation(),
          externalWork(),
          numericalWork(),
          channelSources()),
      std::invalid_argument);
  EXPECT_EQ(ledger.trialBalance(), nullptr);

  auto invalid_dissipation = dissipation();
  invalid_dissipation.bulk_viscous = -1.0;
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          storedEnergy(2.0, 3.0, 4.0, -1.0),
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          invalid_dissipation,
          externalWork(),
          numericalWork(),
          channelSources()),
      std::invalid_argument);
  EXPECT_EQ(ledger.trialBalance(), nullptr);

  auto missing_numerical_channel = numericalWork();
  missing_numerical_channel.vms_pspg =
      std::numeric_limits<double>::quiet_NaN();
  try {
    stageWithoutMaintenance(ledger,
        storedEnergy(2.0, 3.0, 4.0, -1.0),
        storedEnergy(2.5, 3.2, 3.8, -0.8),
        dissipation(),
        externalWork(),
        missing_numerical_channel,
        channelSources());
    FAIL() << "A missing numerical-work channel was accepted.";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(
        std::string(error.what()).find("numerical.vms_pspg"),
        std::string::npos);
  }
  EXPECT_EQ(ledger.trialBalance(), nullptr);

  stageWithoutMaintenance(ledger,
      storedEnergy(2.0, 3.0, 4.0, -1.0),
      storedEnergy(2.5, 3.2, 3.8, -0.8),
      dissipation(),
      externalWork(),
      numericalWork(),
      channelSources());
  EXPECT_THROW(
      ledger.rejectAttempt(FreeSurfaceEnergyRejectionReason::None),
      std::invalid_argument);
  ledger.rejectAttempt(
      FreeSurfaceEnergyRejectionReason::PreacceptRejection);
}

TEST(FreeSurfaceEnergyLedger,
     EveryChannelRequiresOneNamedApplicableOwner)
{
  FreeSurfaceEnergyLedger ledger;
  ledger.beginAttempt(metadata(1u));

  auto missing_owner = channelSources();
  channelSource(missing_owner, EnergyChannelKind::NumericalWork, "extension")
      .owner.clear();
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          storedEnergy(2.0, 3.0, 4.0, -1.0),
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          dissipation(),
          externalWork(),
          numericalWork(),
          missing_owner),
      std::invalid_argument);
  EXPECT_EQ(ledger.trialBalance(), nullptr);

  auto nonzero_inapplicable = channelSources();
  channelSource(
      nonzero_inapplicable, EnergyChannelKind::NumericalWork, "extension")
      .applicability = FreeSurfaceEnergyChannelApplicability::NotApplicable;
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          storedEnergy(2.0, 3.0, 4.0, -1.0),
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          dissipation(),
          externalWork(),
          numericalWork(),
          nonzero_inapplicable),
      std::invalid_argument);
  EXPECT_EQ(ledger.trialBalance(), nullptr);

  auto values = numericalWork();
  values.extension = 0.0;
  stageWithoutMaintenance(ledger,
      storedEnergy(2.0, 3.0, 4.0, -1.0),
      storedEnergy(2.5, 3.2, 3.8, -0.8),
      dissipation(),
      externalWork(),
      values,
      nonzero_inapplicable);
  ASSERT_NE(ledger.trialBalance(), nullptr);
  EXPECT_EQ(
      channelSource(ledger.trialBalance()->sources,
                    EnergyChannelKind::NumericalWork,
                    "extension")
          .applicability,
      FreeSurfaceEnergyChannelApplicability::NotApplicable);
  EXPECT_EQ(
      channelSource(ledger.trialBalance()->sources,
                    EnergyChannelKind::NumericalWork,
                    "extension")
          .owner,
      "test.extension");
  EXPECT_THROW(
      ledger.rejectAttempt(
          FreeSurfaceEnergyRejectionReason::TopologyChange),
      std::invalid_argument);
  ledger.rejectAttempt(
      FreeSurfaceEnergyRejectionReason::PreacceptRejection);
}

TEST(FreeSurfaceEnergyLedger,
     RequiresOneEndpointIntervalAndIncreasingTransactionIdentifiers)
{
  FreeSurfaceEnergyLedger ledger;
  auto invalid_step = metadata(1u);
  invalid_step.step = 0u;
  EXPECT_THROW(
      ledger.beginAttempt(invalid_step),
      std::invalid_argument);

  auto invalid_interval = metadata(1u);
  invalid_interval.time_after = 0.9;
  EXPECT_THROW(
      ledger.beginAttempt(invalid_interval),
      std::invalid_argument);

  auto invalid_mesh_revision = metadata(1u);
  invalid_mesh_revision.mesh_topology_set_revision_before = 0u;
  EXPECT_THROW(
      ledger.beginAttempt(invalid_mesh_revision),
      std::invalid_argument);

  auto invalid_physical_revision = metadata(1u);
  invalid_physical_revision
      .physical_endpoint_algebraic_state_revision = 0u;
  ledger.beginAttempt(invalid_physical_revision);
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          storedEnergy(2.0, 3.0, 4.0, -1.0),
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          dissipation(),
          externalWork(),
          numericalWork(),
          channelSources()),
      std::invalid_argument);
  ledger.rejectUnstagedAttempt(
      FreeSurfaceEnergyRejectionReason::NonlinearSolveFailure);

  EXPECT_THROW(
      ledger.beginAttempt(metadata(2u)),
      std::invalid_argument);
  auto skipped_step = continuationMetadata(2u);
  EXPECT_THROW(
      ledger.beginAttempt(skipped_step),
      std::invalid_argument);
  auto changed_start = metadataForAttempt(2u, 2u);
  changed_start.algebraic_state_revision_before = 99u;
  EXPECT_THROW(
      ledger.beginAttempt(changed_start),
      std::invalid_argument);

  ledger.beginAttempt(metadataForAttempt(2u, 2u));
  stageWithoutMaintenance(ledger,
      storedEnergy(2.0, 3.0, 4.0, -1.0),
      storedEnergy(2.5, 3.2, 3.8, -0.8),
      dissipation(),
      externalWork(),
      numericalWork(),
      channelSources());
  ledger.commitAttempt();
  ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);
  EXPECT_EQ(ledger.acceptedAttempts().front().metadata.attempt, 2u);

  EXPECT_THROW(
      ledger.beginAttempt(metadataForAttempt(2u, 3u)),
      std::invalid_argument);
  auto invalid_next_attempt = continuationMetadata(3u);
  invalid_next_attempt.attempt = 2u;
  EXPECT_THROW(
      ledger.beginAttempt(invalid_next_attempt),
      std::invalid_argument);
  ledger.beginAttempt(continuationMetadata(3u));
  ledger.rejectUnstagedAttempt(
      FreeSurfaceEnergyRejectionReason::NonlinearSolveFailure);
  ASSERT_EQ(ledger.rejectedAttempts().size(), 2u);
  EXPECT_EQ(ledger.rejectedAttempts().back().metadata.step, 5u);
  EXPECT_EQ(ledger.rejectedAttempts().back().metadata.attempt, 1u);
}

TEST(FreeSurfaceEnergyLedger,
     GasApplicabilityMustBeExplicitAndStableAcrossTheStep)
{
  // The gas/compressibility applicability is the gas channel's source: it
  // must be explicit, exact zero while inapplicable, and stable across the
  // attempts of a history.
  FreeSurfaceEnergyLedger ledger;
  ledger.beginAttempt(metadata(1u));

  auto unspecified_gas = channelSources();
  channelSource(unspecified_gas,
                EnergyChannelKind::Stored,
                "gas_or_compressibility")
      .applicability = FreeSurfaceEnergyChannelApplicability::Unspecified;
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          storedEnergy(2.0, 3.0, 4.0, -1.0),
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          dissipation(),
          externalWork(),
          numericalWork(),
          unspecified_gas),
      std::invalid_argument);

  auto before = storedEnergy(2.0, 3.0, 4.0, -1.0);
  auto after = storedEnergy(2.5, 3.2, 3.8, -0.8);
  before.gas_or_compressibility = 0.2;
  after.gas_or_compressibility = 0.3;
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          before,
          after,
          dissipation(),
          externalWork(),
          numericalWork(),
          channelSources()),
      std::invalid_argument);

  auto active_gas_sources = channelSources();
  channelSource(active_gas_sources,
                EnergyChannelKind::Stored,
                "gas_or_compressibility")
      .applicability = FreeSurfaceEnergyChannelApplicability::Produced;
  stageWithoutMaintenance(ledger,
      before,
      after,
      dissipation(),
      externalWork(),
      numericalWork(),
      active_gas_sources);
  ledger.rejectAttempt(
      FreeSurfaceEnergyRejectionReason::PreacceptRejection);

  // The retry of the step cannot declare the gas channel inapplicable.
  ledger.beginAttempt(metadataForAttempt(2u, 2u));
  EXPECT_THROW(
      stageWithoutMaintenance(ledger,
          storedEnergy(2.0, 3.0, 4.0, -1.0),
          storedEnergy(2.5, 3.2, 3.8, -0.8),
          dissipation(),
          externalWork(),
          numericalWork(),
          channelSources()),
      std::invalid_argument);
  ledger.rejectUnstagedAttempt(
      FreeSurfaceEnergyRejectionReason::PreacceptRejection);
}

// The energy participant's consensus words carry a residual-work
// declaration's position in the channel-name table; that position is the
// value of the channel's enumerator, whose name the one table holds there.
TEST(FreeSurfaceEnergyLedger,
     ResidualWorkChannelNamesFollowTheChannelEnumeration)
{
  namespace fs =
      svmp::Physics::formulations::navier_stokes::free_surface;
  std::vector<std::string> names;
  for (const auto& channel :
       svmp::Physics::formulations::navier_stokes::post::freeSurfaceResidualWorkRecord().channels) {
    names.push_back(channel.name);
  }
  ASSERT_EQ(names.size(), 7u);
  ASSERT_EQ(fs::residualWorkChannelNames.size(), names.size());
  for (std::size_t position = 0; position < names.size(); ++position) {
    EXPECT_EQ(names[position],
              fs::residualWorkChannelNames[static_cast<std::size_t>(
                  static_cast<fs::FreeSurfaceResidualWorkChannel>(position))])
        << position;
  }
  EXPECT_EQ(static_cast<std::size_t>(fs::FreeSurfaceResidualWorkChannel::GhostPenalty) + 1u, names.size());
}

} // namespace
