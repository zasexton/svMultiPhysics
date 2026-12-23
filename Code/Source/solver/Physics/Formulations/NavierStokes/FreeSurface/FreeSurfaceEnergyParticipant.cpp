/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Physics/Formulations/NavierStokes/FreeSurface/FreeSurfaceEnergyParticipant.h"

#include "FE/Analysis/DiscreteEnergyIdentity.h"
#include "FE/Core/LogRecord.h"
#include "FE/Core/WordDigest.h"
#include "FE/Core/RankLog.h"
#include "FE/LevelSet/LevelSetConservativePhaseWorkflow.h"
#include "FE/LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h"
#include "FE/Systems/AcceptedStageRecords.h"
#include "FE/Systems/SummationRounding.h"
#include "FE/Systems/SystemCollectives.h"
#include "FE/Systems/SystemState.h"
#include "FE/Systems/TransientSystem.h"
#include "FE/Systems/MeshBoundaryRecordSupport.h"
#include "FE/TimeStepping/StepController.h"
#include "FE/TimeStepping/StepIntegration.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace svmp::Physics::formulations::navier_stokes::free_surface {

using namespace svmp::FE::level_set;
using svmp::FE::LogRecord;
using svmp::FE::logRecord;
using svmp::FE::RecordValues;
using svmp::FE::renderRecord;

using svmp::FE::rank_log::oopCout;
using svmp::FE::systems::acceptedGroupCount;
using svmp::FE::systems::captureFeOrderedVectorCollectively;
using svmp::FE::systems::collectiveAnyTrue;
using svmp::FE::systems::collectiveMaxDouble;
using svmp::FE::systems::collectiveMinDouble;
using svmp::FE::systems::collectiveMinMaxUint64;
using svmp::FE::systems::finiteValuesAgree;
using svmp::FE::systems::requireCollectivePhasePreparation;
using svmp::FE::timestepping::stepRejectReasonName;

namespace {

// The aggregation classification under the names the complete energy
// record layouts read.
void setAggregationEnergy(RecordValues& values,
                          const svmp::FE::constraints::AcceptedAggregationProjection& aggregation)
{
  values.set("aggregation_present", aggregation.present)
      .set("aggregation_neutral", aggregation.neutral)
      .set("aggregation_rootless", aggregation.rootless)
      .set("aggregation_rooted_row_count", aggregation.rooted_row_count)
      .set("aggregation_installed_pin_count", aggregation.installed_pin_count)
      .set("aggregation_maximum_constraint_residual",
           aggregation.maximum_constraint_residual);
}

// The records of this file were rank-0 console lines that set the console
// stream's precision to 17.  The Application console lines that are not
// records yet (TimeLoop: step_start, nonlinear_done, step_accepted, ...)
// print their reals with that precision, so it is still set where those
// lines set it.
void keepConsolePrecision()
{
  svmp::FE::rank_log::setRecordConsolePrecision();
}

using FunctionalChannel = post::FreeSurfaceFunctionalChannel;

// The names of the residual-work record's channels, in its order.
const std::vector<std::string>& residualWorkRecordChannelNames()
{
  static const std::vector<std::string> names = [] {
    std::vector<std::string> channels;
    for (const auto& channel : post::freeSurfaceResidualWorkRecord().channels) {
      channels.push_back(channel.name);
    }
    return channels;
  }();
  return names;
}

// The position of @p channel in the residual-work record's row.
constexpr std::size_t residualWork(FreeSurfaceResidualWorkChannel channel)
{
  return static_cast<std::size_t>(channel);
}

using Channel = FreeSurfaceResidualWorkChannel;

/// The real at @p position of a functional-group record row, or null when the row holds none there.
const svmp::FE::Real* recordReal(const std::vector<svmp::FE::RecordValue>& row, std::size_t position) noexcept
{
  return position < row.size() ? std::get_if<svmp::FE::Real>(&row[position]) : nullptr;
}

} // namespace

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

EnergyParticipant::EnergyParticipant(const svmp::FE::timestepping::StepContext& context)
    : svmp::FE::timestepping::StepContext(context),
      free_surface_boundary_energy_declaration(
          svmp::FE::level_set::functionalGroupHistory(std::as_const(*context.sim.fe_system))
              .externalWorkCoverage())
{
  free_surface_declarations =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).declarations();
  {
    // The run fact: the row part first, then the history, then the source.
    std::optional<svmp::FE::timestepping::DiscreteEnergyLaw> law;
    const svmp::FE::timestepping::TimeHistory* const history = sim.time_history.get();
    if (svmp::FE::timestepping::capabilitiesObserveAttemptEnd(transient_scheme.stage_capabilities) &&
        history != nullptr) {
      law = transient_scheme.integration_source.energyLaw(*history);
    }
    energy_law_evaluated =
        law.has_value() && svmp::FE::timestepping::energyLawIsEndpointDifference(*law);
  }
  free_surface_acceptance_coverage =
      svmp::FE::level_set::requireFunctionalGroupCoverage(
          free_surface_declarations,
          active_comm,
          functionalGroupCoverageTexts);
  has_free_surface_functional =
      free_surface_acceptance_coverage.has_group;
  has_dynamic_contact_stage =
      free_surface_acceptance_coverage.has_stage_group;
  free_surface_residual_work_declarations =
      svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).residualWork();
  const auto [minimum_residual_work_declaration_count,
              maximum_residual_work_declaration_count] =
      collectiveMinMaxUint64(
          static_cast<std::uint64_t>(
              free_surface_residual_work_declarations.size()),
          active_comm);
  if (minimum_residual_work_declaration_count !=
      maximum_residual_work_declaration_count) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Free-surface residual-work declaration count differs across the active FE communicator.");
  }
  if (maximum_residual_work_declaration_count != 0u &&
      maximum_residual_work_declaration_count != 7u) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] The connected free-surface residual-work set must contain exactly seven channel declarations.");
  }
  // The words of each declaration: its position in the channel-name table,
  // 0 when produced and 1 otherwise, its operator tag and its owner.
  std::uint64_t residual_work_declaration_fingerprint =
      14695981039346656037ull;
  const auto& residual_work_channel_names = residualWorkRecordChannelNames();
  for (const auto& declaration :
       free_surface_residual_work_declarations) {
    mixConservativePhaseArtifactFingerprint(
        residual_work_declaration_fingerprint,
        static_cast<std::uint8_t>(
            std::find(residual_work_channel_names.begin(),
                      residual_work_channel_names.end(),
                      declaration.channel) -
            residual_work_channel_names.begin()));
    mixConservativePhaseArtifactFingerprint(
        residual_work_declaration_fingerprint,
        static_cast<std::uint8_t>(
            declaration.source.applicability ==
                    svmp::FE::systems::EnergyChannelApplicability::Produced
                ? 0u
                : 1u));
    mixConservativePhaseArtifactFingerprint(
        residual_work_declaration_fingerprint,
        declaration.operator_tag);
    mixConservativePhaseArtifactFingerprint(
        residual_work_declaration_fingerprint,
        declaration.source.owner);
  }
  const auto [minimum_residual_work_declaration_fingerprint,
              maximum_residual_work_declaration_fingerprint] =
      collectiveMinMaxUint64(
          residual_work_declaration_fingerprint,
          active_comm);
  if (minimum_residual_work_declaration_fingerprint !=
      maximum_residual_work_declaration_fingerprint) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Free-surface residual-work declarations differ across the active FE communicator.");
  }
  const auto [minimum_boundary_energy_declaration_present,
              maximum_boundary_energy_declaration_present] =
      collectiveMinMaxUint64(
          free_surface_boundary_energy_declaration.has_value()
              ? 1u
              : 0u,
          active_comm);
  if (minimum_boundary_energy_declaration_present !=
      maximum_boundary_energy_declaration_present) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Free-surface external-boundary energy declaration presence differs across the active FE communicator.");
  }
  // The words of the declaration: 1 for each of the two channels that is
  // NotApplicable and 0 otherwise, the two facts and the owner.
  std::uint64_t boundary_energy_declaration_fingerprint =
      14695981039346656037ull;
  if (free_surface_boundary_energy_declaration.has_value()) {
    const auto& coverage = *free_surface_boundary_energy_declaration;
    for (const char* channel : {"imposed_traction", "open_boundary_flux"}) {
      mixConservativePhaseArtifactFingerprint(
          boundary_energy_declaration_fingerprint,
          static_cast<std::uint8_t>(
              coverage.applicability(channel) ==
                      svmp::FE::systems::EnergyChannelApplicability::NotApplicable
                  ? 1u
                  : 0u));
    }
    mixConservativePhaseArtifactFingerprint(
        boundary_energy_declaration_fingerprint,
        coverage.fact("homogeneous_velocity_data"));
    mixConservativePhaseArtifactFingerprint(
        boundary_energy_declaration_fingerprint,
        coverage.fact("pressure_dirichlet_absent"));
    mixConservativePhaseArtifactFingerprint(
        boundary_energy_declaration_fingerprint,
        coverage.owner);
  }
  const auto [minimum_boundary_energy_declaration_fingerprint,
              maximum_boundary_energy_declaration_fingerprint] =
      collectiveMinMaxUint64(
          boundary_energy_declaration_fingerprint,
          active_comm);
  if (minimum_boundary_energy_declaration_fingerprint !=
      maximum_boundary_energy_declaration_fingerprint) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Free-surface external-boundary energy declaration differs across the active FE communicator.");
  }
  evaluate_free_surface_residual_work =
      maximum_residual_work_declaration_count != 0u && energy_law_evaluated;
  complete_free_surface_energy_connector_available =
      has_free_surface_functional &&
      evaluate_free_surface_residual_work &&
      free_surface_boundary_energy_declaration.has_value();
  if (evaluate_free_surface_residual_work) {
    // For the support the host holds now; a support installed for an attempt
    // marks it stale (onSupportInstalled).
    free_surface_residual_work_scratch = sim.backend->createVector(sim.fe_system->dofHandler().getNumDofs());
    if (!free_surface_residual_work_scratch)
      throw std::runtime_error("[svMultiPhysics::Application] Could not allocate the free-surface residual-work vector.");
  } else if (maximum_residual_work_declaration_count != 0u) {
    // Map entry R2.133; rank 0 prints it.
    logRecord(LogRecord("LevelSetEnergyParticipant", "residual work stage")
                  .diagnostic("free_surface_residual_work_stage")
                  .rootOnly()
                  .text("status", "not_evaluated")
                  .text("scheme", transient_scheme.canonical_name)
                  .value("temporal_order", sim.fe_system->temporalOrder())
                  .text("reason", "backward_euler_temporal_order_one_required"));
  }
  initial_free_surface_functional_baseline_recorded =
      !has_free_surface_functional;
}

svmp::FE::timestepping::StepHook EnergyParticipant::hooks() const noexcept
{
  return evaluate_free_surface_residual_work
             ? svmp::FE::timestepping::StepHook::CandidateStage |
                   svmp::FE::timestepping::StepHook::SupportInstalled
             : svmp::FE::timestepping::StepHook::None;
}

void EnergyParticipant::onSupportInstalled(const svmp::FE::timestepping::SupportInstallation&)
{
  residual_work_scratch_stale = true;
}

void EnergyParticipant::onCandidateStage(
    const svmp::FE::timestepping::CandidateStageObservation& observation)
{
  const auto expected_size =
      sim.fe_system->dofHandler().getNumDofs();
  if (residual_work_scratch_stale) {
    // A support installed for the attempt replaced the layout the scratch is
    // sized to, even when the new layout happens to have the same size.
    std::exception_ptr failure;
    try { free_surface_residual_work_scratch = sim.backend->createVector(expected_size); }
    catch (...) { failure = std::current_exception(); }
    requireCollectivePhasePreparation(failure, active_comm, "create material stage residual vector");
    residual_work_scratch_stale = false;
  }
  // The attempt's energy law is sampled at the level, which observes the
  // attempt's end; the observation holds the state and its stage stamp.
  const auto& level = observation.time_level;
  const bool local_stage_ready =
      attempt_energy_law.has_value() && attempt_integration.has_value() &&
      svmp::FE::timestepping::energyLawSampledAtObservedEnd(*attempt_energy_law, level) &&
      svmp::FE::timestepping::candidateStageStateReady(
          observation, expected_size) &&
      svmp::FE::systems::record_support::operatorStageBaseGeometryMatches(
          *level.expected_stage_geometry,
          sim.fe_system->meshAccess()) &&
      free_surface_residual_work_scratch != nullptr &&
      free_surface_residual_work_scratch->size() ==
          expected_size &&
      !pending_free_surface_residual_work_stage.has_value();
  if (collectiveAnyTrue(
          !local_stage_ready,
          active_comm)) {
    if (!local_stage_ready) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Free-surface residual work requires one fresh backward-Euler operator-stage state with matching live mesh revisions.");
    }
    throw std::runtime_error(
        "[svMultiPhysics::Application] Another active FE communicator rank rejected free-surface residual-work stage readiness.");
  }

  auto& history = *sim.time_history;
  svmp::FE::systems::SystemStateView stage_state;
  stage_state.time = level.state_time;
  stage_state.dt = level.dt;
  stage_state.effective_dt = level.dt;
  stage_state.dt_prev = history.dtPrev();
  stage_state.u = observation.state_vector->localSpan();
  stage_state.u_prev = history.uPrevSpan();
  stage_state.u_prev2 = history.uPrev2Span();
  stage_state.u_vector = observation.state_vector;
  stage_state.u_prev_vector = &history.uPrev();
  stage_state.u_prev2_vector = &history.uPrev2();
  stage_state.u_history = history.uHistorySpans();
  stage_state.dt_history = history.dtHistory();

  // Each residual is assembled with the attempt's integrator.
  svmp::FE::systems::TransientSystem attempt_transient(*sim.fe_system, attempt_integration->integrator);
  const auto& law = *attempt_energy_law;
  std::vector<svmp::FE::systems::ResidualWorkPairing>
      pairings;
  pairings.reserve(
      free_surface_residual_work_declarations.size());
  const auto constrained_dofs =
      sim.fe_system->constraints().getConstrainedDofs();
  for (const auto& declaration :
       free_surface_residual_work_declarations) {
    const bool produced =
        declaration.source.applicability ==
        svmp::FE::systems::EnergyChannelApplicability::Produced;
    double residual_state_pairing = 0.0;
    if (produced) {
      std::exception_ptr local_assembly_failure;
      try {
        free_surface_residual_work_scratch->zero();
        auto residual_view =
            free_surface_residual_work_scratch
                ->createAssemblyView();
        if (!residual_view) {
          throw std::runtime_error(
              "Free-surface residual-work assembly could not create a vector view.");
        }
        svmp::FE::systems::AssemblyRequest request;
        request.op = declaration.operator_tag;
        request.want_vector = true;
        request.suppress_constraint_inhomogeneity = true;
        request.suppress_auxiliary_coupling_assembly = true;
        request.is_nonlinear_iteration = true;
        const auto assembled = attempt_transient.assemble(
            request,
            stage_state,
            nullptr,
            residual_view.get());
        if (!assembled.success) {
          throw std::runtime_error(
              "Free-surface residual-work operator '" +
              declaration.operator_tag +
              "' failed assembly: " +
              assembled.error_message);
        }
        residual_view =
            free_surface_residual_work_scratch
                ->createAssemblyView();
        if (!residual_view) {
          throw std::runtime_error(
              "Free-surface residual-work constraint projection could not create a vector view.");
        }
        residual_view->beginAssemblyPhase();
        if (!constrained_dofs.empty()) {
          residual_view->zeroVectorEntries(
              constrained_dofs);
        }
        residual_view->finalizeAssembly();
      } catch (...) {
        local_assembly_failure =
            std::current_exception();
      }
      requireCollectivePhasePreparation(
          local_assembly_failure,
          active_comm,
          "free_surface_residual_work_operator_assembly");

      std::exception_ptr local_pairing_failure;
      try {
        residual_state_pairing = static_cast<double>(
            free_surface_residual_work_scratch->dot(
                *observation.state_vector));
        if (!std::isfinite(residual_state_pairing)) {
          throw std::overflow_error(
              "Free-surface residual/state pairing is not finite.");
        }
      } catch (...) {
        local_pairing_failure =
            std::current_exception();
      }
      requireCollectivePhasePreparation(
          local_pairing_failure,
          active_comm,
          "free_surface_residual_work_operator_pairing");
      if (collectiveMinDouble(
              residual_state_pairing,
              active_comm) !=
          collectiveMaxDouble(
              residual_state_pairing,
              active_comm)) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Free-surface residual/state pairing differs across the active FE communicator.");
      }
      // The pairing's step mean under the attempt's energy law; the law of the
      // endpoint-difference form samples the converged end state alone.
      const double end_state_pairing = residual_state_pairing;
      residual_state_pairing = svmp::FE::analysis::lawSampleSum(
          law, level.step_start_time, svmp::FE::analysis::LawSampleWeighting::StepMean,
          [&](const svmp::FE::timestepping::EnergyPairingTerm&, double) {
            FE_ASSERT(svmp::FE::timestepping::energyLawIsEndpointDifference(law));
            return end_state_pairing;
          });
    }
    pairings.push_back(
        svmp::FE::systems::ResidualWorkPairing{
            .declaration = declaration,
            .residual_state_pairing = residual_state_pairing,
        });
  }

  const auto candidate_solution =
      captureFeOrderedVectorCollectively(
          stage_state,
          active_comm);
  const auto live_solution = captureFeOrderedVectorCollectively(
      history.u(), active_comm);
  const auto candidate_state_revision =
      collectiveLevelSetMaintenanceAlgebraicRevision(
          candidate_solution,
          active_comm);
  svmp::FE::systems::requireEndpointUnchanged(
      candidate_state_revision,
      live_solution,
      active_comm,
      svmp::FE::level_set::kMaintenanceAlgebraicRevisionDivergenceText,
      "[svMultiPhysics::Application] Free-surface residual work was not evaluated on the live converged candidate state.");
  const auto works = svmp::FE::systems::evaluateResidualStepWork(
      pairings, residualWorkRecordChannelNames(), level.dt,
      post::freeSurfaceResidualWorkRecord().subject);
  std::vector<std::optional<svmp::FE::Real>> channels(works.begin(), works.end());
  pending_free_surface_residual_work_stage.emplace(
      FreeSurfaceResidualWorkStage{
          .step = level.prospective_accepted_step,
          .attempt_index =
              static_cast<int>(level.prospective_attempt),
          .time = level.state_time,
          .dt = level.dt,
          .algebraic_state_revision =
              candidate_state_revision,
          .pairings = std::move(pairings),
          .channels = std::move(channels),
          .time_level = level,
      });
  const auto& staged =
      *pending_free_surface_residual_work_stage;
  keepConsolePrecision();
  logRecord(LogRecord("LevelSetEnergyParticipant", "residual work stage")
                .diagnostic("free_surface_residual_work_stage")
                .rootOnly()
                .text("status", "staged")
                .value("step", staged.step)
                .value("attempt_index", staged.attempt_index)
                .value("time", staged.time)
                .value("dt", staged.dt)
                .value("algebraic_state_revision", staged.algebraic_state_revision)
                .value("convection_work", *staged.channels[residualWork(Channel::Convection)])
                .value("pressure_continuity_work", *staged.channels[residualWork(Channel::PressureContinuity)])
                .value("nonconservative_body_force_work",
                       *staged.channels[residualWork(Channel::NonconservativeBodyForce)])
                .value("weak_boundary_work", *staged.channels[residualWork(Channel::WeakBoundary)])
                .value("vms_pspg_work", *staged.channels[residualWork(Channel::VmsPspg)])
                .value("cut_stabilization_work", *staged.channels[residualWork(Channel::CutStabilization)])
                .value("ghost_penalty_work", *staged.channels[residualWork(Channel::GhostPenalty)])
                .text("accepted_state_contribution", "staged_not_published"));
}

void EnergyParticipant::requireNoResidualWorkStageAtStepStart() const
{
  if (evaluate_free_surface_residual_work &&
      pending_free_surface_residual_work_stage.has_value()) {
    throw std::logic_error(
        "[svMultiPhysics::Application] A free-surface residual-work stage survived into a new solve/retry attempt.");
  }
}

void EnergyParticipant::beginAttempt(
    const svmp::FE::timestepping::TimeHistory& h)
{
  if (!free_surface_energy_attempt_step.has_value() ||
      *free_surface_energy_attempt_step != h.stepIndex()) {
    free_surface_energy_attempt_step = h.stepIndex();
    free_surface_energy_attempt = 1u;
  } else {
    if (free_surface_energy_attempt ==
        std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error(
          "[svMultiPhysics::Application] Free-surface energy attempt index overflowed.");
    }
    ++free_surface_energy_attempt;
  }
  if (energy_law_evaluated) {
    attempt_energy_law = transient_scheme.integration_source.energyLaw(h);
  } else {
    attempt_energy_law.reset();
  }
  if (evaluate_free_surface_residual_work && attempt_energy_law.has_value() &&
      svmp::FE::timestepping::energyLawIsEndpointDifference(*attempt_energy_law)) {
    attempt_integration = transient_scheme.integration_source.integration(h);
  } else {
    attempt_integration.reset();
  }
  attempt_time_level = svmp::FE::timestepping::resolveAttemptTimeLevel(
      transient_scheme.stage_capabilities, transient_scheme.stage_record_name, sim.fe_system->temporalOrder(), h,
      static_cast<int>(free_surface_energy_attempt), nullptr);
}

void EnergyParticipant::recordInitialBaseline(
    svmp::FE::timestepping::TimeHistory& h)
{
  if (!initial_free_surface_functional_baseline_recorded) {
    if (h.stepIndex() < 0) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] An initial free-surface functional baseline requires a nonnegative step index.");
    }
    const auto initial_solution =
        captureFeOrderedVectorCollectively(
            h.u(), active_comm);
    svmp::FE::level_set::recordInitialFunctionalGroups(
        *sim.fe_system,
        static_cast<std::uint64_t>(h.stepIndex()),
        static_cast<svmp::FE::Real>(h.time()),
        std::span<const svmp::FE::Real>(
            initial_solution.data(), initial_solution.size()),
        energy_law_evaluated,
        current_extension_map_revision(),
        functionalGroupCoverageTexts);
    initial_free_surface_functional_baseline_recorded = true;
  }
}

void EnergyParticipant::requireStagedResidualWorkForAcceptance(
    const svmp::FE::timestepping::TimeHistory& h,
    std::uint64_t step_acceptance_attempt)
{
  if (evaluate_free_surface_residual_work) {
    const auto [minimum_stage_present,
                maximum_stage_present] =
        collectiveMinMaxUint64(
            pending_free_surface_residual_work_stage
                    .has_value()
                ? 1u
                : 0u,
            active_comm);
    if (minimum_stage_present != 1u ||
        maximum_stage_present != 1u) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Free-surface acceptance requires one staged residual-work record on every active FE rank.");
    }
    const auto& residual_work_stage =
        *pending_free_surface_residual_work_stage;
    if (residual_work_stage.step !=
            static_cast<std::uint64_t>(
                h.stepIndex() + 1) ||
        residual_work_stage.attempt_index < 0 ||
        static_cast<std::uint64_t>(
            residual_work_stage.attempt_index + 1) !=
            step_acceptance_attempt ||
        residual_work_stage.time != h.attemptEndTime() ||
        residual_work_stage.dt != h.dt() ||
        residual_work_stage.algebraic_state_revision == 0u) {
      throw std::logic_error(
          "[svMultiPhysics::Application] Staged free-surface residual work does not match the prospective accepted-step transaction.");
    }
  }
}

void EnergyParticipant::requireStagedResidualWorkAtCommitReady(
    const svmp::FE::timestepping::TimeHistory& h,
    std::uint64_t step_acceptance_attempt)
{
  if (evaluate_free_surface_residual_work) {
    const auto [minimum_stage_present,
                maximum_stage_present] =
        collectiveMinMaxUint64(
            pending_free_surface_residual_work_stage
                    .has_value()
                ? 1u
                : 0u,
            active_comm);
    if (minimum_stage_present != 1u ||
        maximum_stage_present != 1u ||
        pending_free_surface_residual_work_stage->step !=
            static_cast<std::uint64_t>(
                h.stepIndex() + 1) ||
        static_cast<std::uint64_t>(
            pending_free_surface_residual_work_stage
                    ->attempt_index +
                1) != step_acceptance_attempt) {
      throw std::logic_error(
          "[svMultiPhysics::Application] Free-surface residual work reached commit-ready without one matching staged record on every active FE rank.");
    }
  }
}

void EnergyParticipant::discardCandidate()
{
  if (pending_free_surface_residual_work_stage.has_value()) {
    keepConsolePrecision();
    logRecord(LogRecord("LevelSetEnergyParticipant", "residual work stage")
                  .diagnostic("free_surface_residual_work_stage")
                  .rootOnly()
                  .text("status", "discarded")
                  .value("step", pending_free_surface_residual_work_stage->step)
                  .value("attempt_index", pending_free_surface_residual_work_stage->attempt_index)
                  .text("accepted_state_convection_work", "0")
                  .text("accepted_state_pressure_continuity_work", "0")
                  .text("accepted_state_nonconservative_body_force_work", "0")
                  .text("accepted_state_weak_boundary_work", "0")
                  .text("accepted_state_vms_pspg_work", "0")
                  .text("accepted_state_cut_stabilization_work", "0")
                  .text("accepted_state_ghost_penalty_work", "0"));
    pending_free_surface_residual_work_stage.reset();
  }
}

void EnergyParticipant::requireAcceptedResidualWorkStage(
    const svmp::FE::timestepping::TimeHistory& h)
{
  if (evaluate_free_surface_residual_work) {
    const auto [minimum_stage_present,
                maximum_stage_present] =
        collectiveMinMaxUint64(
            pending_free_surface_residual_work_stage.has_value()
                ? 1u
                : 0u,
            active_comm);
    if (minimum_stage_present != 1u ||
        maximum_stage_present != 1u ||
        pending_free_surface_residual_work_stage->step !=
            static_cast<std::uint64_t>(h.stepIndex()) ||
        pending_free_surface_residual_work_stage->time !=
            h.time() ||
        pending_free_surface_residual_work_stage->dt != h.dt()) {
      throw std::logic_error(
          "[svMultiPhysics::Application] Accepted free-surface step does not match its staged residual-work record.");
    }
  }
}

void EnergyParticipant::bindAcceptedEndpoint(svmp::FE::timestepping::TimeHistory& h)
{
  if (has_free_surface_functional) {
    const auto endpoint_solution =
        captureFeOrderedVectorCollectively(
            h.u(), active_comm);
    pending_pre_maintenance_endpoint_state_revision =
        collectiveLevelSetMaintenanceAlgebraicRevision(
            endpoint_solution,
            active_comm);
    svmp::FE::level_set::functionalGroupHistory(*sim.fe_system)
        .bindPendingStagesToEndpoint(
            endpoint_solution, pending_pre_maintenance_endpoint_state_revision,
            active_comm);
  }
}

void EnergyParticipant::recordAcceptedStepMaintenanceAccount(
    const svmp::FE::timestepping::TimeHistory& h,
    const FE::level_set::MaintenanceSubstageLedger& level_set_maintenance_work,
    std::size_t pending_phase_accepted_attempt_begin,
    std::size_t pending_phase_accepted_row_begin,
    std::uint64_t step_acceptance_attempt)
{
  if (has_free_surface_functional) {
    const auto& accepted_step_maintenance_attempts =
        level_set_maintenance_work.acceptedAttempts();
    if (pending_phase_accepted_attempt_begin >
        accepted_step_maintenance_attempts.size()) {
      throw std::logic_error(
          "[svMultiPhysics::Application] Accepted-step maintenance account start is outside the accepted-attempt history.");
    }
    const auto& accepted_step_maintenance_rows =
        level_set_maintenance_work.acceptedRows();
    if (pending_phase_accepted_row_begin >
        accepted_step_maintenance_rows.size()) {
      throw std::logic_error(
          "[svMultiPhysics::Application] Accepted-step maintenance account start is outside the accepted-row history.");
    }
    pending_accepted_step_maintenance_energy_account =
        FE::level_set::accumulateMaintenanceStepAccount(
                *post::maintenanceLedgerSchema(),
                std::span<const FE::level_set::MaintenanceLedgerAttempt>(
                    accepted_step_maintenance_attempts)
                    .subspan(
                        pending_phase_accepted_attempt_begin),
                std::span<const FE::level_set::MaintenanceSubstageRow>(
                    accepted_step_maintenance_rows)
                    .subspan(pending_phase_accepted_row_begin));
    if (pending_accepted_step_maintenance_energy_account
            .has_value()) {
      const auto& account =
          *pending_accepted_step_maintenance_energy_account;
      if (account.step !=
              static_cast<std::uint64_t>(h.stepIndex()) ||
          account.attempt != std::max<std::uint64_t>(
                                 1u, step_acceptance_attempt) ||
          account.time != h.time() || account.dt != h.dt()) {
        throw std::logic_error(
            "[svMultiPhysics::Application] Accepted-step maintenance energy account does not match the accepted time-step transaction.");
      }
      FE::level_set::logMaintenanceStepAccount(
          *post::maintenanceLedgerSchema(), account);
      if (account.post_transport.has_value()) {
        const auto history =
            svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system))
                .history();
        const auto declaration_count =
            free_surface_declarations.size();
        if (declaration_count == 0u ||
            history.size() < declaration_count ||
            h.stepIndex() <= 0) {
          throw std::logic_error(
              "[svMultiPhysics::Application] Physical maintenance endpoint channels require a complete preceding accepted functional group.");
        }
        const auto preceding_group =
            history.last(declaration_count);
        const auto preceding_step =
            preceding_group.front().stamp.step;
        const auto preceding_time =
            static_cast<double>(
                preceding_group.front().stamp.time);
        const auto preceding_state_revision =
            preceding_group.front().state_revision;
        const auto preceding_extension_map_revision =
            preceding_group.front().extension_map_revision;
        const auto expected_preceding_step =
            static_cast<std::uint64_t>(h.stepIndex() - 1);
        const double expected_preceding_time =
            account.time - account.dt;
        if (preceding_step != expected_preceding_step ||
            preceding_state_revision == 0u ||
            !finiteValuesAgree(
                preceding_time, expected_preceding_time, 64.0)) {
          throw std::logic_error(
              "[svMultiPhysics::Application] The preceding accepted functional endpoint does not match the physical maintenance interval.");
        }
        double preceding_surface_wall_energy = 0.0;
        std::optional<double>
            preceding_gravitational_energy;
        std::optional<int>
            active_volume_owner_interface_marker;
        std::vector<std::pair<std::uint64_t, std::uint64_t>>
            preceding_snapshot_set;
        std::vector<std::pair<std::uint64_t, std::uint64_t>>
            preceding_mesh_topology_set;
        std::vector<std::pair<std::uint64_t, std::uint64_t>>
            preceding_cut_topology_set;
        preceding_snapshot_set.reserve(declaration_count);
        preceding_mesh_topology_set.reserve(declaration_count);
        preceding_cut_topology_set.reserve(declaration_count);
        for (std::size_t index = 0u;
             index < declaration_count; ++index) {
          const auto& record = preceding_group[index];
          const auto& declaration =
              free_surface_declarations[index];
          const auto* surface_energy = recordReal(record.values, FunctionalChannel::liquid_gas_surface_energy);
          const auto* young_energy = recordReal(record.values, FunctionalChannel::young_wall_energy);
          const auto* gravitational_energy = recordReal(record.values, FunctionalChannel::gravitational_energy);
          if (record.stamp.step != preceding_step ||
              record.stamp.time !=
                  preceding_group.front().stamp.time ||
              record.state_revision !=
                  preceding_state_revision ||
              record.extension_map_revision !=
                  preceding_extension_map_revision ||
              record.declaration.interface.interface_marker !=
                  declaration.interface.interface_marker ||
              svmp::FE::level_set::functionalGroupContentKey(
                  record.declaration) !=
                  svmp::FE::level_set::functionalGroupContentKey(
                  declaration) ||
              surface_energy == nullptr || young_energy == nullptr ||
              !std::isfinite(*surface_energy) ||
              !std::isfinite(*young_energy) ||
              record.geometry_revision.snapshot_revision_key ==
                  0u ||
              record.cut_topology_revision == 0u ||
              (gravitational_energy != nullptr) !=
                  ((declaration.switches & post::active_volume_energy_switch) != 0u)) {
            throw std::logic_error(
                "[svMultiPhysics::Application] The preceding accepted functional group has inconsistent ownership, order, provenance, or energy values.");
          }
          preceding_surface_wall_energy +=
              static_cast<double>(
                  *surface_energy) +
              static_cast<double>(
                  *young_energy);
          const auto set_key = static_cast<std::uint64_t>(
              record.declaration.interface.interface_marker);
          preceding_snapshot_set.emplace_back(
              set_key, record.geometry_revision.snapshot_revision_key);
          preceding_mesh_topology_set.emplace_back(
              set_key, record.geometry_revision.mesh_topology_revision);
          preceding_cut_topology_set.emplace_back(
              set_key, record.cut_topology_revision);
          if (gravitational_energy != nullptr) {
            if (preceding_gravitational_energy.has_value() ||
                !std::isfinite(
                    *gravitational_energy)) {
              throw std::logic_error(
                  "[svMultiPhysics::Application] Physical maintenance endpoint channels require at most one finite active-volume energy owner.");
            }
            preceding_gravitational_energy =
                static_cast<double>(
                    *gravitational_energy);
            active_volume_owner_interface_marker =
                record.declaration.interface.interface_marker;
          }
        }
        if (!std::isfinite(
                preceding_surface_wall_energy)) {
          throw std::overflow_error(
              "[svMultiPhysics::Application] The preceding accepted surface and wall energy sum is not finite.");
        }
        const auto preceding_snapshot_set_revision =
            svmp::FE::revisionSetDigest(preceding_snapshot_set);
        const auto preceding_mesh_topology_set_revision =
            svmp::FE::revisionSetDigest(preceding_mesh_topology_set);
        const auto preceding_cut_topology_set_revision =
            svmp::FE::revisionSetDigest(preceding_cut_topology_set);
        const std::array<std::pair<std::string, std::optional<svmp::FE::Real>>, 2> preceding_energies{{
            {"preceding_gravitational_energy", preceding_gravitational_energy},
            {"preceding_surface_wall_energy", preceding_surface_wall_energy},
        }};
        pending_accepted_step_physical_endpoint_channels =
            FE::level_set::maintenanceStepEndpointChannels(
                *post::maintenanceLedgerSchema(), account, preceding_energies);
        if (evaluate_free_surface_residual_work) {
          if (!pending_free_surface_residual_work_stage
                   .has_value() ||
              !account.maintenance_start.has_value()) {
            throw std::logic_error(
                "[svMultiPhysics::Application] Accepted residual work requires the staged operator endpoint and maintenance-chain start.");
          }
          const auto& residual_work_stage =
              *pending_free_surface_residual_work_stage;
          if (residual_work_stage.step != account.step ||
              residual_work_stage.attempt_index < 0 ||
              static_cast<std::uint64_t>(
                  residual_work_stage.attempt_index + 1) !=
                  account.attempt ||
              residual_work_stage.time != account.time ||
              residual_work_stage.dt != account.dt ||
              residual_work_stage.algebraic_state_revision !=
                  account.maintenance_start
                      ->algebraic_state_revision) {
            throw std::logic_error(
                "[svMultiPhysics::Application] Accepted residual-work stage does not match the physical maintenance-chain start.");
          }
          // The residual works by name, in the order of the residual-work
          // record's channels.
          auto& physical_channels =
              *pending_accepted_step_physical_endpoint_channels;
          const auto names = physical_channels.names("residual_work");
          const auto& works = residual_work_stage.channels;
          for (std::size_t index = 0u; index < names.size(); ++index) {
            physical_channels.set(names[index], works[index]);
          }
        }
        logLevelSetMaintenancePhysicalEndpointChannels(
            account,
            *pending_accepted_step_physical_endpoint_channels,
            preceding_step,
            preceding_time,
            preceding_state_revision,
            preceding_snapshot_set_revision,
            preceding_mesh_topology_set_revision,
            preceding_cut_topology_set_revision,
            preceding_extension_map_revision,
            declaration_count,
            preceding_surface_wall_energy,
            preceding_gravitational_energy,
            active_volume_owner_interface_marker);
      }
    }
  }
}

void EnergyParticipant::publishAcceptedEnergy(svmp::FE::timestepping::TimeHistory& h)
{
  bool accepted_complete_energy_record_connected = false;
  if (has_free_surface_functional) {
    const auto accepted_functional_extension_map_revision =
        current_extension_map_revision();
    const auto accepted_state_solution =
        captureFeOrderedVectorCollectively(
            h.u(), active_comm);
    std::vector<svmp::FE::Real>
        backward_euler_previous_solution;
    if (attempt_energy_law.has_value() &&
        svmp::FE::timestepping::energyLawIsEndpointDifference(*attempt_energy_law)) {
      // The state one lag back of the law's levels (after acceptance, lag L is
      // history slot L + 1).
      const int previous_slot =
          attempt_energy_law->deepestLag(svmp::FE::timestepping::EnergyLevelKind::State) + 1;
      if (h.historyDepth() < previous_slot) {
        throw std::runtime_error(
            "[svMultiPhysics::Application] Backward-Euler free-surface kinetic work requires two accepted-history slots.");
      }
      backward_euler_previous_solution =
          captureFeOrderedVectorCollectively(
              h.uPrevK(previous_slot), active_comm);
    }
    const auto accepted_state_revision =
        collectiveLevelSetMaintenanceAlgebraicRevision(
            accepted_state_solution,
            active_comm);
    if (pending_accepted_step_maintenance_energy_account
            .has_value()) {
      const auto& maintenance_account =
          *pending_accepted_step_maintenance_energy_account;
      const bool maintenance_endpoint_available =
          maintenance_account.maintenance_end.has_value();
      const auto maintenance_endpoint_revision =
          maintenance_endpoint_available
              ? maintenance_account.maintenance_end
                    ->algebraic_state_revision
              : 0u;
      const bool accepted_endpoint_matches_maintenance_end =
          maintenance_endpoint_available &&
          maintenance_endpoint_revision ==
              accepted_state_revision;
      // Map entry R2.145; rank 0 prints it.
      keepConsolePrecision();
      logRecord(LogRecord("LevelSetEnergyParticipant", "maintenance-to-accepted endpoint connection")
                    .diagnostic("level_set_maintenance_accepted_endpoint_connection")
                    .rootOnly()
                    .value("step", h.stepIndex())
                    .value("attempt", maintenance_account.attempt)
                    .boolean("maintenance_endpoint_available", maintenance_endpoint_available)
                    .value("maintenance_endpoint_algebraic_state_revision", maintenance_endpoint_revision)
                    .value("accepted_endpoint_algebraic_state_revision", accepted_state_revision)
                    .boolean("accepted_endpoint_matches_maintenance_end", accepted_endpoint_matches_maintenance_end)
                    .text("accepted_endpoint_match_scope", "algebraic_state_revision_only")
                    .boolean("subsequent_state_change_requires_separate_work",
                             maintenance_endpoint_available && !accepted_endpoint_matches_maintenance_end)
                    .boolean("complete_energy_record_connected", false));
    }
    bool backward_euler_kinetic_work_bound = true;
    // The accepted attempt's level, and its energy law where the participant holds one: the level must be resolved
    // where the endpoint-difference gate reads it, beside a held law.
    FE_ASSERT(!attempt_energy_law ||
              (attempt_time_level.has_value() &&
               attempt_time_level->status == svmp::FE::timestepping::AttemptTimeLevelStatus::Resolved));
    const auto accepted_functional_states =
        svmp::FE::level_set::recordAcceptedFunctionalGroups(
            *sim.fe_system,
            svmp::FE::level_set::FunctionalGroupEndpoint{
                .stamp = {.step = static_cast<std::uint64_t>(h.stepIndex()), .time = h.time(), .dt = h.dt()},
                .pre_maintenance_state_revision = pending_pre_maintenance_endpoint_state_revision,
                .state_revision = accepted_state_revision,
                .extension_map_revision = accepted_functional_extension_map_revision,
                .level = attempt_time_level.has_value() ? &attempt_time_level->level : nullptr,
                .law = attempt_energy_law ? &*attempt_energy_law : nullptr},
            svmp::FE::level_set::functionalGroupHistory(*sim.fe_system)
                .pendingStages(),
            std::span<const svmp::FE::Real>(
                accepted_state_solution.data(),
                accepted_state_solution.size()),
            std::span<const svmp::FE::Real>(
                backward_euler_previous_solution.data(),
                backward_euler_previous_solution.size()),
            functionalGroupCoverageTexts,
            &backward_euler_kinetic_work_bound);
    if (!backward_euler_kinetic_work_bound) {
      // The complete energy ledger cannot telescope across an unbound
      // kinetic-work record; it reports every later record as lacking a
      // complete preceding history.
      free_surface_energy_history_contiguous = false;
    }
    if (pending_accepted_step_maintenance_energy_account
            .has_value() &&
        pending_accepted_step_maintenance_energy_account
            ->maintenance_end.has_value()) {
      const auto declaration_count =
          free_surface_declarations.size();
      if (declaration_count == 0u ||
          accepted_functional_states.size() !=
              declaration_count) {
        throw std::logic_error(
            "[svMultiPhysics::Application] The accepted maintenance endpoint comparison requires a complete current functional group.");
      }
      const auto& maintenance_endpoint =
          *pending_accepted_step_maintenance_energy_account
               ->maintenance_end;
      double current_liquid_gas_surface_energy = 0.0;
      double current_solid_liquid_wall_energy = 0.0;
      std::optional<double> current_kinetic_energy;
      std::optional<double> current_gravitational_energy;
      std::vector<std::pair<std::uint64_t, std::uint64_t>>
          current_snapshot_set;
      std::vector<std::pair<std::uint64_t, std::uint64_t>>
          current_mesh_topology_set;
      std::vector<std::pair<std::uint64_t, std::uint64_t>>
          current_cut_topology_set;
      current_snapshot_set.reserve(declaration_count);
      current_mesh_topology_set.reserve(declaration_count);
      current_cut_topology_set.reserve(declaration_count);
      for (std::size_t index = 0u;
           index < declaration_count; ++index) {
        const auto& state =
            accepted_functional_states[index];
        const auto& declaration =
            free_surface_declarations[index];
        const auto* surface_energy = recordReal(state.values, FunctionalChannel::liquid_gas_surface_energy);
        const auto* young_energy = recordReal(state.values, FunctionalChannel::young_wall_energy);
        const auto* kinetic_energy = recordReal(state.values, FunctionalChannel::kinetic_energy);
        const auto* gravitational_energy = recordReal(state.values, FunctionalChannel::gravitational_energy);
        const bool energy_present = kinetic_energy != nullptr && gravitational_energy != nullptr;
        if (state.declaration.interface.interface_marker !=
                declaration.interface.interface_marker ||
            surface_energy == nullptr || young_energy == nullptr ||
            !std::isfinite(*surface_energy) ||
            !std::isfinite(*young_energy) ||
            state.cut_topology_revision == 0u ||
            energy_present !=
                ((declaration.switches & post::active_volume_energy_switch) != 0u)) {
          throw std::logic_error(
              "[svMultiPhysics::Application] The current accepted functional group cannot be paired with the maintenance endpoint.");
        }
        current_liquid_gas_surface_energy +=
            static_cast<double>(
                *surface_energy);
        current_solid_liquid_wall_energy +=
            static_cast<double>(
                *young_energy);
        const auto set_key =
            static_cast<std::uint64_t>(state.declaration.interface.interface_marker);
        current_snapshot_set.emplace_back(
            set_key, state.geometry_revision.snapshot_revision_key);
        current_mesh_topology_set.emplace_back(
            set_key, state.geometry_revision.mesh_topology_revision);
        current_cut_topology_set.emplace_back(
            set_key, state.cut_topology_revision);
        if (energy_present) {
          if (current_kinetic_energy.has_value() ||
              !std::isfinite(
                  *kinetic_energy) ||
              !std::isfinite(
                  *gravitational_energy)) {
            throw std::logic_error(
                "[svMultiPhysics::Application] The current accepted endpoint requires at most one finite active-volume energy owner.");
          }
          current_kinetic_energy =
              static_cast<double>(
                  *kinetic_energy);
          current_gravitational_energy =
              static_cast<double>(
                  *gravitational_energy);
        }
      }
      if (!std::isfinite(
              current_liquid_gas_surface_energy) ||
          !std::isfinite(
              current_solid_liquid_wall_energy) ||
          current_kinetic_energy.has_value() !=
              maintenance_endpoint.values[post::MaintenanceLedgerEndpointChannel::kinetic_energy].has_value() ||
          current_gravitational_energy.has_value() !=
              maintenance_endpoint.values[post::MaintenanceLedgerEndpointChannel::gravitational_energy]
                  .has_value() ||
          current_kinetic_energy.has_value() !=
              maintenance_endpoint.values[post::MaintenanceLedgerEndpointChannel::modeled_stored_energy]
                  .has_value()) {
        throw std::logic_error(
            "[svMultiPhysics::Application] The current accepted endpoint and maintenance endpoint have inconsistent stored-energy coverage.");
      }
      const auto current_snapshot_set_revision =
          svmp::FE::revisionSetDigest(current_snapshot_set);
      const auto current_mesh_topology_set_revision =
          svmp::FE::revisionSetDigest(current_mesh_topology_set);
      const auto current_cut_topology_set_revision =
          svmp::FE::revisionSetDigest(current_cut_topology_set);
      const double kinetic_energy_change =
          current_kinetic_energy.has_value()
              ? *current_kinetic_energy -
                    *maintenance_endpoint.values[post::MaintenanceLedgerEndpointChannel::kinetic_energy]
              : 0.0;
      const double gravitational_energy_change =
          current_gravitational_energy.has_value()
              ? *current_gravitational_energy -
                    *maintenance_endpoint.values[post::MaintenanceLedgerEndpointChannel::gravitational_energy]
              : 0.0;
      const double liquid_gas_surface_energy_change =
          current_liquid_gas_surface_energy -
          *maintenance_endpoint.values[post::MaintenanceLedgerEndpointChannel::liquid_gas_surface_energy];
      const double solid_liquid_wall_energy_change =
          current_solid_liquid_wall_energy -
          *maintenance_endpoint.values[post::MaintenanceLedgerEndpointChannel::solid_liquid_wall_energy];
      const bool modeled_energy_available =
          current_kinetic_energy.has_value() &&
          maintenance_endpoint.values[post::MaintenanceLedgerEndpointChannel::modeled_stored_energy].has_value();
      const double current_modeled_stored_energy =
          modeled_energy_available
              ? *current_kinetic_energy +
                    *current_gravitational_energy +
                    current_liquid_gas_surface_energy +
                    current_solid_liquid_wall_energy
              : 0.0;
      const double modeled_stored_energy_change =
          modeled_energy_available
              ? current_modeled_stored_energy -
                    *maintenance_endpoint.values[post::MaintenanceLedgerEndpointChannel::modeled_stored_energy]
              : 0.0;
      const std::array<double, 5> endpoint_energy_changes{{
          kinetic_energy_change,
          gravitational_energy_change,
          liquid_gas_surface_energy_change,
          solid_liquid_wall_energy_change,
          modeled_stored_energy_change,
      }};
      if (!std::all_of(
              endpoint_energy_changes.begin(),
              endpoint_energy_changes.end(),
              [](double value) {
                return std::isfinite(value);
              })) {
        throw std::overflow_error(
            "[svMultiPhysics::Application] The maintenance-to-current endpoint energy change is not finite.");
      }
      const bool algebraic_revision_matches =
          maintenance_endpoint.algebraic_state_revision ==
          accepted_state_revision;
      const bool snapshot_revision_matches =
          maintenance_endpoint.snapshot_set_revision ==
          current_snapshot_set_revision;
      const bool mesh_topology_revision_matches =
          maintenance_endpoint.mesh_topology_set_revision ==
          current_mesh_topology_set_revision;
      const bool cut_topology_revision_matches =
          maintenance_endpoint.cut_topology_set_revision ==
          current_cut_topology_set_revision;
      const bool extension_revision_matches =
          maintenance_endpoint.extension_map_revision ==
          accepted_functional_extension_map_revision;
      const bool stored_energy_endpoint_match_available =
          modeled_energy_available;
      const bool component_energy_matches =
          stored_energy_endpoint_match_available &&
          kinetic_energy_change == 0.0 &&
          gravitational_energy_change == 0.0 &&
          liquid_gas_surface_energy_change == 0.0 &&
          solid_liquid_wall_energy_change == 0.0;
      const bool stored_energy_endpoint_match =
          stored_energy_endpoint_match_available &&
          algebraic_revision_matches &&
          snapshot_revision_matches &&
          mesh_topology_revision_matches &&
          cut_topology_revision_matches &&
          extension_revision_matches &&
          component_energy_matches;
      const bool unclassified_post_maintenance_work_required =
          !stored_energy_endpoint_match;
      // Map entry R2.146; rank 0 prints it.
      keepConsolePrecision();
      logRecord(
          LogRecord("LevelSetEnergyParticipant", "maintenance-to-current functional endpoint")
              .diagnostic("level_set_maintenance_current_functional_endpoint")
              .rootOnly()
              .value("step", h.stepIndex())
              .value("attempt", pending_accepted_step_maintenance_energy_account->attempt)
              .value("maintenance_algebraic_state_revision", maintenance_endpoint.algebraic_state_revision)
              .value("current_algebraic_state_revision", accepted_state_revision)
              .boolean("algebraic_revision_matches", algebraic_revision_matches)
              .value("maintenance_snapshot_set_revision", maintenance_endpoint.snapshot_set_revision)
              .value("current_snapshot_set_revision", current_snapshot_set_revision)
              .boolean("snapshot_revision_matches", snapshot_revision_matches)
              .value("maintenance_mesh_topology_set_revision", maintenance_endpoint.mesh_topology_set_revision)
              .value("current_mesh_topology_set_revision", current_mesh_topology_set_revision)
              .boolean("mesh_topology_revision_matches", mesh_topology_revision_matches)
              .value("maintenance_cut_topology_set_revision", maintenance_endpoint.cut_topology_set_revision)
              .value("current_cut_topology_set_revision", current_cut_topology_set_revision)
              .boolean("cut_topology_revision_matches", cut_topology_revision_matches)
              .text("cut_topology_source", "accepted_functional_state")
              .boolean("maintenance_extension_map_revision_available",
                       maintenance_endpoint.extension_map_revision.has_value())
              .boolean("current_extension_map_revision_available", accepted_functional_extension_map_revision.has_value())
              .value("maintenance_extension_map_revision", maintenance_endpoint.extension_map_revision.value_or(0u))
              .value("current_extension_map_revision", accepted_functional_extension_map_revision.value_or(0u))
              .boolean("extension_revision_matches", extension_revision_matches)
              .boolean("kinetic_energy_change_available", current_kinetic_energy.has_value())
              .value("kinetic_energy_change", kinetic_energy_change)
              .boolean("gravitational_energy_change_available", current_gravitational_energy.has_value())
              .value("gravitational_energy_change", gravitational_energy_change)
              .value("liquid_gas_surface_energy_change", liquid_gas_surface_energy_change)
              .value("solid_liquid_wall_energy_change", solid_liquid_wall_energy_change)
              .boolean("modeled_stored_energy_change_available", modeled_energy_available)
              .value("modeled_stored_energy_change", modeled_stored_energy_change)
              .boolean("unclassified_post_maintenance_work_required", unclassified_post_maintenance_work_required)
              .boolean("stored_energy_endpoint_match_available", stored_energy_endpoint_match_available)
              .boolean("stored_energy_endpoint_match", stored_energy_endpoint_match)
              .boolean("complete_energy_record_connected", false));
    }

    svmp::FE::systems::EnergyBalanceCandidateBuilder complete_energy_build(
        free_surface_energy_ledger.catalogue());
    std::optional<svmp::FE::systems::EnergyBalanceCandidate>
        complete_energy_candidate;
    const auto aggregation_prolongations =
        sim.fe_system
            ->finalizedSmallCutAggregationProlongations();
    const auto aggregation_refresh_reports =
        sim.fe_system
            ->completedSmallCutAggregationRefreshReports();
    const auto aggregation_energy =
        svmp::FE::constraints::classifyAcceptedAggregationProjection(
            aggregation_prolongations,
            aggregation_refresh_reports,
            std::span<const svmp::FE::Real>(
                accepted_state_solution.data(),
                accepted_state_solution.size()),
            post::kAcceptedAggregationProjectionTexts);
    const char* const aggregation_text =
        "[svMultiPhysics::Application] Accepted aggregation energy classification differs across the active FE communicator.";
    const std::array<std::uint64_t, 5> aggregation_words{
        aggregation_energy.present ? 1u : 0u,
        aggregation_energy.neutral ? 1u : 0u,
        aggregation_energy.rootless ? 1u : 0u,
        static_cast<std::uint64_t>(aggregation_energy.rooted_row_count),
        static_cast<std::uint64_t>(aggregation_energy.installed_pin_count)};
    svmp::FE::systems::requireWordConsensus(
        aggregation_words, active_comm, aggregation_text);
    const std::array<svmp::FE::Real, 1> aggregation_residual{
        aggregation_energy.maximum_constraint_residual};
    svmp::FE::systems::requireCoefficientWordConsensus(
        aggregation_residual, active_comm, aggregation_text);

    const auto functional_history =
        svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history();
    const auto declaration_count =
        free_surface_declarations.size();
    const bool functional_history_aligned =
        acceptedGroupCount(functional_history.size(), declaration_count)
            .value_or(0u) >= 2u;
    complete_energy_build.require(
        functional_history_aligned,
        "two_complete_accepted_functional_endpoints");
    if (functional_history_aligned) {
      const auto previous_group_begin =
          functional_history.size() - 2u * declaration_count;
      const auto current_group_begin =
          functional_history.size() - declaration_count;
      const auto& energy_sources = post::freeSurfaceEnergyStepSources();
      std::array<std::vector<std::optional<svmp::FE::Real>>, 1> before_rows;
      std::array<std::vector<std::optional<svmp::FE::Real>>, 1> before_work_rows;
      std::array<std::vector<std::optional<svmp::FE::Real>>, 1> after_rows;
      std::array<std::vector<std::optional<svmp::FE::Real>>, 1> after_work_rows;
      const auto before_energy =
          svmp::FE::level_set::acceptedGroupBalanceEndpoint(
              functional_history.subspan(
                  previous_group_begin, declaration_count),
              energy_sources, before_rows[0], before_work_rows[0]);
      const auto after_energy =
          svmp::FE::level_set::acceptedGroupBalanceEndpoint(
              functional_history.subspan(
                  current_group_begin, declaration_count),
              energy_sources, after_rows[0], after_work_rows[0]);

      std::array<std::vector<std::optional<svmp::FE::Real>>, 1> residual_work_rows{
          std::vector<std::optional<svmp::FE::Real>>(
              post::freeSurfaceResidualWorkRecord().channels.size())};
      svmp::FE::systems::EndpointBalanceFacts facts{
          .transaction_id = free_surface_energy_transaction_sequence + 1u,
          .attempt = free_surface_energy_attempt,
          .preceding_history_complete = free_surface_energy_history_contiguous,
          .numerical_maintenance_absent =
              !pending_accepted_step_maintenance_energy_account
                   .has_value() ||
              pending_accepted_step_maintenance_energy_account
                      ->modeled_energy_breakdown
                      .numerical_maintenance_total.row_count == 0u,
          .aggregation_neutral = aggregation_energy.neutral,
          .aggregation_rootless = aggregation_energy.rootless,
      };
      if (pending_free_surface_residual_work_stage.has_value()) {
        residual_work_rows[0] =
            pending_free_surface_residual_work_stage->channels;
        facts.residual_work_state_revision =
            pending_free_surface_residual_work_stage
                ->algebraic_state_revision;
        facts.residual_work_level =
            pending_free_surface_residual_work_stage->time_level;
      }
      using State = svmp::FE::systems::EnergyBalanceRecordState;
      const std::array<svmp::FE::systems::EndpointRecordRead, 5> reads{{
          {State::Before, energy_sources.endpoint_record, before_rows},
          {State::PhysicalEndpoint, energy_sources.endpoint_record, after_rows},
          {State::After, energy_sources.endpoint_record, after_rows},
          {State::PhysicalEndpoint, energy_sources.endpoint_work_record, after_work_rows},
          {State::PhysicalEndpoint, &post::freeSurfaceResidualWorkRecord(), residual_work_rows},
      }};
      svmp::FE::RecordValues source_facts;
      source_facts
          .set(svmp::FE::level_set::kStageEvaluatedGroupFact, has_dynamic_contact_stage)
          .set(svmp::FE::level_set::kAggregationPresentFact, aggregation_energy.present);
      complete_energy_candidate =
          complete_energy_build.endpointBalance(
              post::freeSurfaceEnergyBalanceRequirements(), facts,
              before_energy, after_energy, reads,
              post::freeSurfaceResidualWorkRecord(),
              free_surface_residual_work_declarations,
              free_surface_boundary_energy_declaration, source_facts);
    }

    if (!complete_energy_candidate.has_value()) {
      const bool preceding_history_complete =
          free_surface_energy_history_contiguous;
      free_surface_energy_history_contiguous = false;
      const auto missing =
          complete_energy_build.missingRequirements();
      std::ostringstream missing_requirements;
      for (std::size_t index = 0u; index < missing.size(); ++index) {
        if (index != 0u) {
          missing_requirements << ',';
        }
        missing_requirements << missing[index];
      }
      // Map entry R2.132; rank 0 prints it.
      keepConsolePrecision();
      RecordValues record_values;
      record_values.set("step", h.stepIndex())
          .set("attempt", free_surface_energy_attempt)
          .set("preceding_history_complete", preceding_history_complete)
          .set("missing_requirement_count", missing.size())
          .set("missing_requirements", missing_requirements.str());
      setAggregationEnergy(record_values, aggregation_energy);
      logRecord(renderRecord(energyBalanceUnpublishedRecordLayout(),
                             record_values, true));
    } else {
      auto candidate = std::move(*complete_energy_candidate);
      const auto transaction_id =
          candidate.metadata.transaction_id;
      free_surface_energy_ledger.beginAttempt(candidate.metadata);
      free_surface_energy_ledger.stageBalance(
          std::move(candidate.values),
          std::move(candidate.sources),
          candidate.inputs);
      free_surface_energy_ledger.commitAttempt();
      free_surface_energy_transaction_sequence = transaction_id;
      accepted_complete_energy_record_connected = true;
      const auto& record =
          free_surface_energy_ledger.acceptedAttempts().back();
      // Map entries R2.132 and R2.131; rank 0 prints them.
      keepConsolePrecision();
      auto record_values =
          svmp::FE::systems::energyBalanceRecordValues(
              free_surface_energy_ledger.catalogue(), record);
      setAggregationEnergy(record_values, aggregation_energy);
      logRecord(renderRecord(energyBalanceAcceptedRecordLayout(),
                             record_values, true));
      logRecord(renderRecord(energyBalanceChannelSourcesRecordLayout(),
                             record_values, true));
    }
  }
  if (pending_free_surface_residual_work_stage.has_value()) {
    const auto& residual_work_stage =
        *pending_free_surface_residual_work_stage;
    const bool maintenance_chain_start_available =
        pending_accepted_step_maintenance_energy_account
                .has_value() &&
        pending_accepted_step_maintenance_energy_account
            ->maintenance_start.has_value();
    const bool maintenance_chain_start_matches =
        maintenance_chain_start_available &&
        pending_accepted_step_maintenance_energy_account
                ->maintenance_start
                ->algebraic_state_revision ==
            residual_work_stage.algebraic_state_revision;
    const auto& physical_channels =
        pending_accepted_step_physical_endpoint_channels;
    const bool physical_channel_connection_complete =
        physical_channels.has_value() &&
        std::ranges::all_of(
            physical_channels->names("residual_work"),
            [&](const std::string& name) {
              return physical_channels->real(name).has_value();
            });
    // Map entry R2.133; rank 0 prints it.
    keepConsolePrecision();
    logRecord(LogRecord("LevelSetEnergyParticipant", "residual work stage")
                  .diagnostic("free_surface_residual_work_stage")
                  .rootOnly()
                  .text("status", "accepted")
                  .value("step", residual_work_stage.step)
                  .value("attempt_index", residual_work_stage.attempt_index)
                  .value("time", residual_work_stage.time)
                  .value("dt", residual_work_stage.dt)
                  .value("algebraic_state_revision", residual_work_stage.algebraic_state_revision)
                  .boolean("maintenance_chain_start_available", maintenance_chain_start_available)
                  .boolean("maintenance_chain_start_matches", maintenance_chain_start_matches)
                  .boolean("physical_channel_connection_complete", physical_channel_connection_complete)
                  .value("accepted_state_convection_work",
                         *residual_work_stage.channels[residualWork(Channel::Convection)])
                  .value("accepted_state_pressure_continuity_work",
                         *residual_work_stage.channels[residualWork(Channel::PressureContinuity)])
                  .value("accepted_state_nonconservative_body_force_work",
                         *residual_work_stage.channels[residualWork(Channel::NonconservativeBodyForce)])
                  .value("accepted_state_weak_boundary_work",
                         *residual_work_stage.channels[residualWork(Channel::WeakBoundary)])
                  .value("accepted_state_vms_pspg_work", *residual_work_stage.channels[residualWork(Channel::VmsPspg)])
                  .value("accepted_state_cut_stabilization_work",
                         *residual_work_stage.channels[residualWork(Channel::CutStabilization)])
                  .value("accepted_state_ghost_penalty_work",
                         *residual_work_stage.channels[residualWork(Channel::GhostPenalty)])
                  .boolean("complete_energy_record_connected", accepted_complete_energy_record_connected));
    pending_free_surface_residual_work_stage.reset();
  }
}

void EnergyParticipant::recordRejectedAttempt(
    const svmp::FE::timestepping::TimeHistory& h,
    svmp::FE::timestepping::StepRejectReason reason)
{
  if (complete_free_surface_energy_connector_available &&
      free_surface_energy_history_contiguous) {
    const auto functional_history =
        svmp::FE::level_set::functionalGroupHistory(std::as_const(*sim.fe_system)).history();
    const auto declaration_count =
        free_surface_declarations.size();
    if (h.stepIndex() < 0 ||
        acceptedGroupCount(functional_history.size(), declaration_count)
                .value_or(0u) == 0u) {
      throw std::logic_error(
          "[svMultiPhysics::Application] A rejected free-surface energy attempt requires one complete accepted functional endpoint.");
    }
    std::vector<std::optional<svmp::FE::Real>> before_row;
    std::vector<std::optional<svmp::FE::Real>> before_work_row;
    const auto before =
        svmp::FE::level_set::acceptedGroupBalanceEndpoint(
            functional_history.last(declaration_count),
            post::freeSurfaceEnergyStepSources(), before_row,
            before_work_row);
    const auto accepted_step =
        static_cast<std::uint64_t>(h.stepIndex());
    const double accepted_time_scale = std::max(
        {1.0,
         std::abs(before.accepted_time),
         std::abs(h.time())});
    const double accepted_time_tolerance =
        64.0 * std::numeric_limits<double>::epsilon() *
        accepted_time_scale;
    if (before.accepted_step != accepted_step ||
        std::abs(before.accepted_time - h.time()) >
            accepted_time_tolerance ||
        !free_surface_energy_attempt_step.has_value() ||
        *free_surface_energy_attempt_step != h.stepIndex() ||
        free_surface_energy_attempt == 0u) {
      throw std::logic_error(
          "[svMultiPhysics::Application] Rejected free-surface energy provenance does not match the restored accepted endpoint and solve attempt.");
    }
    if (free_surface_energy_transaction_sequence ==
        std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error(
          "[svMultiPhysics::Application] Free-surface energy transaction identifier overflowed.");
    }
    const auto ledger_reason =
        svmp::FE::timestepping::energyBalanceRejectionReason(reason);
    if (!ledger_reason.has_value()) {
      throw std::invalid_argument(
          "Free-surface energy rejection received an unknown time-loop reason.");
    }
    // The time level of the rejected attempt; the time loop numbers the
    // attempts of a step from zero, the ledger from one.
    const auto attempt_level =
        svmp::FE::timestepping::endpointTimeLevel(
            transient_scheme.stage_capabilities,
            transient_scheme.stage_record_name,
            sim.fe_system->temporalOrder(),
            h,
            static_cast<int>(free_surface_energy_attempt - 1u));
    auto metadata =
        svmp::FE::systems::unstagedAttemptMetadata(
            free_surface_energy_ledger.catalogue(),
            free_surface_energy_transaction_sequence + 1u,
            free_surface_energy_attempt,
            attempt_level,
            before);
    const auto transaction_id = metadata.transaction_id;
    free_surface_energy_ledger.beginAttempt(
        std::move(metadata));
    free_surface_energy_ledger.rejectUnstagedAttempt(
        *ledger_reason);
    free_surface_energy_transaction_sequence = transaction_id;
    const auto& record =
        free_surface_energy_ledger.rejectedAttempts().back();
    // Map entry R2.132; rank 0 prints it.
    keepConsolePrecision();
    auto record_values =
        svmp::FE::systems::energyBalanceRecordValues(
            free_surface_energy_ledger.catalogue(), record);
    record_values.set("time_loop_rejection_reason", stepRejectReasonName(reason))
        .set("topology_change_mapped_to_preaccept",
             reason == svmp::FE::timestepping::StepRejectReason::CutTopologyChanged);
    logRecord(renderRecord(energyBalanceRejectedRecordLayout(),
                           record_values, true));
  } else if (complete_free_surface_energy_connector_available) {
    RecordValues record_values;
    record_values.set("step", h.stepIndex() + 1)
        .set("attempt", free_surface_energy_attempt)
        .set("time_loop_rejection_reason", stepRejectReasonName(reason));
    logRecord(renderRecord(energyBalanceUnpublishedRejectionRecordLayout(),
                           record_values, true));
  }
}

void EnergyParticipant::clearPendingAccount() noexcept
{
  pending_pre_maintenance_endpoint_state_revision = 0u;
  pending_accepted_step_maintenance_energy_account.reset();
  pending_accepted_step_physical_endpoint_channels.reset();
}

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
