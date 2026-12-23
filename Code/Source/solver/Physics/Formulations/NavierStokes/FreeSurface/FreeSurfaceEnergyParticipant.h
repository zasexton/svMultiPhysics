/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_PHYSICS_FREE_SURFACE_ENERGYPARTICIPANT_H
#define SVMP_PHYSICS_FREE_SURFACE_ENERGYPARTICIPANT_H

/**
 * @file FreeSurfaceEnergyParticipant.h
 * @brief Step participant of the free-surface energy account of a level-set
 *        run including
 *        the
 *        functional and residual-work declarations of the run, the
 *        endpoint residual-work stage of each candidate, the initial
 *        functional baseline, the accepted-step maintenance energy account
 *        and physical-endpoint channels, the accepted functional record and
 *        the complete energy ledger with its accepted and rejected records.
 */

#include "FE/Backends/Interfaces/GenericVector.h"
#include "FE/Core/LogRecord.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "FE/LevelSet/EnergyBalanceStepParticipant.h"
#include "FE/LevelSet/Maintenance/MaintenanceSubstageLedger.h"
#include "FE/Systems/EnergyBalanceLedger.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/OperatorStageMetadata.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"
#include "FE/TimeStepping/StepContext.h"
#include "FE/TimeStepping/DiscreteEnergyLaw.h"
#include "FE/TimeStepping/StepController.h"
#include "FE/TimeStepping/StepIntegration.h"
#include "FE/TimeStepping/StepParticipants.h"
#include "FE/TimeStepping/TimeHistory.h"
#include "FE/TimeStepping/TimeLoop.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace svmp::Physics::formulations::navier_stokes::free_surface {

/**
 * Log the physical-endpoint channels of an accepted-step account (map entry
 * R2.139; rank 0 prints it): @p channels as
 * FE::level_set::maintenanceStepEndpointChannels returned them for
 * @p account, with the values of the preceding accepted group.
 */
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
    std::optional<int> active_volume_owner_interface_marker);

class EnergyParticipant final
    : public svmp::FE::timestepping::IStepParticipant,
      private svmp::FE::timestepping::StepContext {
public:
  struct FreeSurfaceResidualWorkStage {
    std::uint64_t step{0u};
    int attempt_index{-1};
    double time{0.0};
    double dt{0.0};
    std::uint64_t algebraic_state_revision{0u};
    std::vector<svmp::FE::systems::ResidualWorkPairing>
        pairings{};
    /// The row of post::freeSurfaceResidualWorkRecord(): each channel's step
    /// work, absent until staged.
    std::vector<std::optional<svmp::FE::Real>> channels =
        std::vector<std::optional<svmp::FE::Real>>(
            post::freeSurfaceResidualWorkRecord().channels.size());
    /// The time level of the observed stage.
    svmp::FE::systems::OperatorStageMeasurementMetadata time_level{};
  };
  /// Reads the free-surface functional, residual-work and exterior-boundary
  /// energy declarations and checks them on the active FE communicator
  /// (collective); allocates the residual-work vector when residual work
  /// is evaluated: when the run's energy law is evaluated
  /// (energy_law_evaluated).
  explicit EnergyParticipant(const svmp::FE::timestepping::StepContext& context);

  /// CandidateStage and SupportInstalled when residual work is evaluated;
  /// None otherwise.
  [[nodiscard]] svmp::FE::timestepping::StepHook hooks() const noexcept override;

  /// A support installed for the attempt replaces the layout the residual
  /// scratch is sized to: the scratch is re-created at the next candidate
  /// stage, inside one phase agreement.
  void onSupportInstalled(
      const svmp::FE::timestepping::SupportInstallation& installation) override;

  /// Assembles, with the attempt's integrator, and stages the residual work
  /// of a converged operator stage at which the attempt's energy law is
  /// sampled (collective).
  void onCandidateStage(
      const svmp::FE::timestepping::CandidateStageObservation& observation)
      override;

  /// Requires that no residual-work stage survived into a new attempt.
  void requireNoResidualWorkStageAtStepStart() const;

  /// Counts the energy attempts of the step of @p h and holds the energy law,
  /// the integration and the level the run's integrator issues for the
  /// attempt @p h holds.
  void beginAttempt(const svmp::FE::timestepping::TimeHistory& h);

  /// Records the initial functional baseline once, before the first solve.
  void recordInitialBaseline(svmp::FE::timestepping::TimeHistory& h);

  /// Requires one staged residual-work record of the prospective accepted
  /// step on every rank (collective).
  void requireStagedResidualWorkForAcceptance(
      const svmp::FE::timestepping::TimeHistory& h,
      std::uint64_t step_acceptance_attempt);

  /// Requires the staged residual-work record at commit-ready (collective).
  void requireStagedResidualWorkAtCommitReady(
      const svmp::FE::timestepping::TimeHistory& h,
      std::uint64_t step_acceptance_attempt);

  /// Logs and drops the residual-work stage of a discarded candidate.
  void discardCandidate();

  /// Requires the accepted step to match its staged residual-work record.
  void requireAcceptedResidualWorkStage(
      const svmp::FE::timestepping::TimeHistory& h);

  /// Records the pre-maintenance endpoint revision of the accepted step and
  /// binds the pending contact stages of the functional group store to it
  /// (collective).
  void bindAcceptedEndpoint(svmp::FE::timestepping::TimeHistory& h);

  /// Aggregates the accepted-step maintenance energy account from the
  /// maintenance work ledger and evaluates its physical-endpoint channels.
  void recordAcceptedStepMaintenanceAccount(
      const svmp::FE::timestepping::TimeHistory& h,
      const FE::level_set::MaintenanceSubstageLedger&
          level_set_maintenance_work,
      std::size_t pending_phase_accepted_attempt_begin,
      std::size_t pending_phase_accepted_row_begin,
      std::uint64_t step_acceptance_attempt);

  /// Records the accepted functionals of @p h with the pending contact
  /// stages of the functional group store and publishes the complete energy
  /// record and the accepted residual work (collective).
  void publishAcceptedEnergy(svmp::FE::timestepping::TimeHistory& h);

  /// Records a rejected energy attempt of the step after @p h.
  void recordRejectedAttempt(
      const svmp::FE::timestepping::TimeHistory& h,
      svmp::FE::timestepping::StepRejectReason reason);

  /// Forgets the pending accepted-step account.
  void clearPendingAccount() noexcept;

  svmp::FE::systems::EnergyBalanceLedger free_surface_energy_ledger{
      post::freeSurfaceEnergyBalanceCatalogue()};
  std::uint64_t free_surface_energy_transaction_sequence{0u};
  bool free_surface_energy_history_contiguous{true};
  std::uint64_t free_surface_energy_attempt{0u};
  std::optional<int> free_surface_energy_attempt_step{};

  std::span<const svmp::FE::level_set::FunctionalGroupDeclaration>
      free_surface_declarations{};
  svmp::FE::level_set::FunctionalGroupCoverage
      free_surface_acceptance_coverage{};
  bool has_free_surface_functional{false};
  bool has_dynamic_contact_stage{false};
  std::span<const svmp::FE::systems::ResidualWorkDeclaration>
      free_surface_residual_work_declarations{};
  const std::optional<svmp::FE::systems::ExternalWorkCoverage>&
      free_surface_boundary_energy_declaration;
  bool evaluate_free_surface_residual_work{false};
  /// The run's integrator observes its attempts at their end
  /// (capabilitiesObserveAttemptEnd on the issued row) and issues the attempt
  /// the history holds at construction an endpoint-difference energy law.  The
  /// history and the source are read only when the row part holds; no
  /// history, or a default source, issues no law.
  bool energy_law_evaluated{false};
  /// The energy law the run's integrator issued for the current attempt, held
  /// from beginAttempt; absent unless energy_law_evaluated.
  std::optional<svmp::FE::timestepping::DiscreteEnergyLaw> attempt_energy_law{};
  /// The current attempt's integrator and stage map, held from beginAttempt;
  /// absent unless residual work is evaluated and the held law has the
  /// endpoint-difference form.
  std::optional<svmp::FE::timestepping::StepIntegration> attempt_integration{};
  /// The level of the current attempt as the run's integrator issues it,
  /// resolved from beginAttempt (resolveAttemptTimeLevel; the default level
  /// unless Resolved); the publication records the accepted attempt at it.
  std::optional<svmp::FE::timestepping::AttemptTimeLevel> attempt_time_level{};
  bool complete_free_surface_energy_connector_available{false};
  std::optional<FreeSurfaceResidualWorkStage>
      pending_free_surface_residual_work_stage;
  std::unique_ptr<svmp::FE::backends::GenericVector>
      free_surface_residual_work_scratch;
  bool initial_free_surface_functional_baseline_recorded{true};

  std::uint64_t pending_pre_maintenance_endpoint_state_revision{0u};
  std::optional<FE::level_set::MaintenanceStepAccount>
      pending_accepted_step_maintenance_energy_account;
  std::optional<svmp::FE::RecordValues>
      pending_accepted_step_physical_endpoint_channels;

private:
  /// True when a support was installed after the residual scratch was
  /// created.
  bool residual_work_scratch_stale{false};
};

} // namespace svmp::Physics::formulations::navier_stokes::free_surface

#endif // SVMP_PHYSICS_FREE_SURFACE_ENERGYPARTICIPANT_H
