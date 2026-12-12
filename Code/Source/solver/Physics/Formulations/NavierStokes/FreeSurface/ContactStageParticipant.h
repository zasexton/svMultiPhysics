/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#pragma once

/**
 * @file ContactStageParticipant.h
 * @ingroup fe_level_set
 * @brief Step participant of the accepted contact stages of level-set
 *        interfaces with a dynamic contact law: the exact capture of each
 *        solve attempt's operator stage when the run's integrator requires
 *        it (ContactOperatorStageCapture.h), the collective time level of
 *        the contact stage, the pending accepted contact stages of a
 *        candidate (ContactLineStageObservables.h) and their binding to the
 *        accepted endpoint.
 *
 * The contact-stage candidate is built by the application inside its
 * level-set geometry transaction and stored in the pending members below.
 */

#include "FE/Core/Types.h"
#include "FE/LevelSet/LevelSetWallContactConstraint.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/FreeSurfaceRecordTypes.h"
#include "FE/Systems/AcceptedStageRecords.h"
#include "FE/Systems/OperatorStageMetadata.h"
#include "FE/Systems/SystemCollectives.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/ContactOperatorStageCapture.h"
#include "FE/TimeStepping/StepContext.h"
#include "FE/TimeStepping/StepParticipants.h"
#include "FE/TimeStepping/TimeHistory.h"
#include "FE/TimeStepping/TimeLoop.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace svmp::Physics::formulations::navier_stokes::free_surface {

/// Thrown when the finalized endpoint state is not the one the accepted
/// contact stages were reconstructed from
/// (FE::systems::requireEndpointUnchanged).
inline constexpr const char* kAcceptedContactStageEndpointChangedText =
    "[svMultiPhysics::Application] The finalized endpoint state differs from the endpoint used to reconstruct accepted contact-stage provenance.";

/// The texts of the binding of the accepted contact stages to the accepted
/// endpoint revision (FE::systems::bindAcceptedStagesToEndpointRevision).
inline constexpr FE::systems::EndpointBindingTexts
    kAcceptedContactStageBindingTexts{
        .endpoint_revision =
            "[svMultiPhysics::Application] The pre-maintenance endpoint state revision must be nonzero and identical across the FE communicator.",
        .coverage =
            "[svMultiPhysics::Application] Accepted contact-stage binding coverage differs across the FE communicator.",
        .storage_phase = "accepted_contact_stage_bound_revision_storage",
        .stage_revision =
            "[svMultiPhysics::Application] Accepted contact-stage composite revision differs across the FE communicator.",
    };

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
class ContactStageParticipant final
    : public svmp::FE::timestepping::IStepParticipant,
      private svmp::FE::timestepping::StepContext {
public:
  /// @p has_dynamic_contact_stage: a dynamic contact law is declared on
  /// every rank; @p free_surface_declarations: the FE system's free-surface
  /// functional declarations; @p fitted_ale_operator_stage_state_size: the
  /// FE state size.  Throws when the run's integrator requires exact stage
  /// capture of an FE system that is not of temporal order one.
  ContactStageParticipant(
      const svmp::FE::timestepping::StepContext& context,
      bool has_dynamic_contact_stage,
      std::span<const FreeSurfaceDiscreteFunctionalDeclaration>
          free_surface_declarations,
      svmp::FE::GlobalIndex fitted_ale_operator_stage_state_size);

  /// CandidateStage when the operator stage of each attempt is captured.
  [[nodiscard]] svmp::FE::timestepping::StepHook hooks() const noexcept override;

  /// Captures the operator stage of a solve attempt whose issued time level
  /// requires exact capture (collective).
  void onCandidateStage(
      const svmp::FE::timestepping::CandidateStageObservation& observation)
      override;

  /// Counts the solve attempts of the step of @p h and requires that no
  /// observation survived the previous attempt (collective).
  void beginAttempt(const svmp::FE::timestepping::TimeHistory& h);

  /// The time level of the contact stage of the current attempt of
  /// @p history, validated and agreed on the active FE communicator
  /// (collective).
  [[nodiscard]] svmp::FE::systems::OperatorStageMeasurementMetadata
  resolveTimeLevelCollectively(
      const svmp::FE::timestepping::TimeHistory& history,
      int expected_attempt_index,
      std::string_view phase);

  /// Forgets the pending accepted contact stages.
  void clearPendingProvenance() noexcept;

  /// Requires the pending stages' endpoint to be @p endpoint_solution and
  /// binds them to @p pending_pre_maintenance_endpoint_state_revision
  /// (collective).
  void bindAcceptedStagesToEndpoint(
      std::span<const svmp::FE::Real> endpoint_solution,
      std::uint64_t pending_pre_maintenance_endpoint_state_revision);

  bool has_dynamic_contact_stage{false};
  std::span<const FreeSurfaceDiscreteFunctionalDeclaration>
      free_surface_declarations{};
  svmp::FE::GlobalIndex fitted_ale_operator_stage_state_size{0};
  bool capture_dynamic_contact_operator_stage{false};
  std::optional<DynamicContactOperatorStageCapture>
      pending_dynamic_contact_operator_stage_capture;
  std::optional<int> dynamic_contact_solve_attempt_step;
  int dynamic_contact_solve_attempt_index{-1};
  std::vector<FreeSurfaceAcceptedContactStageState>
      pending_contact_stages;
  std::vector<svmp::FE::level_set::LevelSetWallContactConstraint>
      pending_contact_stage_constraints;
  std::vector<svmp::FE::Real> pending_contact_stage_solution;
  std::uint64_t
      pending_contact_stage_endpoint_algebraic_revision{0u};
};
#endif

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
