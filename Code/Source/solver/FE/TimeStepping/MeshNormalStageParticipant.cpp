/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "TimeStepping/MeshNormalStageParticipant.h"

#include "Backends/Interfaces/GenericVector.h"
#include "Systems/FESystem.h"
#include "Systems/MeshNormalConstraintStageMeasurements.h"

#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace svmp {
namespace FE {
namespace timestepping {

void requireMeshNormalStageSchemeCoverage(
    std::uint64_t declaration_count,
    bool scheme_supported,
    std::string_view scheme_name,
    int temporal_order)
{
  if (declaration_count == 0u || scheme_supported) {
    return;
  }
  throw std::runtime_error(
      "[svMultiPhysics::Application] Registered fitted-ALE operator-stage "
      "normal measurements require a supported temporal-order-one scheme "
      "before the transient TimeLoop starts; scheme='" +
      std::string(scheme_name) + "' temporal_order=" +
      std::to_string(temporal_order) + " declaration_count=" +
      std::to_string(declaration_count) +
      ". Supported schemes are BackwardEuler, DG0, and first-order "
      "GeneralizedAlpha.");
}

MeshNormalStageParticipant::MeshNormalStageParticipant(
    const MeshNormalStageContext& context)
    : context_(context)
{
  const auto fitted_ale_operator_stage_declarations =
      systems::meshNormalConstraintStageMeasurements(*context_.system)
          .fittedALENormalOperatorStageMeasurementDeclarations();
  const auto [minimum_fitted_ale_measurement_count,
              maximum_fitted_ale_measurement_count] =
      systems::collectiveMinMaxUint64(
          static_cast<std::uint64_t>(
              fitted_ale_operator_stage_declarations.size()),
          context_.comm);
  if (minimum_fitted_ale_measurement_count !=
      maximum_fitted_ale_measurement_count) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Fitted-ALE operator-stage normal "
        "measurement declaration count differs across the active FE "
        "communicator.");
  }
  const bool local_fitted_ale_operator_stage_scheme_supported =
      context_.system->temporalOrder() == 1 &&
      context_.stage_capabilities.observation_available;
  const auto [minimum_fitted_ale_scheme_supported,
              maximum_fitted_ale_scheme_supported] =
      systems::collectiveMinMaxUint64(
          local_fitted_ale_operator_stage_scheme_supported ? 1u : 0u,
          context_.comm);
  if (minimum_fitted_ale_scheme_supported !=
      maximum_fitted_ale_scheme_supported) {
    throw std::runtime_error(
        "[svMultiPhysics::Application] Fitted-ALE operator-stage "
        "measurement scheme support differs across the active FE "
        "communicator.");
  }
  const bool fitted_ale_operator_stage_scheme_supported =
      maximum_fitted_ale_scheme_supported == 1u;
  evaluate_fitted_ale_operator_stage =
      maximum_fitted_ale_measurement_count != 0u &&
      fitted_ale_operator_stage_scheme_supported;
  fitted_ale_operator_stage_state_size =
      context_.system->dofHandler().getNumDofs();
  requireMeshNormalStageSchemeCoverage(
      maximum_fitted_ale_measurement_count,
      fitted_ale_operator_stage_scheme_supported,
      context_.scheme_name,
      context_.system->temporalOrder());
}

StepHook MeshNormalStageParticipant::hooks() const noexcept
{
  return evaluate_fitted_ale_operator_stage ? StepHook::CandidateStage
                                            : StepHook::None;
}

void MeshNormalStageParticipant::onCandidateStage(
    const CandidateStageObservation& observation)
{
  // The level the integrator issued for this attempt: of the run's own
  // integrator, observed, at temporal order one and in the parameter shape
  // its answers certify.
  const auto& level = observation.time_level;
  const bool local_stage_ready =
      candidateStageObservationReady(observation,
                                     fitted_ale_operator_stage_state_size) &&
      level.capabilities == context_.stage_capabilities &&
      level.capabilities.observation_available &&
      level.capabilities.exact_capture_required ==
          !level.integrator_parameters.empty() &&
      level.temporal_order == 1;
  if (systems::collectiveAnyTrue(!local_stage_ready, context_.comm)) {
    if (!local_stage_ready) {
      throw std::runtime_error(
          "[svMultiPhysics::Application] Fitted-ALE operator-stage "
          "measurement requires matching temporal-order-one stage "
          "state/rate vectors, scheme coordinates, and a complete "
          "rank-local mesh revision stamp.");
    }
    throw std::runtime_error(
        "[svMultiPhysics::Application] Another active FE "
        "communicator rank rejected fitted-ALE operator-stage "
        "measurement readiness.");
  }

  const auto stage_state_revision =
      context_.state_fingerprint(*observation.state_vector);
  const auto stage_rate_revision =
      context_.state_fingerprint(*observation.rate_vector);

  std::optional<systems::SystemStateView> stage_state;
  std::optional<systems::OperatorStageMeasurementMetadata> stage_metadata;
  std::exception_ptr local_stage_construction_failure;
  try {
    stage_state.emplace();
    stage_state->time = level.state_time;
    stage_state->dt = level.dt;
    stage_state->effective_dt = level.dt;
    stage_state->dt_prev = level.dt;
    stage_state->u_vector = observation.state_vector;
    stage_state->u_prev_vector = observation.rate_vector;
    stage_state->u_prev2 = {};
    stage_state->u_prev2_vector = nullptr;
    stage_state->u_history = {};
    stage_state->dt_history = {};

    // The issued level with the revisions this participant certifies.
    auto metadata = level;
    metadata.state_revision = stage_state_revision;
    metadata.rate_revision = stage_rate_revision;
    stage_metadata.emplace(std::move(metadata));
  } catch (...) {
    local_stage_construction_failure = std::current_exception();
  }
  if (systems::collectiveAnyTrue(
          local_stage_construction_failure != nullptr, context_.comm)) {
    if (local_stage_construction_failure != nullptr) {
      std::rethrow_exception(local_stage_construction_failure);
    }
    throw std::runtime_error(
        "[svMultiPhysics::Application] Another active FE "
        "communicator rank could not construct fitted-ALE "
        "operator-stage measurement metadata.");
  }
  systems::meshNormalConstraintStageMeasurements(*context_.system)
      .stageFittedALENormalOperatorStageMeasurements(
          *stage_state, std::move(*stage_metadata));
}

void MeshNormalStageParticipant::discardCandidate() noexcept
{
  systems::meshNormalConstraintStageMeasurements(*context_.system)
      .discardPendingFittedALENormalOperatorStageMeasurements();
}

void MeshNormalStageParticipant::commitAccepted(const TimeHistory& h)
{
  if (evaluate_fitted_ale_operator_stage) {
    systems::meshNormalConstraintStageMeasurements(*context_.system)
        .commitPendingFittedALENormalOperatorStageMeasurements(
            static_cast<std::uint64_t>(h.stepIndex()),
            static_cast<Real>(h.time()),
            static_cast<Real>(h.dt()));
  }
}

} // namespace timestepping
} // namespace FE
} // namespace svmp
