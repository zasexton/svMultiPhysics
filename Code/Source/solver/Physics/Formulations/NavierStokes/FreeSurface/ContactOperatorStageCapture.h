/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#pragma once

/**
 * @file ContactOperatorStageCapture.h
 * @ingroup fe_timestepping
 * @brief Capture of a converged operator stage: the time level the
 *        integrator issued for a solve attempt whose stage it requires to be
 *        captured exactly, with the base mesh revision, the exact field
 *        slices of the stage state that a later reconstruction overlays and
 *        their cross-rank consensus, and the time level of the contact stage
 *        of an attempt (the attempt's endpoint, or the captured stage).
 *
 * The fields are those of the declared interfaces with a dynamic contact law
 * (level set and velocity), and the boundary fingerprint covers their walls.
 */

#include "FE/Core/Types.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/FreeSurfaceRecordTypes.h"
#include "FE/Systems/OperatorStageMetadata.h"
#include "FE/Systems/SystemCollectives.h"
#include "FE/TimeStepping/TimeHistory.h"
#include "FE/TimeStepping/TimeLoop.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace svmp::FE {
namespace assembly {
class IMeshAccess;
} // namespace assembly
namespace backends {
class GenericVector;
} // namespace backends
namespace systems {
class FESystem;
} // namespace systems

} // namespace svmp::FE

namespace svmp::Physics::formulations::navier_stokes::free_surface {

/// The exact values of one field of an operator-stage state.
struct DynamicContactOperatorStageFieldSlice {
  FE::FieldId field{FE::INVALID_FIELD_ID};
  FE::GlobalIndex offset{0};
  FE::GlobalIndex count{0};
  std::vector<FE::Real> values{};
};

/// The retained field slices of an operator-stage state.
struct DynamicContactOperatorStageState {
  FE::GlobalIndex full_state_size{0};
  std::vector<DynamicContactOperatorStageFieldSlice> fields{};
};

/// One captured operator stage: the time level the integrator issued for the
/// attempt, the stage's base mesh revision, the wall fingerprint and the
/// retained field slices.
struct DynamicContactOperatorStageCapture {
  FE::systems::OperatorStageMeasurementMetadata time_level{};
  FE::timestepping::CandidateStageMeshRevision mesh_revision{};
  std::uint64_t contact_wall_boundary_fingerprint{0u};
  DynamicContactOperatorStageState operator_stage_state{};
};

/// The base mesh and coordinate frame of @p captured still match
/// @p live_mesh (generated-domain epochs may advance).
[[nodiscard]] bool dynamicContactStageMeshRevisionMatches(
    const FE::timestepping::CandidateStageMeshRevision& captured,
    const FE::assembly::IMeshAccess& live_mesh);

/// Rank-local fingerprint of the boundary faces of the dynamic-contact walls
/// of @p declarations.
[[nodiscard]] std::uint64_t dynamicContactWallBoundaryFingerprint(
    const FE::assembly::IMeshAccess& mesh,
    std::span<const FreeSurfaceDiscreteFunctionalDeclaration>
        declarations);

/// The captured mesh revision and wall fingerprint match @p live_mesh.
[[nodiscard]] bool dynamicContactStageProvenanceMatches(
    const DynamicContactOperatorStageCapture& captured,
    const FE::assembly::IMeshAccess& live_mesh,
    std::span<const FreeSurfaceDiscreteFunctionalDeclaration>
        declarations);

/// The capture of a complete, temporal-order-one candidate stage whose
/// issued time level requires exact capture, with state and rate vectors of
/// @p expected_state_size entries, and whose times and integrator parameters
/// agree (throws std::invalid_argument otherwise).
[[nodiscard]] DynamicContactOperatorStageCapture
makeDynamicContactOperatorStageCapture(
    const FE::timestepping::CandidateStageObservation& observation,
    FE::GlobalIndex expected_state_size);

/// The exact owned values of the level-set and velocity fields of the
/// dynamic-contact declarations in @p state, agreed on every rank.
[[nodiscard]] DynamicContactOperatorStageState
captureDynamicContactOperatorStageState(
    const FE::systems::FESystem& system,
    std::span<const FreeSurfaceDiscreteFunctionalDeclaration>
        declarations,
    const FE::backends::GenericVector& state,
    const FE::systems::CollectiveCommunicator& comm);

/// Writes the retained slices of @p exact_state into @p stage_solution after
/// checking them against the current field layout.
void overlayDynamicContactOperatorStageState(
    const FE::systems::FESystem& system,
    std::span<const FreeSurfaceDiscreteFunctionalDeclaration>
        declarations,
    const DynamicContactOperatorStageState& exact_state,
    std::span<FE::Real> stage_solution);

/// Requires the metadata and values of @p observation to be bitwise
/// identical on every rank of @p comm.
void requireDynamicContactOperatorStageObservationConsensus(
    const DynamicContactOperatorStageCapture& observation,
    const FE::systems::CollectiveCommunicator& comm);

/// The time level of the contact stage of the current attempt of @p history
/// (FE::timestepping::resolveAttemptTimeLevel): the attempt's endpoint level
/// when @p capabilities certify an endpoint stage, the level of @p captured
/// when they require exact capture; each refusal is std::logic_error with
/// its text.
[[nodiscard]] FE::systems::OperatorStageMeasurementMetadata
resolveFreeSurfaceContactStageTimeLevel(
    const FE::systems::OperatorStageCapabilities& capabilities,
    std::string_view record_name,
    int temporal_order,
    const FE::timestepping::TimeHistory& history,
    int expected_attempt_index,
    const std::optional<DynamicContactOperatorStageCapture>& captured);

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
