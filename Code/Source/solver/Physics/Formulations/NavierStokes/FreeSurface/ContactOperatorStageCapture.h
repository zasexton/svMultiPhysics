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
 *        captured exactly, with the base mesh revision and the exact field
 *        slices of the stage state (FE::systems::captureFieldSlicesCollectively)
 *        that a later reconstruction overlays, and the time level of the
 *        contact stage of an attempt (the attempt's endpoint, or the captured
 *        stage).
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
} // namespace svmp::FE

namespace svmp::Physics::formulations::navier_stokes::free_surface {

/// One captured operator stage: the time level the integrator issued for the
/// attempt, the stage's base mesh revision, the wall fingerprint and the
/// retained field slices.
struct DynamicContactOperatorStageCapture {
  FE::systems::OperatorStageMeasurementMetadata time_level{};
  FE::timestepping::CandidateStageMeshRevision mesh_revision{};
  std::uint64_t contact_wall_boundary_fingerprint{0u};
  FE::systems::FieldSliceSnapshot operator_stage_state{};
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

/// The level-set and velocity fields of the declarations with a dynamic
/// contact law: the fields whose operator-stage slices are captured.
[[nodiscard]] std::vector<FE::FieldId> dynamicContactStageFields(
    std::span<const FreeSurfaceDiscreteFunctionalDeclaration>
        declarations);

/// The texts of the capture, overlay and consensus of the dynamic-contact
/// operator-stage slices.
inline constexpr FE::systems::FieldSliceTexts kDynamicContactStageSliceTexts{
    .state_layout =
        "Dynamic-contact operator-stage retention requires the current full "
        "FE state layout.",
    .no_fields =
        "Dynamic-contact operator-stage retention requires at least one "
        "declared level-set/velocity field pair.",
    .invalid_field =
        "Dynamic-contact operator-stage retention found an invalid field.",
    .slice_outside_state =
        "Dynamic-contact operator-stage field slice exceeds the current FE "
        "state layout.",
    .slices_overlap =
        "Dynamic-contact operator-stage field slices overlap in the current "
        "FE state layout.",
    .layout_phase = "dynamic_contact_operator_stage_layout",
    .layout_differs =
        "[svMultiPhysics::Application] Dynamic-contact operator-stage field "
        "layout differs across the active FE communicator.",
    .layout_digest_differs =
        "[svMultiPhysics::Application] Dynamic-contact operator-stage field "
        "layout digest differs after exact metadata consensus.",
    .unordered_rows =
        "Dynamic-contact operator-stage retention requires strictly "
        "ordered, unique, in-range backend-owned rows.",
    .no_read_view =
        "Dynamic-contact operator-stage retention requires an owned-row "
        "read view.",
    .read_preparation_phase =
        "dynamic_contact_operator_stage_owned_read_preparation",
    .read_phase = "dynamic_contact_operator_stage_owned_read",
    .row_outside_chunk =
        "Dynamic-contact operator-stage owned read returned an "
        "out-of-range value.",
    .capture_requires_mpi =
        "[svMultiPhysics::Application] Distributed dynamic-contact "
        "operator-stage retention requires MPI.",
    .one_owner =
        "[svMultiPhysics::Application] Dynamic-contact operator-stage "
        "retention requires every requested FE row to have exactly one "
        "backend owner.",
    .non_finite =
        "[svMultiPhysics::Application] Dynamic-contact operator-stage "
        "retention reconstructed a non-finite owned value.",
    .state_size_differs =
        "Dynamic-contact operator-stage snapshot does not match the current "
        "full FE state size.",
    .stale_coverage =
        "Dynamic-contact operator-stage snapshot has stale field coverage.",
    .stale_layout =
        "Dynamic-contact operator-stage snapshot has stale field layout or "
        "invalid retained values.",
    .metadata_differs =
        "[svMultiPhysics::Application] Dynamic-contact generalized-alpha "
        "operator-stage metadata differs across the active FE communicator.",
    .values_differ =
        "[svMultiPhysics::Application] Dynamic-contact generalized-alpha "
        "operator-stage values differ across the active FE communicator.",
    .consensus_requires_mpi =
        "[svMultiPhysics::Application] Distributed dynamic-contact "
        "operator-stage consensus requires MPI.",
    .digest_differs =
        "[svMultiPhysics::Application] Dynamic-contact generalized-alpha "
        "operator-stage digest differs after exact consensus.",
};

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
