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
 * @brief What the contact-stage participant hands to FE's capture of a
 *        converged operator stage (FE::timestepping::AttemptStageParticipant,
 *        FE::systems::captureFieldSlicesCollectively): the captured fields, the
 *        fingerprint of the dynamic-contact walls and the texts.
 *
 * The fields are those of the declared interfaces with a dynamic contact law
 * (level set and velocity), and the boundary fingerprint covers their walls.
 */

#include "FE/Core/Types.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "FE/Systems/SystemCollectives.h"
#include "FE/TimeStepping/StepParticipants.h"

#include <cstdint>
#include <span>
#include <vector>

namespace svmp::FE {
namespace assembly {
class IMeshAccess;
} // namespace assembly
} // namespace svmp::FE

namespace svmp::Physics::formulations::navier_stokes::free_surface {

/// Rank-local fingerprint of the boundary faces of the dynamic-contact walls
/// of @p declarations.
[[nodiscard]] std::uint64_t dynamicContactWallBoundaryFingerprint(
    const FE::assembly::IMeshAccess& mesh,
    std::span<const FE::level_set::FunctionalGroupDeclaration>
        declarations);

/// The level-set and velocity fields of the declarations with a dynamic
/// contact law: the fields whose operator-stage slices are captured.
[[nodiscard]] std::vector<FE::FieldId> dynamicContactStageFields(
    std::span<const FE::level_set::FunctionalGroupDeclaration>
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

/// The texts of the contact-stage participant's capture of the operator stage
/// and of the time level of an attempt's contact stage.
inline constexpr FE::timestepping::AttemptStageTexts
    kDynamicContactAttemptStageTexts{
        .not_one_shot =
            "Dynamic-contact generalized-alpha candidate-stage "
            "provenance is not one-shot.",
        .incomplete_level =
            "Dynamic-contact generalized-alpha provenance requires one complete "
            "temporal-order-one candidate-stage observation.",
        .inconsistent_level =
            "Dynamic-contact generalized-alpha provenance has inconsistent "
            "scheme parameters or stage times.",
        .stale_stamp =
            "Dynamic-contact generalized-alpha provenance has a stale "
            "candidate-stage mesh revision.",
        .other_attempt =
            "Dynamic-contact generalized-alpha provenance does not "
            "belong to the active solve/retry attempt.",
        .capture_phase = "dynamic_contact_generalized_alpha_observation_capture",
        .unavailable =
            "[svMultiPhysics::Application] Dynamic-contact generalized-"
            "alpha provenance remained unavailable after collective "
            "capture validation.",
        .storage_phase = "dynamic_contact_generalized_alpha_observation_storage",
        .survived_attempt =
            "[svMultiPhysics::Application] Dynamic-contact generalized-alpha "
            "provenance survived into a new solve/retry attempt.",
        .unexpected_capture =
            "Endpoint contact-stage construction received generalized-alpha "
            "provenance.",
        .stale_capture =
            "Dynamic-contact generalized-alpha stage provenance is stale for the "
            "current candidate step.",
        .missing_capture =
            "Dynamic-contact generalized-alpha stage construction is missing its "
            "authentic candidate-stage provenance.",
        .unsupported_order =
            "[svMultiPhysics::Application] Dynamic-contact generalized-alpha "
            "provenance currently requires a temporal-order-one FE system.",
        .stale_provenance =
            "Dynamic-contact generalized-alpha candidate-stage "
            "base-mesh or contact-wall provenance is stale for the "
            "live FE mesh.",
        .level_unavailable =
            "[svMultiPhysics::Application] Contact-stage temporal "
            "coordinates remained unavailable after collective validation.",
        .level_differs =
            "[svMultiPhysics::Application] Contact-stage temporal "
            "provenance differs across the active FE communicator.",
    };

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
