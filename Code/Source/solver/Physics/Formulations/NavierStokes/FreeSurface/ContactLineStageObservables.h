/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#pragma once

/**
 * @file ContactLineStageObservables.h
 * @ingroup fe_interfaces
 * @brief Contact-line observables of an accepted stage: the dynamic contact
 *        state (contact angles, contact-line speeds, wall slip and their
 *        dissipations) of every declared interface with a dynamic contact
 *        law, evaluated on its authoritative geometry snapshot at the stage
 *        solution, reduced over the FE communicator, with the stage's
 *        temporal provenance and revision, and their binding to the accepted
 *        endpoint revision.
 *
 * The functions were moved from Physics/Formulations/NavierStokes/
 * FreeSurface/FreeSurfaceContactStages with bodies, messages and collective
 * order unchanged.  The declarations of the interfaces (contact laws, walls,
 * equilibrium angles) are the formulation's data, passed by the caller.
 * Every function that takes a communicator, or evaluates stages, is
 * collective.
 */

#include "FE/Core/Types.h"
#include "FE/LevelSet/LevelSetWallContactConstraint.h"
#include "FE/Forms/FormExpr.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/FreeSurfaceRecordTypes.h"
#include "FE/Systems/OperatorStageMetadata.h"
#include "FE/Systems/SystemCollectives.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp::FE {
namespace systems {
class FESystem;
} // namespace systems

} // namespace svmp::FE

namespace svmp::Physics::formulations::navier_stokes::free_surface {

/// The composite revision of an accepted contact stage: the previous and
/// endpoint state revisions, the snapshot revision, the stage time and stage
/// fraction of the stage's time level @p stage_level, a word for whether the
/// level has integrator parameters, each parameter value in list order, and
/// the stage solution; every real with -0 written as +0.
[[nodiscard]] std::uint64_t acceptedContactStageRevision(
    std::uint64_t previous_state_revision,
    std::uint64_t endpoint_state_revision,
    std::uint64_t snapshot_revision,
    const FE::systems::OperatorStageMeasurementMetadata& stage_level,
    std::span<const FE::Real> stage_solution);

/// The accepted contact stages of the @p declarations with a dynamic contact
/// law, on the current authoritative geometry snapshots of @p system at
/// @p stage_solution, at the stage of the time level @p stage_level (an
/// attempt's level, or FE::timestepping::endpointTimeLevel(t) for an initial
/// or steady state).  The declared wall forms are evaluated at the level's
/// stage time and the step length @p step_length.  Collective over the
/// system communicator.
[[nodiscard]] std::vector<FreeSurfaceAcceptedContactStageState>
evaluateAcceptedFreeSurfaceContactStages(
    const FE::systems::FESystem& system,
    std::span<const FreeSurfaceDiscreteFunctionalDeclaration> declarations,
    const FE::systems::OperatorStageMeasurementMetadata& stage_level,
    FE::Real step_length,
    std::uint64_t previous_state_revision, std::uint64_t endpoint_state_revision,
    std::span<const FE::Real> stage_solution);

/// Binds @p stages to the accepted endpoint @p endpoint_state_revision:
/// recomputes their composite revisions with @p stage_solution.  Collective.
void bindAcceptedFreeSurfaceContactStagesToEndpointRevision(
    std::span<FreeSurfaceAcceptedContactStageState> stages,
    std::uint64_t endpoint_state_revision,
    std::span<const FE::Real> stage_solution,
    const FE::systems::CollectiveCommunicator& comm);

/**
 * @brief The accepted wall-contact cells of the accepted contact stages:
 *        for every declaration with a dynamic Ren-E contact law, the
 *        retained, owned contact rules of its stage's geometry snapshot on
 *        the dynamic-contact walls, canonicalized across the FE
 *        communicator.  Collective.
 *
 * Moved from the Navier-Stokes FreeSurfaceContactStages with body and
 * messages unchanged.
 */
[[nodiscard]] std::vector<FE::level_set::LevelSetWallContactConstraint>
captureAcceptedContactStageWallConstraints(
    const FE::systems::FESystem& system,
    std::span<const FreeSurfaceDiscreteFunctionalDeclaration>
        declarations,
    std::span<const FreeSurfaceAcceptedContactStageState>
        accepted_contact_stages);

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
