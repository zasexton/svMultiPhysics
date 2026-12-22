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
 *        temporal provenance and revision (FE::systems::AcceptedStageProvenance;
 *        the binding to the accepted endpoint revision is
 *        FE::systems::bindAcceptedStagesToEndpointRevision).
 *
 * The functions were moved from Physics/Formulations/NavierStokes/
 * FreeSurface/FreeSurfaceContactStages with bodies, messages and collective
 * order unchanged.  The declarations of the interfaces (contact laws, walls,
 * equilibrium angles) are the formulation's data, passed by the caller.
 * Every function that takes a communicator, or evaluates stages, is
 * collective.
 */

#include "FE/Core/Types.h"
#include "FE/LevelSet/LevelSetContactCellConstraint.h"
#include "FE/Forms/FormExpr.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/SnapshotFunctionals.h"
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

/// The accepted contact stages of the @p declarations with a dynamic contact
/// law, on the current authoritative geometry snapshots of @p system at
/// @p stage_solution, at the stage of the time level @p stage_level (an
/// attempt's level, or FE::timestepping::endpointTimeLevel(t) for an initial
/// or steady state).  The declared wall forms are evaluated at the level's
/// stage time and the step length @p step_length.  Each stage's revision is
/// FE::systems::acceptedStageRevision.  Collective over the system
/// communicator.
/**
 * @brief The accepted contact stage of @p provenance and the evaluator's
 *        @p state, as the contact-stage catalogue's rows
 *        (post::freeSurfaceContactStageCatalogue): its totals and one row per
 *        wall, each value entered under its channel name and converted once
 *        (FE::systems::rowFromValues).  The contact evaluator's thin mapping
 *        onto the FE stage block.
 */
[[nodiscard]] FE::level_set::AcceptedInterfaceStage acceptedContactStageOf(
    const FE::systems::AcceptedStageProvenance& provenance,
    const FreeSurfaceDynamicContactState& state,
    std::vector<std::pair<std::string, FE::Real>> declared_functional_masses);

[[nodiscard]] std::vector<FE::level_set::AcceptedInterfaceStage>
evaluateAcceptedFreeSurfaceContactStages(
    const FE::systems::FESystem& system,
    std::span<const FE::level_set::FunctionalGroupDeclaration> declarations,
    const FE::systems::OperatorStageMeasurementMetadata& stage_level,
    FE::Real step_length,
    std::uint64_t previous_state_revision, std::uint64_t endpoint_state_revision,
    std::span<const FE::Real> stage_solution);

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
[[nodiscard]] std::vector<FE::level_set::LevelSetContactCellConstraint>
captureAcceptedContactStageWallConstraints(
    const FE::systems::FESystem& system,
    std::span<const FE::level_set::FunctionalGroupDeclaration>
        declarations,
    std::span<const FE::level_set::AcceptedInterfaceStage>
        accepted_contact_stages);

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
