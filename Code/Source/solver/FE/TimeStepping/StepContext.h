/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_STEPCONTEXT_H
#define SVMP_FE_TIMESTEPPING_STEPCONTEXT_H

/**
 * @file StepContext.h
 * @brief What step participants share with the time loop of a run: the FE
 *        system, solution history and backend factory, the time-integration
 *        selection, the active communicator and the host services they call.
 *
 * A participant may derive from StepContext, so that code moved out of a
 * host's transient loop keeps the names it used there (sim,
 * transient_scheme, active_comm and the service functions).  A participant
 * decides by what the run's integrator certifies about its attempts
 * (transient_scheme.stage_capabilities) and by what it issues for each
 * attempt (transient_scheme.integration_source), never by the scheme.
 * A service becomes an FE call once FE provides it.  candidateStageRun and
 * candidateStageContext give the mesh-free form a candidate-stage participant
 * takes (StepParticipants.h).
 */

#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Systems/FESystem.h"
#include "Systems/OperatorStageMetadata.h"
#include "TimeStepping/StepIntegration.h"
#include "TimeStepping/StepParticipants.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#include "Mesh/Core/MeshComm.h"
#endif

#include <concepts>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>

namespace svmp {
namespace FE {
namespace timestepping {

/**
 * @brief The FE system, solution history and backend factory of a run, as
 *        a host's simulation components hold them.
 *
 * Converts implicitly from any object with these three members, and on to
 * systems::FESystemHandle.  Valid while the referenced pointers are.
 */
struct RunComponents {
    template <class Components>
        requires std::convertible_to<
                     decltype((std::declval<Components&>().fe_system)),
                     const std::unique_ptr<systems::FESystem>&> &&
                 std::convertible_to<
                     decltype((std::declval<Components&>().time_history)),
                     const std::unique_ptr<TimeHistory>&> &&
                 std::convertible_to<
                     decltype((std::declval<Components&>().backend)),
                     const std::unique_ptr<backends::BackendFactory>&>
    RunComponents(Components& components) noexcept
        : fe_system(components.fe_system),
          time_history(components.time_history),
          backend(components.backend)
    {
    }

    const std::unique_ptr<systems::FESystem>& fe_system;
    const std::unique_ptr<TimeHistory>& time_history;
    const std::unique_ptr<backends::BackendFactory>& backend;
};

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
struct StepContext {
    /// The run's FE system, solution history and backend factory.
    RunComponents sim;
    /// The run's transient time integration, as its participants see it.
    TransientScheme transient_scheme{};
    /// The active FE communicator of the run.
    svmp::MeshComm active_comm{};

    /// The host stages the cut context before each frozen inner solve, so the
    /// cut geometry of a state inside an attempt is not regenerated from that
    /// state (the value the host gives
    /// level_set::LevelSetGeometryParticipant::Options::externally_staged).
    bool cut_context_staged_externally{false};

    /// Communicator-wide fingerprint of the content of a distributed FE
    /// vector (the host's mesh-boundary state fingerprint).  Collective.
    std::function<std::uint64_t(
        const backends::GenericVector& state,
        const svmp::MeshComm& comm)>
        collectiveMeshBoundaryStateFingerprint{};

    /// Revision of the accepted level-set extension maps of the run, absent
    /// without extension maps (the host's extension registry).
    std::function<std::optional<std::uint64_t>()>
        current_extension_map_revision{};
};

/// What a candidate-stage participant reads of the run of @p context apart
/// from its FE system.
[[nodiscard]] inline CandidateStageRun candidateStageRun(const StepContext& context)
{
    return {.transient_scheme = context.transient_scheme,
            .comm = systems::CollectiveCommunicator(context.active_comm)};
}

/// The candidate-stage context of the run of @p context: its FE system,
/// candidateStageRun(@p context), and the run's fingerprint bound to its
/// active communicator.
[[nodiscard]] inline CandidateStageContext candidateStageContext(const StepContext& context)
{
    return {.system = context.sim.fe_system.get(),
            .run = candidateStageRun(context),
            .state_fingerprint = [fingerprint = context.collectiveMeshBoundaryStateFingerprint,
                                  comm = context.active_comm](const backends::GenericVector& state) {
                return fingerprint(state, comm);
            }};
}
#endif

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_STEPCONTEXT_H
