/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_MESHNORMALSTAGEPARTICIPANT_H
#define SVMP_FE_TIMESTEPPING_MESHNORMALSTAGEPARTICIPANT_H

/**
 * @file MeshNormalStageParticipant.h
 * @brief Step participant of the mesh-normal constraint operator-stage
 *        measurements (Systems/MeshNormalConstraintStageMeasurements.h).
 *
 * Before the transient loop it checks, collectively, that the ranks agree on
 * the number of measurements and on the integrator's support, and that the
 * integrator observes the system's attempts (its row, which answers for the
 * system's temporal order) when measurements are declared.  At the converged operator stage of a candidate it stages the
 * measurements with the time level the integrator issued for the attempt, a
 * discarded candidate drops them, and an accepted step publishes them.
 */

#include "Core/Types.h"
#include "Systems/OperatorStageMetadata.h"
#include "Systems/SystemCollectives.h"
#include "TimeStepping/StepParticipants.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeLoop.h"

#include <cstdint>
#include <functional>
#include <string_view>

namespace svmp {
namespace FE {

namespace timestepping {

/// Throws when operator-stage measurements are declared
/// (@p declaration_count > 0) and the scheme is not supported.
void requireMeshNormalStageSchemeCoverage(
    std::uint64_t declaration_count,
    bool scheme_supported,
    std::string_view scheme_name,
    int temporal_order);

/**
 * The participant reads of the run its candidate-stage context: the FE system
 * whose measurements it stages, what the run's integrator certifies about
 * every attempt and the integrator's configuration word (for the coverage
 * error), the active FE communicator, and the fingerprint of the stage
 * metadata's state and rate revisions.
 */
class MeshNormalStageParticipant : public IStepParticipant {
public:
    /// Checks the declarations and scheme support on the active FE
    /// communicator (collective); throws when they differ across ranks or
    /// the scheme is unsupported.
    explicit MeshNormalStageParticipant(const CandidateStageContext& context);

    /// CandidateStage when there are measurements to evaluate.
    [[nodiscard]] StepHook hooks() const noexcept override;

    /// Stages the operator-stage measurement of a converged candidate.
    void onCandidateStage(const CandidateStageObservation& observation) override;

    /// Drops the staged measurement of a discarded candidate.
    void discardCandidate() noexcept;

    /// Publishes the staged measurement of the accepted step @p h.
    void commitAccepted(const TimeHistory& h);

    bool evaluate_fitted_ale_operator_stage{false};
    GlobalIndex fitted_ale_operator_stage_state_size{0};

private:
    CandidateStageContext context_;
};

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_MESHNORMALSTAGEPARTICIPANT_H
