/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_STEP_INTEGRATION_H
#define SVMP_FE_TIMESTEPPING_STEP_INTEGRATION_H

/**
 * @file StepIntegration.h
 * @brief The integrator and stage-to-endpoint map of one TimeLoop step
 *
 * A verification tool outside FE/TimeStepping that assembles a residual as
 * the TimeLoop does for a step (e.g. analysis::checkRowConsistency) needs the
 * step's `systems::TimeIntegrator` and its `systems::StageEndpointMap`.  This
 * helper builds both from the TimeLoop options, as the TimeLoop builds them,
 * so the caller reads no scheme parameter (alpha_f, alpha_m, gamma) and does
 * not branch on the scheme kind.
 *
 * The file also issues the time level of an attempt (below): the integrator
 * states where each attempt's operator sampled its state and rate and what it
 * certifies, so that consumers outside FE/TimeStepping need no scheme either.
 */

#include "Systems/OperatorStageMetadata.h"
#include "Systems/StageEndpointMap.h"
#include "Systems/TimeIntegrator.h"
#include "TimeStepping/DiscreteEnergyLaw.h"
#include "TimeStepping/TimeLoop.h"
#include "TimeStepping/TimeSteppingUtils.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace timestepping {

struct StepIntegration {
    std::shared_ptr<const systems::TimeIntegrator> integrator{};
    systems::StageEndpointMap stage_map{};   ///< identity for an endpoint step
    /// For a step whose levels list evaluation samples (StepIntegrationSource::sampleIntegration): one integrator per
    /// sample, in the samples' order, with which the solve assembles the residual it adds at that sample, its
    /// time-derivative and other terms weighted by the sample's StageWeights (weightedStageIntegrator); integrator is
    /// then null, since no one integrator holds the step.  Empty otherwise.
    std::vector<std::shared_ptr<const systems::TimeIntegrator>> sample_integrators{};
};

/**
 * @brief The integrator and stage map of step @p step_index of a TimeLoop run
 *
 * BackwardEuler: the backward-difference integrator (BDF1 for dt(u)), the
 * identity map.  BDF2 from step 1 on: the BDF2 integrator for (step,
 * previous_step), the identity map.  GeneralizedAlpha (first order): the
 * carried-rate integrator with the parameters the TimeLoop uses for
 * (previous_step, step), for a run that carries its rate from the first step
 * (utils::generalizedAlphaFirstOrderForAttempt with a continuing rate from
 * step 1), and their stage-to-endpoint map.  Refused: step 0 of
 * BDF2, its starting step (startingThetaAtStep; the TimeLoop's Crank-Nicolson
 * start averages endpoint residuals; no TimeIntegrator holds that step) and
 * every other scheme.
 */
[[nodiscard]] StepIntegration stepIntegrationForStep(const TimeLoopOptions& options,
                                                     int step_index,
                                                     double step,
                                                     double previous_step);

/**
 * @brief The theta of the theta step the TimeLoop takes as the starting step of a run with @p options, or empty
 *        when its starting step is not a theta step
 *
 * BDF2: 0.5 (the Crank-Nicolson start, which gives the global scheme its order).  Every other scheme: empty.  With
 * startingThetaAtStep it is the one source of the starting step's theta: the TimeLoop's solve, the energy law of
 * that step, its step integration and its evaluation samples read it, with the weights of thetaStepStageWeights
 * and thetaStepAdditionWeights.
 */
[[nodiscard]] std::optional<double> startingStepTheta(const TimeLoopOptions& options) noexcept;

/// @p starting_theta when the step with index @p step_index (TimeHistory::stepIndex() of its attempt) is the
/// starting step of its run (step_index < 1); otherwise empty.  The one statement of which step starts a run.
[[nodiscard]] std::optional<double> startingThetaAtStep(std::optional<double> starting_theta,
                                                        int step_index) noexcept;

/**
 * @brief What the integrator of a run issues for each of its attempts, as one value that a participant holds
 *        (TransientScheme::integration_source)
 *
 * Built only by stepIntegrationSource from the run's options; a default-constructed source issues nothing.
 *
 * The evaluation samples (samples): where the converged operator evaluated an attempt's residual, with weights
 * (systems::OperatorStageSample).  The source answers for the levels the run's integrator issues for its attempts,
 * and only for them: the level the TimeLoop observes, the level resolveAttemptTimeLevel resolves and the level
 * nextAttemptTimeLevel returns.  Those exist only under a capability row that certifies a stage
 * (observation_available or endpoint_stage).  A run whose row certifies no stage is issued no level, and the
 * source issues no samples for it either; that empty list states nothing about where such an integrator evaluates
 * its residual.  The row states the limit and every integrator answers it; the rows and this source are widened
 * together.  For an issued level the list is empty exactly when the operator evaluated the attempt's residual at
 * the level's own stage alone.  Whether a level has samples, and how many, depends only on the run's options and
 * the step index, never on a value of the level, so every rank of a run gets the same count.
 *
 * For the attempt a run's history holds at the attempt's start, the source also issues the attempt's energy law or
 * why there is none (energyLaw, issuedEnergyLaw) and its integrator and stage map (integration, as
 * stepIntegrationForStep states them for that step).  A default-constructed source issues neither and reads nothing
 * from the history it is given.
 */
class StepIntegrationSource {
public:
    StepIntegrationSource() = default;

    /// The evaluation samples of @p level, a level the run's integrator issued for an attempt of the step with
    /// index @p step_index (TimeHistory::stepIndex() of that attempt): times from the level's step_start_time and
    /// step_end_time, fractions increasing, weights summing to one, the level's own stage among them.  Empty when
    /// the issued level's residual was evaluated at its own stage alone.  A level the integrator did not issue for
    /// an attempt (one a caller builds from a level body, or the level of a state that no attempt produced) is
    /// outside the source's domain.
    [[nodiscard]] std::vector<systems::OperatorStageSample>
    samples(const systems::OperatorStageMeasurementMetadata& level, int step_index) const;

    /// Whether samples lists samples for a level of the step with index @p step_index (TimeHistory::stepIndex() of
    /// its attempt): the step is the starting step of a run whose starting step is a theta step
    /// (startingThetaAtStep).  By the class contract this depends only on the run's options and the step index.
    [[nodiscard]] bool listsSamples(int step_index) const noexcept;

    /// Whether listsSamples(k) holds for some step index k >= 0: the run's starting step is a theta step.
    [[nodiscard]] bool mayListSamples() const noexcept;

    /// The energy law of the attempt @p history holds at its start, or why there is none: issuedEnergyLaw(options,
    /// history), which reads TimeHistory::stepIndex(), dt() and dtPrev() as the time loop sets them before
    /// on_step_start and the carried-rate rule of the attempt's time level.  A default source issues none
    /// (EnergyLawAbsence::NotIssued) and reads nothing from @p history.  An absence is never thrown.
    [[nodiscard]] IssuedEnergyLaw energyLaw(const TimeHistory& history) const;

    /// The integrator and stage map of the attempt @p history holds at its start: stepIntegrationForStep(options,
    /// history.stepIndex(), history.dt(), history.dtPrev()).  Throws where that refuses, and
    /// InvalidArgumentException for a default source, which reads nothing from @p history.
    [[nodiscard]] StepIntegration integration(const TimeHistory& history) const;

    /// The integration of the step with index @p step_index when listsSamples(step_index): no step integrator, the
    /// identity map, and one sample integrator per sample that samples() lists for the step's levels, in that order:
    /// the backward-difference integrator the theta step solves with, weighted by thetaStepAdditionWeights at the
    /// start sample and by thetaStepStageWeights at the end sample (weightedStageIntegrator), the weights whose
    /// non-time-derivative part each sample's weight states.  Without samples (and for a default source) an empty
    /// integration.  Depends only on the run's options and the step index.
    [[nodiscard]] StepIntegration sampleIntegration(int step_index) const;

    [[nodiscard]] friend bool operator==(const StepIntegrationSource&, const StepIntegrationSource&) = default;

private:
    friend StepIntegrationSource stepIntegrationSource(const TimeLoopOptions& options) noexcept;
    /// startingStepTheta of the run's options; absent in a default source.
    std::optional<double> starting_theta_{};
    /// The two options energyLawForStep and stepIntegrationForStep read (the scheme and the generalized-alpha
    /// spectral radius); absent in a default source.
    std::optional<std::pair<SchemeKind, double>> scheme_and_radius_{};
};

/// The source of what the integrator of a run with @p options issues for each attempt.
[[nodiscard]] StepIntegrationSource stepIntegrationSource(const TimeLoopOptions& options) noexcept;

/**
 * @brief Whether (alpha_m, alpha_f, gamma) are parameters this time loop issues for a first-order
 *        generalized-alpha step of length @p dt, on constant or nonuniform steps
 *
 * All four values must be finite, dt positive and alpha_f in [1/2, 1].  At alpha_f = 1/2 the family holds one
 * point, alpha_m = gamma = 1/2.  Otherwise alpha_m and gamma must lie on the straight lines that
 * utils::generalizedAlphaFirstOrderForStep traces as the ratio of the previous to the current step runs from 0
 * to infinity (both limits included), at one common ratio; each comparison is systems::finiteValuesAgree with
 * factor 512.
 */
[[nodiscard]] bool generalizedAlphaFirstOrderFamilyContains(Real alpha_m, Real alpha_f, Real gamma,
                                                            Real dt) noexcept;

// ---------------------------------------------------------------------------
// The time level of an attempt
//
// For each solve attempt the integrator issues one time level, a
// systems::OperatorStageMeasurementMetadata: where the converged operator
// sampled the state and the rate, the stage fraction, the rate-stencil time,
// what the integrator certifies (the capability answers) and, for a level
// that requires exact capture, the integrator's named parameters in its
// record order.  Every level is built by one of two bodies, endpointTimeLevel (no
// parameters) and generalizedAlphaTimeLevel (parameters); both copy the
// capability row and the record name they receive, and the table functions
// operatorStageCapabilities and operatorStageRecordName are the only writers
// of a row and a name.  The bodies check nothing; validation is the separate
// systems::operatorStageTimeIdentities, timeLevelParametersAgree,
// timeLevelBelongsToAttempt and checkRecordedTimeLevel.
// ---------------------------------------------------------------------------

/**
 * @brief What the integrator of a run with @p options certifies about every attempt of a system of temporal order
 *        @p temporal_order (the highest time derivative its forms hold)
 *
 * The answers below were qualified for systems of temporal order one only, so for every other order no answer is
 * true: this is the one statement of that limit, and a consumer reads the row, never the order.  At order one:
 * BackwardEuler: observed, endpoint stage, endpoint work.  DG0: observed only (it runs the backward-Euler step,
 * but its endpoint reconstruction and endpoint work are not qualified).  GeneralizedAlpha: observed, exact capture
 * (also at alpha_f = 1).  BDF2 and VSVO_BDF: endpoint stage only (BDF2 step 0, the Crank-Nicolson start, is
 * reported nominally).  Every other scheme: no answer is true.
 */
[[nodiscard]] systems::OperatorStageCapabilities operatorStageCapabilities(const TimeLoopOptions& options,
                                                                           int temporal_order) noexcept;

/// The record name of a level issued under @p options: "GeneralizedAlphaFirstOrder" for GeneralizedAlpha,
/// otherwise schemeName(options.scheme) ("BackwardEuler", "DG0", "BDF2", ...).
[[nodiscard]] std::string_view operatorStageRecordName(const TimeLoopOptions& options) noexcept;

/**
 * @brief The one endpoint-shaped level body: a level without parameters for the attempt [start, end] of length dt
 *
 * Copies @p capabilities, @p record_name, the order, step, attempt, start, end and dt; state_time = rate_time =
 * end; stage_fraction = rate_fraction = 1; rate_stencil_time = state_time - step_start_time; no parameters, no
 * rate stencil.  Pure: it checks nothing.
 */
[[nodiscard]] systems::OperatorStageMeasurementMetadata
endpointTimeLevel(const systems::OperatorStageCapabilities& capabilities, std::string_view record_name,
                  int temporal_order, std::uint64_t step, std::uint64_t attempt, Real start, Real end, Real dt);

/// The endpoint level of the attempt interval @p history holds: endpointTimeLevel(capabilities, record_name,
/// temporal_order, stepIndex() + 1, attempt, time(), attemptEndTime(), dt()).
[[nodiscard]] systems::OperatorStageMeasurementMetadata
endpointTimeLevel(const systems::OperatorStageCapabilities& capabilities, std::string_view record_name,
                  int temporal_order, const TimeHistory& history, int attempt);

/// The level of a state that no observed attempt produced (an initial state, a steady solve):
/// endpointTimeLevel({}, "", 0, 0, 0, state_time, state_time, 0), so dt = 0, rate_stencil_time = 0 and no
/// capability is true.
[[nodiscard]] systems::OperatorStageMeasurementMetadata endpointTimeLevel(Real state_time);

/**
 * @brief The one parameter level body: a first-order generalized-alpha level
 *
 * Copies @p capabilities, @p record_name, the order, step, attempt, start, end, dt, state and rate times;
 * stage_fraction = alpha_f, rate_fraction = alpha_m, rate_stencil_time = gamma alpha_f dt / alpha_m, and the
 * parameters ("alpha_m", "alpha_f", "gamma", "dt") in that order.  Pure: it checks nothing.
 */
[[nodiscard]] systems::OperatorStageMeasurementMetadata
generalizedAlphaTimeLevel(const systems::OperatorStageCapabilities& capabilities, std::string_view record_name,
                          const utils::GeneralizedAlphaFirstOrderParams& params, int temporal_order,
                          std::uint64_t step, std::uint64_t attempt, Real start, Real end, Real dt, Real state_time,
                          Real rate_time);

/**
 * @brief The level of the next attempt after the accepted state @p committed, for a caller that prepares
 *        geometry before the solve
 *
 * Step committed.stepIndex() + 1, attempt @p attempt (the attempt's solve ordinal in its step), start
 * committed.time(), end @p end_time, step @p dt, and the row operatorStageCapabilities(options, temporal_order).
 * With exact capture (GeneralizedAlpha) the parameters of utils::generalizedAlphaFirstOrderForAttempt, with the
 * rate continuing when committed.stepIndex() > 0 and the history holds a rate, and their stage and rate times;
 * otherwise, for an observed scheme (BackwardEuler, DG0), the endpoint body.  Refused: every row that does not
 * observe its attempts (every scheme off temporal order one).
 */
[[nodiscard]] systems::OperatorStageMeasurementMetadata
nextAttemptTimeLevel(const TimeLoopOptions& options, int temporal_order, const TimeHistory& committed, Real dt,
                     Real end_time, std::uint64_t attempt);

/// The state at the stage of @p level: out = (1 - stage_fraction) start + stage_fraction end, through
/// blendStates (the expression, not an interpolant: see there).
void operatorStageStateAtStage(const systems::OperatorStageMeasurementMetadata& level, std::span<const Real> start,
                               std::span<const Real> end, std::span<Real> out);

/// How the integrator that issued a level carries a quantity it transports from the attempt start to the stage.
enum class StagePathKind : std::uint8_t {
    StageValue,       ///< the stage value, held over [start, stage]
    LinearFromStart,  ///< linear in time from the start value to the stage value
};

/// The path of a transported quantity from the attempt start to the stage of a level (operatorStagePath).
struct StagePath {
    StagePathKind kind{StagePathKind::StageValue};
    Real elapsed{0.0};       ///< the time from the attempt start to the stage: dt * stage_fraction
    Real stage_weight{0.0};  ///< the weight of the stage value in the quantity's integral over that time
};

/**
 * @brief The path on which the integrator that issued @p level carries a transported quantity from the attempt
 *        start to the stage
 *
 * The kind is decided from the row the integrator wrote: a level that requires exact capture has a stage state
 * that blends the start and end states, so the quantity is linear in time from its start value to its stage value
 * (LinearFromStart, also when the stage is the end); every other level holds the stage value over the interval
 * (StageValue).  `elapsed` is the one product level.dt * level.stage_fraction, and `stage_weight` is how far a unit
 * change of the stage value moves the quantity's integral over [start, stage]: elapsed / 2 on a linear path,
 * elapsed for a held value.  The two kinds cover every level this file issues; a level that carries a quantity on
 * another path gets its kind where it is issued.  Pure.
 */
[[nodiscard]] StagePath operatorStagePath(const systems::OperatorStageMeasurementMetadata& level) noexcept;

/// Whether @p level belongs to the current attempt of @p history: step stepIndex() + 1, attempt @p attempt, and
/// start, dt and end equal to time(), dt() and attemptEndTime() within factor 512 (systems::finiteValuesAgree).
[[nodiscard]] bool timeLevelBelongsToAttempt(const systems::OperatorStageMeasurementMetadata& level,
                                             const TimeHistory& history, int attempt) noexcept;

/// Whether the integrator that answered @p capabilities observes every attempt at its end: it hands every converged
/// attempt to the candidate-stage hook (observation_available) and the stage of every attempt is its end
/// (endpoint_stage).  A consumer that reads only the end state of an attempt needs nothing more of the integrator.
/// The row is answered for the system's temporal order (operatorStageCapabilities), so this reads the row only.
[[nodiscard]] bool capabilitiesObserveAttemptEnd(const systems::OperatorStageCapabilities& capabilities) noexcept;

/// Whether @p level observes its attempt's end state: its capabilities observe every attempt at its end
/// (capabilitiesObserveAttemptEnd), and it is the end level those capabilities promise, with no parameters, over a
/// finite positive step, with the state at the step's end (state_time == step_end_time).
[[nodiscard]] bool timeLevelObservesAttemptEnd(const systems::OperatorStageMeasurementMetadata& level) noexcept;

/// Whether the state of @p level is its attempt's end state: its stage fraction is one bit for bit, and its row
/// rebuilds the stage from the accepted endpoint states (no exact_capture_required: a captured stage is the converged
/// operator's state, not the accepted end state, even at fraction one).  @p level is an issued level or the level of
/// one of its evaluation samples (systems::operatorStageSampleLevel).  Reads only @p level.
[[nodiscard]] bool timeLevelStateIsAttemptEnd(const systems::OperatorStageMeasurementMetadata& level) noexcept;

/// Whether the level the run's integrator issues for an attempt of the step with index @p step_index names an
/// evaluation point whose state is not the attempt's end state: its own stage is one that only a capture holds
/// (row.exact_capture_required), or @p source lists samples for that step (StepIntegrationSource::listsSamples; a
/// listed level has at least two samples with increasing fractions, so one lies before the end).  Reads only the
/// row, the source's presence rule and the step index, so every rank of a run answers alike.
[[nodiscard]] bool issuedLevelSamplesOffTheEndState(const systems::OperatorStageCapabilities& row,
                                                    const StepIntegrationSource& source, int step_index) noexcept;

/// The same for some step of the run: the row's exact capture, or StepIntegrationSource::mayListSamples.
[[nodiscard]] bool issuedLevelsMaySampleOffTheEndState(const systems::OperatorStageCapabilities& row,
                                                       const StepIntegrationSource& source) noexcept;

/**
 * @brief Whether @p law, the energy law of an attempt, is sampled where @p level states the attempt's operator
 *        evaluated its residual and sampled its rate
 *
 * law.step == level.dt, and level.state_time is finite and the stage-coordinate time of its stage fraction
 * (utils::stageCoordinateTime(stage_fraction, step_start_time, dt, step_end_time)).  Then either the level lists
 * evaluation samples (systems::OperatorStageSample) and the law's pairing terms are those samples in order, or the
 * level lists none and the law has one pairing term at the level's own stage (weight one, the level's stage and rate
 * fractions).  A term matches a sample when: its time fraction is the sample's stage fraction f bit for bit; its
 * weight agrees with the sample's weight times law.step (systems::finiteValuesAgree, factor 64); its state
 * combination is the stage state f names, State levels with 1 - f on lag 1 and f on lag 0 (a lag it does not name
 * holds 0, so lag 0 alone at f = 1 and lag 1 alone at f = 0); and its rate combination either reads no Rate level,
 * where the sample's rate is taken at its own fraction (a listed sample, or the level's own stage when its rate
 * fraction is its stage fraction), or is the same blend of Rate levels at r, the rate fraction the level states for
 * that sample (level.rate_fraction for the level's own stage, the sample's stage fraction for a listed sample).
 * Reads only @p law and @p level: no scheme, row or parameter list.
 */
[[nodiscard]] bool energyLawMatchesTimeLevel(const DiscreteEnergyLaw& law,
                                             const systems::OperatorStageMeasurementMetadata& level) noexcept;

/// The evaluation samples of @p law at @p level, the data a consumer that reads no law checks a balance against: one
/// per pairing term, in order, with the state time and stage fraction of the level's own stage (a level without
/// evaluation samples) or of the listed sample the term matches, and the term's weight divided by law.step as its
/// weight.  Empty unless energyLawMatchesTimeLevel(@p law, @p level).
[[nodiscard]] std::vector<systems::OperatorStageSample>
energyLawEvaluationSamples(const DiscreteEnergyLaw& law, const systems::OperatorStageMeasurementMetadata& level);

/// The outcome of resolveAttemptTimeLevel.
enum class AttemptTimeLevelStatus : std::uint8_t {
    Resolved,           ///< level holds the attempt's level
    UnexpectedCapture,  ///< an endpoint stage received a captured level that another row, name or order issued
    MissingCapture,     ///< the integrator certifies no endpoint stage and no captured level was supplied
    Stale,              ///< the captured level belongs to another attempt
};

struct AttemptTimeLevel {
    AttemptTimeLevelStatus status{AttemptTimeLevelStatus::MissingCapture};
    systems::OperatorStageMeasurementMetadata level{};  ///< the resolved level; default unless Resolved
};

/**
 * @brief The time level of the current attempt of @p history
 *
 * With an endpoint stage: the endpoint level of the attempt interval when @p captured is not given; otherwise Stale
 * when the captured level does not belong to the attempt (timeLevelBelongsToAttempt), UnexpectedCapture when it
 * carries another capability row, record name or temporal order than @p capabilities, @p record_name and
 * @p temporal_order, and else the captured level, the state the attempt's converged operator was observed at.  With
 * exact capture: the captured level when it belongs to the attempt, Stale when it does not, MissingCapture when none
 * is given.  Otherwise MissingCapture.
 */
[[nodiscard]] AttemptTimeLevel resolveAttemptTimeLevel(const systems::OperatorStageCapabilities& capabilities,
                                                       std::string_view record_name, int temporal_order,
                                                       const TimeHistory& history, int attempt,
                                                       const systems::OperatorStageMeasurementMetadata* captured);

/// Whether a level's integrator parameters belong to the issuing integrator's family and agree with its stage
/// fraction and with a step.  Every member is true for a level without parameters.
struct TimeLevelParameterAgreement {
    bool family{false};          ///< exactly the issued entries, in order, inside the family
    bool stage_fraction{false};  ///< stage_fraction ~ the alpha_f entry (finiteValuesAgree, 512)
    bool step{false};            ///< the dt entry ~ the step (finiteValuesAgree, 512)
    [[nodiscard]] bool all() const noexcept { return family && stage_fraction && step; }
};

/// The parameter agreement of @p level with a step of length @p step.
[[nodiscard]] TimeLevelParameterAgreement
timeLevelParametersAgree(const systems::OperatorStageMeasurementMetadata& level, Real step) noexcept;

/**
 * @brief The interval over which the integrator that issued @p level turns a change of the step's endpoint into a
 *        change of its carried rate
 *
 * For a level with parameters: dt times the issued gamma entry (dt, then times gamma).  For a level eligible for
 * endpoint work, whose rate is the one-step difference of the accepted endpoints: dt.  NaN otherwise, and for
 * parameters that are not the entries generalizedAlphaTimeLevel issues.
 */
[[nodiscard]] Real timeLevelRateUpdateInterval(const systems::OperatorStageMeasurementMetadata& level) noexcept;

/// A recorded level against the accepted end time and step it is recorded for.
struct RecordedTimeLevelCheck {
    bool complete{false};    ///< operatorStageTimeIdentities: finite_times, stage_fraction and samples
    bool shape{false};       ///< operatorStageTimeIdentities: shape
    bool stage_time{false};  ///< state_time ~ accepted_end_time - (1 - stage_fraction) accepted_step
    TimeLevelParameterAgreement parameters{};  ///< timeLevelParametersAgree(level, accepted_step)
    [[nodiscard]] bool all() const noexcept { return complete && shape && stage_time && parameters.all(); }
};

/// Check @p level against the accepted step it is recorded for; "~" is finiteValuesAgree with
/// @p stage_time_factor for the stage time and 512 for the parameters.
[[nodiscard]] RecordedTimeLevelCheck checkRecordedTimeLevel(const systems::OperatorStageMeasurementMetadata& level,
                                                            Real accepted_end_time, Real accepted_step,
                                                            Real stage_time_factor) noexcept;

/// Whether two recorded levels name the same stage: equal state times, equal stage fractions, equal integrator
/// parameter lists (names and values, in list order) and equal evaluation sample lists (in list order).  The attempt
/// and the other members are not compared.
[[nodiscard]] bool sameRecordedTimeLevel(const systems::OperatorStageMeasurementMetadata& a,
                                         const systems::OperatorStageMeasurementMetadata& b) noexcept;

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_STEP_INTEGRATION_H
