/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "TimeStepping/StepIntegration.h"

#include "Core/FEException.h"
#include "Systems/SummationRounding.h"
#include "TimeStepping/GeneralizedAlpha.h"
#include "TimeStepping/MovingMeshTimeIntegration.h"
#include "TimeStepping/MultiStageScheme.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeHistoryCheckpoint.h"
#include "TimeStepping/TimeSteppingUtils.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace svmp {
namespace FE {
namespace timestepping {

StepIntegration stepIntegrationForStep(const TimeLoopOptions& options,
                                       int step_index,
                                       double step,
                                       double previous_step)
{
    FE_THROW_IF(!(step > 0.0) || !std::isfinite(step), InvalidArgumentException,
                "stepIntegrationForStep: the step must be finite and positive");
    const double previous = previous_step > 0.0 ? previous_step : step;
    StepIntegration out;
    switch (options.scheme) {
        case SchemeKind::BackwardEuler:
            out.integrator = std::make_shared<systems::BackwardDifferenceIntegrator>();
            return out;
        case SchemeKind::BDF2:
            FE_THROW_IF(startingThetaAtStep(startingStepTheta(options), step_index).has_value(),
                        InvalidArgumentException,
                        "stepIntegrationForStep: step 0 of BDF2 is the TimeLoop's Crank-Nicolson start, which "
                        "averages endpoint residuals; no TimeIntegrator holds it");
            out.integrator = std::make_shared<systems::BDF2Integrator>();
            return out;
        case SchemeKind::GeneralizedAlpha: {
            // As TimeLoop, for a run that carries its rate from the first step.
            const auto p = utils::generalizedAlphaFirstOrderForAttempt(options.generalized_alpha_rho_inf,
                                                                       step_index > 0, previous, step);
            out.integrator = std::make_shared<GeneralizedAlphaFirstOrderIntegrator>(
                GeneralizedAlphaFirstOrderIntegratorOptions{
                    .alpha_m = p.alpha_m, .alpha_f = p.alpha_f, .gamma = p.gamma, .history_rate_order = 0});
            out.stage_map = generalizedAlphaStageEndpointMap(p.alpha_f, p.gamma, step);
            return out;
        }
        default:
            break;
    }
    FE_NOT_IMPLEMENTED("stepIntegrationForStep: no step integration is recorded for this scheme");
}

std::optional<double> startingStepTheta(const TimeLoopOptions& options) noexcept
{
    return options.scheme == SchemeKind::BDF2 ? std::optional<double>{0.5} : std::nullopt;
}

std::optional<double> startingThetaAtStep(std::optional<double> starting_theta, int step_index) noexcept
{
    return step_index < 1 ? starting_theta : std::nullopt;
}

std::vector<systems::OperatorStageSample>
StepIntegrationSource::samples(const systems::OperatorStageMeasurementMetadata& level, int step_index) const
{
    const auto theta = startingThetaAtStep(starting_theta_, step_index);
    if (!theta.has_value()) {
        return {};
    }
    // The theta step's two residuals: the start state's, then the end state's (its own stage).
    return {
        systems::OperatorStageSample{.state_time = level.step_start_time,
                                     .stage_fraction = Real{0.0},
                                     .weight = thetaStepAdditionWeights(*theta).non_time_derivative},
        systems::OperatorStageSample{.state_time = level.step_end_time,
                                     .stage_fraction = Real{1.0},
                                     .weight = thetaStepStageWeights(*theta).non_time_derivative},
    };
}

bool StepIntegrationSource::listsSamples(int step_index) const noexcept
{
    return startingThetaAtStep(starting_theta_, step_index).has_value();
}

bool StepIntegrationSource::mayListSamples() const noexcept
{
    return starting_theta_.has_value();
}

IssuedEnergyLaw StepIntegrationSource::energyLaw(const TimeHistory& history) const
{
    if (!scheme_and_radius_.has_value()) {
        return {};
    }
    TimeLoopOptions options;
    options.scheme = scheme_and_radius_->first;
    options.generalized_alpha_rho_inf = scheme_and_radius_->second;
    return issuedEnergyLaw(options, history);
}

StepIntegration StepIntegrationSource::integration(const TimeHistory& history) const
{
    FE_THROW_IF(!scheme_and_radius_.has_value(), InvalidArgumentException,
                "StepIntegrationSource::integration: a default source issues no step integration");
    TimeLoopOptions options;
    options.scheme = scheme_and_radius_->first;
    options.generalized_alpha_rho_inf = scheme_and_radius_->second;
    return stepIntegrationForStep(options, history.stepIndex(), history.dt(), history.dtPrev());
}

StepIntegration StepIntegrationSource::sampleIntegration(int step_index) const
{
    StepIntegration out;
    const auto theta = startingThetaAtStep(starting_theta_, step_index);
    if (!theta.has_value()) {
        return out;
    }
    // The theta step's two residuals as its solve assembles them (TimeLoop's theta step): the start state's with the
    // addition weights, then the end state's with the stage weights, both on the backward-difference integrator; in
    // the order of samples().
    const auto base = std::make_shared<const systems::BackwardDifferenceIntegrator>();
    out.sample_integrators.push_back(weightedStageIntegrator(base, thetaStepAdditionWeights(*theta)));
    out.sample_integrators.push_back(weightedStageIntegrator(base, thetaStepStageWeights(*theta)));
    return out;
}

StepIntegrationSource stepIntegrationSource(const TimeLoopOptions& options) noexcept
{
    StepIntegrationSource source;
    source.starting_theta_ = startingStepTheta(options);
    source.scheme_and_radius_ = std::pair<SchemeKind, double>{options.scheme, options.generalized_alpha_rho_inf};
    return source;
}

bool generalizedAlphaFirstOrderFamilyContains(Real alpha_m, Real alpha_f, Real gamma, Real dt) noexcept
{
    const Real m = alpha_m;
    const Real f = alpha_f;
    if (!std::isfinite(m) || !std::isfinite(f) || !std::isfinite(gamma) ||
        !std::isfinite(dt) || dt <= 0.0 || f < 0.5 || f > 1.0) {
        return false;
    }
    if (f == 0.5) {
        return systems::finiteValuesAgree(m, 0.5, Real{512.0}) && systems::finiteValuesAgree(gamma, 0.5, Real{512.0});
    }

    // For lag = f - 1/2 and r = previous_dt/dt, s = 1/(1-lag+lag*r).
    // Both recorded coordinates must correspond to the same positive step ratio.
    const Real m_slope = 2.0 * f - 1.5;
    const Real gamma_slope = f - 1.0;
    const Real s = std::abs(m_slope) > std::abs(gamma_slope)
                       ? (m - 1.0) / m_slope
                       : (gamma - 1.0) / gamma_slope;
    const Real tolerance = 512.0 * std::numeric_limits<Real>::epsilon();
    return s >= -tolerance && s <= 1.0 / (1.5 - f) + tolerance &&
           systems::finiteValuesAgree(m, 1.0 + m_slope * s, Real{512.0}) &&
           systems::finiteValuesAgree(gamma, 1.0 + gamma_slope * s, Real{512.0});
}

namespace {

/// The parameter names of a first-order generalized-alpha level, in record order.
constexpr std::array<std::string_view, 4> kFirstOrderParameterNames{"alpha_m", "alpha_f", "gamma", "dt"};

/// Whether @p parameters are exactly the entries generalizedAlphaTimeLevel issues, in its order.
bool issuedFirstOrderEntries(const std::vector<std::pair<std::string, Real>>& parameters) noexcept
{
    return parameters.size() == kFirstOrderParameterNames.size() &&
           std::equal(parameters.begin(), parameters.end(), kFirstOrderParameterNames.begin(),
                      [](const auto& entry, std::string_view name) { return entry.first == name; });
}

} // namespace

systems::OperatorStageCapabilities operatorStageCapabilities(const TimeLoopOptions& options,
                                                             int temporal_order) noexcept
{
    if (temporal_order != 1) {
        return {};
    }
    switch (options.scheme) {
        case SchemeKind::BackwardEuler:
            return {.observation_available = true, .endpoint_stage = true, .endpoint_work_eligible = true};
        case SchemeKind::DG0:
            // DG0 runs the backward-Euler step, but its endpoint reconstruction and endpoint work are not
            // qualified, so it is observed only.  Admitting it is this one row plus a qualification test.
            return {.observation_available = true};
        case SchemeKind::GeneralizedAlpha:
            return {.observation_available = true, .exact_capture_required = true};
        case SchemeKind::BDF2:      // step 0 (the Crank-Nicolson start) is reported nominally
        case SchemeKind::VSVO_BDF:
            return {.endpoint_stage = true};
        case SchemeKind::ThetaMethod:
        case SchemeKind::TRBDF2:
        case SchemeKind::Newmark:
        case SchemeKind::DG1:
        case SchemeKind::DG:
        case SchemeKind::CG1:
        case SchemeKind::CG2:
        case SchemeKind::CG:
            break;
    }
    return {};
}

std::string_view operatorStageRecordName(const TimeLoopOptions& options) noexcept
{
    return options.scheme == SchemeKind::GeneralizedAlpha ? std::string_view{"GeneralizedAlphaFirstOrder"}
                                                          : schemeName(options.scheme);
}

systems::OperatorStageMeasurementMetadata
endpointTimeLevel(const systems::OperatorStageCapabilities& capabilities, std::string_view record_name,
                  int temporal_order, std::uint64_t step, std::uint64_t attempt, Real start, Real end, Real dt)
{
    systems::OperatorStageMeasurementMetadata level;
    level.scheme_name = std::string(record_name);
    level.temporal_order = temporal_order;
    level.prospective_accepted_step = step;
    level.prospective_attempt = attempt;
    level.step_start_time = start;
    level.step_end_time = end;
    level.state_time = end;
    level.rate_time = end;
    level.dt = dt;
    level.stage_fraction = Real{1.0};
    level.rate_fraction = Real{1.0};
    level.rate_stencil_time = level.state_time - level.step_start_time;
    level.capabilities = capabilities;
    return level;
}

systems::OperatorStageMeasurementMetadata
endpointTimeLevel(const systems::OperatorStageCapabilities& capabilities, std::string_view record_name,
                  int temporal_order, const TimeHistory& history, int attempt)
{
    return endpointTimeLevel(capabilities, record_name, temporal_order,
                             static_cast<std::uint64_t>(history.stepIndex() + 1), static_cast<std::uint64_t>(attempt),
                             static_cast<Real>(history.time()), static_cast<Real>(history.attemptEndTime()),
                             static_cast<Real>(history.dt()));
}

systems::OperatorStageMeasurementMetadata endpointTimeLevel(Real state_time)
{
    return endpointTimeLevel({}, {}, 0, 0u, 0u, state_time, state_time, Real{0.0});
}

systems::OperatorStageMeasurementMetadata
generalizedAlphaTimeLevel(const systems::OperatorStageCapabilities& capabilities, std::string_view record_name,
                          const utils::GeneralizedAlphaFirstOrderParams& params, int temporal_order,
                          std::uint64_t step, std::uint64_t attempt, Real start, Real end, Real dt, Real state_time,
                          Real rate_time)
{
    const auto alpha_m = static_cast<Real>(params.alpha_m);
    const auto alpha_f = static_cast<Real>(params.alpha_f);
    const auto gamma = static_cast<Real>(params.gamma);
    systems::OperatorStageMeasurementMetadata level;
    level.scheme_name = std::string(record_name);
    level.temporal_order = temporal_order;
    level.prospective_accepted_step = step;
    level.prospective_attempt = attempt;
    level.step_start_time = start;
    level.step_end_time = end;
    level.state_time = state_time;
    level.rate_time = rate_time;
    level.dt = dt;
    level.stage_fraction = alpha_f;
    level.rate_fraction = alpha_m;
    level.rate_stencil_time = gamma * alpha_f * dt / alpha_m;
    level.capabilities = capabilities;
    level.integrator_parameters = {
        {std::string(kFirstOrderParameterNames[0]), alpha_m},
        {std::string(kFirstOrderParameterNames[1]), alpha_f},
        {std::string(kFirstOrderParameterNames[2]), gamma},
        {std::string(kFirstOrderParameterNames[3]), dt},
    };
    return level;
}

systems::OperatorStageMeasurementMetadata
nextAttemptTimeLevel(const TimeLoopOptions& options, int temporal_order, const TimeHistory& committed, Real dt,
                     Real end_time, std::uint64_t attempt)
{
    const auto capabilities = operatorStageCapabilities(options, temporal_order);
    const auto record_name = operatorStageRecordName(options);
    const auto step = static_cast<std::uint64_t>(committed.stepIndex() + 1);
    const auto start = static_cast<Real>(committed.time());
    if (capabilities.exact_capture_required) {
        const bool continuing_rate = committed.stepIndex() > 0 && committed.hasUDotState();
        const auto params = utils::generalizedAlphaFirstOrderForAttempt(options.generalized_alpha_rho_inf,
                                                                        continuing_rate, committed.dtPrev(), dt);
        return generalizedAlphaTimeLevel(capabilities, record_name, params, temporal_order, step, attempt, start,
                                         end_time, dt, utils::stageCoordinateTime(params.alpha_f, start, dt, end_time),
                                         utils::stageCoordinateTime(params.alpha_m, start, dt, end_time));
    }
    FE_THROW_IF(!capabilities.observation_available, InvalidArgumentException,
                "nextAttemptTimeLevel: the scheme issues no time level for its attempts");
    return endpointTimeLevel(capabilities, record_name, temporal_order, step, attempt, start, end_time, dt);
}

void operatorStageStateAtStage(const systems::OperatorStageMeasurementMetadata& level, std::span<const Real> start,
                               std::span<const Real> end, std::span<Real> out)
{
    blendStates(start, end, level.stage_fraction, out);
}

StagePath operatorStagePath(const systems::OperatorStageMeasurementMetadata& level) noexcept
{
    StagePath path;
    path.kind = level.capabilities.exact_capture_required ? StagePathKind::LinearFromStart : StagePathKind::StageValue;
    path.elapsed = level.dt * level.stage_fraction;
    path.stage_weight = path.kind == StagePathKind::LinearFromStart ? path.elapsed / 2 : path.elapsed;
    return path;
}

bool timeLevelBelongsToAttempt(const systems::OperatorStageMeasurementMetadata& level, const TimeHistory& history,
                               int attempt) noexcept
{
    return level.prospective_accepted_step == static_cast<std::uint64_t>(history.stepIndex() + 1) &&
           level.prospective_attempt == static_cast<std::uint64_t>(attempt) &&
           systems::finiteValuesAgree(level.step_start_time, static_cast<Real>(history.time()), Real{512.0}) &&
           systems::finiteValuesAgree(level.dt, static_cast<Real>(history.dt()), Real{512.0}) &&
           systems::finiteValuesAgree(level.step_end_time, static_cast<Real>(history.attemptEndTime()), Real{512.0});
}

bool capabilitiesObserveAttemptEnd(const systems::OperatorStageCapabilities& capabilities) noexcept
{
    return capabilities.observation_available && capabilities.endpoint_stage;
}

bool timeLevelObservesAttemptEnd(const systems::OperatorStageMeasurementMetadata& level) noexcept
{
    return capabilitiesObserveAttemptEnd(level.capabilities) && level.integrator_parameters.empty() &&
           std::isfinite(level.dt) && level.dt > 0.0 &&
           std::isfinite(level.state_time) && level.state_time == level.step_end_time;
}

bool timeLevelStateIsAttemptEnd(const systems::OperatorStageMeasurementMetadata& level) noexcept
{
    return std::bit_cast<std::uint64_t>(level.stage_fraction) == std::bit_cast<std::uint64_t>(Real{1.0}) &&
           !level.capabilities.exact_capture_required;
}

bool issuedLevelSamplesOffTheEndState(const systems::OperatorStageCapabilities& row,
                                      const StepIntegrationSource& source, int step_index) noexcept
{
    return row.exact_capture_required || source.listsSamples(step_index);
}

bool issuedLevelsMaySampleOffTheEndState(const systems::OperatorStageCapabilities& row,
                                         const StepIntegrationSource& source) noexcept
{
    return row.exact_capture_required || source.mayListSamples();
}

namespace {

/// Whether @p combination is the blend of @p kind levels at @p f: 1 - f on lag 1 and f on lag 0, a lag it does not
/// name holding 0; each lag named once and no other level.
[[nodiscard]] bool combinationIsBlendAt(const EnergyLevelCombination& combination, EnergyLevelKind kind,
                                        Real f) noexcept
{
    std::array<bool, 2> named{false, false};
    std::array<Real, 2> coefficient{Real{0.0}, Real{0.0}};
    for (const auto& term : combination) {
        if (term.level.kind != kind || term.level.lag < 0 || term.level.lag > 1 ||
            named[static_cast<std::size_t>(term.level.lag)]) {
            return false;
        }
        named[static_cast<std::size_t>(term.level.lag)] = true;
        coefficient[static_cast<std::size_t>(term.level.lag)] = term.coefficient;
    }
    return coefficient[0] == f && coefficient[1] == Real{1.0} - f;
}

/// Whether the pairing term @p term of a law of step @p step matches the sample at stage fraction @p fraction with
/// step fraction @p weight, rate fraction @p rate_fraction, and a rate taken at its own fraction when
/// @p rate_at_own_fraction (energyLawMatchesTimeLevel).
[[nodiscard]] bool pairingTermMatchesSample(const EnergyPairingTerm& term, Real fraction, Real weight,
                                            Real rate_fraction, bool rate_at_own_fraction, double step) noexcept
{
    if (std::bit_cast<std::uint64_t>(term.time_fraction) != std::bit_cast<std::uint64_t>(fraction) ||
        !systems::finiteValuesAgree(term.weight, weight * static_cast<Real>(step), Real{64.0}) ||
        !combinationIsBlendAt(term.state, EnergyLevelKind::State, fraction)) {
        return false;
    }
    const bool reads_rate = std::any_of(term.rate.begin(), term.rate.end(), [](const EnergyLevelTerm& level_term) {
        return level_term.level.kind == EnergyLevelKind::Rate;
    });
    return reads_rate ? combinationIsBlendAt(term.rate, EnergyLevelKind::Rate, rate_fraction) : rate_at_own_fraction;
}

} // namespace

bool energyLawMatchesTimeLevel(const DiscreteEnergyLaw& law, const systems::OperatorStageMeasurementMetadata& level) noexcept
{
    if (!(law.step == level.dt) || !std::isfinite(level.state_time) ||
        !(level.state_time == utils::stageCoordinateTime(level.stage_fraction, level.step_start_time, level.dt,
                                                         level.step_end_time))) {
        return false;
    }
    const auto& samples = level.evaluation_samples;
    if (samples.empty()) {
        const bool rate_at_own_fraction =
            std::bit_cast<std::uint64_t>(level.rate_fraction) == std::bit_cast<std::uint64_t>(level.stage_fraction);
        return law.pairing.size() == 1u &&
               pairingTermMatchesSample(law.pairing.front(), level.stage_fraction, Real{1.0}, level.rate_fraction,
                                        rate_at_own_fraction, law.step);
    }
    if (law.pairing.size() != samples.size()) {
        return false;
    }
    for (std::size_t k = 0; k < samples.size(); ++k) {
        if (!pairingTermMatchesSample(law.pairing[k], samples[k].stage_fraction, samples[k].weight,
                                      samples[k].stage_fraction, true, law.step)) {
            return false;
        }
    }
    return true;
}

std::vector<systems::OperatorStageSample>
energyLawEvaluationSamples(const DiscreteEnergyLaw& law, const systems::OperatorStageMeasurementMetadata& level)
{
    std::vector<systems::OperatorStageSample> samples;
    if (!energyLawMatchesTimeLevel(law, level)) {
        return samples;
    }
    const auto step = static_cast<Real>(law.step);
    if (level.evaluation_samples.empty()) {
        samples.push_back(systems::OperatorStageSample{.state_time = level.state_time,
                                                       .stage_fraction = level.stage_fraction,
                                                       .weight = law.pairing.front().weight / step});
        return samples;
    }
    for (std::size_t k = 0; k < law.pairing.size(); ++k) {
        samples.push_back(systems::OperatorStageSample{.state_time = level.evaluation_samples[k].state_time,
                                                       .stage_fraction = level.evaluation_samples[k].stage_fraction,
                                                       .weight = law.pairing[k].weight / step});
    }
    return samples;
}

AttemptTimeLevel resolveAttemptTimeLevel(const systems::OperatorStageCapabilities& capabilities,
                                         std::string_view record_name, int temporal_order, const TimeHistory& history,
                                         int attempt, const systems::OperatorStageMeasurementMetadata* captured)
{
    if (capabilities.endpoint_stage) {
        if (captured == nullptr) {
            return {.status = AttemptTimeLevelStatus::Resolved,
                    .level = endpointTimeLevel(capabilities, record_name, temporal_order, history, attempt)};
        }
        if (!timeLevelBelongsToAttempt(*captured, history, attempt)) {
            return {.status = AttemptTimeLevelStatus::Stale};
        }
        // A captured level resolves the attempt only if this row issued it, under this record name and order.
        if (captured->capabilities != capabilities || captured->scheme_name != record_name ||
            captured->temporal_order != temporal_order) {
            return {.status = AttemptTimeLevelStatus::UnexpectedCapture};
        }
        return {.status = AttemptTimeLevelStatus::Resolved, .level = *captured};
    }
    if (!capabilities.exact_capture_required || captured == nullptr) {
        return {.status = AttemptTimeLevelStatus::MissingCapture};
    }
    if (!timeLevelBelongsToAttempt(*captured, history, attempt)) {
        return {.status = AttemptTimeLevelStatus::Stale};
    }
    return {.status = AttemptTimeLevelStatus::Resolved, .level = *captured};
}

TimeLevelParameterAgreement timeLevelParametersAgree(const systems::OperatorStageMeasurementMetadata& level,
                                                     Real step) noexcept
{
    const auto& parameters = level.integrator_parameters;
    if (parameters.empty()) {
        return {.family = true, .stage_fraction = true, .step = true};
    }
    if (!issuedFirstOrderEntries(parameters)) {
        return {};
    }
    const Real alpha_m = parameters[0].second;
    const Real alpha_f = parameters[1].second;
    const Real gamma = parameters[2].second;
    const Real dt = parameters[3].second;
    return {.family = generalizedAlphaFirstOrderFamilyContains(alpha_m, alpha_f, gamma, dt),
            .stage_fraction = systems::finiteValuesAgree(level.stage_fraction, alpha_f, Real{512.0}),
            .step = systems::finiteValuesAgree(dt, step, Real{512.0})};
}

Real timeLevelRateUpdateInterval(const systems::OperatorStageMeasurementMetadata& level) noexcept
{
    const auto& parameters = level.integrator_parameters;
    if (parameters.empty()) {
        return level.capabilities.endpoint_work_eligible ? level.dt : std::numeric_limits<Real>::quiet_NaN();
    }
    if (!issuedFirstOrderEntries(parameters)) {
        return std::numeric_limits<Real>::quiet_NaN();
    }
    // The first-order rate update divides the endpoint increment by gamma dt.
    Real interval = level.dt;
    interval *= parameters[2].second;
    return interval;
}

RecordedTimeLevelCheck checkRecordedTimeLevel(const systems::OperatorStageMeasurementMetadata& level,
                                              Real accepted_end_time, Real accepted_step,
                                              Real stage_time_factor) noexcept
{
    const auto identities = systems::operatorStageTimeIdentities(level, stage_time_factor);
    const Real expected_stage_time = accepted_end_time - (Real{1.0} - level.stage_fraction) * accepted_step;
    return {.complete = identities.finite_times && identities.stage_fraction && identities.samples,
            .shape = identities.shape,
            .stage_time = systems::finiteValuesAgree(level.state_time, expected_stage_time, stage_time_factor),
            .parameters = timeLevelParametersAgree(level, accepted_step)};
}

bool sameRecordedTimeLevel(const systems::OperatorStageMeasurementMetadata& a,
                           const systems::OperatorStageMeasurementMetadata& b) noexcept
{
    return a.state_time == b.state_time && a.stage_fraction == b.stage_fraction &&
           a.integrator_parameters == b.integrator_parameters && a.evaluation_samples == b.evaluation_samples;
}

} // namespace timestepping
} // namespace FE
} // namespace svmp
