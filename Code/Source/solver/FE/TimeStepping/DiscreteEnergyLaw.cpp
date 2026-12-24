/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "TimeStepping/DiscreteEnergyLaw.h"

#include "Core/FEException.h"
#include "Systems/TimeIntegrator.h"
#include "TimeStepping/MultiStageScheme.h"
#include "TimeStepping/StepIntegration.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace svmp {
namespace FE {
namespace timestepping {

namespace {

[[nodiscard]] EnergyLevelTerm state(int lag, Real coefficient)
{
    return EnergyLevelTerm{.level = EnergyLevel{.kind = EnergyLevelKind::State, .lag = lag},
                           .coefficient = coefficient};
}

[[nodiscard]] EnergyLevelTerm rate(int lag, Real coefficient)
{
    return EnergyLevelTerm{.level = EnergyLevel{.kind = EnergyLevelKind::Rate, .lag = lag},
                           .coefficient = coefficient};
}

void requirePositiveStep(double step, const char* who)
{
    FE_THROW_IF(!(step > 0.0) || !std::isfinite(step), InvalidArgumentException,
                std::string(who) + ": the step must be finite and positive");
}

} // namespace

int DiscreteEnergyLaw::deepestLag(EnergyLevelKind kind) const noexcept
{
    int deepest = -1;
    auto visit = [&](const EnergyLevelCombination& combination, int shift) {
        for (const auto& term : combination) {
            if (term.level.kind == kind) {
                deepest = std::max(deepest, term.level.lag + shift);
            }
        }
    };
    for (const auto& term : pairing) {
        visit(term.rate, 0);
        visit(term.state, 0);
    }
    for (const auto& term : energy) {
        visit(term.combination, 1);
    }
    for (const auto& term : remainder) {
        visit(term.combination, 0);
    }
    return deepest;
}

namespace {

[[nodiscard]] bool endStateAlone(const EnergyLevelCombination& combination) noexcept
{
    return combination.size() == 1u && combination.front().level.kind == EnergyLevelKind::State &&
           combination.front().level.lag == 0 && combination.front().coefficient == Real{1.0};
}

[[nodiscard]] bool statesOnly(const EnergyLevelCombination& combination) noexcept
{
    return std::all_of(combination.begin(), combination.end(),
                       [](const EnergyLevelTerm& term) { return term.level.kind == EnergyLevelKind::State; });
}

} // namespace

bool energyLawIsEndpointDifference(const DiscreteEnergyLaw& law) noexcept
{
    if (!(std::isfinite(law.step) && law.step > 0.0) || law.pairing.size() != 1u || law.energy.size() != 1u ||
        law.remainder.size() != 1u) {
        return false;
    }
    const auto& pairing = law.pairing.front();
    if (!(pairing.weight == static_cast<Real>(law.step)) || !endStateAlone(pairing.state) ||
        !(pairing.time_fraction == Real{1.0}) || !statesOnly(pairing.rate)) {
        return false;
    }
    if (!endStateAlone(law.energy.front().combination)) {
        return false;
    }
    const auto& remainder = law.remainder.front().combination;
    return remainder.size() == 2u && statesOnly(remainder) && remainder[0].level.lag == 0 &&
           remainder[1].level.lag == 1 && remainder[0].coefficient != Real{0.0} &&
           remainder[1].coefficient == -remainder[0].coefficient;
}

namespace {

/// The step-scaled weights b_j = step * a_j of a first-derivative stencil of at most two history levels, and the
/// tolerance of its identities, 64 eps (|b0| + |b1| + |b2|).
struct OneLegWeights {
    Real b0{0.0};
    Real b1{0.0};
    Real b2{0.0};
    Real tolerance{0.0};
};

/// The weights of @p dt1 at @p step after the checks every stencil an integrator issues meets: a finite positive
/// step, a first-derivative stencil of one or two history levels, consistent (its weights sum to zero), with a
/// negative first history weight.  Each failure throws its text.
OneLegWeights oneLegWeights(const assembly::TimeDerivativeStencil& dt1, double step)
{
    requirePositiveStep(step, "oneLegEnergyLaw");
    FE_THROW_IF(dt1.order != 1, InvalidArgumentException,
                "oneLegEnergyLaw: the stencil must be a first-derivative stencil");
    FE_THROW_IF(dt1.a.empty() || dt1.requiredHistoryStates() > 2, InvalidArgumentException,
                "oneLegEnergyLaw: a G-norm law is available for stencils of one or two history levels only");

    const Real k = static_cast<Real>(step);
    OneLegWeights w;
    w.b0 = k * dt1.coeff(0);
    w.b1 = k * dt1.coeff(1);
    w.b2 = k * dt1.coeff(2);
    const Real size = std::abs(w.b0) + std::abs(w.b1) + std::abs(w.b2);
    w.tolerance = Real(64) * std::numeric_limits<Real>::epsilon() * size;
    FE_THROW_IF(!(size > 0.0) || std::abs(w.b0 + w.b1 + w.b2) > w.tolerance, InvalidArgumentException,
                "oneLegEnergyLaw: the stencil is not consistent (its weights do not sum to zero)");
    FE_THROW_IF(!(w.b1 < 0.0), InvalidArgumentException,
                "oneLegEnergyLaw: the stencil has no G-norm law (its first history weight is not negative)");
    return w;
}

/// The refusal of a one-leg stencil without a real G-norm law (oneLegLawAdmits).
constexpr const char* kNoRealGNormLaw =
    "oneLegEnergyLaw: the stencil has no real G-norm law (b1^2 < 8 b2; e.g. variable-step BDF2 "
    "with a step ratio above one)";

/// Whether the G-norm law of the weights @p w exists: x^2 - s x + b2/2 with s^2 = -b1/2 has real roots within the
/// weights' tolerance.  False for variable-step BDF2 with a step ratio above one.
[[nodiscard]] bool oneLegLawAdmits(const OneLegWeights& w) noexcept
{
    const Real s = std::sqrt(-0.5 * w.b1);
    const Real discriminant = s * s - 2.0 * w.b2;
    return !(discriminant < -w.tolerance);
}

/// The refusal of carried-rate parameters outside identity (8) (carriedRateLawAdmits).
constexpr const char* kCarriedRateIdentityRefusal =
    "generalizedAlphaEnergyLaw: identity (8) needs gamma = 1/2 + alpha_m - alpha_f = alpha_f "
    "(a constant step of the spectral-radius family)";

/// Whether identity (8) holds for the carried-rate parameters: gamma = 1/2 + alpha_m - alpha_f and gamma = alpha_f,
/// each within 64 eps (1 + |alpha_f| + |alpha_m| + |gamma|) (the spectral-radius family at a constant step).
[[nodiscard]] bool carriedRateLawAdmits(Real alpha_f, Real alpha_m, Real gamma) noexcept
{
    const Real tolerance = Real(64) * std::numeric_limits<Real>::epsilon() *
                           (Real(1) + std::abs(alpha_f) + std::abs(alpha_m) + std::abs(gamma));
    return !(std::abs(gamma - (0.5 + alpha_m - alpha_f)) > tolerance || std::abs(gamma - alpha_f) > tolerance);
}

} // namespace

DiscreteEnergyLaw oneLegEnergyLaw(const assembly::TimeDerivativeStencil& dt1, double step)
{
    const auto w = oneLegWeights(dt1, step);
    FE_THROW_IF(!oneLegLawAdmits(w), InvalidArgumentException, kNoRealGNormLaw);
    const Real k = static_cast<Real>(step);
    const Real b1 = w.b1;
    const Real b2 = w.b2;

    // Coefficient matching of b0 x0.x0 + b1 x0.x1 + b2 x0.x2 against
    // E(x0,x1) - E(x1,x2) + |c0 x0 + c1 x1 + c2 x2|^2.
    const Real s = std::sqrt(-0.5 * b1);
    const Real discriminant = s * s - 2.0 * b2;
    // c0 >= c2; a one-level stencil (b2 = 0) has c2 = 0 exactly.
    Real c0 = s;
    Real c2 = 0.0;
    if (b2 != 0.0) {
        const Real root = std::sqrt(std::max(discriminant, Real(0)));
        c0 = 0.5 * (s + root);
        c2 = 0.5 * (s - root);
    }
    const Real c1 = -(c0 + c2);

    DiscreteEnergyLaw law;
    law.name = "one-leg G-norm (" + std::to_string(dt1.requiredHistoryStates()) + " history levels)";
    law.step = step;

    EnergyPairingTerm pairing;
    pairing.weight = k;
    for (int j = 0; j <= dt1.requiredHistoryStates(); ++j) {
        if (dt1.coeff(j) != 0.0) {
            pairing.rate.push_back(state(j, dt1.coeff(j)));
        }
    }
    pairing.state = {state(0, 1.0)};
    pairing.time_fraction = 1.0;
    law.pairing.push_back(std::move(pairing));

    if (c2 != 0.0) {
        law.energy.push_back(EnergySquareTerm{.weight = c2 * c2, .combination = {state(0, 1.0)}});
        law.energy.push_back(EnergySquareTerm{.weight = 1.0, .combination = {state(0, c1), state(1, c2)}});
    } else {
        law.energy.push_back(EnergySquareTerm{.weight = c1 * c1, .combination = {state(0, 1.0)}});
    }
    EnergySquareTerm remainder{.weight = 1.0, .combination = {state(0, c0), state(1, c1)}};
    if (c2 != 0.0) {
        remainder.combination.push_back(state(2, c2));
    }
    law.remainder.push_back(std::move(remainder));
    return law;
}

DiscreteEnergyLaw endpointTrapezoidalEnergyLaw(double step, double theta)
{
    requirePositiveStep(step, "endpointTrapezoidalEnergyLaw");
    FE_THROW_IF(theta != 0.5, InvalidArgumentException,
                "endpointTrapezoidalEnergyLaw: identity (9) holds for the theta step at theta = 1/2 only");
    const Real k = static_cast<Real>(step);

    DiscreteEnergyLaw law;
    law.name = "endpoint trapezoidal";
    law.step = step;
    // The theta step's two residuals: the start state's, then the end state's.
    law.pairing.push_back(EnergyPairingTerm{.weight = thetaStepAdditionWeights(theta).non_time_derivative * k,
                                            .rate = {rate(1, 1.0)},
                                            .state = {state(1, 1.0)},
                                            .time_fraction = 0.0});
    law.pairing.push_back(EnergyPairingTerm{.weight = thetaStepStageWeights(theta).non_time_derivative * k,
                                            .rate = {rate(0, 1.0)},
                                            .state = {state(0, 1.0)},
                                            .time_fraction = 1.0});
    law.energy.push_back(EnergySquareTerm{.weight = 0.5, .combination = {state(0, 1.0)}});
    law.energy.push_back(EnergySquareTerm{.weight = 0.125 * k * k, .combination = {rate(0, 1.0)}});
    return law;
}

DiscreteEnergyLaw generalizedAlphaEnergyLaw(const utils::GeneralizedAlphaFirstOrderParams& params, double step)
{
    requirePositiveStep(step, "generalizedAlphaEnergyLaw");
    const Real alpha_f = static_cast<Real>(params.alpha_f);
    const Real alpha_m = static_cast<Real>(params.alpha_m);
    const Real gamma = static_cast<Real>(params.gamma);
    FE_THROW_IF(!std::isfinite(alpha_f) || !std::isfinite(alpha_m) || !std::isfinite(gamma) || !(alpha_f > 0.0),
                InvalidArgumentException, "generalizedAlphaEnergyLaw: invalid parameters");
    FE_THROW_IF(!carriedRateLawAdmits(alpha_f, alpha_m, gamma), InvalidArgumentException,
                kCarriedRateIdentityRefusal);

    const Real k = static_cast<Real>(step);
    const Real d = alpha_f - 0.5;

    DiscreteEnergyLaw law;
    law.name = "carried-rate generalized-alpha";
    law.step = step;
    law.pairing.push_back(EnergyPairingTerm{
        .weight = k,
        .rate = {rate(1, 1.0 - alpha_m), rate(0, alpha_m)},
        .state = {state(1, 1.0 - alpha_f), state(0, alpha_f)},
        .time_fraction = alpha_f});
    law.energy.push_back(EnergySquareTerm{.weight = 0.5, .combination = {state(0, 1.0), rate(0, k * d)}});
    law.energy.push_back(EnergySquareTerm{.weight = 0.5 * k * k * d * d, .combination = {rate(0, 1.0)}});
    law.remainder.push_back(
        EnergySquareTerm{.weight = 2.0 * k * k * d * d * d, .combination = {rate(0, 1.0), rate(1, -1.0)}});
    return law;
}

namespace {

/// The energy law of step @p step_index of a run with @p options, or why there is none, with the text that states
/// the absence (the refusing builder's text for StepChange and InvalidStep, the scheme refusal for NotIssued).  The
/// carried rate continues from the previous step when @p continuing_rate.  The one body of issuedEnergyLaw and
/// energyLawForStep.
struct StepLaw {
    IssuedEnergyLaw issued{};
    std::string refusal{};
};

StepLaw stepLaw(const TimeLoopOptions& options, int step_index, double step, double previous_step,
                bool continuing_rate)
{
    const auto absent = [](EnergyLawAbsence absence, std::string refusal) {
        return StepLaw{.issued = {.law = std::nullopt, .absence = absence}, .refusal = std::move(refusal)};
    };
    const auto issue = [](DiscreteEnergyLaw law) {
        return StepLaw{.issued = {.law = std::move(law), .absence = EnergyLawAbsence::None}, .refusal = {}};
    };
    if (!(step > 0.0) || !std::isfinite(step)) {
        return absent(EnergyLawAbsence::InvalidStep, "energyLawForStep: the step must be finite and positive");
    }
    const double previous = previous_step > 0.0 ? previous_step : step;
    switch (options.scheme) {
        case SchemeKind::BackwardEuler: {
            systems::SystemStateView view;
            view.dt = step;
            const auto context = systems::BackwardDifferenceIntegrator{}.buildContext(1, view);
            return issue(oneLegEnergyLaw(*context.dt1, step));
        }
        case SchemeKind::BDF2: {
            if (const auto theta = startingThetaAtStep(startingStepTheta(options), step_index)) {
                return issue(endpointTrapezoidalEnergyLaw(step, *theta));
            }
            systems::SystemStateView view;
            view.dt = step;
            view.dt_prev = previous;
            const auto context = systems::BDF2Integrator{}.buildContext(1, view);
            if (!oneLegLawAdmits(oneLegWeights(*context.dt1, step))) {
                return absent(EnergyLawAbsence::StepChange, kNoRealGNormLaw);
            }
            return issue(oneLegEnergyLaw(*context.dt1, step));
        }
        case SchemeKind::GeneralizedAlpha: {
            // As TimeLoop: the parameters of the attempt for the step lengths and the carried-rate rule.
            if (continuing_rate && !std::isfinite(previous)) {
                return absent(EnergyLawAbsence::InvalidStep,
                              "generalized-alpha step lengths must be finite and positive");
            }
            const auto params = utils::generalizedAlphaFirstOrderForAttempt(options.generalized_alpha_rho_inf,
                                                                            continuing_rate, previous, step);
            const Real alpha_f = static_cast<Real>(params.alpha_f);
            const Real alpha_m = static_cast<Real>(params.alpha_m);
            const Real gamma = static_cast<Real>(params.gamma);
            if (std::isfinite(alpha_f) && std::isfinite(alpha_m) && std::isfinite(gamma) && alpha_f > 0.0 &&
                !carriedRateLawAdmits(alpha_f, alpha_m, gamma)) {
                return absent(EnergyLawAbsence::StepChange, kCarriedRateIdentityRefusal);
            }
            return issue(generalizedAlphaEnergyLaw(params, step));
        }
        default:
            break;
    }
    return absent(EnergyLawAbsence::NotIssued, "energyLawForStep: no discrete energy law is recorded for this scheme");
}

} // namespace

DiscreteEnergyLaw energyLawForStep(const TimeLoopOptions& options,
                                   int step_index,
                                   double step,
                                   double previous_step)
{
    // A run that carries its rate from the first step.
    auto answer = stepLaw(options, step_index, step, previous_step, step_index > 0);
    if (answer.issued.law.has_value()) {
        return std::move(*answer.issued.law);
    }
    if (answer.issued.absence == EnergyLawAbsence::NotIssued) {
        FE_NOT_IMPLEMENTED(answer.refusal);
    }
    FE_THROW(InvalidArgumentException, answer.refusal);
}

std::string_view energyLawAbsenceName(EnergyLawAbsence absence) noexcept
{
    switch (absence) {
        case EnergyLawAbsence::None:
            return "none";
        case EnergyLawAbsence::NotIssued:
            return "not_issued";
        case EnergyLawAbsence::StepChange:
            return "step_change";
        case EnergyLawAbsence::InvalidStep:
            return "invalid_step";
    }
    return "invalid_step";
}

IssuedEnergyLaw issuedEnergyLaw(const TimeLoopOptions& options, const TimeHistory& history)
{
    const bool continuing_rate = history.stepIndex() > 0 && history.hasUDotState();
    return stepLaw(options, history.stepIndex(), history.dt(), history.dtPrev(), continuing_rate).issued;
}

IssuedEnergyLaw issuedEnergyLaw(const TimeLoopOptions& options,
                                int step_index,
                                double step,
                                double previous_step)
{
    return stepLaw(options, step_index, step, previous_step, step_index > 0).issued;
}

} // namespace timestepping
} // namespace FE
} // namespace svmp
