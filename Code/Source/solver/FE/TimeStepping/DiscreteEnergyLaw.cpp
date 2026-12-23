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

DiscreteEnergyLaw oneLegEnergyLaw(const assembly::TimeDerivativeStencil& dt1, double step)
{
    requirePositiveStep(step, "oneLegEnergyLaw");
    FE_THROW_IF(dt1.order != 1, InvalidArgumentException,
                "oneLegEnergyLaw: the stencil must be a first-derivative stencil");
    FE_THROW_IF(dt1.a.empty() || dt1.requiredHistoryStates() > 2, InvalidArgumentException,
                "oneLegEnergyLaw: a G-norm law is available for stencils of one or two history levels only");

    const Real k = static_cast<Real>(step);
    const Real b0 = k * dt1.coeff(0);
    const Real b1 = k * dt1.coeff(1);
    const Real b2 = k * dt1.coeff(2);
    const Real size = std::abs(b0) + std::abs(b1) + std::abs(b2);
    const Real tolerance = Real(64) * std::numeric_limits<Real>::epsilon() * size;
    FE_THROW_IF(!(size > 0.0) || std::abs(b0 + b1 + b2) > tolerance, InvalidArgumentException,
                "oneLegEnergyLaw: the stencil is not consistent (its weights do not sum to zero)");
    FE_THROW_IF(!(b1 < 0.0), InvalidArgumentException,
                "oneLegEnergyLaw: the stencil has no G-norm law (its first history weight is not negative)");

    // Coefficient matching of b0 x0.x0 + b1 x0.x1 + b2 x0.x2 against
    // E(x0,x1) - E(x1,x2) + |c0 x0 + c1 x1 + c2 x2|^2.
    const Real s = std::sqrt(-0.5 * b1);
    Real discriminant = s * s - 2.0 * b2;
    FE_THROW_IF(discriminant < -tolerance, InvalidArgumentException,
                "oneLegEnergyLaw: the stencil has no real G-norm law (b1^2 < 8 b2; e.g. variable-step BDF2 "
                "with a step ratio above one)");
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
    const Real tolerance = Real(64) * std::numeric_limits<Real>::epsilon() *
                           (Real(1) + std::abs(alpha_f) + std::abs(alpha_m) + std::abs(gamma));
    FE_THROW_IF(!std::isfinite(alpha_f) || !std::isfinite(alpha_m) || !std::isfinite(gamma) || !(alpha_f > 0.0),
                InvalidArgumentException, "generalizedAlphaEnergyLaw: invalid parameters");
    FE_THROW_IF(std::abs(gamma - (0.5 + alpha_m - alpha_f)) > tolerance || std::abs(gamma - alpha_f) > tolerance,
                InvalidArgumentException,
                "generalizedAlphaEnergyLaw: identity (8) needs gamma = 1/2 + alpha_m - alpha_f = alpha_f "
                "(a constant step of the spectral-radius family)");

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

DiscreteEnergyLaw energyLawForStep(const TimeLoopOptions& options,
                                   int step_index,
                                   double step,
                                   double previous_step)
{
    requirePositiveStep(step, "energyLawForStep");
    const double previous = previous_step > 0.0 ? previous_step : step;
    switch (options.scheme) {
        case SchemeKind::BackwardEuler: {
            systems::SystemStateView view;
            view.dt = step;
            const auto context = systems::BackwardDifferenceIntegrator{}.buildContext(1, view);
            return oneLegEnergyLaw(*context.dt1, step);
        }
        case SchemeKind::BDF2: {
            if (const auto theta = startingThetaAtStep(startingStepTheta(options), step_index)) {
                return endpointTrapezoidalEnergyLaw(step, *theta);
            }
            systems::SystemStateView view;
            view.dt = step;
            view.dt_prev = previous;
            const auto context = systems::BDF2Integrator{}.buildContext(1, view);
            return oneLegEnergyLaw(*context.dt1, step);
        }
        case SchemeKind::GeneralizedAlpha: {
            // As TimeLoop, for a run that carries its rate from the first step.
            return generalizedAlphaEnergyLaw(
                utils::generalizedAlphaFirstOrderForAttempt(options.generalized_alpha_rho_inf, step_index > 0,
                                                            previous, step),
                step);
        }
        default:
            break;
    }
    FE_NOT_IMPLEMENTED("energyLawForStep: no discrete energy law is recorded for this scheme");
}

} // namespace timestepping
} // namespace FE
} // namespace svmp
