/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_DISCRETE_ENERGY_LAW_H
#define SVMP_FE_TIMESTEPPING_DISCRETE_ENERGY_LAW_H

/**
 * @file DiscreteEnergyLaw.h
 * @brief The algebraic energy identity of one step of a time integrator
 *
 * For a symmetric positive semidefinite mass M and the levels of a state
 * sequence (states U^j and, for one-step schemes that carry a rate, the
 * carried rates g^j), a step n -> n+1 of the integrators below satisfies an
 * identity of the form
 *
 *     sum_t w_t (M L_t, R_t)  =  E_{n+1} - E_n + D_n ,
 *
 * where each L_t, R_t is a fixed linear combination of the levels (the stage
 * rate and the stage state the spatial terms are tested with), E is a sum of
 * weighted squared M-norms of level combinations (E_n is E_{n+1} one level
 * earlier), and D_n >= 0 is the algorithmic remainder.  Testing the discrete
 * equation M A_* + F(U_*) = 0 with U_* turns the left side into the work and
 * dissipation of the spatial terms, which is how a formulation proves
 * unconditional stability.  A DiscreteEnergyLaw records that identity as data
 * (which levels, which weights) so a scheme-neutral evaluator
 * (analysis::evaluateEnergyIdentity) can check it on a computed sequence.
 *
 * Only this file and its implementation read scheme parameters (the
 * generalized-alpha alpha_f, alpha_m, gamma and the scheme kind):
 *
 * - oneLegEnergyLaw: the G-norm identity of a one-leg stencil
 *   dU/dt ~ a0 U^{n+1} + a1 U^n + a2 U^{n-1} with sum(a) = 0, derived from the
 *   integrator's own `assembly::TimeDerivativeStencil` (BDF1; constant-step
 *   BDF2, report identity (7): E = 1/4(|U^{n+1}|^2 + |2U^{n+1} - U^n|^2),
 *   D = 1/4 |U^{n+1} - 2U^n + U^{n-1}|^2).
 * - endpointTrapezoidalEnergyLaw: the TimeLoop's Crank-Nicolson start of BDF2
 *   (endpoint-averaged spatial terms), identity (9), with the endpoint rates
 *   g_j that satisfy each endpoint's instantaneous balance:
 *   E_j = 1/2 |U^j|^2 + k^2/8 |g_j|^2, D = 0.
 * - generalizedAlphaEnergyLaw: the carried-rate first-order generalized-alpha
 *   step at a constant step, identity (8): with d = alpha_f - 1/2 and
 *   Y = U + k d g, E = 1/2 (|Y|^2 + k^2 d^2 |g|^2), D = 2 k^2 d^3 |g^{n+1} - g^n|^2.
 * - energyLawForStep: the law of the step the TimeLoop takes for a scheme.
 * - issuedEnergyLaw: the same law, or why the integrator issues none for an
 *   attempt (EnergyLawAbsence), never thrown for an absence.
 */

#include "Assembly/TimeIntegrationContext.h"
#include "Core/Types.h"
#include "TimeStepping/TimeLoop.h"
#include "TimeStepping/TimeSteppingUtils.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace svmp {
namespace FE {
namespace timestepping {

/// A level of the sequence, counted back from the end of the step: lag 0 is
/// level n+1, lag 1 is level n, lag 2 is level n-1.
enum class EnergyLevelKind : std::uint8_t {
    State,   ///< U^j
    Rate,    ///< the carried rate g^j (or an endpoint rate)
};

struct EnergyLevel {
    EnergyLevelKind kind{EnergyLevelKind::State};
    int lag{0};
};

struct EnergyLevelTerm {
    EnergyLevel level{};
    Real coefficient{0.0};
};

/// sum_i coefficient_i * level_i
using EnergyLevelCombination = std::vector<EnergyLevelTerm>;

/// weight * (M rate, state); the spatial terms tested with `state` are
/// evaluated at t_n + time_fraction * k.
struct EnergyPairingTerm {
    Real weight{0.0};
    EnergyLevelCombination rate{};
    EnergyLevelCombination state{};
    Real time_fraction{1.0};
};

/// weight * |combination|_M^2
struct EnergySquareTerm {
    Real weight{0.0};
    EnergyLevelCombination combination{};
};

struct DiscreteEnergyLaw {
    std::string name{};
    double step{0.0};
    std::vector<EnergyPairingTerm> pairing{};
    std::vector<EnergySquareTerm> energy{};      ///< E_{n+1}; E_n is the same one lag later
    std::vector<EnergySquareTerm> remainder{};   ///< D_n >= 0

    /// The largest lag of a state (rate) level any term reads, counting the
    /// one-lag shift of E_n; -1 when no term reads that kind.
    [[nodiscard]] int deepestLag(EnergyLevelKind kind) const noexcept;
};

/**
 * @brief Whether @p law has the endpoint-difference form: one pairing term
 *        whose weight is law.step (finite and positive), whose state
 *        combination is the end state alone (State level, lag 0, coefficient
 *        1) at time fraction 1, and whose rate combination reads State levels
 *        only; one energy term over the end state alone; one remainder term
 *        over the end state and the state one level earlier, with
 *        coefficients c and -c (c != 0); no Rate level in any term.
 *
 * Reads only @p law.
 */
[[nodiscard]] bool energyLawIsEndpointDifference(const DiscreteEnergyLaw& law) noexcept;

/**
 * @brief The G-norm identity of a consistent one-leg stencil of at most two
 *        history levels, scaled by @p step
 *
 * With b_j = step * a_j (sum b_j = 0) the identity is
 * step (M A, U^{n+1}) = E_{n+1} - E_n + |c0 U^{n+1} + c1 U^n + c2 U^{n-1}|_M^2,
 * E_{n+1} = c2^2 |U^{n+1}|^2 + |c1 U^{n+1} + c2 U^n|^2, where c0 >= c2 are the
 * roots of x^2 - s x + b2/2 with s^2 = -b1/2, c1 = -(c0 + c2).  Refuses a
 * stencil that is inconsistent, has more than two history levels, or has no
 * real G-norm of this form (variable-step BDF2 with a step ratio above one).
 */
[[nodiscard]] DiscreteEnergyLaw oneLegEnergyLaw(const assembly::TimeDerivativeStencil& dt1, double step);

/**
 * @brief Identity (9) of the endpoint-trapezoidal (Crank-Nicolson) theta step
 *        of length @p step at @p theta
 *
 * Its two pairing terms are the theta step's two residuals: the start state's
 * at time fraction 0 with the weight thetaStepAdditionWeights(theta) times the
 * step, and the end state's at time fraction 1 with the weight
 * thetaStepStageWeights(theta) times the step.  Identity (9) holds at theta =
 * 1/2 only, so every other theta is refused (as generalizedAlphaEnergyLaw
 * refuses other parameters).
 */
[[nodiscard]] DiscreteEnergyLaw endpointTrapezoidalEnergyLaw(double step, double theta);

/**
 * @brief Identity (8) of the carried-rate first-order generalized-alpha step
 *
 * Holds for gamma = 1/2 + alpha_m - alpha_f and gamma = alpha_f (the
 * spectral-radius family at a constant step); refuses other parameters, such
 * as the weights of a step-length change.
 */
[[nodiscard]] DiscreteEnergyLaw generalizedAlphaEnergyLaw(const utils::GeneralizedAlphaFirstOrderParams& params,
                                                          double step);

/**
 * @brief The law of step @p step_index of a TimeLoop run with @p options
 *
 * BackwardEuler: the one-leg law of the BDF1 stencil.  BDF2: the endpoint
 * trapezoidal law at its starting step (the TimeLoop's Crank-Nicolson start,
 * at startingStepTheta through startingThetaAtStep), then the one-leg law of
 * the BDF2 integrator's stencil for (step, previous_step).
 * GeneralizedAlpha: the law of the first-order parameters the TimeLoop uses
 * for (previous_step, step), for a run that carries its rate from the first
 * step (utils::generalizedAlphaFirstOrderForAttempt).  Other schemes are
 * refused.
 */
[[nodiscard]] DiscreteEnergyLaw energyLawForStep(const TimeLoopOptions& options,
                                                 int step_index,
                                                 double step,
                                                 double previous_step);

/// Why the integrator issues no energy law for an attempt: None when it issues one; NotIssued when the scheme issues
/// none; StepChange when the law holds only at steps the attempt's step lengths do not meet (the carried-rate
/// identity at a change of the step length, a one-leg stencil without a real G-norm); InvalidStep when a step length
/// the law reads is not finite and positive.
enum class EnergyLawAbsence : std::uint8_t { None, NotIssued, StepChange, InvalidStep };

/// The energy law the integrator issues for an attempt, or why there is none (law is empty exactly when absence is
/// not None).
/// The record word of @p absence: "none", "not_issued", "step_change" or "invalid_step".
[[nodiscard]] std::string_view energyLawAbsenceName(EnergyLawAbsence absence) noexcept;

struct IssuedEnergyLaw {
    std::optional<DiscreteEnergyLaw> law{};
    EnergyLawAbsence absence{EnergyLawAbsence::NotIssued};
};

/**
 * @brief The energy law of the attempt @p history holds at its start, or why there is none
 *
 * The step index, step and previous step are the history's (stepIndex(), dt(), dtPrev(), as the time loop sets
 * them before on_step_start), and a carried rate continues from the previous step exactly when stepIndex() > 0 and
 * the history holds a rate (the rule of nextAttemptTimeLevel), so the law and the attempt's time level are built
 * from one rule.  Each admissibility condition is the one the throwing builders state.  Never throws for an
 * absence; a stencil or parameter set that no integrator issues stays a thrown defect of its builder.
 */
[[nodiscard]] IssuedEnergyLaw issuedEnergyLaw(const TimeLoopOptions& options, const TimeHistory& history);

/// The same for explicit step data and a run that carries its rate from the first step (the step data of
/// energyLawForStep, which throws through this answer for an absence).
[[nodiscard]] IssuedEnergyLaw issuedEnergyLaw(const TimeLoopOptions& options,
                                              int step_index,
                                              double step,
                                              double previous_step);

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_DISCRETE_ENERGY_LAW_H
