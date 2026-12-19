/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_ANALYSIS_DISCRETE_ENERGY_IDENTITY_H
#define SVMP_FE_ANALYSIS_DISCRETE_ENERGY_IDENTITY_H

/**
 * @file DiscreteEnergyIdentity.h
 * @brief Scheme-neutral check of a discrete energy identity on a state sequence
 *
 * A `timestepping::DiscreteEnergyLaw` (built in FE/TimeStepping, the only
 * place that reads scheme parameters) states, for each step n -> n+1,
 *
 *     P_n := sum_t w_t (M L_t, R_t)  =  E_{n+1} - E_n + D_n ,
 *
 * with level combinations L_t (stage rates), R_t (stage states), energy E and
 * algorithmic remainder D >= 0.  evaluateEnergyIdentity evaluates every term
 * on a recorded sequence with a caller's symmetric mass and returns:
 *
 * - left_side = E_{n+1} - E_n + D_n,
 * - rate_pairing = P_n from the recorded levels (the identity itself: it holds
 *   to round-off exactly when the levels obey the integrator's update, e.g.
 *   the carried-rate recursion of a stage integrator),
 * - right_side = the caller's supplied work minus dissipation of the spatial
 *   terms at the stages, sum_t w_t [W(R_t) - D(R_t)] (the energy balance of
 *   the discrete equation tested with its stage state), when supplied,
 * - the normalized defects |rate_pairing - left_side| / scale and
 *   |right_side - left_side| / scale, scale = |E_{n+1}| + |E_n| + |D_n| +
 *   |right_side| (+ the absolute supplied magnitude, when given).
 *
 * The evaluator reads no scheme parameter: only the law's weights and levels.
 * A formulation with several fields whose energy is that of a combined
 * variable (e.g. U = u + z) records the combined sequence for the law and
 * evaluates its own work and dissipation at the stage combinations
 * (combineLevels applies a law's combination to any sequence).
 */

#include "Core/Types.h"
#include "TimeStepping/DiscreteEnergyLaw.h"

#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace svmp {
namespace FE {
namespace analysis {

/// The accepted levels of a run: states U^0..U^N and, when the law reads
/// them, the matching rates g^0..g^N (carried or endpoint rates).
struct EnergyStateSequence {
    std::vector<std::vector<Real>> states{};
    std::vector<std::vector<Real>> rates{};
};

/// y = M x for a symmetric positive semidefinite M (y is sized like x and
/// overwritten).
using SymmetricOperatorApply = std::function<void(std::span<const Real> x, std::span<Real> y)>;

/// M as a dense row-major n x n matrix (copied).
[[nodiscard]] SymmetricOperatorApply denseSymmetricOperator(std::vector<Real> matrix, std::size_t n);

/// The work minus dissipation of the spatial terms, W(state) - D(state), at
/// time @p time for the stage state @p state of a pairing term.
using StageWorkFunction = std::function<Real(double time, std::span<const Real> state)>;

struct EnergyIdentityStep {
    int step{0};                        ///< n (levels n+1, n, n-1 are lags 0, 1, 2)
    Real energy_before{0.0};            ///< E_n
    Real energy_after{0.0};             ///< E_{n+1}
    Real algorithmic_remainder{0.0};    ///< D_n
    Real left_side{0.0};                ///< E_{n+1} - E_n + D_n
    Real rate_pairing{0.0};             ///< P_n from the recorded levels
    std::optional<Real> right_side{};   ///< supplied work minus dissipation
    Real scale{0.0};
    Real identity_defect{0.0};          ///< |P_n - left_side| / scale
    std::optional<Real> balance_defect{};   ///< |right_side - left_side| / scale
};

struct EnergyIdentityReport {
    std::vector<EnergyIdentityStep> steps{};
    Real max_identity_defect{0.0};
    std::optional<Real> max_balance_defect{};
};

/// sum_i c_i level_i of @p combination at step @p step of @p sequence.
[[nodiscard]] std::vector<Real> combineLevels(const timestepping::EnergyLevelCombination& combination,
                                              const EnergyStateSequence& sequence,
                                              int step);

/**
 * @brief sum_t w_t * work(t_n + f_t k, R_t): the right side of step @p step
 *        from a spatial work function, with t_n = @p step_start_time.
 *
 * @p magnitude, when given, receives sum_t |w_t| * |work(...)|.
 */
[[nodiscard]] Real stageWork(const timestepping::DiscreteEnergyLaw& law,
                             const EnergyStateSequence& sequence,
                             int step,
                             double step_start_time,
                             const StageWorkFunction& work,
                             Real* magnitude = nullptr);

/**
 * @brief Evaluate @p law at step @p step of @p sequence with mass @p mass
 *
 * @p supplied_work is the right side (work minus dissipation, in the units of
 * E: already multiplied by the pairing weights); @p supplied_magnitude, when
 * positive, is added to the scale (the sum of the absolute terms that make up
 * the right side).  Refuses a step whose levels the sequence does not hold.
 */
[[nodiscard]] EnergyIdentityStep evaluateEnergyIdentity(const timestepping::DiscreteEnergyLaw& law,
                                                        const EnergyStateSequence& sequence,
                                                        int step,
                                                        const SymmetricOperatorApply& mass,
                                                        std::optional<Real> supplied_work = std::nullopt,
                                                        Real supplied_magnitude = 0.0);

/// Accumulate @p step into @p report (maxima over steps).
void appendEnergyIdentityStep(EnergyIdentityReport& report, EnergyIdentityStep step);

} // namespace analysis
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_ANALYSIS_DISCRETE_ENERGY_IDENTITY_H
