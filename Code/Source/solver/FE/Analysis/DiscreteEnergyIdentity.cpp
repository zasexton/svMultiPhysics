/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Analysis/DiscreteEnergyIdentity.h"

#include "Core/FEException.h"
#include "Systems/EnergyBalanceLedger.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace analysis {

namespace {

using timestepping::EnergyLevelCombination;
using timestepping::EnergyLevelKind;

[[nodiscard]] const std::vector<Real>& levelVector(const EnergyStateSequence& sequence,
                                                   EnergyLevelKind kind,
                                                   int index)
{
    const auto& levels = kind == EnergyLevelKind::State ? sequence.states : sequence.rates;
    FE_THROW_IF(index < 0 || static_cast<std::size_t>(index) >= levels.size(), InvalidArgumentException,
                std::string("evaluateEnergyIdentity: the sequence has no ") +
                    (kind == EnergyLevelKind::State ? "state" : "rate") + " level " + std::to_string(index));
    return levels[static_cast<std::size_t>(index)];
}

[[nodiscard]] std::vector<Real> combine(const EnergyLevelCombination& combination,
                                        const EnergyStateSequence& sequence,
                                        int newest_level)
{
    FE_THROW_IF(combination.empty(), InvalidArgumentException,
                "evaluateEnergyIdentity: empty level combination");
    std::vector<Real> out;
    for (const auto& term : combination) {
        const auto& level = levelVector(sequence, term.level.kind, newest_level - term.level.lag);
        if (out.empty()) {
            out.assign(level.size(), Real(0));
        }
        FE_THROW_IF(level.size() != out.size(), InvalidArgumentException,
                    "evaluateEnergyIdentity: levels of different sizes");
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] += term.coefficient * level[i];
        }
    }
    return out;
}

[[nodiscard]] Real massPairing(const SymmetricOperatorApply& mass,
                               std::span<const Real> left,
                               std::span<const Real> right,
                               std::vector<Real>& work)
{
    work.assign(left.size(), Real(0));
    mass(left, work);
    long double sum = 0.0L;
    for (std::size_t i = 0; i < right.size(); ++i) {
        sum += static_cast<long double>(work[i]) * static_cast<long double>(right[i]);
    }
    return static_cast<Real>(sum);
}

[[nodiscard]] Real squares(const std::vector<timestepping::EnergySquareTerm>& terms,
                           const EnergyStateSequence& sequence,
                           int newest_level,
                           const SymmetricOperatorApply& mass,
                           std::vector<Real>& work)
{
    Real total = 0.0;
    for (const auto& term : terms) {
        const auto v = combine(term.combination, sequence, newest_level);
        total += term.weight * massPairing(mass, v, v, work);
    }
    return total;
}

[[nodiscard]] Real quadraticSquares(const std::vector<timestepping::EnergySquareTerm>& terms,
                                    const EnergyStateSequence& sequence,
                                    int newest_level,
                                    const SymmetricQuadraticForm& quadratic)
{
    Real total = 0.0;
    for (const auto& term : terms) {
        const auto v = combine(term.combination, sequence, newest_level);
        total += term.weight * quadratic(v);
    }
    return total;
}

void requireEvaluableLaw(const timestepping::DiscreteEnergyLaw& law)
{
    FE_THROW_IF(law.pairing.empty() || law.energy.empty(), InvalidArgumentException,
                "evaluateEnergyIdentity: the law '" + law.name + "' has no pairing or no energy");
}

/// The report of step @p step from its terms, for either statement of the mass: the left side (E_{n+1} - E_n
/// first), the scale and the two defects.
[[nodiscard]] EnergyIdentityStep identityStep(int step, Real energy_after, Real energy_before, Real remainder,
                                              Real pairing, std::optional<Real> supplied_work,
                                              Real supplied_magnitude)
{
    EnergyIdentityStep out;
    out.step = step;
    out.energy_after = energy_after;
    out.energy_before = energy_before;
    out.algorithmic_remainder = remainder;
    // Sum the small difference before the remainder: E_{n+1} - E_n is formed first.
    out.left_side = (out.energy_after - out.energy_before) + out.algorithmic_remainder;
    out.rate_pairing = pairing;

    Real scale = std::abs(out.energy_after) + std::abs(out.energy_before) + std::abs(out.algorithmic_remainder);
    if (supplied_work) {
        out.right_side = *supplied_work;
        scale += std::abs(*supplied_work) + std::max(supplied_magnitude, Real(0));
    } else {
        scale += std::abs(pairing);
    }
    out.scale = scale;
    const Real denominator = scale > 0.0 ? scale : Real(1);
    out.identity_defect = std::abs(out.rate_pairing - out.left_side) / denominator;
    if (out.right_side) {
        out.balance_defect = std::abs(*out.right_side - out.left_side) / denominator;
    }
    return out;
}

} // namespace

SymmetricOperatorApply denseSymmetricOperator(std::vector<Real> matrix, std::size_t n)
{
    FE_THROW_IF(matrix.size() != n * n, InvalidArgumentException,
                "denseSymmetricOperator: matrix size mismatch");
    return [matrix = std::move(matrix), n](std::span<const Real> x, std::span<Real> y) {
        FE_THROW_IF(x.size() != n || y.size() != n, InvalidArgumentException,
                    "denseSymmetricOperator: vector size mismatch");
        for (std::size_t i = 0; i < n; ++i) {
            long double sum = 0.0L;
            for (std::size_t j = 0; j < n; ++j) {
                sum += static_cast<long double>(matrix[i * n + j]) * static_cast<long double>(x[j]);
            }
            y[i] = static_cast<Real>(sum);
        }
    };
}

std::vector<Real> combineLevels(const EnergyLevelCombination& combination,
                                const EnergyStateSequence& sequence,
                                int step)
{
    return combine(combination, sequence, step + 1);
}

Real lawSampleSum(const timestepping::DiscreteEnergyLaw& law, double step_start_time, LawSampleWeighting weighting,
                  const LawSampleFunction& value, Real* magnitude)
{
    FE_THROW_IF(!value, InvalidArgumentException, "lawSampleSum: no value function");
    const bool mean = weighting == LawSampleWeighting::StepMean;
    FE_THROW_IF(mean && !(std::isfinite(law.step) && law.step > 0.0), InvalidArgumentException,
                "lawSampleSum: the step mean needs a finite positive step");
    std::vector<double> products;
    products.reserve(law.pairing.size());
    std::vector<double> magnitudes;
    if (magnitude != nullptr) {
        magnitudes.reserve(law.pairing.size());
    }
    for (const auto& term : law.pairing) {
        const Real sample = value(term, step_start_time + static_cast<double>(term.time_fraction) * law.step);
        const Real coefficient = mean ? term.weight / static_cast<Real>(law.step) : term.weight;
        products.push_back(coefficient * sample);
        if (magnitude != nullptr) {
            magnitudes.push_back(std::abs(products.back()));
        }
    }
    if (magnitude != nullptr) {
        *magnitude = systems::sumInOrder(magnitudes);
    }
    return systems::sumInOrder(products);
}

Real stageWork(const timestepping::DiscreteEnergyLaw& law,
               const EnergyStateSequence& sequence,
               int step,
               double step_start_time,
               const StageWorkFunction& work,
               Real* magnitude)
{
    FE_THROW_IF(!work, InvalidArgumentException, "stageWork: no work function");
    return lawSampleSum(
        law, step_start_time, LawSampleWeighting::StepSum,
        [&](const timestepping::EnergyPairingTerm& term, double time) {
            return work(time, combine(term.state, sequence, step + 1));
        },
        magnitude);
}

EnergyIdentityStep evaluateEnergyIdentity(const timestepping::DiscreteEnergyLaw& law,
                                          const EnergyStateSequence& sequence,
                                          int step,
                                          const SymmetricOperatorApply& mass,
                                          std::optional<Real> supplied_work,
                                          Real supplied_magnitude)
{
    FE_THROW_IF(!mass, InvalidArgumentException, "evaluateEnergyIdentity: no mass operator");
    requireEvaluableLaw(law);
    const int newest = step + 1;
    std::vector<Real> work;

    const Real energy_after = squares(law.energy, sequence, newest, mass, work);
    const Real energy_before = squares(law.energy, sequence, newest - 1, mass, work);
    const Real remainder = squares(law.remainder, sequence, newest, mass, work);
    Real pairing = 0.0;
    for (const auto& term : law.pairing) {
        const auto left = combine(term.rate, sequence, newest);
        const auto right = combine(term.state, sequence, newest);
        pairing += term.weight * massPairing(mass, left, right, work);
    }
    return identityStep(step, energy_after, energy_before, remainder, pairing, supplied_work, supplied_magnitude);
}

PolarizedPairing quadraticFormPairing(const SymmetricQuadraticForm& q,
                                      const timestepping::EnergyPairingTerm& term,
                                      const EnergyStateSequence& sequence,
                                      int step)
{
    FE_THROW_IF(!q, InvalidArgumentException, "quadraticFormPairing: no quadratic form");
    EnergyLevelCombination scaled = term.rate;
    for (auto& level_term : scaled) {
        level_term.coefficient = term.weight * level_term.coefficient;
    }
    const int newest = step + 1;
    const auto a = combine(scaled, sequence, newest);
    const auto r = combine(term.state, sequence, newest);
    FE_THROW_IF(a.size() != r.size(), InvalidArgumentException,
                "quadraticFormPairing: the rate and state combinations have different sizes");
    std::vector<Real> sum(a.size());
    std::vector<Real> difference(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum[i] = a[i] + r[i];
        difference[i] = a[i] - r[i];
    }
    return PolarizedPairing{.sum_square = 0.25 * q(sum), .difference_square = 0.25 * q(difference)};
}

EnergyIdentityStep evaluateEnergyIdentity(const timestepping::DiscreteEnergyLaw& law,
                                          const EnergyStateSequence& sequence,
                                          int step,
                                          const SymmetricQuadraticForm& quadratic,
                                          std::optional<Real> supplied_work,
                                          Real supplied_magnitude)
{
    FE_THROW_IF(!quadratic, InvalidArgumentException, "evaluateEnergyIdentity: no quadratic form");
    requireEvaluableLaw(law);
    const int newest = step + 1;
    const Real energy_after = quadraticSquares(law.energy, sequence, newest, quadratic);
    const Real energy_before = quadraticSquares(law.energy, sequence, newest - 1, quadratic);
    const Real remainder = quadraticSquares(law.remainder, sequence, newest, quadratic);
    Real sum_square = 0.0;
    Real difference_square = 0.0;
    for (const auto& term : law.pairing) {
        const auto halves = quadraticFormPairing(quadratic, term, sequence, step);
        sum_square += halves.sum_square;
        difference_square += halves.difference_square;
    }
    auto out = identityStep(step, energy_after, energy_before, remainder, sum_square - difference_square,
                            supplied_work, supplied_magnitude);
    out.pairing_sum_square = sum_square;
    out.pairing_difference_square = difference_square;
    return out;
}

void appendEnergyIdentityStep(EnergyIdentityReport& report, EnergyIdentityStep step)
{
    report.max_identity_defect = std::max(report.max_identity_defect, step.identity_defect);
    if (step.balance_defect) {
        report.max_balance_defect = std::max(report.max_balance_defect.value_or(Real(0)), *step.balance_defect);
    }
    report.steps.push_back(std::move(step));
}

} // namespace analysis
} // namespace FE
} // namespace svmp
