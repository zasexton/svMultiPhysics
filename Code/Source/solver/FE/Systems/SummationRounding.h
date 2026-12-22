/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_SYSTEMS_SUMMATIONROUNDING_H
#define SVMP_FE_SYSTEMS_SUMMATIONROUNDING_H

/**
 * @file SummationRounding.h
 * @brief Rounding bound for comparing two floating-point sums of the same terms,
 *        a relative check of a residual against the magnitudes of its
 *        operands (finiteResidualWithin) with its two forms, a relative
 *        comparison of two finite reals (finiteValuesAgree) and a relative
 *        check of a difference identity (differenceIdentityHolds), and a
 *        relative check of a moment bound (momentBoundHolds).
 *
 * An integral can be summed in two
 * ways, for example the active volume summed per retained rule and summed over
 * every quadrature weight of those rules.  The two sums agree in exact
 * arithmetic and differ in floating point by rounding that grows with the
 * number of terms, so a fixed number of units in the last place cannot
 * separate rounding from a genuine inconsistency once the rules hold enough
 * points.
 *
 * The bound below follows from the standard model of floating-point
 * arithmetic, fl(x + y) = (x + y)(1 + d) with |d| <= u, where u is the unit
 * roundoff of round-to-nearest (u = 2^-53 for binary64, half the machine
 * epsilon).  Any summation that repeatedly adds two partial sums (recursive
 * summation, per-rule sums added to a total, MPI reductions) passes each term
 * through at most n - 1 additions that combine it with other terms; adding a
 * partial sum that is exactly zero, such as that of an MPI rank without terms,
 * is exact.  The computed sum s of the exact sum S of n terms therefore obeys
 *
 *     |s - S| <= gamma_{n-1} * sum_i |x_i|,    gamma_k = k u / (1 - k u)
 *
 * (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., sec. 4.2),
 * and two sums a and b of the same terms, with n_a and n_b terms, obey
 *
 *     |a - b| <= (gamma_{n_a - 1} + gamma_{n_b - 1}) * sum_i |x_i|.
 *
 * For nonnegative terms sum_i |x_i| = S <= s / (1 - gamma_{n-1}), so either
 * computed sum bounds the absolute sum.  The bound has no free parameter.  The
 * tolerance itself is evaluated in floating point; its relative rounding of a
 * few u is second order next to gamma.
 */

#include "Core/Types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>

namespace svmp {
namespace FE {
namespace systems {

/// Unit roundoff u of round-to-nearest Real arithmetic (half the machine epsilon).
inline constexpr Real kSummationUnitRoundoff =
    std::numeric_limits<Real>::epsilon() / Real{2.0};

/**
 * gamma_{n-1} for a sum of n terms: zero for at most one term (such a sum is
 * exact) and +infinity once (n - 1) u reaches one, where the model gives no
 * bound.
 */
[[nodiscard]] inline Real summationErrorFactor(
    std::uint64_t term_count) noexcept
{
    if (term_count <= 1u) {
        return Real{0.0};
    }
    const Real ku = static_cast<Real>(term_count - 1u) *
                    kSummationUnitRoundoff;
    if (!(ku < Real{1.0})) {
        return std::numeric_limits<Real>::infinity();
    }
    return ku / (Real{1.0} - ku);
}

/**
 * Largest |a - b| that rounding allows when a sums a_terms terms and b sums
 * b_terms terms of the same values, given absolute_sum >= sum_i |x_i|.
 */
[[nodiscard]] inline Real summationTolerance(
    std::uint64_t a_terms,
    std::uint64_t b_terms,
    Real absolute_sum) noexcept
{
    if (absolute_sum == Real{0.0}) {
        return Real{0.0};
    }
    return (summationErrorFactor(a_terms) +
            summationErrorFactor(b_terms)) *
           absolute_sum;
}

/// True when two sums of the same terms agree within the rounding bound.
[[nodiscard]] inline bool summationsAgree(
    Real a,
    std::uint64_t a_terms,
    Real b,
    std::uint64_t b_terms,
    Real absolute_sum) noexcept
{
    return std::abs(a - b) <=
           summationTolerance(a_terms, b_terms, absolute_sum);
}

/**
 * Bound on sum_i |x_i| for nonnegative terms from the two computed sums:
 * each computed sum s of n terms gives S <= s / (1 - gamma_{n-1}); the larger
 * of the two bounds is returned.
 */
[[nodiscard]] inline Real nonnegativeSummationAbsoluteBound(
    Real a,
    std::uint64_t a_terms,
    Real b,
    std::uint64_t b_terms) noexcept
{
    const auto bound = [](Real sum, std::uint64_t terms) {
        const Real factor = summationErrorFactor(terms);
        if (!(factor < Real{1.0})) {
            return std::numeric_limits<Real>::infinity();
        }
        return std::abs(sum) / (Real{1.0} - factor);
    };
    return std::max(bound(a, a_terms), bound(b, b_terms));
}

/// True when two sums of the same nonnegative terms agree within the bound.
[[nodiscard]] inline bool nonnegativeSummationsAgree(
    Real a,
    std::uint64_t a_terms,
    Real b,
    std::uint64_t b_terms) noexcept
{
    return summationsAgree(
        a,
        a_terms,
        b,
        b_terms,
        nonnegativeSummationAbsoluteBound(
            a, a_terms, b, b_terms));
}

/**
 * True when every operand is finite and @p residual is at most @p factor
 * machine epsilons of the largest operand magnitude, taken as at least one:
 *
 *     |residual| <= factor * epsilon * max(1, |operand|...).
 *
 * The caller computes the residual from the operands it lists; a residual
 * that overflows never holds.  This is the one body of the relative checks
 * below and of the declared identities whose tolerance scales with the terms
 * of an expansion (ChannelTolerance::Scale): a residual of an expansion that
 * cancels terms of the size of its operands carries round-off of that size,
 * not of the residual's.  Each caller states the factor of the identity it
 * checks; there is no default.
 */
[[nodiscard]] inline bool finiteResidualWithin(
    Real residual,
    std::span<const Real> operands,
    Real factor) noexcept
{
    Real scale{1.0};
    for (const Real operand : operands) {
        if (!std::isfinite(operand)) {
            return false;
        }
        scale = std::max(scale, std::abs(operand));
    }
    return std::abs(residual) <=
           factor * std::numeric_limits<Real>::epsilon() * scale;
}

/// finiteResidualWithin with the operands as a list.
[[nodiscard]] inline bool finiteResidualWithin(
    Real residual,
    std::initializer_list<Real> operands,
    Real factor) noexcept
{
    return finiteResidualWithin(
        residual, std::span<const Real>(operands.begin(), operands.size()), factor);
}

/**
 * True when two reals are both finite and differ by at most @p factor
 * machine epsilons of the larger magnitude, taken as at least one:
 *
 *     |lhs - rhs| <= factor * epsilon * max(1, |lhs|, |rhs|).
 *
 * A non-finite operand never agrees, and the comparison is symmetric
 * (finiteResidualWithin of lhs - rhs over {lhs, rhs}).  Each caller states the
 * factor of the identity it checks; there is no default.
 */
[[nodiscard]] inline bool finiteValuesAgree(
    Real lhs,
    Real rhs,
    Real factor) noexcept
{
    return finiteResidualWithin(lhs - rhs, {lhs, rhs}, factor);
}

/**
 * True when three reals are finite and @p observed equals the difference
 * @p minuend - @p subtrahend within @p factor machine epsilons of the largest
 * of the three magnitudes, taken as at least one:
 *
 *     |observed - (minuend - subtrahend)|
 *         <= factor * epsilon * max(1, |observed|, |minuend|, |subtrahend|).
 *
 * A non-finite operand never holds, and neither does a difference that
 * overflows.  The identity is not symmetric in the minuend and the
 * subtrahend (finiteResidualWithin of the difference over the three
 * operands).  Each caller states the factor of the identity it checks; there
 * is no default.
 */
[[nodiscard]] inline bool differenceIdentityHolds(
    Real observed,
    Real minuend,
    Real subtrahend,
    Real factor) noexcept
{
    return finiteResidualWithin(observed - (minuend - subtrahend),
                                {observed, minuend, subtrahend}, factor);
}

/**
 * True when two reals are finite and @p moment_squared does not exceed
 * @p bound by more than @p factor machine epsilons of the larger magnitude,
 * taken as at least one:
 *
 *     moment_squared <= bound + factor * epsilon * max(1, |moment_squared|, |bound|).
 *
 * This is the rounded form of a Cauchy-Schwarz bound, for example
 * (integral of f)^2 <= measure * (integral of f^2).  A non-finite operand
 * never holds.  Each caller states the factor of the bound it checks; there is
 * no default.
 */
[[nodiscard]] inline bool momentBoundHolds(
    Real moment_squared,
    Real bound,
    Real factor) noexcept
{
    if (!std::isfinite(moment_squared) || !std::isfinite(bound)) {
        return false;
    }
    const Real scale =
        std::max({Real{1.0}, std::abs(moment_squared), std::abs(bound)});
    return moment_squared <=
           bound + factor * std::numeric_limits<Real>::epsilon() * scale;
}

} // namespace systems
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_SYSTEMS_SUMMATIONROUNDING_H
