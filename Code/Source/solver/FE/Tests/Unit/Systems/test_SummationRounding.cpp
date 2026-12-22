/**
 * @file test_SummationRounding.cpp
 * @brief Tests of the derived rounding bound for sums of the same terms.
 */

#include <gtest/gtest.h>

#include "Systems/SummationRounding.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <vector>

using svmp::FE::Real;
using svmp::FE::systems::nonnegativeSummationAbsoluteBound;
using svmp::FE::systems::nonnegativeSummationsAgree;
using svmp::FE::systems::summationErrorFactor;
using svmp::FE::systems::summationsAgree;
using svmp::FE::systems::summationTolerance;
using svmp::FE::systems::kSummationUnitRoundoff;

namespace {

Real recursiveSum(const std::vector<Real>& terms)
{
    Real sum{0.0};
    for (const auto term : terms) {
        sum += term;
    }
    return sum;
}

// Per-rule sums added to a total, as the functional state sums rule measures
// that are themselves recursive sums of the rule weights.
Real ruleGroupedSum(const std::vector<Real>& terms, std::uint64_t seed)
{
    std::mt19937_64 generator(seed);
    std::uniform_int_distribution<std::size_t> rule_size(1u, 12u);
    Real total{0.0};
    std::size_t begin = 0u;
    while (begin < terms.size()) {
        const auto end = std::min(terms.size(), begin + rule_size(generator));
        Real rule{0.0};
        for (std::size_t i = begin; i < end; ++i) {
            rule += terms[i];
        }
        total += rule;
        begin = end;
    }
    return total;
}

// Contiguous rank-local sums followed by a reduction tree over the ranks.
Real rankReducedSum(const std::vector<Real>& terms, std::size_t ranks)
{
    std::vector<Real> partial(ranks, Real{0.0});
    const std::size_t chunk = (terms.size() + ranks - 1u) / ranks;
    for (std::size_t i = 0u; i < terms.size(); ++i) {
        partial[i / chunk] += terms[i];
    }
    while (partial.size() > 1u) {
        std::vector<Real> next;
        for (std::size_t i = 0u; i < partial.size(); i += 2u) {
            next.push_back(i + 1u < partial.size() ? partial[i] + partial[i + 1u]
                                                   : partial[i]);
        }
        partial.swap(next);
    }
    return partial.front();
}

std::vector<Real> permuted(std::vector<Real> terms, std::uint64_t seed)
{
    std::mt19937_64 generator(seed);
    std::shuffle(terms.begin(), terms.end(), generator);
    return terms;
}

// Quadrature-weight-like terms spanning nine decades.
std::vector<Real> wideRangeTerms(std::size_t count, std::uint64_t seed)
{
    std::mt19937_64 generator(seed);
    std::uniform_real_distribution<Real> exponent(Real{-12.0}, Real{-3.0});
    std::vector<Real> terms(count);
    for (auto& term : terms) {
        term = std::pow(Real{10.0}, exponent(generator));
    }
    return terms;
}

// Terms of similar size, as on a uniform mesh.
std::vector<Real> nearlyEqualTerms(std::size_t count, std::uint64_t seed)
{
    std::mt19937_64 generator(seed);
    std::uniform_real_distribution<Real> value(Real{0.09}, Real{0.11});
    std::vector<Real> terms(count);
    for (auto& term : terms) {
        term = value(generator);
    }
    return terms;
}

enum class TermFamily { WideRange, NearlyEqual, Constant };

// Constant terms make recursive summation drift the most: the partial sum
// rounds the same way for long runs of additions.
std::vector<Real> familyTerms(TermFamily family,
                              std::size_t count,
                              std::uint64_t seed)
{
    switch (family) {
        case TermFamily::WideRange:
            return wideRangeTerms(count, seed);
        case TermFamily::NearlyEqual:
            return nearlyEqualTerms(count, seed);
        case TermFamily::Constant:
            break;
    }
    return std::vector<Real>(count, Real{0.1});
}

bool fixedFiveHundredTwelveUlpNear(Real a, Real b)
{
    const Real scale = std::max({Real{1.0}, std::abs(a), std::abs(b)});
    return std::abs(a - b) <=
           Real{512.0} * std::numeric_limits<Real>::epsilon() * scale;
}

} // namespace

TEST(FreeSurfaceFunctionalRounding, ErrorFactorIsHighamGammaOfTheAdditionCount)
{
    const Real u = kSummationUnitRoundoff;
    EXPECT_EQ(u, std::ldexp(Real{1.0}, -53));
    EXPECT_EQ(summationErrorFactor(0u), Real{0.0});
    EXPECT_EQ(summationErrorFactor(1u), Real{0.0});
    EXPECT_EQ(summationErrorFactor(2u), u / (Real{1.0} - u));
    const Real k = Real{999999.0};
    EXPECT_EQ(summationErrorFactor(1000000u),
              k * u / (Real{1.0} - k * u));
    EXPECT_LT(summationErrorFactor(1000u),
              summationErrorFactor(1001u));
    EXPECT_TRUE(std::isinf(summationErrorFactor(
        std::numeric_limits<std::uint64_t>::max())));
}

TEST(FreeSurfaceFunctionalRounding, AtMostOneTermRequiresExactAgreement)
{
    EXPECT_EQ(summationTolerance(1u, 1u, Real{3.0}), Real{0.0});
    EXPECT_TRUE(nonnegativeSummationsAgree(
        Real{0.25}, 1u, Real{0.25}, 1u));
    EXPECT_FALSE(nonnegativeSummationsAgree(
        Real{0.25}, 1u, std::nextafter(Real{0.25}, Real{1.0}), 1u));
    EXPECT_TRUE(
        nonnegativeSummationsAgree(Real{0.0}, 0u, Real{0.0}, 0u));
    EXPECT_FALSE(nonnegativeSummationsAgree(
        std::numeric_limits<Real>::quiet_NaN(), 10u, Real{1.0}, 10u));
    EXPECT_FALSE(nonnegativeSummationsAgree(
        std::numeric_limits<Real>::infinity(),
        10u,
        std::numeric_limits<Real>::infinity(),
        10u));
}

TEST(FreeSurfaceFunctionalRounding, ToleranceIsTheSumOfBothSidesBounds)
{
    const std::uint64_t a_terms = 300000u;
    const std::uint64_t b_terms = 4000u;
    const Real absolute_sum = Real{2.5};
    EXPECT_EQ(summationTolerance(a_terms, b_terms, absolute_sum),
              (summationErrorFactor(a_terms) +
               summationErrorFactor(b_terms)) *
                  absolute_sum);
    const Real a = Real{2.5};
    const Real bound =
        nonnegativeSummationAbsoluteBound(a, a_terms, a, b_terms);
    EXPECT_EQ(bound,
              a / (Real{1.0} - summationErrorFactor(a_terms)));
}

TEST(FreeSurfaceFunctionalRounding,
     AcceptsEqualSumsOfUpToAMillionTermsInAnyOrderAndGrouping)
{
    std::size_t old_bound_rejections = 0u;
    for (const std::size_t count : {100000u, 300000u, 1000000u}) {
        for (const auto family : {TermFamily::WideRange,
                                  TermFamily::NearlyEqual,
                                  TermFamily::Constant}) {
            const auto terms = familyTerms(family, count, 11u + count);
            const auto n = static_cast<std::uint64_t>(count);
            const Real forward = recursiveSum(terms);
            const std::vector<Real> sums{
                recursiveSum(permuted(terms, 23u)),
                recursiveSum(permuted(terms, 29u)),
                ruleGroupedSum(terms, 31u),
                ruleGroupedSum(permuted(terms, 37u), 41u),
                rankReducedSum(terms, 7u),
                rankReducedSum(permuted(terms, 43u), 64u),
            };
            for (const auto other : sums) {
                EXPECT_TRUE(nonnegativeSummationsAgree(
                    forward, n, other, n))
                    << "count=" << count
                    << " family=" << static_cast<int>(family)
                    << " forward=" << forward << " other=" << other;
                if (!fixedFiveHundredTwelveUlpNear(forward, other)) {
                    ++old_bound_rejections;
                }
            }
        }
    }
    // The fixed 512-ulp bound rejects some of these genuinely equal sums;
    // that is the false failure the derived bound removes.
    EXPECT_GT(old_bound_rejections, 0u);
}

TEST(FreeSurfaceFunctionalRounding,
     RejectsATenToTheMinusTenRelativeInconsistency)
{
    for (const std::size_t count : {100000u, 300000u}) {
        for (const auto family : {TermFamily::WideRange,
                                  TermFamily::NearlyEqual,
                                  TermFamily::Constant}) {
            const auto terms = familyTerms(family, count, 53u + count);
            const auto n = static_cast<std::uint64_t>(count);
            const Real forward = recursiveSum(terms);
            const Real grouped = ruleGroupedSum(permuted(terms, 61u), 67u);
            ASSERT_TRUE(
                nonnegativeSummationsAgree(forward, n, grouped, n));
            const Real relative = Real{1.0e-10};
            EXPECT_FALSE(nonnegativeSummationsAgree(
                forward, n, grouped * (Real{1.0} + relative), n))
                << "count=" << count
                << " family=" << static_cast<int>(family);
            EXPECT_FALSE(nonnegativeSummationsAgree(
                forward * (Real{1.0} - relative), n, grouped, n))
                << "count=" << count
                << " family=" << static_cast<int>(family);

            // One term missing from one side whose relative size is 1e-10.
            auto inconsistent = terms;
            inconsistent.push_back(relative * forward);
            EXPECT_FALSE(nonnegativeSummationsAgree(
                forward, n, recursiveSum(permuted(inconsistent, 71u)), n + 1u))
                << "count=" << count
                << " family=" << static_cast<int>(family);
        }
    }
}

TEST(FreeSurfaceFunctionalRounding, SignedTermsUseTheirAbsoluteSum)
{
    const std::size_t count = 300000u;
    auto terms = wideRangeTerms(count, 73u);
    std::mt19937_64 generator(79u);
    std::bernoulli_distribution negative(0.5);
    for (auto& term : terms) {
        if (negative(generator)) {
            term = -term;
        }
    }
    std::vector<Real> magnitudes(terms.size());
    std::transform(terms.begin(), terms.end(), magnitudes.begin(),
                   [](Real term) { return std::abs(term); });
    const auto n = static_cast<std::uint64_t>(count);
    const Real computed_absolute = recursiveSum(magnitudes);
    const Real absolute_sum = nonnegativeSummationAbsoluteBound(
        computed_absolute, n, computed_absolute, n);
    const Real forward = recursiveSum(terms);
    const Real grouped = ruleGroupedSum(permuted(terms, 83u), 89u);
    EXPECT_TRUE(summationsAgree(forward, n, grouped, n, absolute_sum));
    EXPECT_FALSE(summationsAgree(
        forward, n, grouped + Real{1.0e-10} * absolute_sum, n, absolute_sum));
}


// finiteValuesAgree: two finite reals agree when they differ by at most
// factor machine epsilons of max(1, |lhs|, |rhs|).  The factors are the
// three that callers state (64, 256 and 512); every row also holds with the
// operands swapped.
TEST(SummationRounding, FiniteValuesAgreeOnlyWithinTheStatedFactor)
{
    using svmp::FE::systems::finiteValuesAgree;
    constexpr Real eps = std::numeric_limits<Real>::epsilon();
    constexpr Real inf = std::numeric_limits<Real>::infinity();
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    struct Row {
        const char* name;
        Real lhs;
        Real rhs;
        bool at_64;
        bool at_256;
        bool at_512;
    };
    const std::vector<Row> rows{
        {"equal", 1.0, 1.0, true, true, true},
        {"+0 and -0", Real{0.0}, -Real{0.0}, true, true, true},
        {"60 eps at scale 1", 1.0, 1.0 + 60.0 * eps, true, true, true},
        {"65 eps at scale 1", 1.0, 1.0 + 65.0 * eps, false, true, true},
        {"257 eps at scale 1", 1.0, 1.0 + 257.0 * eps, false, false, true},
        {"513 eps at scale 1", 1.0, 1.0 + 513.0 * eps, false, false, false},
        // The scale is the larger magnitude: 65 eps of 1024 is out at 64.
        {"65 eps at scale 1024", 1024.0, 1024.0 + 65.0 * eps * 1024.0, false, true, true},
        {"60 eps at scale 1024", -1024.0, -1024.0 - 60.0 * eps * 1024.0, true, true, true},
        // Below one the scale is one, so small values agree absolutely.
        {"tiny values", 1.0e-20, 2.0e-20, true, true, true},
        {"opposite signs below one", 1.0e-16, -1.0e-16, true, true, true},
        {"+inf and +inf", inf, inf, false, false, false},
        {"-inf and -inf", -inf, -inf, false, false, false},
        {"+inf and a finite value", inf, 5.0, false, false, false},
        {"NaN and NaN", nan, nan, false, false, false},
        {"NaN and a finite value", nan, 1.0, false, false, false},
    };
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        EXPECT_EQ(finiteValuesAgree(row.lhs, row.rhs, 64.0), row.at_64);
        EXPECT_EQ(finiteValuesAgree(row.lhs, row.rhs, 256.0), row.at_256);
        EXPECT_EQ(finiteValuesAgree(row.lhs, row.rhs, 512.0), row.at_512);
        EXPECT_EQ(finiteValuesAgree(row.rhs, row.lhs, 64.0), row.at_64);
        EXPECT_EQ(finiteValuesAgree(row.rhs, row.lhs, 256.0), row.at_256);
        EXPECT_EQ(finiteValuesAgree(row.rhs, row.lhs, 512.0), row.at_512);
    }
}

// The one body of the relative checks: |residual| <= f eps max(1, |operand|...)
// with every operand finite.  The two forms are calls of it with their own
// residual and operand lists, so each decides as its earlier inline body did:
// that body is written out here and compared on a sweep that includes the
// boundaries and non-finite operands.
TEST(SummationRounding, FiniteResidualWithinIsTheBodyOfBothRelativeChecks)
{
    using svmp::FE::systems::differenceIdentityHolds;
    using svmp::FE::systems::finiteResidualWithin;
    using svmp::FE::systems::finiteValuesAgree;
    constexpr Real eps = std::numeric_limits<Real>::epsilon();
    constexpr Real inf = std::numeric_limits<Real>::infinity();
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    // Accepting and refusing at the boundary of a scale set by a term, not by the residual.
    const Real tolerance = 2048.0 * eps * 4.0e6;
    EXPECT_TRUE(finiteResidualWithin(tolerance, {1.0, -4.0e6, 3.0}, 2048.0));
    EXPECT_FALSE(finiteResidualWithin(std::nextafter(tolerance, inf), {1.0, -4.0e6, 3.0}, 2048.0));
    EXPECT_FALSE(finiteResidualWithin(1.0e-300, std::span<const Real>{}, 0.0)) << "no operand: the scale is one";
    EXPECT_TRUE(finiteResidualWithin(0.0, std::span<const Real>{}, 0.0));
    EXPECT_TRUE(finiteResidualWithin(2.0 * eps, std::span<const Real>{}, 2.0));
    EXPECT_FALSE(finiteResidualWithin(0.0, {1.0, inf}, 2048.0));
    EXPECT_FALSE(finiteResidualWithin(0.0, {nan}, 2048.0));
    EXPECT_FALSE(finiteResidualWithin(inf, {1.0}, 2048.0)) << "an overflowed residual";
    EXPECT_FALSE(finiteResidualWithin(nan, {1.0}, 2048.0));
    // The earlier bodies, written out.
    const auto agree_inline = [](Real lhs, Real rhs, Real factor) {
        if (!std::isfinite(lhs) || !std::isfinite(rhs)) {
            return false;
        }
        const Real scale = std::max({Real{1.0}, std::abs(lhs), std::abs(rhs)});
        return std::abs(lhs - rhs) <= factor * std::numeric_limits<Real>::epsilon() * scale;
    };
    const auto difference_inline = [](Real observed, Real minuend, Real subtrahend, Real factor) {
        if (!std::isfinite(observed) || !std::isfinite(minuend) || !std::isfinite(subtrahend)) {
            return false;
        }
        const Real scale = std::max({Real{1.0}, std::abs(observed), std::abs(minuend), std::abs(subtrahend)});
        return std::abs(observed - (minuend - subtrahend)) <= factor * std::numeric_limits<Real>::epsilon() * scale;
    };
    std::vector<Real> values{0.0,  -0.0, 1.0,     -1.0,     1.0 + 64.0 * eps, 1.0 + 65.0 * eps,
                             1.0e300, -1.0e300, 1.0e-20, 1024.0, inf,              -inf,
                             nan,  std::numeric_limits<Real>::max(), std::numeric_limits<Real>::denorm_min()};
    std::mt19937_64 generator(4321);
    std::uniform_real_distribution<Real> spread(-2.0, 2.0);
    for (int i = 0; i < 12; ++i) {
        values.push_back(spread(generator));
        values.push_back(values.back() * (1.0 + 60.0 * eps));
    }
    for (const Real factor : {64.0, 512.0, 2048.0}) {
        for (const Real a : values) {
            for (const Real b : values) {
                EXPECT_EQ(finiteValuesAgree(a, b, factor), agree_inline(a, b, factor)) << a << " " << b;
                for (const Real c : {0.0, 1.0, -1.0e300, inf, values[16]}) {
                    EXPECT_EQ(differenceIdentityHolds(a, b, c, factor), difference_inline(a, b, c, factor))
                        << a << " " << b << " " << c;
                }
            }
        }
    }
}

TEST(SummationRounding, DifferenceIdentityHoldsOnlyWithinTheStatedFactor)
{
    using svmp::FE::systems::differenceIdentityHolds;
    constexpr Real eps = std::numeric_limits<Real>::epsilon();
    constexpr Real inf = std::numeric_limits<Real>::infinity();
    constexpr Real largest = std::numeric_limits<Real>::max();
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    // 4 - 1 = 3; the scale is the minuend's magnitude, 4.  Both edges of
    // 3 +- factor * eps * 4 are representable, so the tolerance edge holds
    // and the next representable value beyond it does not.
    for (const Real factor : {Real{64.0}, Real{2048.0}}) {
        SCOPED_TRACE(factor);
        const Real tolerance = factor * eps * Real{4.0};
        const Real above = Real{3.0} + tolerance;
        const Real below = Real{3.0} - tolerance;
        ASSERT_EQ(above - Real{3.0}, tolerance);
        ASSERT_EQ(Real{3.0} - below, tolerance);
        EXPECT_TRUE(differenceIdentityHolds(Real{3.0}, Real{4.0}, Real{1.0}, factor));
        EXPECT_TRUE(differenceIdentityHolds(above, Real{4.0}, Real{1.0}, factor));
        EXPECT_TRUE(differenceIdentityHolds(below, Real{4.0}, Real{1.0}, factor));
        EXPECT_FALSE(differenceIdentityHolds(std::nextafter(above, inf), Real{4.0}, Real{1.0}, factor));
        EXPECT_FALSE(differenceIdentityHolds(std::nextafter(below, -inf), Real{4.0}, Real{1.0}, factor));
        // Not symmetric: the swapped operands describe -3.
        EXPECT_FALSE(differenceIdentityHolds(Real{3.0}, Real{1.0}, Real{4.0}, factor));
        EXPECT_TRUE(differenceIdentityHolds(Real{-3.0}, Real{1.0}, Real{4.0}, factor));
    }
    // Below one the scale is one, so small values agree absolutely.
    EXPECT_TRUE(differenceIdentityHolds(Real{0.0}, Real{1.0e-20}, Real{2.0e-20}, Real{64.0}));
    EXPECT_TRUE(differenceIdentityHolds(Real{0.0}, -Real{0.0}, Real{0.0}, Real{64.0}));
    EXPECT_TRUE(differenceIdentityHolds(-Real{0.0}, Real{0.0}, Real{0.0}, Real{64.0}));
    EXPECT_FALSE(differenceIdentityHolds(Real{0.0}, Real{1.0}, Real{0.0}, Real{64.0}));
    // A non-finite operand never holds, in any position.
    for (const Real bad : {inf, -inf, nan}) {
        EXPECT_FALSE(differenceIdentityHolds(bad, Real{1.0}, Real{1.0}, Real{2048.0}));
        EXPECT_FALSE(differenceIdentityHolds(Real{0.0}, bad, Real{1.0}, Real{2048.0}));
        EXPECT_FALSE(differenceIdentityHolds(Real{0.0}, Real{1.0}, bad, Real{2048.0}));
    }
    EXPECT_FALSE(differenceIdentityHolds(inf, inf, Real{0.0}, Real{2048.0}));
    // Finite operands whose difference overflows do not hold.
    EXPECT_FALSE(differenceIdentityHolds(largest, largest, -largest, Real{2048.0}));
    EXPECT_TRUE(differenceIdentityHolds(largest, largest, Real{0.0}, Real{2048.0}));
}

// differenceIdentityHolds decides as the three checks of its form written
// before it, copied here as they read: a staging check with its own
// finiteness test (factor 2048), a finalize check of operands proven finite
// with the difference formed first (factor 2048), and an interval check of
// finite times whose observed value is the duration (factor 64).
TEST(SummationRounding, DifferenceIdentityHoldsAsTheReplacedChecksDecide)
{
    using svmp::FE::systems::differenceIdentityHolds;
    constexpr Real eps = std::numeric_limits<Real>::epsilon();
    constexpr Real inf = std::numeric_limits<Real>::infinity();
    const auto staging = [](Real observed, Real negative, Real positive) {
        if (!std::isfinite(observed) || !std::isfinite(negative) ||
            !std::isfinite(positive)) {
            return false;
        }
        const Real scale = std::max(
            {Real{1.0},
             std::abs(observed),
             std::abs(negative),
             std::abs(positive)});
        return std::abs(observed - (negative - positive)) <=
               Real{2048.0} * std::numeric_limits<Real>::epsilon() * scale;
    };
    const auto finalize_fails = [](Real observed, Real negative, Real positive) {
        const Real expected = negative - positive;
        return std::abs(observed - expected) >
               Real{2048.0} * std::numeric_limits<Real>::epsilon() *
                   std::max({Real{1.0},
                             std::abs(observed),
                             std::abs(negative),
                             std::abs(positive)});
    };
    const auto interval_fails = [](double dt, double time_after, double time_before) {
        const double time_span = time_after - time_before;
        const double time_scale = std::max({1.0,
                                            std::abs(time_before),
                                            std::abs(time_after),
                                            std::abs(dt)});
        const double time_tolerance = 64.0 * std::numeric_limits<double>::epsilon() * time_scale;
        return std::abs(time_span - dt) > time_tolerance;
    };
    const auto finite = [](Real a, Real b, Real c) {
        return std::isfinite(a) && std::isfinite(b) && std::isfinite(c);
    };
    std::size_t holding = 0u;
    std::size_t failing = 0u;
    std::size_t mismatches = 0u;
    std::string first_mismatch;
    const auto check = [&](Real a, Real b, Real c) {
        const bool holds_2048 = differenceIdentityHolds(a, b, c, Real{2048.0});
        const bool holds_64 = differenceIdentityHolds(a, b, c, Real{64.0});
        const bool agree = holds_2048 == staging(a, b, c) &&
                           (!finite(a, b, c) || (holds_2048 == !finalize_fails(a, b, c) &&
                                                 holds_64 == !interval_fails(a, b, c)));
        if (!agree && mismatches++ == 0u) {
            first_mismatch = std::to_string(a) + " " + std::to_string(b) + " " + std::to_string(c);
        }
        (holds_2048 ? holding : failing) += 1u;
    };
    const std::vector<Real> special{
        Real{0.0}, -Real{0.0}, Real{1.0}, Real{-1.0}, Real{0.5}, Real{3.0}, Real{4.0}, Real{-2.5},
        Real{1.0} + eps, Real{3.0} + Real{2048.0} * eps * Real{4.0},
        std::nextafter(Real{3.0} + Real{2048.0} * eps * Real{4.0}, inf),
        Real{3.0} + Real{64.0} * eps * Real{4.0},
        std::nextafter(Real{3.0} + Real{64.0} * eps * Real{4.0}, inf),
        Real{1.0e-300}, std::numeric_limits<Real>::denorm_min(), Real{1.0e16}, Real{1.0e16} + Real{2.0},
        Real{1.0e300}, Real{-1.0e300}, std::numeric_limits<Real>::max(), -std::numeric_limits<Real>::max(),
        inf, -inf, std::numeric_limits<Real>::quiet_NaN()};
    for (const Real a : special) {
        for (const Real b : special) {
            for (const Real c : special) {
                check(a, b, c);
            }
        }
    }
    // Operands near the tolerance edge on both sides, over many magnitudes.
    std::mt19937_64 generator(20261212u);
    std::uniform_real_distribution<Real> exponent(Real{-8.0}, Real{8.0});
    std::uniform_real_distribution<Real> offset(Real{-1.5}, Real{1.5});
    std::bernoulli_distribution negative(0.5);
    for (int sample = 0; sample < 20000; ++sample) {
        const Real b = (negative(generator) ? Real{-1.0} : Real{1.0}) * std::pow(Real{10.0}, exponent(generator));
        const Real c = (negative(generator) ? Real{-1.0} : Real{1.0}) * std::pow(Real{10.0}, exponent(generator));
        const Real difference = b - c;
        const Real factor = (sample % 2 == 0) ? Real{2048.0} : Real{64.0};
        const Real scale = std::max({Real{1.0}, std::abs(difference), std::abs(b), std::abs(c)});
        const Real a = difference + offset(generator) * factor * eps * scale;
        check(a, b, c);
        check(a, c, b);
    }
    EXPECT_EQ(mismatches, 0u) << "first at " << first_mismatch;
    EXPECT_GT(holding, 10000u);
    EXPECT_GT(failing, 10000u);
}

TEST(SummationRounding, MomentBoundHoldsOnlyWithinTheStatedFactor)
{
    using svmp::FE::systems::momentBoundHolds;
    constexpr Real eps = std::numeric_limits<Real>::epsilon();
    constexpr Real inf = std::numeric_limits<Real>::infinity();
    constexpr Real largest = std::numeric_limits<Real>::max();
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    for (const Real factor : {Real{64.0}, Real{2048.0}}) {
        SCOPED_TRACE(factor);
        // Bound 4: the edge 4 + factor * eps * 4 is representable and holds
        // (its own magnitude raises the scale by far less than an ulp of the
        // bound); the next representable value beyond it does not.
        const Real edge = Real{4.0} + factor * eps * Real{4.0};
        ASSERT_EQ(edge - Real{4.0}, factor * eps * Real{4.0});
        EXPECT_TRUE(momentBoundHolds(Real{4.0}, Real{4.0}, factor));
        EXPECT_TRUE(momentBoundHolds(Real{1.0}, Real{4.0}, factor));
        EXPECT_TRUE(momentBoundHolds(edge, Real{4.0}, factor));
        EXPECT_FALSE(momentBoundHolds(std::nextafter(edge, inf), Real{4.0}, factor));
        // Below one the scale is one: 0.5 is within the factor of 0.5 - factor * eps.
        const Real lower = Real{0.5} - factor * eps;
        ASSERT_EQ(lower + factor * eps, Real{0.5});
        EXPECT_TRUE(momentBoundHolds(Real{0.5}, lower, factor));
        EXPECT_FALSE(momentBoundHolds(std::nextafter(Real{0.5}, inf), lower, factor));
        // A bound is one-sided: any value below the bound holds.
        EXPECT_TRUE(momentBoundHolds(-largest, Real{0.0}, factor));
    }
    EXPECT_TRUE(momentBoundHolds(Real{0.0}, -Real{0.0}, Real{2048.0}));
    EXPECT_TRUE(momentBoundHolds(-Real{0.0}, Real{0.0}, Real{2048.0}));
    // A non-finite operand never holds, in either position.
    for (const Real bad : {inf, -inf, nan}) {
        EXPECT_FALSE(momentBoundHolds(bad, Real{1.0}, Real{2048.0}));
        EXPECT_FALSE(momentBoundHolds(Real{0.0}, bad, Real{2048.0}));
        EXPECT_FALSE(momentBoundHolds(bad, bad, Real{2048.0}));
    }
}

// momentBoundHolds decides as the staging check of its form written before
// it, copied here as it reads (factor 2048).
TEST(SummationRounding, MomentBoundHoldsAsTheReplacedCheckDecides)
{
    using svmp::FE::systems::momentBoundHolds;
    constexpr Real eps = std::numeric_limits<Real>::epsilon();
    constexpr Real inf = std::numeric_limits<Real>::infinity();
    const auto staging = [](Real moment_squared, Real bound) {
        const Real scale = std::max(
            {Real{1.0}, std::abs(moment_squared), std::abs(bound)});
        return std::isfinite(moment_squared) && std::isfinite(bound) &&
               moment_squared <=
                   bound + Real{2048.0} *
                               std::numeric_limits<Real>::epsilon() * scale;
    };
    std::size_t holding = 0u;
    std::size_t failing = 0u;
    std::size_t mismatches = 0u;
    std::string first_mismatch;
    const auto check = [&](Real moment_squared, Real bound) {
        const bool holds = momentBoundHolds(moment_squared, bound, Real{2048.0});
        if (holds != staging(moment_squared, bound) && mismatches++ == 0u) {
            first_mismatch = std::to_string(moment_squared) + " " + std::to_string(bound);
        }
        (holds ? holding : failing) += 1u;
    };
    const Real edge = Real{4.0} + Real{2048.0} * eps * Real{4.0};
    const std::vector<Real> special{
        Real{0.0}, -Real{0.0}, Real{1.0}, Real{-1.0}, Real{0.5}, Real{4.0}, edge, std::nextafter(edge, inf),
        Real{1.0} + eps, Real{1.0e-300}, std::numeric_limits<Real>::denorm_min(), Real{1.0e16},
        Real{1.0e16} + Real{2.0}, Real{1.0e300}, Real{-1.0e300}, std::numeric_limits<Real>::max(),
        -std::numeric_limits<Real>::max(), inf, -inf, std::numeric_limits<Real>::quiet_NaN()};
    for (const Real moment_squared : special) {
        for (const Real bound : special) {
            check(moment_squared, bound);
        }
    }
    // Values near the tolerance edge on both sides, over many magnitudes.
    std::mt19937_64 generator(20261213u);
    std::uniform_real_distribution<Real> exponent(Real{-8.0}, Real{8.0});
    std::uniform_real_distribution<Real> offset(Real{-1.0}, Real{3.0});
    std::bernoulli_distribution negative(0.25);
    for (int sample = 0; sample < 20000; ++sample) {
        const Real bound =
            (negative(generator) ? Real{-1.0} : Real{1.0}) * std::pow(Real{10.0}, exponent(generator));
        const Real scale = std::max(Real{1.0}, std::abs(bound));
        check(bound + offset(generator) * Real{2048.0} * eps * scale, bound);
    }
    EXPECT_EQ(mismatches, 0u) << "first at " << first_mismatch;
    EXPECT_GT(holding, 8000u);
    EXPECT_GT(failing, 8000u);
}
