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
