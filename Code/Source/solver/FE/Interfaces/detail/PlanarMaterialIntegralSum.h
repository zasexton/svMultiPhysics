/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "Interfaces/detail/PlanarMaterialBalanceGeometry.h"

#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

namespace svmp::FE::interfaces::detail
{
// Each clipped chart can introduce a different rational denominator. Building
// their least common multiple on every addition is prohibitively expensive for
// a full mesh. Combine like denominators exactly. Use rigorous dyadic bounds
// to certify the rounded total, with exact pairwise summation for ambiguous cases.
class PlanarMaterialIntegralSum {
    using Rational = PlanarRational;
    using Integer = boost::multiprecision::cpp_int;
    std::map<Integer, Integer> numerators_;

    static Real roundedRational(const Rational& value)
    {
        if (value == 0) return 0;
        auto result = static_cast<Real>(value);
        if (std::abs(result) <= std::numeric_limits<Real>::min()) {
            // Rounding to a full significand and then scaling into the subnormal
            // range can round twice. Divide directly in units of the least Real.
            constexpr int shift = std::numeric_limits<Real>::digits - std::numeric_limits<Real>::min_exponent;
            boost::multiprecision::cpp_int magnitude = abs(numerator(value));
            magnitude <<= shift;
            const auto divisor = denominator(value);
            boost::multiprecision::cpp_int units, remainder;
            divide_qr(magnitude, divisor, units, remainder);
            remainder <<= 1;
            const int midpoint = remainder.compare(divisor);
            if (midpoint > 0 || (midpoint == 0 && bit_test(units, 0))) ++units;
            result = std::ldexp(units.convert_to<Real>(), -shift);
            if (value < 0) result = -result;
        }
        return result;
    }

    static Real representable(const Rational& value)
    {
        const auto result = roundedRational(value);
        if (!std::isfinite(result) || (result == 0 && value != 0))
            throw std::range_error("unrepresentable planar component balance integral");
        return result;
    }

    Rational exact() const
    {
        std::vector<Rational> parts;
        for (const auto& [d, n] : numerators_)
            if (n != 0) parts.emplace_back(n, d);
        while (parts.size() > 1) {
            std::size_t out = 0;
            for (std::size_t i = 0; i < parts.size(); i += 2) {
                if (out != i) parts[out] = std::move(parts[i]);
                if (i + 1 < parts.size()) parts[out] += parts[i + 1];
                ++out;
            }
            parts.resize(out);
        }
        return parts.empty() ? Rational(0) : std::move(parts.front());
    }

  public:
    void add(const Rational& value)
    {
        if (value != 0) numerators_[denominator(value)] += numerator(value);
    }

    void pack(std::vector<std::uint64_t>& words) const
    {
        const auto count = words.size();
        words.push_back(0);
        for (const auto& [d, n] : numerators_) {
            if (n == 0) continue;
            appendPlanarRational(words, Rational(n, d));
            ++words[count];
        }
    }

    void unpack(std::span<const std::uint64_t>& words)
    {
        if (words.empty() || words.front() >= words.size())
            throw std::invalid_argument("invalid planar field sum length");
        const auto count = words.front();
        words = words.subspan(1);
        for (std::uint64_t i = 0; i < count; ++i) add(readPlanarRational(words));
    }

    Real value(const Rational& scale = 1) const
    {
        if (scale == 0 || numerators_.empty()) return 0;
        if (numerators_.size() <= 4) return representable(exact() * scale);
        // One guard bit per possible term-count bit beyond the least Real.
        // The bounds remain valid for any count and for either sign of scale.
        constexpr int bits = std::numeric_limits<Real>::digits - std::numeric_limits<Real>::min_exponent
                           + std::numeric_limits<std::size_t>::digits;
        Integer lower = 0, upper = 0;
        for (const auto& [d, n] : numerators_) {
            if (n == 0) continue;
            Integer quotient, remainder;
            const Integer shifted = n << bits;
            divide_qr(shifted, d, quotient, remainder);
            lower += quotient;
            upper += quotient;
            if (remainder < 0) --lower;
            if (remainder > 0) ++upper;
        }
        const Rational unit = scale / (Integer(1) << bits);
        if (lower == upper) return representable(lower * unit);
        const auto a = roundedRational(lower * unit), b = roundedRational(upper * unit);
        if (a == b) {
            if (a != 0 && std::isfinite(a)) return a;
            if (lower > 0 || upper < 0)
                throw std::range_error("unrepresentable planar component balance integral");
        }
        return representable(exact() * scale);
    }
};
} // namespace svmp::FE::interfaces::detail
