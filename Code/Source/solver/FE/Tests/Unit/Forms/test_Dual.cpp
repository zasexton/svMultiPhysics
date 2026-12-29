/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file test_Dual.cpp
 * @brief Unit tests for FE/Forms forward-mode Dual scalar utilities
 */

#include <gtest/gtest.h>

#include "Forms/Dual.h"

#include <bit>
#include <cmath>
#include <cstdint>

namespace svmp {
namespace FE {
namespace forms {
namespace test {

TEST(DualTest, BasicArithmeticAndDerivatives)
{
    DualWorkspace ws;
    ws.reset(2);

    Dual u = makeDualConstant(3.0, ws.alloc());
    Dual v = makeDualConstant(4.0, ws.alloc());

    u.deriv[0] = 1.0;  // du/du = 1
    v.deriv[1] = 1.0;  // dv/dv = 1

    // f(u,v) = u*v + u
    Dual uv = mul(u, v, makeDualConstant(0.0, ws.alloc()));
    Dual f = add(uv, u, makeDualConstant(0.0, ws.alloc()));

    EXPECT_NEAR(f.value, 15.0, 0.0);
    EXPECT_NEAR(f.deriv[0], 5.0, 1e-15);  // df/du = v + 1
    EXPECT_NEAR(f.deriv[1], 3.0, 1e-15);  // df/dv = u
}

TEST(DualTest, NegationAndSubtraction)
{
    DualWorkspace ws;
    ws.reset(1);

    Dual u = makeDualConstant(2.0, ws.alloc());
    u.deriv[0] = 1.0;

    Dual nu = neg(u, makeDualConstant(0.0, ws.alloc()));
    EXPECT_NEAR(nu.value, -2.0, 0.0);
    EXPECT_NEAR(nu.deriv[0], -1.0, 0.0);

    Dual z = sub(u, u, makeDualConstant(0.0, ws.alloc()));
    EXPECT_NEAR(z.value, 0.0, 0.0);
    EXPECT_NEAR(z.deriv[0], 0.0, 0.0);
}

TEST(DualTest, PowerKeepsEachIndependentSeed)
{
    DualWorkspace ws;
    ws.reset(2);
    auto base = makeDualConstant(-2.0, ws.alloc());
    auto exponent = makeDualConstant(2.0, ws.alloc());
    base.deriv[0] = 1.0;
    exponent.deriv[1] = 1.0;
    auto out = makeDualConstant(0.0, ws.alloc());
    auto result = pow(base, exponent, out);
    EXPECT_DOUBLE_EQ(result.deriv[0], -4.0);
    EXPECT_TRUE(std::isnan(result.deriv[1]));
    base.value = 2.0;
    result = pow(base, exponent, out);
    EXPECT_DOUBLE_EQ(result.deriv[0], 4.0);
    EXPECT_DOUBLE_EQ(result.deriv[1], 4.0 * std::log(2.0));
    base.value = 0.0;
    exponent.value = 1.0;
    result = pow(base, exponent, out);
    EXPECT_DOUBLE_EQ(result.deriv[0], 1.0);
    EXPECT_DOUBLE_EQ(result.deriv[1], 0.0);
    exponent.value = 0.0;
    EXPECT_DOUBLE_EQ(pow(base, exponent, out).deriv[0], 0.0);
}

// acos: the value is std::acos's, the derivative -da/sqrt(1 - a^2) inside (-1, 1); at a = +-1 the root is 0 and the
// denominator is 1 (sqrt's guard), so the derivative is -da; outside [-1, 1] both are NaN.
TEST(DualTest, ArcCosineTakesTheSqrtZeroGuardAtTheEndsOfItsDomain)
{
    const auto bits = [](Real value) { return std::bit_cast<std::uint64_t>(value); };
    DualWorkspace ws;
    ws.reset(2);
    auto a = makeDualConstant(0.0, ws.alloc());
    a.deriv[0] = 0.75;
    a.deriv[1] = -2.0;
    auto out = makeDualConstant(0.0, ws.alloc());
    for (const Real x : {-0.9, -0.5, 0.0, 0.3, 0.99}) {
        SCOPED_TRACE(x);
        a.value = x;
        const auto r = acos(a, out);
        EXPECT_EQ(bits(r.value), bits(std::acos(x)));
        const Real root = std::sqrt(1.0 - x * x);
        EXPECT_EQ(bits(r.deriv[0]), bits(-0.75 / root));
        EXPECT_EQ(bits(r.deriv[1]), bits(2.0 / root));
    }
    for (const Real x : {-1.0, 1.0}) {
        SCOPED_TRACE(x);
        a.value = x;
        const auto r = acos(a, out);
        EXPECT_EQ(bits(r.value), bits(std::acos(x)));
        EXPECT_EQ(r.deriv[0], -0.75);
        EXPECT_EQ(r.deriv[1], 2.0);
    }
    a.value = 1.5;
    const auto r = acos(a, out);
    EXPECT_TRUE(std::isnan(r.value));
    EXPECT_TRUE(std::isnan(r.deriv[0]));
    EXPECT_TRUE(std::isnan(r.deriv[1]));
}

} // namespace test
} // namespace forms
} // namespace FE
} // namespace svmp

