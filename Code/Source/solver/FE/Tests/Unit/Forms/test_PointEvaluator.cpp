/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Assembly/TimeIntegrationContext.h"
#include "Forms/PointEvaluator.h"
#include "Forms/Vocabulary.h"
#include "Spaces/H1Space.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

namespace svmp {
namespace FE {
namespace forms {
namespace test {

TEST(PointEvaluatorTest, EvaluatesTimeAndTimeStep)
{
    PointEvalContext ctx;
    ctx.x = {1.0, 2.0, 3.0};
    ctx.time = 2.5;
    ctx.dt = 0.1;

    EXPECT_DOUBLE_EQ(evaluateScalarAt(t(), ctx), 2.5);
    EXPECT_DOUBLE_EQ(evaluateScalarAt(deltat(), ctx), 0.1);
    EXPECT_DOUBLE_EQ(evaluateScalarAt(t() + deltat(), ctx), 2.6);
}

TEST(PointEvaluatorTest, EffectiveTimeStepIsOneOverA0OfTheStencil)
{
    PointEvalContext ctx;
    ctx.dt = 0.1;
    EXPECT_DOUBLE_EQ(evaluateScalarAt(deltat_eff(), ctx), 0.1);   // no stencil: the step

    // First-order generalized-alpha, rho_inf = 0.5: a0 = alpha_m / (gamma alpha_f dt) = 18.75.
    assembly::TimeIntegrationContext time_ctx;
    assembly::TimeDerivativeStencil dt1;
    dt1.order = 1;
    dt1.a = {18.75, -18.75, 0.0};
    time_ctx.dt1 = dt1;
    ctx.time_integration = &time_ctx;
    EXPECT_DOUBLE_EQ(evaluateScalarAt(deltat_eff(), ctx), 1.0 / 18.75);
    EXPECT_DOUBLE_EQ(evaluateScalarAt(deltat_eff(), ctx), assembly::effectiveTimeStep(&time_ctx, ctx.dt));
}

TEST(PointEvaluatorTest, EvaluatesSpatialAndTimeCoefficients)
{
    const auto g = FormExpr::coefficient("g", [](Real x, Real y, Real z) { return x + 2.0 * y + 3.0 * z; });
    const auto h = FormExpr::coefficient("h", [](Real x, Real, Real, Real t) { return x + t; });

    PointEvalContext ctx;
    ctx.x = {1.0, 2.0, 3.0};
    ctx.time = 4.0;
    ctx.dt = 0.0;

    EXPECT_DOUBLE_EQ(evaluateScalarAt(g, ctx), 14.0);
    EXPECT_DOUBLE_EQ(evaluateScalarAt(h, ctx), 5.0);
}

TEST(PointEvaluatorTest, DetectsTimeDependence)
{
    EXPECT_FALSE(isTimeDependent(FormExpr::constant(1.0)));
    EXPECT_TRUE(isTimeDependent(t()));

    const auto spatial = FormExpr::coefficient("g", [](Real x, Real, Real) { return x; });
    const auto temporal = FormExpr::coefficient("h", [](Real x, Real, Real, Real t) { return x + t; });

    EXPECT_FALSE(isTimeDependent(spatial));
    EXPECT_TRUE(isTimeDependent(temporal));
    EXPECT_TRUE(isTimeDependent(temporal + deltat()));
}

TEST(PointEvaluatorTest, RejectsTestTrialFunctions)
{
    spaces::H1Space space(ElementType::Tetra4, 1);
    const auto v = TestFunction(space, "v");

    PointEvalContext ctx;
    ctx.x = {0.0, 0.0, 0.0};
    ctx.time = 0.0;

    EXPECT_THROW((void)evaluateScalarAt(v, ctx), std::invalid_argument);
}

// The dual evaluator keeps the operand of a unary scalar function alive while the function reads it: the value and
// the derivative of each function of a seeded integral are their closed forms.
TEST(PointEvaluatorTest, DualUnaryScalarFunctionsReadALiveOperand)
{
    const auto x = FormExpr::boundaryIntegralRef(0);
    const std::array<Real, 1> integrals{0.64};
    PointEvalContext ctx;
    ctx.coupled_integrals = integrals;
    DualWorkspace ws;
    PointDualSeedContext seeds;
    seeds.deriv_dim = 1;
    struct Case {
        const char* name;
        FormExpr expr;
        Real value;
        Real derivative;
    };
    const std::vector<Case> cases = {
        {"sqrt", sqrt(x), std::sqrt(0.64), 0.5 / std::sqrt(0.64)},
        {"exp", exp(x), std::exp(0.64), std::exp(0.64)},
        {"log", log(x), std::log(0.64), 1.0 / 0.64},
        {"abs of a negative operand", abs(-x), 0.64, 1.0},
        {"sign", sign(x), 1.0, 0.0},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        const auto d = evaluateScalarAtDual(c.expr, ctx, ws, seeds);
        EXPECT_DOUBLE_EQ(d.value, c.value);
        ASSERT_EQ(d.deriv.size(), 1u);
        EXPECT_DOUBLE_EQ(d.deriv[0], c.derivative);
    }
}

// acos(a) has the bits of std::acos at every point and is NaN outside [-1, 1]; its point derivative is
// -a'/sqrt(1 - a^2) with sqrt's zero guard, so it is -a' at a = +-1.
TEST(PointEvaluatorTest, InverseCosineHasTheBitsOfStdAcosAndAGuardedDerivative)
{
    const auto bits = [](Real value) { return std::bit_cast<std::uint64_t>(value); };
    const auto x = FormExpr::coefficient("x", [](Real X, Real, Real) { return X; });
    const auto integral = FormExpr::boundaryIntegralRef(0);

    PointEvalContext ctx;
    DualWorkspace ws;
    PointDualSeedContext seeds;
    seeds.deriv_dim = 1;
    for (const Real a : {-1.0, -0.5, -0.0, 0.0, 0.25, 1.0}) {
        SCOPED_TRACE(::testing::Message() << "a=" << a);
        ctx.x = {a, 0.0, 0.0};
        EXPECT_EQ(bits(evaluateScalarAt(acos(x), ctx)), bits(std::acos(a)));

        const std::array<Real, 1> integrals{a};
        ctx.coupled_integrals = integrals;
        ws.reset(1);
        const auto d = evaluateScalarAtDual(acos(integral), ctx, ws, seeds);
        EXPECT_EQ(bits(d.value), bits(std::acos(a)));
        const Real root = std::sqrt(1.0 - a * a);
        ASSERT_EQ(d.deriv.size(), 1u);
        EXPECT_EQ(bits(d.deriv[0]), bits(-1.0 / (root != 0.0 ? root : 1.0)));
    }
    EXPECT_EQ(bits(evaluateScalarAt(acos(FormExpr::constant(1.0)), ctx)), bits(0.0));

    ctx.x = {2.0, 0.0, 0.0};
    EXPECT_TRUE(std::isnan(evaluateScalarAt(acos(x), ctx)));
    const std::array<Real, 1> outside{2.0};
    ctx.coupled_integrals = outside;
    ws.reset(1);
    const auto d = evaluateScalarAtDual(acos(integral), ctx, ws, seeds);
    EXPECT_TRUE(std::isnan(d.value));
    EXPECT_TRUE(std::isnan(d.deriv[0]));
}

} // namespace test
} // namespace forms
} // namespace FE
} // namespace svmp

