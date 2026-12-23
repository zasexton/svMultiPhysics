/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Core/FEException.h"

#include "Assembly/TimeIntegrationContext.h"
#include "Systems/OperatorStageMetadata.h"
#include "TimeStepping/DiscreteEnergyLaw.h"
#include "TimeStepping/GeneralizedAlpha.h"
#include "TimeStepping/MultiStageScheme.h"
#include "TimeStepping/StepIntegration.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeSteppingUtils.h"

#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

namespace ts_test = svmp::FE::timestepping::test;

TEST(TimeSteppingUtils, ClampDtRespectsBounds)
{
    using svmp::FE::timestepping::utils::clampDt;
    EXPECT_DOUBLE_EQ(clampDt(1.0, 0.0, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(clampDt(1.0, 0.5, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(clampDt(0.25, 0.5, 0.0), 0.5);
    EXPECT_DOUBLE_EQ(clampDt(2.0, 0.0, 1.5), 1.5);
    EXPECT_DOUBLE_EQ(clampDt(2.0, 0.5, 1.5), 1.5);
    EXPECT_DOUBLE_EQ(clampDt(1.0, 0.5, 1.5), 1.0);
}

TEST(TimeSteppingUtils, GeneralizedAlphaFirstOrderFromRhoInfMatchesReferenceEndpoints)
{
    using svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf;

    {
        const auto p = generalizedAlphaFirstOrderFromRhoInf(1.0);
        EXPECT_NEAR(p.alpha_m, 0.5, 1e-15);
        EXPECT_NEAR(p.alpha_f, 0.5, 1e-15);
        EXPECT_NEAR(p.gamma, 0.5, 1e-15);
    }
    {
        const auto p = generalizedAlphaFirstOrderFromRhoInf(0.0);
        EXPECT_NEAR(p.alpha_m, 1.5, 1e-15);
        EXPECT_NEAR(p.alpha_f, 1.0, 1e-15);
        EXPECT_NEAR(p.gamma, 1.0, 1e-15);
    }

    EXPECT_THROW(generalizedAlphaFirstOrderFromRhoInf(-0.1), svmp::FE::InvalidArgumentException);
    EXPECT_THROW(generalizedAlphaFirstOrderFromRhoInf(1.1), svmp::FE::InvalidArgumentException);
    EXPECT_THROW(generalizedAlphaFirstOrderFromRhoInf(std::numeric_limits<double>::infinity()), svmp::FE::InvalidArgumentException);
    EXPECT_THROW(generalizedAlphaFirstOrderFromRhoInf(std::numeric_limits<double>::quiet_NaN()), svmp::FE::InvalidArgumentException);
}

TEST(TimeSteppingUtils, NonuniformGeneralizedAlphaHasTheBDF2AndMidpointLimits)
{
    namespace utils = svmp::FE::timestepping::utils;
    for (const int exponent : {-900, 0, 900}) {
        const double previous_dt = std::ldexp(1.0, exponent);
        const double dt = 0.5 * previous_dt;
        // At rho=0 the injected old rate is the previous backward difference.
        // The new difference has weight (2*dt + previous_dt)/(dt + previous_dt).
        const auto bdf = utils::generalizedAlphaFirstOrderForStep(0.0, previous_dt, dt);
        EXPECT_DOUBLE_EQ(bdf.alpha_m, 4.0 / 3.0);
        EXPECT_DOUBLE_EQ(bdf.alpha_f, 1.0);
        EXPECT_DOUBLE_EQ(bdf.gamma, 1.0);
        EXPECT_EQ(utils::generalizedAlphaFirstOrderForStep(1.0, previous_dt, dt),
                  utils::generalizedAlphaFirstOrderFromRhoInf(1.0));
        EXPECT_EQ(utils::generalizedAlphaFirstOrderForStep(0.25, dt, dt),
                  utils::generalizedAlphaFirstOrderFromRhoInf(0.25));
    }
    EXPECT_THROW((void)utils::generalizedAlphaFirstOrderForStep(0.5, 0.0, 1.0), svmp::FE::InvalidArgumentException);
    EXPECT_THROW((void)utils::generalizedAlphaFirstOrderForStep(
                     0.5, 1.0, std::numeric_limits<double>::infinity()), svmp::FE::InvalidArgumentException);
}

TEST(TimeSteppingUtils, GeneralizedAlphaSecondOrderFromRhoInfMatchesReferenceEndpoints)
{
    using svmp::FE::timestepping::utils::generalizedAlphaSecondOrderFromRhoInf;

    {
        const auto p = generalizedAlphaSecondOrderFromRhoInf(1.0);
        EXPECT_NEAR(p.alpha_m, 0.5, 1e-15);
        EXPECT_NEAR(p.alpha_f, 0.5, 1e-15);
        EXPECT_NEAR(p.gamma, 0.5, 1e-15);
        EXPECT_NEAR(p.beta, 0.25, 1e-15);
    }
    {
        const auto p = generalizedAlphaSecondOrderFromRhoInf(0.0);
        EXPECT_NEAR(p.alpha_m, 2.0, 1e-15);
        EXPECT_NEAR(p.alpha_f, 1.0, 1e-15);
        EXPECT_NEAR(p.gamma, 1.5, 1e-15);
        EXPECT_NEAR(p.beta, 1.0, 1e-15);
    }

    EXPECT_THROW(generalizedAlphaSecondOrderFromRhoInf(-0.1), svmp::FE::InvalidArgumentException);
    EXPECT_THROW(generalizedAlphaSecondOrderFromRhoInf(1.1), svmp::FE::InvalidArgumentException);
    EXPECT_THROW(generalizedAlphaSecondOrderFromRhoInf(std::numeric_limits<double>::infinity()), svmp::FE::InvalidArgumentException);
    EXPECT_THROW(generalizedAlphaSecondOrderFromRhoInf(std::numeric_limits<double>::quiet_NaN()), svmp::FE::InvalidArgumentException);
}

TEST(TimeSteppingUtils, InitializeSecondOrderStateFromDisplacementHistoryUsesAvailableHistory)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeSteppingUtils tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    using svmp::FE::timestepping::utils::initializeSecondOrderStateFromDisplacementHistory;

    auto factory = ts_test::createTestFactory();
    ASSERT_NE(factory.get(), nullptr);

    constexpr double dt = 0.1;
    const std::vector<svmp::FE::Real> coeff = {1.0, -0.5, 0.25, 2.0};

    auto history = svmp::FE::timestepping::TimeHistory::allocate(*factory,
                                                                 static_cast<svmp::FE::GlobalIndex>(coeff.size()),
                                                                 /*history_depth=*/4,
                                                                 /*allocate_second_order_state=*/true);
    history.setDt(dt);
    history.setPrevDt(dt);
    history.setDtHistory(std::vector<double>{dt, dt, dt, dt});

    auto uAt = [&](double t) {
        std::vector<svmp::FE::Real> u(coeff.size(), 0.0);
        for (std::size_t i = 0; i < u.size(); ++i) {
            u[i] = coeff[i] * static_cast<svmp::FE::Real>(t * t);
        }
        return u;
    };

    ts_test::setVectorByDof(history.uPrevK(1), uAt(0.0));
    ts_test::setVectorByDof(history.uPrevK(2), uAt(-dt));
    ts_test::setVectorByDof(history.uPrevK(3), uAt(-2.0 * dt));
    ts_test::setVectorByDof(history.uPrevK(4), uAt(-3.0 * dt));

    history.uDot().zero();
    history.uDDot().zero();

    const auto rep = initializeSecondOrderStateFromDisplacementHistory(
        history,
        history.uDot().localSpan(),
        history.uDDot().localSpan(),
        /*overwrite_u_dot=*/true,
        /*overwrite_u_ddot=*/true,
        /*max_points=*/6);

    EXPECT_TRUE(rep.initialized_velocity);
    EXPECT_TRUE(rep.initialized_acceleration);
    EXPECT_GE(rep.velocity_points, 3);
    EXPECT_GE(rep.acceleration_points, 3);

    // u(t) = c*t^2 => u'(0)=0, u''(0)=2c
    const auto v = history.uDot().localSpan();
    const auto a = history.uDDot().localSpan();
    ASSERT_EQ(v.size(), coeff.size());
    ASSERT_EQ(a.size(), coeff.size());
    for (std::size_t i = 0; i < coeff.size(); ++i) {
        EXPECT_NEAR(v[i], 0.0, 1e-12);
        EXPECT_NEAR(a[i], static_cast<svmp::FE::Real>(2.0) * coeff[i], 1e-10);
    }
}

TEST(TimeSteppingUtils, InitializeSecondOrderStateFromDisplacementHistoryRespectsMaxPoints)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeSteppingUtils tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    using svmp::FE::timestepping::utils::initializeSecondOrderStateFromDisplacementHistory;

    auto factory = ts_test::createTestFactory();
    ASSERT_NE(factory.get(), nullptr);

    constexpr double dt = 0.1;
    const std::vector<svmp::FE::Real> coeff = {1.0, -0.5, 0.25, 2.0};

    auto history = svmp::FE::timestepping::TimeHistory::allocate(*factory,
                                                                 static_cast<svmp::FE::GlobalIndex>(coeff.size()),
                                                                 /*history_depth=*/7,
                                                                 /*allocate_second_order_state=*/true);
    history.setDt(dt);
    history.setPrevDt(dt);
    history.setDtHistory(std::vector<double>(static_cast<std::size_t>(history.historyDepth()), dt));

    auto uAt = [&](double t) {
        std::vector<svmp::FE::Real> u(coeff.size(), 0.0);
        for (std::size_t i = 0; i < u.size(); ++i) {
            u[i] = coeff[i] * static_cast<svmp::FE::Real>(t * t);
        }
        return u;
    };

    for (int k = 1; k <= history.historyDepth(); ++k) {
        const double t = -static_cast<double>(k - 1) * dt;
        ts_test::setVectorByDof(history.uPrevK(k), uAt(t));
    }

    history.uDot().zero();
    history.uDDot().zero();

    const auto rep = initializeSecondOrderStateFromDisplacementHistory(
        history,
        history.uDot().localSpan(),
        history.uDDot().localSpan(),
        /*overwrite_u_dot=*/true,
        /*overwrite_u_ddot=*/true,
        /*max_points=*/3);

    EXPECT_TRUE(rep.initialized_velocity);
    EXPECT_TRUE(rep.initialized_acceleration);
    EXPECT_EQ(rep.velocity_points, 3);
    EXPECT_EQ(rep.acceleration_points, 3);
}

// ---------------------------------------------------------------------------
// The time level of an attempt (TimeStepping/StepIntegration.h)
// ---------------------------------------------------------------------------

namespace {

namespace ts = svmp::FE::timestepping;
namespace systems = svmp::FE::systems;
using svmp::FE::Real;
using Level = systems::OperatorStageMeasurementMetadata;
using Capabilities = systems::OperatorStageCapabilities;

using ts_test::bits;
using ts_test::fromBits;
using ts_test::realWords;
using ts_test::schemeOptions;

// Clock words of the F0.3 golden TimeLoopStageTimes.CandidateStageClockKeepsItsBits:
// a run from t = 1 to 1.25 with dt = 0.1 (steps 0.1, 0.1 and the remainder),
// and one step from 0.2 to the requested end 0.9.
constexpr std::uint64_t kOne = 0x3ff0000000000000u;
constexpr std::uint64_t kT11 = 0x3ff199999999999au;        // 1.1
constexpr std::uint64_t kT12 = 0x3ff3333333333334u;        // 1.2000000000000002
constexpr std::uint64_t kT125 = 0x3ff4000000000000u;       // 1.25
constexpr std::uint64_t kTenth = 0x3fb999999999999au;      // 0.1
constexpr std::uint64_t kRemainder = 0x3fa9999999999980u;  // 0.04999999999999982
constexpr std::uint64_t kT02 = 0x3fc999999999999au;        // 0.2
constexpr std::uint64_t kT09 = 0x3feccccccccccccdu;        // 0.9, while 0.2 + 0.7 rounds below it
constexpr std::uint64_t kT07 = 0x3fe6666666666666u;        // 0.7

ts::TimeHistory historyAt(double time, int step_index, double dt, double end_time)
{
    ts::TimeHistory history;
    history.setStepIndex(step_index);
    history.setTime(time);
    history.setAttemptInterval(dt, end_time);
    return history;
}

// The same attempt for a history of two entries that holds a rate state, as the history of a run that carries its
// rate from the first step does.
ts::TimeHistory rateHistoryAt(const svmp::FE::backends::BackendFactory& factory, double time, int step_index,
                              double dt, double end_time)
{
    auto history = ts::TimeHistory::allocate(factory, 2, /*history_depth=*/2, /*allocate_second_order_state=*/true);
    history.setStepIndex(step_index);
    history.setTime(time);
    history.setAttemptInterval(dt, end_time);
    return history;
}

} // namespace

// The capability table for every scheme, with its record name.  For a
// temporal-order-one system: DG0 is observed only (its endpoint stage and
// endpoint work are not qualified), BDF2 and VSVO-BDF certify an endpoint stage
// without an observation, and generalized-alpha requires exact capture.  For a
// system of any other temporal order (a stationary one, one of second order)
// no scheme certifies anything, and the record name is the same.
TEST(TimeLevel, CapabilityTableCoversEveryScheme)
{
    struct Row {
        ts::SchemeKind scheme;
        Capabilities capabilities;
        const char* record_name;
    };
    const Capabilities none{};
    const std::vector<Row> rows{
        {ts::SchemeKind::BackwardEuler, {.observation_available = true, .endpoint_stage = true,
                                         .exact_capture_required = false, .endpoint_work_eligible = true},
         "BackwardEuler"},
        {ts::SchemeKind::BDF2, {.endpoint_stage = true}, "BDF2"},
        {ts::SchemeKind::ThetaMethod, none, "ThetaMethod"},
        {ts::SchemeKind::TRBDF2, none, "TRBDF2"},
        {ts::SchemeKind::GeneralizedAlpha, {.observation_available = true, .exact_capture_required = true},
         "GeneralizedAlphaFirstOrder"},
        {ts::SchemeKind::Newmark, none, "Newmark"},
        {ts::SchemeKind::VSVO_BDF, {.endpoint_stage = true}, "VSVO_BDF"},
        {ts::SchemeKind::DG0, {.observation_available = true}, "DG0"},
        {ts::SchemeKind::DG1, none, "DG1"},
        {ts::SchemeKind::DG, none, "DG"},
        {ts::SchemeKind::CG1, none, "CG1"},
        {ts::SchemeKind::CG2, none, "CG2"},
        {ts::SchemeKind::CG, none, "CG"},
    };
    ASSERT_EQ(rows.size(), 13u);
    for (const auto& row : rows) {
        SCOPED_TRACE(row.record_name);
        const auto options = schemeOptions(row.scheme);
        const auto capabilities = ts::operatorStageCapabilities(options, 1);
        EXPECT_EQ(capabilities, row.capabilities);
        EXPECT_EQ(ts::operatorStageRecordName(options), row.record_name);
        // An endpoint stage carries no parameters, so it never needs exact capture.
        EXPECT_FALSE(capabilities.endpoint_stage && capabilities.exact_capture_required);
        // Endpoint work needs an observed endpoint stage.
        EXPECT_TRUE(!capabilities.endpoint_work_eligible ||
                    (capabilities.observation_available && capabilities.endpoint_stage));
        for (const int temporal_order : {0, 2, 3, -1}) {
            SCOPED_TRACE("temporal order " + std::to_string(temporal_order));
            EXPECT_EQ(ts::operatorStageCapabilities(options, temporal_order), none);
            EXPECT_EQ(ts_test::issuedRow(row.scheme, temporal_order).capabilities, none);
            EXPECT_EQ(ts_test::issuedRow(row.scheme, temporal_order).record_name, row.record_name);
        }
        EXPECT_EQ(ts_test::issuedRow(row.scheme).capabilities, row.capabilities);
    }
}

// The starting step's theta has one source: 1/2 for BDF2, whose first step the
// time loop takes as a theta step, and none for every other scheme; the
// starting step is the step of index 0 (also a negative index), and only that
// step carries it.  stepIntegrationForStep refuses exactly that step of BDF2.
TEST(TimeLevel, StartingStepThetaIsIssuedForTheStartingStepOnly)
{
    ASSERT_EQ(ts_test::kSchemeKinds.size(), 13u);
    for (const auto scheme : ts_test::kSchemeKinds) {
        const auto options = schemeOptions(scheme);
        SCOPED_TRACE(std::string(ts::operatorStageRecordName(options)));
        const auto theta = ts::startingStepTheta(options);
        EXPECT_EQ(theta.has_value(), scheme == ts::SchemeKind::BDF2);
        for (const int step_index : {0, 1, 2}) {
            const auto at_step = ts::startingThetaAtStep(theta, step_index);
            if (scheme == ts::SchemeKind::BDF2 && step_index == 0) {
                ASSERT_TRUE(at_step.has_value());
                EXPECT_EQ(bits(*at_step), bits(0.5));
            } else {
                EXPECT_FALSE(at_step.has_value()) << "step " << step_index;
            }
        }
    }
    EXPECT_EQ(ts::startingThetaAtStep(0.3, 0), std::optional<double>{0.3});
    EXPECT_EQ(ts::startingThetaAtStep(0.3, -1), std::optional<double>{0.3});
    EXPECT_FALSE(ts::startingThetaAtStep(0.3, 1).has_value());
    EXPECT_FALSE(ts::startingThetaAtStep(std::nullopt, 0).has_value());
    const auto bdf2 = schemeOptions(ts::SchemeKind::BDF2);
    EXPECT_THROW((void)ts::stepIntegrationForStep(bdf2, 0, 0.1, 0.1), svmp::FE::InvalidArgumentException);
    EXPECT_NO_THROW((void)ts::stepIntegrationForStep(bdf2, 1, 0.1, 0.1));
}

// The integration source issues the evaluation samples of a level: the two
// samples of the theta step that starts a BDF2 run (its start state with the
// weight 1 - theta, its end state, the level's own stage, with theta), built
// from the level's start and end times and the weight functions the solve
// reads, bit for bit; none for any later step of BDF2 and none for any step of
// an integrator whose level is evaluated at its own stage alone (BackwardEuler,
// DG0, GeneralizedAlpha, VSVO_BDF).  The eight integrators whose row certifies
// no stage are issued no level, so they are outside the source's domain: the
// entries below pin the body's answer on a level built with their row and
// assert no evaluation point for them.  A default source issues none, and two
// sources of equal options compare equal.
TEST(TimeLevel, TheIntegrationSourceIssuesTheStartingThetaStepsSamples)
{
    const ts_test::IssuedAttempt attempt{.step = 1u, .attempt = 0u, .start = fromBits(kOne), .end = fromBits(kT11),
                                         .dt = fromBits(kTenth)};
    for (const auto scheme : ts_test::kSchemeKinds) {
        const auto row = ts_test::issuedRow(scheme);
        SCOPED_TRACE(std::string(row.record_name));
        const auto level = ts_test::issuedEndpointLevel(scheme, attempt);
        EXPECT_EQ(row.integration_source, ts::stepIntegrationSource(schemeOptions(scheme)));
        for (const int step_index : {0, 1, 2}) {
            const auto samples = row.integration_source.samples(level, step_index);
            if (scheme != ts::SchemeKind::BDF2 || step_index != 0) {
                EXPECT_TRUE(samples.empty()) << "step " << step_index;
                continue;
            }
            ASSERT_EQ(samples.size(), 2u);
            const double theta = *ts::startingStepTheta(schemeOptions(scheme));
            EXPECT_EQ(bits(samples[0].state_time), kOne);
            EXPECT_EQ(bits(samples[0].stage_fraction), bits(0.0));
            EXPECT_EQ(bits(samples[0].weight), bits(ts::thetaStepAdditionWeights(theta).non_time_derivative));
            EXPECT_EQ(bits(samples[1].state_time), kT11);
            EXPECT_EQ(bits(samples[1].stage_fraction), kOne);
            EXPECT_EQ(bits(samples[1].weight), bits(ts::thetaStepStageWeights(theta).non_time_derivative));
            EXPECT_EQ(samples[0].weight, 0.5);
            EXPECT_EQ(samples[1].weight, 0.5);
            // The level's own stage is the end sample.
            auto sampled = level;
            sampled.evaluation_samples = samples;
            EXPECT_EQ(systems::ownStageSampleIndex(sampled), std::optional<std::size_t>{1u});
        }
    }
    EXPECT_TRUE(ts::StepIntegrationSource{}.samples(ts_test::issuedEndpointLevel(ts::SchemeKind::BDF2), 0).empty());
    EXPECT_EQ(ts::StepIntegrationSource{}, ts::StepIntegrationSource{});
    EXPECT_FALSE(ts::stepIntegrationSource(schemeOptions(ts::SchemeKind::BDF2)) == ts::StepIntegrationSource{});
}

// A requested first-rate initialization is applied only by the integrator that
// carries a first-order rate (first-order generalized-alpha); every other
// integrator ignores the request, so a host may store it as made.
TEST(TimeLoopOptions, FirstRateInitializationNeedsACarriedFirstOrderRate)
{
    ASSERT_EQ(ts_test::kSchemeKinds.size(), 13u);
    for (const auto scheme : ts_test::kSchemeKinds) {
        SCOPED_TRACE(std::string(ts::operatorStageRecordName(schemeOptions(scheme))));
        for (const bool requested : {true, false}) {
            auto options = schemeOptions(scheme);
            options.initialize_first_order_rate_from_pde = requested;
            EXPECT_EQ(options.initializesFirstOrderRate(),
                      requested && scheme == ts::SchemeKind::GeneralizedAlpha);
        }
    }
    // The default request is the PDE-consistent rate.
    EXPECT_TRUE(schemeOptions(ts::SchemeKind::GeneralizedAlpha).initializesFirstOrderRate());
    EXPECT_FALSE(schemeOptions(ts::SchemeKind::BackwardEuler).initializesFirstOrderRate());
}

// The one endpoint-shaped body, field by field, on the F0.3 endpoint rows: the
// rate-stencil time is state_time - step_start_time (1.1 - 1 is one rounding
// away from dt = 0.1), and the body copies whatever row and name it is given.
TEST(TimeLevel, EndpointBodyCopiesItsOperands)
{
    struct Row {
        const char* name;
        std::uint64_t start, end, dt, rate_stencil_time;
    };
    const std::vector<Row> rows{
        {"first step of 0.1 from t = 1", kOne, kT11, kTenth, 0x3fb99999999999a0u},
        {"shorter third step", kT12, kT125, kRemainder, kRemainder},
        {"from 0.2 to the requested end 0.9", kT02, kT09, kT07, kT07},
    };
    const Capabilities off_table{.observation_available = true, .endpoint_stage = true,
                                 .exact_capture_required = true, .endpoint_work_eligible = true};
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        const auto level = ts::endpointTimeLevel(off_table, "X", 1, 7u, 2u, fromBits(row.start), fromBits(row.end),
                                                 fromBits(row.dt));
        EXPECT_EQ(level.scheme_name, "X");
        EXPECT_EQ(level.capabilities, off_table);
        EXPECT_EQ(level.temporal_order, 1);
        EXPECT_EQ(level.prospective_accepted_step, 7u);
        EXPECT_EQ(level.prospective_attempt, 2u);
        EXPECT_EQ(realWords(level), (std::vector<std::uint64_t>{row.start, row.end, row.end, row.end, row.dt, kOne,
                                                                kOne, row.rate_stencil_time}));
        EXPECT_FALSE(level.rate_stencil.has_value());
        EXPECT_FALSE(level.expected_stage_geometry.has_value());
        EXPECT_EQ(level.state_revision, 0u);
        EXPECT_EQ(level.rate_revision, 0u);
        EXPECT_TRUE(level.derivative_fields.empty());
        EXPECT_TRUE(level.integrator_parameters.empty());
    }
    EXPECT_NE(bits(ts::endpointTimeLevel({}, "", 1, 1u, 0u, 1.0, fromBits(kT11), fromBits(kTenth)).rate_stencil_time),
              kTenth);

    // The body is pure: non-finite and inconsistent operands are copied, not checked.
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Level odd;
    ASSERT_NO_THROW(odd = ts::endpointTimeLevel({}, "", 0, 0u, 0u, inf, nan, -1.0));
    EXPECT_TRUE(std::isinf(odd.step_start_time));
    EXPECT_TRUE(std::isnan(odd.state_time));
    EXPECT_TRUE(std::isnan(odd.rate_stencil_time));
    EXPECT_EQ(odd.dt, -1.0);
}

// The wrappers are the body on the operands they forward: the attempt interval
// of a history (end = attemptEndTime(), not time() + dt()), and a state no
// attempt produced (start = end, dt = 0, no capability).  Endpoint levels of
// backward Euler, BDF2 at step 0 (the Crank-Nicolson start, reported at the
// endpoint) and at step 1, and VSVO-BDF.
TEST(TimeLevel, EndpointWrappersAreTheBodyOnTheirOperands)
{
    for (const auto scheme : {ts::SchemeKind::BackwardEuler, ts::SchemeKind::BDF2, ts::SchemeKind::VSVO_BDF}) {
        const auto options = schemeOptions(scheme);
        const auto capabilities = ts::operatorStageCapabilities(options, 1);
        const auto name = ts::operatorStageRecordName(options);
        struct Interval {
            const char* label;
            int step_index;
            std::uint64_t start, dt, end;
        };
        for (const auto& interval : {Interval{"step 0 at t = 1, dt = 0.1", 0, kOne, kTenth, kT11},
                                     Interval{"step 1 at t = 1.1, dt = 0.1", 1, kT11, kTenth, kT12},
                                     Interval{"unequal: 0.2 to the requested end 0.9", 1, kT02, kT07, kT09}}) {
            SCOPED_TRACE(std::string(name) + ", " + interval.label);
            const auto history =
                historyAt(fromBits(interval.start), interval.step_index, fromBits(interval.dt), fromBits(interval.end));
            const auto level = ts::endpointTimeLevel(capabilities, name, 1, history, 3);
            EXPECT_EQ(level, ts::endpointTimeLevel(capabilities, name, 1,
                                                   static_cast<std::uint64_t>(interval.step_index + 1), 3u,
                                                   fromBits(interval.start), fromBits(interval.end),
                                                   fromBits(interval.dt)));
            EXPECT_EQ(bits(level.state_time), bits(static_cast<Real>(history.attemptEndTime())));
            EXPECT_EQ(level.prospective_accepted_step, static_cast<std::uint64_t>(interval.step_index + 1));
            EXPECT_EQ(level.capabilities, capabilities);
            EXPECT_EQ(level.scheme_name, name);
            EXPECT_EQ(level.stage_fraction, 1.0);
        }
    }
    {
        SCOPED_TRACE("unequal interval: the end is the attempt end, not time() + dt()");
        const auto history = historyAt(fromBits(kT02), 1, fromBits(kT07), fromBits(kT09));
        ASSERT_NE(bits(history.time() + history.dt()), kT09);
        EXPECT_EQ(bits(ts::endpointTimeLevel({}, "", 1, history, 0).step_end_time), kT09);
    }

    // A state no attempt produced: the exempt row.
    const auto exempt = ts::endpointTimeLevel(Real{0.75});
    EXPECT_EQ(exempt, ts::endpointTimeLevel({}, "", 0, 0u, 0u, 0.75, 0.75, 0.0));
    EXPECT_EQ(exempt.scheme_name, "");
    EXPECT_EQ(exempt.capabilities, Capabilities{});
    EXPECT_EQ(exempt.temporal_order, 0);
    EXPECT_EQ(exempt.prospective_accepted_step, 0u);
    EXPECT_EQ(exempt.prospective_attempt, 0u);
    EXPECT_EQ(realWords(exempt), (std::vector<std::uint64_t>{bits(0.75), bits(0.75), bits(0.75), bits(0.75),
                                                             bits(0.0), kOne, kOne, bits(0.0)}));
    EXPECT_TRUE(exempt.integrator_parameters.empty());
    EXPECT_FALSE(exempt.rate_stencil.has_value());
    const auto identities = systems::operatorStageTimeIdentities(exempt, 64.0);
    EXPECT_TRUE(identities.finite_times);
    EXPECT_TRUE(identities.stage_fraction);
    EXPECT_TRUE(identities.shape);
    EXPECT_FALSE(identities.positive_step);
    EXPECT_TRUE(identities.end_time);
    EXPECT_TRUE(identities.state_time);
    EXPECT_TRUE(identities.rate_time);
    EXPECT_TRUE(identities.rate_stencil_time);
}

// The one parameter body: the list is exactly (alpha_m, alpha_f, gamma, dt)
// with the input doubles, the stage and rate fractions are alpha_f and alpha_m,
// the payload holds the same doubles, the rate-stencil time is
// gamma alpha_f dt / alpha_m, and the row and name are the ones passed in.
TEST(TimeLevel, ParameterBodyIssuesTheListInRecordOrder)
{
    const auto options = schemeOptions(ts::SchemeKind::GeneralizedAlpha, 0.5);
    const auto capabilities = ts::operatorStageCapabilities(options, 1);
    const auto name = ts::operatorStageRecordName(options);
    const auto params = ts::utils::generalizedAlphaFirstOrderForStep(0.5, 0.1, fromBits(kRemainder));
    const auto level = ts::generalizedAlphaTimeLevel(capabilities, name, params, 1, 3u, 1u, fromBits(kT12),
                                                     fromBits(kT125), fromBits(kRemainder), 1.23, 1.24);
    EXPECT_EQ(level.scheme_name, "GeneralizedAlphaFirstOrder");
    EXPECT_EQ(level.capabilities, capabilities);
    EXPECT_EQ(level.temporal_order, 1);
    EXPECT_EQ(level.prospective_accepted_step, 3u);
    EXPECT_EQ(level.prospective_attempt, 1u);
    ASSERT_EQ(level.integrator_parameters.size(), 4u);
    const std::vector<std::string> names{"alpha_m", "alpha_f", "gamma", "dt"};
    for (std::size_t i = 0; i < names.size(); ++i) {
        EXPECT_EQ(level.integrator_parameters[i].first, names[i]);
    }
    const double rate_stencil_time = params.gamma * params.alpha_f * fromBits(kRemainder) / params.alpha_m;
    EXPECT_EQ(realWords(level),
              (std::vector<std::uint64_t>{kT12, kT125, bits(1.23), bits(1.24), kRemainder, bits(params.alpha_f),
                                          bits(params.alpha_m), bits(rate_stencil_time), bits(params.alpha_m),
                                          bits(params.alpha_f), bits(params.gamma), kRemainder}));
    EXPECT_FALSE(level.rate_stencil.has_value());
    // Exact capture exactly when the list is not empty.
    EXPECT_EQ(level.capabilities.exact_capture_required, !level.integrator_parameters.empty());

    // The body copies the row and the name it receives, and checks nothing.
    const Capabilities off_table{.observation_available = true, .endpoint_stage = true,
                                 .exact_capture_required = true, .endpoint_work_eligible = true};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Level odd;
    ASSERT_NO_THROW(odd = ts::generalizedAlphaTimeLevel(off_table, "X", {.alpha_m = nan, .alpha_f = 2.0, .gamma = -1.0},
                                                        2, 0u, 0u, 0.0, 1.0, 0.0, 5.0, 6.0));
    EXPECT_EQ(odd.capabilities, off_table);
    EXPECT_EQ(odd.scheme_name, "X");
    EXPECT_EQ(odd.stage_fraction, 2.0);
    EXPECT_TRUE(std::isnan(odd.rate_fraction));
    EXPECT_EQ(odd.state_time, 5.0);

    // Whole-level equality covers the new members, the operator stencil included.
    auto copy = level;
    EXPECT_EQ(copy, level);
    copy.rate_stencil = svmp::FE::assembly::TimeDerivativeStencil{.order = 1, .a = {10.0, -10.0}};
    EXPECT_NE(copy, level);
    auto same_stencil = copy;
    EXPECT_EQ(same_stencil, copy);
    same_stencil.rate_stencil->a[1] = -9.0;
    EXPECT_NE(same_stencil, copy);
    copy = level;
    copy.integrator_parameters[2].second += 0.125;
    EXPECT_NE(copy, level);
}

// The level of the next attempt follows the time loop's clock bit for bit: the
// parameters of the carried-rate rule (the rate continues only after the first
// step and when the history holds one), their stage and rate times, and the
// table's row and name.  The expected words are those of the F0.3 golden
// TimeLoopStageTimes.CandidateStageClockKeepsItsBits.
TEST(TimeLevel, NextAttemptLevelFollowsTheTimeLoopClock)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeStepping tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    auto factory = ts_test::createTestFactory();
    ASSERT_NE(factory, nullptr);
    const auto committed = [&](std::uint64_t time, int step_index, bool carries_rate) {
        auto history = ts::TimeHistory::allocate(*factory, 1, 2, carries_rate);
        history.setStepIndex(step_index);
        history.setTime(fromBits(time));
        history.setPrevDt(fromBits(kTenth));
        return history;
    };
    struct Row {
        const char* name;
        double rho_inf;
        std::uint64_t start;
        int step_index;
        bool carries_rate;
        std::uint64_t dt, end, state, rate, alpha_f, alpha_m, gamma;
    };
    const std::vector<Row> rows{
        {"rho_inf = 0.5, first step", 0.5, kOne, 0, false, kTenth, kT11, 0x3ff1111111111111u, 0x3ff1555555555555u,
         0x3fe5555555555555u, 0x3feaaaaaaaaaaaabu, 0x3fe5555555555557u},
        {"rho_inf = 0.5, third step, continuing rate", 0.5, kT12, 2, true, kRemainder, kT125, 0x3ff3bbbbbbbbbbbcu,
         0x3ff3e2be2be2be2cu, 0x3fe5555555555555u, 0x3feb6db6db6db6ddu, 0x3fe6db6db6db6db9u},
        // Without a carried rate a later step starts a new estimate: equal-step parameters.
        {"rho_inf = 0.5, third step, no carried rate", 0.5, kT12, 2, false, kRemainder, kT125,
         bits(fromBits(kT12) + fromBits(0x3fe5555555555555u) * fromBits(kRemainder)),
         bits(fromBits(kT12) + fromBits(0x3feaaaaaaaaaaaabu) * fromBits(kRemainder)), 0x3fe5555555555555u,
         0x3feaaaaaaaaaaaabu, 0x3fe5555555555557u},
        // alpha_f = 1: the stage time is the end itself, yet exact capture is required.
        {"alpha_f = 1, first step", 0.0, kOne, 0, false, kTenth, kT11, kT11, 0x3ff2666666666666u, kOne,
         0x3ff8000000000000u, kOne},
        {"alpha_f = 1, second step", 0.0, kT11, 1, true, kTenth, kT12, kT12, kT125, kOne, 0x3ff8000000000000u, kOne},
        {"alpha_f = 1, third step", 0.0, kT12, 2, true, kRemainder, kT125, kT125, 0x3ff4444444444444u, kOne,
         0x3ff5555555555552u, kOne},
        {"alpha_f = 1, from 0.2 to the requested end 0.9", 0.0, kT02, 0, false, kT07, kT09, kT09,
         0x3ff3ffffffffffffu, kOne, 0x3ff8000000000000u, kOne},
    };
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        const auto options = schemeOptions(ts::SchemeKind::GeneralizedAlpha, row.rho_inf);
        const auto history = committed(row.start, row.step_index, row.carries_rate);
        const auto level = ts::nextAttemptTimeLevel(options, 1, history, fromBits(row.dt), fromBits(row.end), 0u);
        EXPECT_EQ(level.capabilities, ts::operatorStageCapabilities(options, 1));
        EXPECT_EQ(level.scheme_name, ts::operatorStageRecordName(options));
        EXPECT_EQ(level.scheme_name, "GeneralizedAlphaFirstOrder");
        EXPECT_TRUE(level.capabilities.exact_capture_required);
        EXPECT_EQ(level.prospective_accepted_step, static_cast<std::uint64_t>(row.step_index + 1));
        EXPECT_EQ(level.prospective_attempt, 0u);
        const auto params = ts::utils::GeneralizedAlphaFirstOrderParams{
            .alpha_m = fromBits(row.alpha_m), .alpha_f = fromBits(row.alpha_f), .gamma = fromBits(row.gamma)};
        EXPECT_EQ(realWords(level),
                  realWords(ts::generalizedAlphaTimeLevel(level.capabilities, level.scheme_name, params, 1,
                                                          level.prospective_accepted_step, 0u, fromBits(row.start),
                                                          fromBits(row.end), fromBits(row.dt), fromBits(row.state),
                                                          fromBits(row.rate))));
        EXPECT_EQ(bits(level.state_time), row.state);
        EXPECT_EQ(bits(level.rate_time), row.rate);
        EXPECT_EQ(bits(level.stage_fraction), row.alpha_f);
        EXPECT_FALSE(level.integrator_parameters.empty());
    }

    // Backward Euler and DG0: one call of the endpoint body with their rows.
    for (const auto scheme : {ts::SchemeKind::BackwardEuler, ts::SchemeKind::DG0}) {
        const auto options = schemeOptions(scheme);
        const auto history = committed(kT02, 4, true);
        const auto level = ts::nextAttemptTimeLevel(options, 1, history, fromBits(kT07), fromBits(kT09), 0u);
        EXPECT_EQ(level, ts::endpointTimeLevel(ts::operatorStageCapabilities(options, 1),
                                               ts::operatorStageRecordName(options), 1, 5u, 0u, fromBits(kT02),
                                               fromBits(kT09), fromBits(kT07)));
        EXPECT_EQ(level.scheme_name, scheme == ts::SchemeKind::DG0 ? "DG0" : "BackwardEuler");
    }

    // Refused: schemes without an observed level, and every scheme for a system of another temporal order (its
    // row observes nothing there).
    const auto history = committed(kOne, 0, false);
    for (const auto scheme : {ts::SchemeKind::BDF2, ts::SchemeKind::VSVO_BDF, ts::SchemeKind::ThetaMethod,
                              ts::SchemeKind::Newmark, ts::SchemeKind::CG}) {
        EXPECT_THROW((void)ts::nextAttemptTimeLevel(schemeOptions(scheme), 1, history, 0.1, 1.1, 0u),
                     svmp::FE::InvalidArgumentException);
    }
    for (const int temporal_order : {0, 2}) {
        SCOPED_TRACE("temporal order " + std::to_string(temporal_order));
        for (const auto scheme :
             {ts::SchemeKind::BackwardEuler, ts::SchemeKind::DG0, ts::SchemeKind::GeneralizedAlpha}) {
            EXPECT_THROW((void)ts::nextAttemptTimeLevel(schemeOptions(scheme, 0.5), temporal_order, history, 0.1, 1.1,
                                                        0u),
                         svmp::FE::InvalidArgumentException);
        }
    }
    // The carried-rate rule keeps the step checks of the parameter function.
    EXPECT_THROW((void)ts::nextAttemptTimeLevel(schemeOptions(ts::SchemeKind::GeneralizedAlpha, 0.5), 1, history,
                                                0.0, 1.0, 0u),
                 svmp::FE::InvalidArgumentException);
}

// The attempt word of the next attempt's level is the one its caller gives (the attempt's solve ordinal in its
// step), and it changes nothing else of the level.  Every integrator whose row observes its attempts is covered,
// read from its row.
TEST(TimeLevel, NextAttemptLevelCarriesTheAttemptWordItIsGiven)
{
    const auto history = historyAt(fromBits(kT12), 2, fromBits(kRemainder), fromBits(kT125));
    int observed = 0;
    for (const auto scheme : ts_test::kSchemeKinds) {
        const auto options = schemeOptions(scheme, 0.5);
        if (!ts::operatorStageCapabilities(options, 1).observation_available) {
            continue;
        }
        ++observed;
        SCOPED_TRACE(std::string(ts::operatorStageRecordName(options)));
        const auto first = ts::nextAttemptTimeLevel(options, 1, history, fromBits(kRemainder), fromBits(kT125), 0u);
        EXPECT_EQ(first.prospective_accepted_step, 3u);
        EXPECT_EQ(first.prospective_attempt, 0u);
        for (const std::uint64_t attempt : {std::uint64_t{1}, std::uint64_t{7}, std::uint64_t{1} << 40}) {
            auto level =
                ts::nextAttemptTimeLevel(options, 1, history, fromBits(kRemainder), fromBits(kT125), attempt);
            EXPECT_EQ(level.prospective_attempt, attempt);
            level.prospective_attempt = 0u;
            EXPECT_EQ(level, first);
        }
    }
    EXPECT_GT(observed, 0);
}

// The shape of every issued row: backward Euler and DG0 levels carry no
// parameters and have both fractions 1; DG0 does not certify an endpoint
// stage; generalized-alpha levels carry parameters, also at alpha_f = 1.  All
// neutral identities hold on each.
TEST(TimeLevel, IssuedRowsHaveTheirShape)
{
    const auto history = historyAt(1.0, 0, 0.1, 1.1);
    for (const auto scheme : {ts::SchemeKind::BackwardEuler, ts::SchemeKind::DG0}) {
        const auto options = schemeOptions(scheme);
        const auto level = ts::endpointTimeLevel(ts::operatorStageCapabilities(options, 1),
                                                 ts::operatorStageRecordName(options), 1, history, 0);
        EXPECT_TRUE(level.integrator_parameters.empty());
        EXPECT_EQ(level.stage_fraction, 1.0);
        EXPECT_EQ(level.rate_fraction, 1.0);
        EXPECT_FALSE(level.capabilities.exact_capture_required);
        EXPECT_EQ(level.capabilities.endpoint_stage, scheme == ts::SchemeKind::BackwardEuler);
        const auto identities = systems::operatorStageTimeIdentities(level, 64.0);
        EXPECT_TRUE(identities.finite_times && identities.positive_step && identities.stage_fraction &&
                    identities.shape && identities.end_time && identities.state_time && identities.rate_time &&
                    identities.rate_stencil_time);
    }
    for (const double rho_inf : {0.5, 0.0}) {
        const auto options = schemeOptions(ts::SchemeKind::GeneralizedAlpha, rho_inf);
        const auto params = ts::utils::generalizedAlphaFirstOrderFromRhoInf(rho_inf);
        const auto level = ts::generalizedAlphaTimeLevel(
            ts::operatorStageCapabilities(options, 1), ts::operatorStageRecordName(options), params, 1, 1u, 0u, 1.0,
            1.1, 0.1, ts::utils::stageCoordinateTime(params.alpha_f, 1.0, 0.1, 1.1),
            ts::utils::stageCoordinateTime(params.alpha_m, 1.0, 0.1, 1.1));
        EXPECT_FALSE(level.integrator_parameters.empty());
        EXPECT_TRUE(level.capabilities.exact_capture_required);
        const auto identities = systems::operatorStageTimeIdentities(level, 64.0);
        EXPECT_TRUE(identities.finite_times && identities.positive_step && identities.stage_fraction &&
                    identities.shape && identities.end_time && identities.state_time && identities.rate_time &&
                    identities.rate_stencil_time && identities.samples);
    }
    // The level of the theta step that starts a BDF2 run, with the two samples its integrator issues, and the level
    // of an evaluation at each sample: every identity holds.  The level of the end sample is the issued level.
    const auto bdf2 = schemeOptions(ts::SchemeKind::BDF2);
    auto starter = ts::endpointTimeLevel(ts::operatorStageCapabilities(bdf2, 1), ts::operatorStageRecordName(bdf2), 1,
                                         history, 0);
    starter.evaluation_samples = ts::stepIntegrationSource(bdf2).samples(starter, history.stepIndex());
    ASSERT_EQ(starter.evaluation_samples.size(), 2u);
    EXPECT_TRUE(starter.integrator_parameters.empty());
    EXPECT_EQ(starter.stage_fraction, 1.0);
    EXPECT_EQ(starter.rate_fraction, 1.0);
    const auto start_level = systems::operatorStageSampleLevel(starter, 0u);
    const auto end_level = systems::operatorStageSampleLevel(starter, 1u);
    EXPECT_EQ(end_level, starter);
    EXPECT_EQ(bits(start_level.state_time), bits(1.0));
    EXPECT_EQ(bits(start_level.stage_fraction), bits(0.0));
    EXPECT_EQ(start_level.evaluation_samples, starter.evaluation_samples);
    EXPECT_EQ(ts_test::realWords(start_level)[3], ts_test::realWords(starter)[3]) << "the rate time is kept";
    EXPECT_THROW((void)systems::operatorStageSampleLevel(starter, 2u), std::out_of_range);
    for (const Level* level : std::initializer_list<const Level*>{&starter, &start_level, &end_level}) {
        SCOPED_TRACE(::testing::Message() << "stage fraction " << level->stage_fraction);
        const auto identities = systems::operatorStageTimeIdentities(*level, 64.0);
        EXPECT_TRUE(identities.finite_times && identities.positive_step && identities.stage_fraction &&
                    identities.shape && identities.end_time && identities.state_time && identities.rate_time &&
                    identities.rate_stencil_time && identities.samples);
        EXPECT_EQ(systems::ownStageSampleIndex(*level),
                  std::optional<std::size_t>{level == &start_level ? 0u : 1u});
    }
    // Without its samples the start level is refused: its stage fraction is outside (0, 1], it is not the end and
    // its state time is not the end time.
    auto bare = start_level;
    bare.evaluation_samples.clear();
    const auto bare_identities = systems::operatorStageTimeIdentities(bare, 64.0);
    EXPECT_FALSE(bare_identities.stage_fraction);
    EXPECT_FALSE(bare_identities.shape);
    EXPECT_FALSE(bare_identities.state_time);
    EXPECT_TRUE(bare_identities.samples);
}

// The state at the stage is the expression (1 - theta) u_start + theta u_end,
// bit for bit, with 1 - theta rounded once.  It is not the identity at
// theta = 1: an end entry of -0 over a start entry with a clear sign bit gives
// +0, and a non-finite start entry gives NaN.
TEST(TimeLevel, StateAtTheStageIsTheBlendExpression)
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<Real> start{0.0, -0.0, 1.0, -1.0, 3.5, inf, nan, -0.0, 2.0, 1.0e300};
    const std::vector<Real> end{-0.0, -0.0, -0.0, -0.0, 0.25, 2.0, 2.0, 0.0, inf, -1.0e300};
    const auto params = ts::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    const auto stage_level = ts::generalizedAlphaTimeLevel({}, "", params, 1, 1u, 0u, 0.0, 0.1, 0.1, 0.0, 0.0);
    const auto endpoint_level = ts::endpointTimeLevel({}, "", 1, 1u, 0u, 0.0, 0.1, 0.1);
    auto shifted_level = endpoint_level;
    shifted_level.stage_fraction = 0.5;
    for (const Level* level : std::initializer_list<const Level*>{&endpoint_level, &stage_level, &shifted_level}) {
        const Real theta = level->stage_fraction;
        SCOPED_TRACE(::testing::Message() << "theta = " << theta);
        std::vector<Real> out(start.size(), Real{7.0});
        ts::operatorStageStateAtStage(*level, start, end, out);
        for (std::size_t i = 0; i < start.size(); ++i) {
            const Real expression = (Real{1.0} - theta) * start[i] + theta * end[i];
            EXPECT_EQ(bits(out[i]), bits(expression)) << "entry " << i;
        }
    }
    // The explicit signed-zero and non-finite rows at theta = 1.
    std::vector<Real> out(start.size());
    ts::operatorStageStateAtStage(endpoint_level, start, end, out);
    EXPECT_EQ(bits(out[0]), bits(0.0));   // +0 over -0 gives +0, not the end's -0
    EXPECT_EQ(bits(out[1]), bits(-0.0));  // -0 over -0 keeps -0
    EXPECT_EQ(bits(out[2]), bits(0.0));   // 1 over -0 gives +0
    EXPECT_EQ(bits(out[3]), bits(-0.0));  // -1 over -0 gives -0
    EXPECT_EQ(out[4], 0.25);
    EXPECT_TRUE(std::isnan(out[5]));      // 0 * inf
    EXPECT_TRUE(std::isnan(out[6]));
    EXPECT_NE(bits(out[0]), bits(end[0]));
    // The kernel's own checks: equal sizes and a finite weight.
    std::vector<Real> short_out(start.size() - 1);
    EXPECT_THROW(ts::operatorStageStateAtStage(endpoint_level, start, end, short_out),
                 svmp::FE::InvalidArgumentException);
    auto nan_level = endpoint_level;
    nan_level.stage_fraction = nan;
    EXPECT_THROW(ts::operatorStageStateAtStage(nan_level, start, end, out), svmp::FE::InvalidArgumentException);
}

// The stage path is decided from the row the integrator wrote on the level: a row that requires exact capture
// carries a transported quantity linearly from its start value to its stage value, also when the stage is the end;
// every other row holds the stage value.  The elapsed time is the one product dt * stage_fraction, and the stage
// weight is half of it on a linear path and all of it for a held value, bit for bit.
TEST(TimeLevel, StagePathFollowsTheIssuedRow)
{
    using ts::StagePathKind;
    const auto expect_path = [](const Level& level, StagePathKind kind) {
        const auto path = ts::operatorStagePath(level);
        EXPECT_EQ(path.kind, kind);
        const Real elapsed = level.dt * level.stage_fraction;
        EXPECT_EQ(bits(path.elapsed), bits(elapsed));
        EXPECT_EQ(bits(path.stage_weight), bits(kind == StagePathKind::LinearFromStart ? elapsed / 2 : elapsed));
        return path;
    };
    const std::vector<ts_test::IssuedAttempt> attempts{
        {.step = 1u, .attempt = 0u, .start = fromBits(kOne), .end = fromBits(kT11), .dt = fromBits(kTenth)},
        {.step = 3u, .attempt = 2u, .start = fromBits(kT12), .end = fromBits(kT125), .dt = fromBits(kRemainder)},
        {.step = 1u, .attempt = 1u, .start = fromBits(kT02), .end = fromBits(kT09), .dt = fromBits(kT07)},
    };
    // Every row, through the level body its integrator issues.
    int linear_rows = 0;
    for (const auto scheme : ts_test::kSchemeKinds) {
        const auto row = ts_test::issuedRow(scheme);
        SCOPED_TRACE(std::string(row.record_name));
        const auto kind =
            row.capabilities.exact_capture_required ? StagePathKind::LinearFromStart : StagePathKind::StageValue;
        linear_rows += kind == StagePathKind::LinearFromStart ? 1 : 0;
        for (const auto& attempt : attempts) {
            if (row.capabilities.exact_capture_required) {
                for (const double rho_inf : {0.5, 0.0}) {
                    expect_path(ts_test::issuedParameterLevel(rho_inf, attempt), kind);
                }
            } else {
                const auto path = expect_path(ts_test::issuedEndpointLevel(scheme, attempt), kind);
                EXPECT_EQ(bits(path.elapsed), bits(attempt.dt));  // an endpoint body's stage is its end
            }
        }
    }
    EXPECT_GT(linear_rows, 0);

    // The bits on intervals of the F0.3 clock: with the stage fraction 2/3 of rho_inf = 0.5, and at alpha_f = 1,
    // where the stage is the end and the path is still linear; an endpoint level holds its value.
    const Level level = ts_test::issuedParameterLevel(0.5, attempts[0]);
    ASSERT_EQ(bits(level.stage_fraction), 0x3fe5555555555555u);
    auto path = expect_path(level, StagePathKind::LinearFromStart);
    EXPECT_EQ(bits(path.elapsed), 0x3fb1111111111111u);
    EXPECT_EQ(bits(path.stage_weight), 0x3fa1111111111111u);
    path = expect_path(ts_test::issuedParameterLevel(0.5, attempts[1]), StagePathKind::LinearFromStart);
    EXPECT_EQ(bits(path.elapsed), 0x3fa1111111111100u);
    EXPECT_EQ(bits(path.stage_weight), 0x3f91111111111100u);
    path = expect_path(ts_test::issuedParameterLevel(0.0, attempts[2]), StagePathKind::LinearFromStart);
    EXPECT_EQ(bits(path.elapsed), kT07);
    EXPECT_EQ(bits(path.stage_weight), 0x3fd6666666666666u);
    path = expect_path(ts_test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler, attempts[0]),
                       StagePathKind::StageValue);
    EXPECT_EQ(bits(path.elapsed), kTenth);
    EXPECT_EQ(bits(path.stage_weight), kTenth);

    // The level of the theta step that starts a BDF2 run carries evaluation samples; its path is decided from its
    // row, which certifies no observation, so no participant that reads the path is handed it.  The path reads no
    // sample: the stage value held over the step.
    auto starter = ts_test::issuedEndpointLevel(ts::SchemeKind::BDF2, attempts[0]);
    starter.evaluation_samples =
        ts::stepIntegrationSource(schemeOptions(ts::SchemeKind::BDF2)).samples(starter, 0);
    ASSERT_EQ(starter.evaluation_samples.size(), 2u);
    ASSERT_FALSE(starter.capabilities.observation_available);
    path = expect_path(starter, StagePathKind::StageValue);
    EXPECT_EQ(bits(path.elapsed), kTenth);

    // The row decides, not the body: an endpoint body under a row that requires exact capture is linear, and a
    // parameter body under a row that does not is held.
    const Capabilities capture{.observation_available = true, .exact_capture_required = true};
    path = expect_path(ts::endpointTimeLevel(capture, "X", 1, 1u, 0u, 1.0, 1.1, 0.1), StagePathKind::LinearFromStart);
    EXPECT_EQ(bits(path.stage_weight), bits(0.1 / 2));
    const auto params = ts::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    expect_path(ts::generalizedAlphaTimeLevel({.observation_available = true}, "X", params, 1, 1u, 0u, 1.0, 1.1, 0.1,
                                              1.0, 1.0),
                StagePathKind::StageValue);
}

// The carried-rate rule is the parameter function of the selected step: the
// previous step when the rate continues, the step itself when it starts anew.
TEST(TimeLevel, CarriedRateRuleSelectsTheStep)
{
    for (const double rho_inf : {0.5, 0.0, 1.0}) {
        for (const auto& [previous, step] : {std::pair{0.1, 0.1}, std::pair{0.1, fromBits(kRemainder)},
                                             std::pair{0.05, 0.2}}) {
            SCOPED_TRACE(::testing::Message() << rho_inf << ", " << previous << " -> " << step);
            EXPECT_EQ(ts::utils::generalizedAlphaFirstOrderForAttempt(rho_inf, true, previous, step),
                      ts::utils::generalizedAlphaFirstOrderForStep(rho_inf, previous, step));
            EXPECT_EQ(ts::utils::generalizedAlphaFirstOrderForAttempt(rho_inf, false, previous, step),
                      ts::utils::generalizedAlphaFirstOrderForStep(rho_inf, step, step));
        }
    }
    // A run that carries its rate from the first step: the step functions use
    // a continuing rate from step 1 on, as before.
    const auto options = schemeOptions(ts::SchemeKind::GeneralizedAlpha, 0.5);
    const auto map_words = [](const svmp::FE::systems::StageEndpointMap& map) {
        return std::array<std::uint64_t, 5>{bits(map.stage_scale), bits(map.previous_scale), bits(map.stage_lag),
                                            bits(map.increment_scale), bits(map.previous_rate_scale)};
    };
    for (const auto& [step_index, rate_step] : {std::pair{1, 0.1}, std::pair{0, 0.05}}) {
        const auto p = ts::utils::generalizedAlphaFirstOrderForStep(0.5, rate_step, 0.05);
        EXPECT_EQ(map_words(ts::stepIntegrationForStep(options, step_index, 0.05, 0.1).stage_map),
                  map_words(ts::generalizedAlphaStageEndpointMap(p.alpha_f, p.gamma, 0.05)));
    }

    // The stage coordinate time: the end itself at coordinate one.
    ASSERT_NE(bits(fromBits(kT02) + fromBits(kT07)), kT09);
    EXPECT_EQ(bits(ts::utils::stageCoordinateTime(1.0, fromBits(kT02), fromBits(kT07), fromBits(kT09))), kT09);
    EXPECT_EQ(bits(ts::utils::stageCoordinateTime(0.5, fromBits(kT02), fromBits(kT07), fromBits(kT09))),
              bits(fromBits(kT02) + 0.5 * fromBits(kT07)));
}

// Parameter agreement reports each part: the family, the stage fraction
// against the alpha_f entry and the dt entry against the step.  A level
// without parameters agrees in every part; a list with other names or another
// length agrees in none.
TEST(TimeLevel, ParameterAgreementReportsEachPart)
{
    const auto options = schemeOptions(ts::SchemeKind::GeneralizedAlpha, 0.5);
    const auto capabilities = ts::operatorStageCapabilities(options, 1);
    const auto name = ts::operatorStageRecordName(options);
    const double dt = fromBits(kRemainder);
    const auto params = ts::utils::generalizedAlphaFirstOrderForStep(0.5, 0.1, dt);
    const auto level = ts::generalizedAlphaTimeLevel(capabilities, name, params, 1, 3u, 0u, fromBits(kT12),
                                                     fromBits(kT125), dt, 0.0, 0.0);
    using Agreement = ts::TimeLevelParameterAgreement;
    const auto parts = [](const Agreement& a) { return std::array<bool, 3>{a.family, a.stage_fraction, a.step}; };
    EXPECT_EQ(parts(ts::timeLevelParametersAgree(level, dt)), (std::array<bool, 3>{true, true, true}));
    EXPECT_TRUE(ts::timeLevelParametersAgree(level, dt).all());
    {
        SCOPED_TRACE("alpha_f = 1, equal steps");
        const auto zero = ts::utils::generalizedAlphaFirstOrderFromRhoInf(0.0);
        EXPECT_TRUE(ts::timeLevelParametersAgree(
                        ts::generalizedAlphaTimeLevel(capabilities, name, zero, 1, 1u, 0u, 1.0, 1.1, 0.1, 1.1, 1.15),
                        0.1)
                        .all());
    }
    auto off_stage = level;
    off_stage.stage_fraction += 1.0e-3;
    EXPECT_EQ(parts(ts::timeLevelParametersAgree(off_stage, dt)), (std::array<bool, 3>{true, false, true}));
    EXPECT_EQ(parts(ts::timeLevelParametersAgree(level, dt * 1.01)), (std::array<bool, 3>{true, true, false}));
    auto out_of_family = level;
    out_of_family.integrator_parameters[2].second += 0.125;  // gamma
    EXPECT_EQ(parts(ts::timeLevelParametersAgree(out_of_family, dt)), (std::array<bool, 3>{false, true, true}));
    auto other_names = level;
    other_names.integrator_parameters[0].first = "x";
    EXPECT_EQ(parts(ts::timeLevelParametersAgree(other_names, dt)), (std::array<bool, 3>{false, false, false}));
    auto other_order = level;
    std::swap(other_order.integrator_parameters[0], other_order.integrator_parameters[1]);
    EXPECT_EQ(parts(ts::timeLevelParametersAgree(other_order, dt)), (std::array<bool, 3>{false, false, false}));
    auto shorter = level;
    shorter.integrator_parameters.pop_back();
    EXPECT_EQ(parts(ts::timeLevelParametersAgree(shorter, dt)), (std::array<bool, 3>{false, false, false}));
    auto longer = level;
    longer.integrator_parameters.emplace_back("dt", dt);
    EXPECT_EQ(parts(ts::timeLevelParametersAgree(longer, dt)), (std::array<bool, 3>{false, false, false}));
    const auto endpoint =
        ts::endpointTimeLevel(ts::operatorStageCapabilities(schemeOptions(ts::SchemeKind::BackwardEuler), 1),
                              "BackwardEuler", 1, 1u, 0u, 1.0, 1.1, 0.1);
    EXPECT_EQ(parts(ts::timeLevelParametersAgree(endpoint, 123.0)), (std::array<bool, 3>{true, true, true}));
    // Agreement within 512 epsilons of scale, not beyond.
    const double eps = std::numeric_limits<double>::epsilon();
    EXPECT_TRUE(ts::timeLevelParametersAgree(level, dt * (1.0 + 500.0 * eps)).step);
    EXPECT_FALSE(ts::timeLevelParametersAgree(level, dt + 600.0 * eps).step);
}

// The rate-update interval: dt times the issued gamma entry (dt, then times
// gamma) for a level with parameters; dt for a level eligible for endpoint
// work; NaN for every other level and for parameters that are not the
// entries the parameter body issues.
TEST(TimeLevel, RateUpdateIntervalIsTheStepTimesTheIssuedGamma)
{
    const double dt = fromBits(kRemainder);
    const auto params = ts::utils::generalizedAlphaFirstOrderForStep(0.5, 0.1, dt);
    const ts_test::IssuedAttempt attempt{.step = 3u, .attempt = 0u, .start = fromBits(kT12), .end = fromBits(kT125),
                                         .dt = dt};
    double gamma_dt = dt;
    gamma_dt *= params.gamma;
    const auto level = ts_test::issuedParameterLevel(params, attempt);
    EXPECT_EQ(bits(ts::timeLevelRateUpdateInterval(level)), bits(gamma_dt));
    EXPECT_NE(bits(ts::timeLevelRateUpdateInterval(level)), bits(level.rate_stencil_time));
    for (const auto scheme : ts_test::kSchemeKinds) {
        SCOPED_TRACE(static_cast<int>(scheme));
        const double interval = ts::timeLevelRateUpdateInterval(ts_test::issuedEndpointLevel(scheme, attempt));
        if (scheme == ts::SchemeKind::BackwardEuler) {
            EXPECT_EQ(bits(interval), bits(dt));
        } else {
            EXPECT_TRUE(std::isnan(interval));
        }
    }
    auto other_names = level;
    other_names.integrator_parameters[2].first = "x";
    EXPECT_TRUE(std::isnan(ts::timeLevelRateUpdateInterval(other_names)));
    auto other_order = level;
    std::swap(other_order.integrator_parameters[1], other_order.integrator_parameters[2]);
    EXPECT_TRUE(std::isnan(ts::timeLevelRateUpdateInterval(other_order)));
    auto shorter = level;
    shorter.integrator_parameters.pop_back();
    EXPECT_TRUE(std::isnan(ts::timeLevelRateUpdateInterval(shorter)));
}

// Membership: a captured level belongs to the current attempt when its step,
// attempt, start, dt and end agree with the attempt interval of the history.
TEST(TimeLevel, MembershipChecksTheAttemptInterval)
{
    const auto history = historyAt(fromBits(kT12), 2, fromBits(kRemainder), fromBits(kT125));
    const auto options = schemeOptions(ts::SchemeKind::GeneralizedAlpha, 0.5);
    const auto params = ts::utils::generalizedAlphaFirstOrderForStep(0.5, 0.1, fromBits(kRemainder));
    const auto level = ts::generalizedAlphaTimeLevel(
        ts::operatorStageCapabilities(options, 1), ts::operatorStageRecordName(options), params, 1, 3u, 1u,
        fromBits(kT12), fromBits(kT125), fromBits(kRemainder), 1.23, 1.24);
    EXPECT_TRUE(ts::timeLevelBelongsToAttempt(level, history, 1));
    EXPECT_FALSE(ts::timeLevelBelongsToAttempt(level, history, 0));
    auto other_step = level;
    other_step.prospective_accepted_step = 2u;
    EXPECT_FALSE(ts::timeLevelBelongsToAttempt(other_step, history, 1));
    for (const auto member : {&Level::step_start_time, &Level::dt, &Level::step_end_time}) {
        auto stale = level;
        stale.*member += 1.0e-3;
        EXPECT_FALSE(ts::timeLevelBelongsToAttempt(stale, history, 1));
        auto rounded = level;
        rounded.*member += 100.0 * std::numeric_limits<double>::epsilon() * std::abs(level.*member);
        EXPECT_TRUE(ts::timeLevelBelongsToAttempt(rounded, history, 1));
    }
    auto non_finite = level;
    non_finite.step_end_time = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(ts::timeLevelBelongsToAttempt(non_finite, history, 1));
}

// The observed end of an attempt.  The row part reads exactly two answers, an
// observation and the end as the stage, on each of the sixteen rows; on the
// rows the integrators issue, at any temporal order, it holds exactly where
// endpoint work does, so a gate that reads it in place of endpoint work admits
// the same integrators today.  The level part is the row part on the level's
// row and the end level's own terms: each term refuses on its own, the start
// time, the rate time, the fractions and the order member are not read, and
// +0 and -0 agree.  Endpoint work is the level part and one more answer, on
// every row of every level below.
TEST(TimeLevel, ObservedEndLevelIsTheObservedEndpointOfAFinitePositiveStep)
{
    std::vector<Capabilities> every_row;
    for (unsigned answers = 0u; answers < 16u; ++answers) {
        every_row.push_back({.observation_available = (answers & 1u) != 0u,
                             .endpoint_stage = (answers & 2u) != 0u,
                             .exact_capture_required = (answers & 4u) != 0u,
                             .endpoint_work_eligible = (answers & 8u) != 0u});
    }
    for (std::size_t answers = 0u; answers < every_row.size(); ++answers) {
        const auto& row = every_row[answers];
        EXPECT_EQ(ts::capabilitiesObserveAttemptEnd(row), row.observation_available && row.endpoint_stage)
            << answers;
    }
    for (const auto scheme : ts_test::kSchemeKinds) {
        SCOPED_TRACE(static_cast<int>(scheme));
        for (const int temporal_order : {1, 0, 2}) {
            const auto row = ts_test::issuedRow(scheme, temporal_order).capabilities;
            EXPECT_EQ(ts::capabilitiesObserveAttemptEnd(row), row.endpoint_work_eligible) << temporal_order;
            EXPECT_EQ(ts::capabilitiesObserveAttemptEnd(row),
                      scheme == ts::SchemeKind::BackwardEuler && temporal_order == 1)
                << temporal_order;
        }
        EXPECT_EQ(ts::timeLevelObservesAttemptEnd(ts_test::issuedEndpointLevel(scheme)),
                  scheme == ts::SchemeKind::BackwardEuler);
    }
    for (const double rho_inf : {1.0, 0.5, 0.0}) {
        EXPECT_FALSE(ts::timeLevelObservesAttemptEnd(ts_test::issuedParameterLevel(rho_inf))) << rho_inf;
    }

    const auto end_level = ts_test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler);
    struct Change {
        const char* name;
        void (*edit)(Level&);
        bool observes;          ///< the level part on the changed level
        bool level_terms_hold;  ///< the end level's own terms on the changed level
    };
    const std::vector<Change> changes{
        {"the issued end level", [](Level&) {}, true, true},
        {"no endpoint work", [](Level& l) { l.capabilities.endpoint_work_eligible = false; }, true, true},
        {"no observation", [](Level& l) { l.capabilities.observation_available = false; }, false, true},
        {"the stage is not the end", [](Level& l) { l.capabilities.endpoint_stage = false; }, false, true},
        // A level of a system of another temporal order carries the row its integrator answers for that order.
        {"temporal order zero",
         [](Level& l) {
             l.temporal_order = 0;
             l.capabilities = ts_test::issuedRow(ts::SchemeKind::BackwardEuler, 0).capabilities;
         },
         false, true},
        {"temporal order two",
         [](Level& l) {
             l.temporal_order = 2;
             l.capabilities = ts_test::issuedRow(ts::SchemeKind::BackwardEuler, 2).capabilities;
         },
         false, true},
        {"integrator parameters", [](Level& l) { l.integrator_parameters.emplace_back("dt", l.dt); }, false, false},
        {"a zero step", [](Level& l) { l.dt = 0.0; }, false, false},
        {"a negative step", [](Level& l) { l.dt = -0.1; }, false, false},
        {"an infinite step", [](Level& l) { l.dt = std::numeric_limits<double>::infinity(); }, false, false},
        {"a NaN step", [](Level& l) { l.dt = std::numeric_limits<double>::quiet_NaN(); }, false, false},
        {"an infinite state time at an infinite end",
         [](Level& l) { l.state_time = l.step_end_time = std::numeric_limits<double>::infinity(); }, false, false},
        {"a NaN state time at a NaN end",
         [](Level& l) { l.state_time = l.step_end_time = std::numeric_limits<double>::quiet_NaN(); }, false, false},
        {"a state time one ulp before the end",
         [](Level& l) { l.state_time = std::nextafter(l.step_end_time, 0.0); }, false, false},
        {"NaN start, rate time, fractions and stencil time",
         [](Level& l) {
             const double nan = std::numeric_limits<double>::quiet_NaN();
             l.step_start_time = nan;
             l.rate_time = nan;
             l.stage_fraction = nan;
             l.rate_fraction = nan;
             l.rate_stencil_time = nan;
         },
         true, true},
        {"a +0 state time at a -0 end",
         [](Level& l) {
             l.state_time = 0.0;
             l.step_end_time = -0.0;
         },
         true, true},
        {"a -0 state time at a +0 end",
         [](Level& l) {
             l.state_time = -0.0;
             l.step_end_time = 0.0;
         },
         true, true},
    };
    for (const auto& change : changes) {
        SCOPED_TRACE(change.name);
        auto level = end_level;
        change.edit(level);
        EXPECT_EQ(ts::timeLevelObservesAttemptEnd(level), change.observes);
        for (std::size_t answers = 0u; answers < every_row.size(); ++answers) {
            const auto& row = every_row[answers];
            level.capabilities = row;
            EXPECT_EQ(ts::timeLevelObservesAttemptEnd(level),
                      ts::capabilitiesObserveAttemptEnd(row) && change.level_terms_hold)
                << answers;
        }
    }
}

// The source of a run's integrator issues the energy law of the attempt the
// history holds: for the history of a run that carries its rate from the first
// step, energyLawForStep of the run's options at the history's step, step and
// previous step where that records one, std::nullopt exactly where it refuses,
// never a throw; a default source issues none.
TEST(StepIntegrationSource, EnergyLawIsTheLawOfTheStepWhereOneIsRecorded)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeSteppingUtils tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    auto factory = ts_test::createTestFactory();
    ASSERT_NE(factory.get(), nullptr);
    const auto same = [](const ts::DiscreteEnergyLaw& a, const ts::DiscreteEnergyLaw& b) {
        const auto same_combination = [](const ts::EnergyLevelCombination& x, const ts::EnergyLevelCombination& y) {
            return std::equal(x.begin(), x.end(), y.begin(), y.end(), [](const auto& p, const auto& q) {
                return p.level.kind == q.level.kind && p.level.lag == q.level.lag &&
                       bits(p.coefficient) == bits(q.coefficient);
            });
        };
        const auto same_squares = [&](const auto& x, const auto& y) {
            return std::equal(x.begin(), x.end(), y.begin(), y.end(), [&](const auto& p, const auto& q) {
                return bits(p.weight) == bits(q.weight) && same_combination(p.combination, q.combination);
            });
        };
        return a.name == b.name && bits(a.step) == bits(b.step) &&
               std::equal(a.pairing.begin(), a.pairing.end(), b.pairing.begin(), b.pairing.end(),
                          [&](const auto& p, const auto& q) {
                              return bits(p.weight) == bits(q.weight) && same_combination(p.rate, q.rate) &&
                                     same_combination(p.state, q.state) &&
                                     bits(p.time_fraction) == bits(q.time_fraction);
                          }) &&
               same_squares(a.energy, b.energy) && same_squares(a.remainder, b.remainder);
    };
    std::size_t issued = 0u;
    std::size_t refused = 0u;
    for (const auto scheme : ts_test::kSchemeKinds) {
        for (const int step : {0, 1, 2}) {
            for (const double ratio : {1.0, 0.5, 2.0}) {
                const double dt = 0.1;
                ts::TimeHistory history = rateHistoryAt(*factory, 1.0, step, dt, 1.0 + dt);
                history.setPrevDt(ratio * dt);
                const auto options = ts_test::schemeOptions(scheme, 0.5);
                const auto source = ts::stepIntegrationSource(options);
                std::optional<ts::DiscreteEnergyLaw> law;
                EXPECT_NO_THROW(law = source.energyLaw(history).law) << static_cast<int>(scheme);
                try {
                    const auto expected = ts::energyLawForStep(options, step, dt, ratio * dt);
                    ASSERT_TRUE(law.has_value()) << static_cast<int>(scheme) << " " << step << " " << ratio;
                    EXPECT_TRUE(same(*law, expected)) << static_cast<int>(scheme) << " " << step << " " << ratio;
                    ++issued;
                } catch (const svmp::FE::FEException&) {
                    EXPECT_FALSE(law.has_value()) << static_cast<int>(scheme) << " " << step << " " << ratio;
                    ++refused;
                }
            }
        }
    }
    EXPECT_GT(issued, 0u);
    EXPECT_GT(refused, 0u);
    ts::TimeHistory zero_step = historyAt(1.0, 0, 0.0, 1.0);
    EXPECT_FALSE(ts::stepIntegrationSource(ts_test::schemeOptions(ts::SchemeKind::BackwardEuler))
                     .energyLaw(zero_step)
                     .law.has_value());
    EXPECT_FALSE(ts::StepIntegrationSource{}.energyLaw(historyAt(1.0, 1, 0.1, 1.1)).law.has_value());
    // A source that issues no evaluation samples still issues its energy law, so it is not the default source.
    EXPECT_FALSE(ts::stepIntegrationSource(ts_test::schemeOptions(ts::SchemeKind::BackwardEuler)) ==
                 ts::StepIntegrationSource{});
}

// The issued energy law states why it is absent: InvalidStep for a step that is
// not finite and positive (under every scheme, as energyLawForStep refuses it
// first), NotIssued for a scheme that issues none (DG0 and every scheme without
// a recorded law), StepChange for a step-length change at which the scheme's law
// does not hold (a carried-rate step after a step of another length, a BDF2 step
// longer than its predecessor).  Where a law is issued it is energyLawForStep's,
// bit for bit, and energyLawForStep throws exactly at the absences:
// NotImplementedException for NotIssued, InvalidArgumentException otherwise.
TEST(DiscreteEnergyLaw, TheIssuedLawStatesWhyItIsAbsent)
{
    using Absence = ts::EnergyLawAbsence;
    const auto words = [](const ts::DiscreteEnergyLaw& law) {
        std::vector<std::uint64_t> out{bits(law.step)};
        const auto add = [&](const ts::EnergyLevelCombination& combination) {
            for (const auto& term : combination) {
                out.push_back(static_cast<std::uint64_t>(term.level.kind));
                out.push_back(static_cast<std::uint64_t>(term.level.lag));
                out.push_back(bits(term.coefficient));
            }
        };
        for (const auto& term : law.pairing) {
            out.push_back(bits(term.weight));
            out.push_back(bits(term.time_fraction));
            add(term.rate);
            add(term.state);
        }
        for (const auto* squares : {&law.energy, &law.remainder}) {
            for (const auto& term : *squares) {
                out.push_back(bits(term.weight));
                add(term.combination);
            }
        }
        return out;
    };
    std::size_t step_changes = 0u;
    for (const auto scheme : ts_test::kSchemeKinds) {
        const auto options = ts_test::schemeOptions(scheme, 0.5);
        for (const int step : {0, 1, 2}) {
            for (const double ratio : {1.0, 0.5, 2.0}) {
                SCOPED_TRACE(::testing::Message() << static_cast<int>(scheme) << " step " << step << " ratio " << ratio);
                const double dt = 0.1;
                const auto issued = ts::issuedEnergyLaw(options, step, dt, ratio * dt);
                EXPECT_EQ(issued.law.has_value(), issued.absence == Absence::None);
                try {
                    const auto expected = ts::energyLawForStep(options, step, dt, ratio * dt);
                    ASSERT_TRUE(issued.law.has_value());
                    EXPECT_EQ(issued.law->name, expected.name);
                    EXPECT_EQ(words(*issued.law), words(expected));
                } catch (const svmp::FE::NotImplementedException&) {
                    EXPECT_EQ(issued.absence, Absence::NotIssued);
                } catch (const svmp::FE::InvalidArgumentException&) {
                    EXPECT_EQ(issued.absence, Absence::StepChange);
                    ++step_changes;
                }
            }
        }
        for (const double invalid : {0.0, -0.1, std::numeric_limits<double>::quiet_NaN(),
                                     std::numeric_limits<double>::infinity()}) {
            SCOPED_TRACE(::testing::Message() << static_cast<int>(scheme) << " step " << invalid);
            const auto issued = ts::issuedEnergyLaw(options, 1, invalid, 0.1);
            EXPECT_EQ(issued.absence, Absence::InvalidStep);
            EXPECT_FALSE(issued.law.has_value());
            EXPECT_THROW((void)ts::energyLawForStep(options, 1, invalid, 0.1), svmp::FE::InvalidArgumentException);
        }
    }
    EXPECT_GT(step_changes, 0u);
    // The named cases.
    const auto absence = [](ts::SchemeKind scheme, int step, double previous) {
        return ts::issuedEnergyLaw(ts_test::schemeOptions(scheme, 0.5), step, 0.1, previous).absence;
    };
    EXPECT_EQ(absence(ts::SchemeKind::DG0, 1, 0.1), Absence::NotIssued);
    EXPECT_EQ(absence(ts::SchemeKind::ThetaMethod, 1, 0.1), Absence::NotIssued);
    EXPECT_EQ(absence(ts::SchemeKind::GeneralizedAlpha, 1, 0.05), Absence::StepChange);
    EXPECT_EQ(absence(ts::SchemeKind::GeneralizedAlpha, 1, 0.2), Absence::StepChange);
    EXPECT_EQ(absence(ts::SchemeKind::GeneralizedAlpha, 0, 0.05), Absence::None);
    EXPECT_EQ(absence(ts::SchemeKind::BDF2, 1, 0.05), Absence::StepChange);
    EXPECT_EQ(absence(ts::SchemeKind::BDF2, 1, 0.2), Absence::None);
    EXPECT_EQ(absence(ts::SchemeKind::BDF2, 0, 0.05), Absence::None);
    EXPECT_EQ(absence(ts::SchemeKind::BackwardEuler, 1, 0.05), Absence::None);
}

// The history form builds the law with the carried-rate rule of the attempt's
// time level (nextAttemptTimeLevel): a history without a rate state starts a new
// rate at step 1 after a step of another length, so the law is the constant-step
// law whose stage fraction and end rate weight are the level's stage and rate
// fractions, bit for bit; the same history with a rate state carries it, so the
// level's parameters move and the law is absent (a step change).
TEST(DiscreteEnergyLaw, TheHistoryLawFollowsTheCarriedRateRuleOfTheLevel)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeSteppingUtils tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    auto factory = ts_test::createTestFactory();
    ASSERT_NE(factory.get(), nullptr);
    const auto options = ts_test::schemeOptions(ts::SchemeKind::GeneralizedAlpha, 0.5);
    for (const bool with_rate : {false, true}) {
        SCOPED_TRACE(with_rate);
        ts::TimeHistory history =
            with_rate ? rateHistoryAt(*factory, 1.0, 1, 0.1, 1.1) : historyAt(1.0, 1, 0.1, 1.1);
        history.setPrevDt(0.05);
        const auto issued = ts::issuedEnergyLaw(options, history);
        const auto level = ts::nextAttemptTimeLevel(options, 1, history, 0.1, 1.1, 0u);
        if (with_rate) {
            EXPECT_EQ(issued.absence, ts::EnergyLawAbsence::StepChange);
            EXPECT_FALSE(issued.law.has_value());
            EXPECT_NE(bits(level.rate_fraction),
                      bits(Real(ts::utils::generalizedAlphaFirstOrderFromRhoInf(0.5).alpha_m)));
            continue;
        }
        ASSERT_EQ(issued.absence, ts::EnergyLawAbsence::None);
        ASSERT_TRUE(issued.law.has_value());
        ASSERT_EQ(issued.law->pairing.size(), 1u);
        const auto& term = issued.law->pairing.front();
        EXPECT_EQ(bits(term.time_fraction), bits(level.stage_fraction));
        const auto end_rate = std::find_if(term.rate.begin(), term.rate.end(), [](const ts::EnergyLevelTerm& t) {
            return t.level.kind == ts::EnergyLevelKind::Rate && t.level.lag == 0;
        });
        ASSERT_NE(end_rate, term.rate.end());
        EXPECT_EQ(bits(end_rate->coefficient), bits(level.rate_fraction));
    }
}

// The source of a run's integrator also issues the attempt's integrator and
// stage map: stepIntegrationForStep of the run's options at the history's
// step, step and previous step (the same integrator type, name and map
// words), and its refusal where that refuses; a default source refuses.
TEST(StepIntegrationSource, IntegrationIsTheStepIntegrationOfTheAttempt)
{
    const auto map_words = [](const svmp::FE::systems::StageEndpointMap& map) {
        return std::array<std::uint64_t, 8>{bits(map.predictor_rate_scale), map.transforms_stage ? 1u : 0u,
                                            bits(map.stage_scale),          bits(map.previous_scale),
                                            bits(map.stage_lag),            map.updates_rate ? 1u : 0u,
                                            bits(map.increment_scale),      bits(map.previous_rate_scale)};
    };
    std::size_t issued = 0u;
    std::size_t refused = 0u;
    for (const auto scheme : ts_test::kSchemeKinds) {
        for (const int step : {0, 1, 2}) {
            const double dt = 0.1;
            ts::TimeHistory history = historyAt(1.0, step, dt, 1.0 + dt);
            history.setPrevDt(0.5 * dt);
            const auto options = ts_test::schemeOptions(scheme, 0.5);
            const auto source = ts::stepIntegrationSource(options);
            SCOPED_TRACE(::testing::Message() << static_cast<int>(scheme) << " step " << step);
            std::optional<ts::StepIntegration> expected;
            try {
                expected = ts::stepIntegrationForStep(options, step, dt, 0.5 * dt);
            } catch (const svmp::FE::FEException&) {
                EXPECT_THROW((void)source.integration(history), svmp::FE::FEException);
                ++refused;
                continue;
            }
            const auto integration = source.integration(history);
            ASSERT_NE(integration.integrator, nullptr);
            const auto& got = *integration.integrator;
            const auto& want = *expected->integrator;
            EXPECT_EQ(typeid(got), typeid(want));
            EXPECT_EQ(got.name(), want.name());
            EXPECT_EQ(map_words(integration.stage_map), map_words(expected->stage_map));
            ++issued;
        }
    }
    EXPECT_GT(issued, 0u);
    EXPECT_GT(refused, 0u);
    EXPECT_THROW((void)ts::StepIntegrationSource{}.integration(historyAt(1.0, 1, 0.1, 1.1)),
                 svmp::FE::InvalidArgumentException);
}

// The law replaces the capability bit: energyLawSampledAtObservedEnd holds
// for backward Euler's law of the level's step at its observed end, and
// answers every case of the table of the endpoint-work level predicate it
// replaced, with the bit itself no longer read.
TEST(TimeLevel, TheEnergyLawSampledAtTheObservedEndAnswersTheEndpointWorkTable)
{
    const auto lawOf = [](ts::SchemeKind scheme, double step, double rho_inf = 1.0) {
        return ts::energyLawForStep(ts_test::schemeOptions(scheme, rho_inf), 1, step, step);
    };
    const auto backward_euler = lawOf(ts::SchemeKind::BackwardEuler, 0.1);
    for (const auto scheme : ts_test::kSchemeKinds) {
        const auto level = ts_test::issuedEndpointLevel(scheme);
        EXPECT_EQ(ts::energyLawSampledAtObservedEnd(backward_euler, level), scheme == ts::SchemeKind::BackwardEuler)
            << static_cast<int>(scheme);
        const auto own = ts::stepIntegrationSource(ts_test::schemeOptions(scheme))
                             .energyLaw(historyAt(1.0, 0, level.dt, level.step_end_time))
                             .law;
        if (own.has_value()) {
            EXPECT_EQ(ts::energyLawSampledAtObservedEnd(*own, level), scheme == ts::SchemeKind::BackwardEuler)
                << static_cast<int>(scheme);
        }
    }
    for (const double rho_inf : {1.0, 0.5, 0.0}) {
        const auto level = ts_test::issuedParameterLevel(rho_inf);
        EXPECT_FALSE(ts::energyLawSampledAtObservedEnd(backward_euler, level)) << rho_inf;
        EXPECT_FALSE(ts::energyLawSampledAtObservedEnd(lawOf(ts::SchemeKind::GeneralizedAlpha, 0.1, rho_inf), level))
            << rho_inf;
    }

    const auto eligible = ts_test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler);
    ASSERT_TRUE(ts::energyLawSampledAtObservedEnd(backward_euler, eligible));
    const auto sampled = [&](auto change) {
        auto level = eligible;
        change(level);
        return ts::energyLawSampledAtObservedEnd(backward_euler, level);
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(sampled([](Level& l) { l.capabilities.observation_available = false; }));
    EXPECT_FALSE(sampled([](Level& l) { l.capabilities.endpoint_stage = false; }));
    // The capability bit is not read: the law replaces it.
    EXPECT_TRUE(sampled([](Level& l) { l.capabilities.endpoint_work_eligible = false; }));
    // A level of a system of another temporal order carries the row its integrator answers for that order.
    for (const int temporal_order : {0, 2}) {
        EXPECT_FALSE(sampled([&](Level& l) {
            l.temporal_order = temporal_order;
            l.capabilities = ts_test::issuedRow(ts::SchemeKind::BackwardEuler, temporal_order).capabilities;
        })) << temporal_order;
    }
    EXPECT_FALSE(sampled([](Level& l) { l.integrator_parameters.emplace_back("dt", l.dt); }));
    EXPECT_FALSE(sampled([](Level& l) { l.dt = 0.0; }));
    EXPECT_FALSE(sampled([](Level& l) { l.dt = -0.1; }));
    EXPECT_FALSE(sampled([&](Level& l) { l.dt = inf; }));
    EXPECT_FALSE(sampled([&](Level& l) { l.dt = nan; }));
    EXPECT_FALSE(sampled([&](Level& l) { l.state_time = l.step_end_time = inf; }));
    EXPECT_FALSE(sampled([&](Level& l) { l.state_time = l.step_end_time = nan; }));
    EXPECT_FALSE(sampled([](Level& l) { l.state_time = std::nextafter(l.step_end_time, 0.0); }));
    EXPECT_TRUE(sampled([&](Level& l) {
        l.step_start_time = nan;
        l.rate_time = nan;
        l.stage_fraction = nan;
        l.rate_fraction = nan;
        l.rate_stencil_time = nan;
    }));
    EXPECT_TRUE(sampled([](Level& l) {
        l.state_time = 0.0;
        l.step_end_time = -0.0;
    }));
    EXPECT_TRUE(sampled([](Level& l) {
        l.state_time = -0.0;
        l.step_end_time = 0.0;
    }));
    // The law's step one ulp off the level's step.
    auto off = backward_euler;
    off.step = std::nextafter(off.step, 1.0);
    EXPECT_FALSE(ts::energyLawSampledAtObservedEnd(off, eligible));
}

// The energy law and the time level of an attempt agree where the integrator
// issues both: for every scheme, steps 0-2 and step ratios {1, 0.5, 2}, the law
// the run's source issues for the history of a run that carries its rate
// matches the level the integrator issues for that attempt, with the source's
// samples (the observed level of nextAttemptTimeLevel, or the endpoint level of
// a row that certifies an endpoint stage without an observation): backward
// Euler's endpoint law, the generalized-alpha law at its stage, the BDF2
// starter's two samples and BDF2's one-leg law.  Each conjunct refuses its
// mismatch; the capability row is not read.
TEST(TimeLevel, TheEnergyLawMatchesTheLevelTheIntegratorIssues)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "TimeSteppingUtils tests require the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    auto factory = ts_test::createTestFactory();
    ASSERT_NE(factory.get(), nullptr);
    std::size_t matched = 0u;
    std::size_t with_samples = 0u;
    for (const auto scheme : ts_test::kSchemeKinds) {
        const auto options = ts_test::schemeOptions(scheme, 0.5);
        const auto source = ts::stepIntegrationSource(options);
        const auto row = ts::operatorStageCapabilities(options, 1);
        for (const int step : {0, 1, 2}) {
            for (const double ratio : {1.0, 0.5, 2.0}) {
                SCOPED_TRACE(::testing::Message() << static_cast<int>(scheme) << " step " << step << " ratio " << ratio);
                const double dt = 0.1;
                ts::TimeHistory history = rateHistoryAt(*factory, 1.0, step, dt, 1.0 + dt);
                history.setPrevDt(ratio * dt);
                const auto issued = source.energyLaw(history);
                if (!issued.law.has_value() || !(row.observation_available || row.endpoint_stage)) {
                    continue;
                }
                auto level = row.observation_available
                                 ? ts::nextAttemptTimeLevel(options, 1, history, dt, 1.0 + dt, 0u)
                                 : ts::endpointTimeLevel(row, ts::operatorStageRecordName(options), 1, history, 0);
                level.evaluation_samples = source.samples(level, step);
                with_samples += level.evaluation_samples.empty() ? 0u : 1u;
                EXPECT_TRUE(ts::energyLawMatchesTimeLevel(*issued.law, level));
                ++matched;
            }
        }
    }
    EXPECT_GT(matched, 0u);
    EXPECT_GT(with_samples, 0u);

    const auto lawOf = [](ts::SchemeKind scheme, int step, double dt, double rho_inf = 0.5) {
        return ts::energyLawForStep(ts_test::schemeOptions(scheme, rho_inf), step, dt, dt);
    };
    // Backward Euler: its law of the level's step at its endpoint level, and the carried table of its level terms.
    const auto backward_euler = lawOf(ts::SchemeKind::BackwardEuler, 1, 0.1);
    const auto eligible = ts_test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler);
    ASSERT_TRUE(ts::energyLawMatchesTimeLevel(backward_euler, eligible));
    const auto matches = [&](const ts::DiscreteEnergyLaw& law, auto change) {
        auto level = eligible;
        change(level);
        return ts::energyLawMatchesTimeLevel(law, level);
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(matches(backward_euler, [](Level& l) { l.capabilities = {}; }));
    EXPECT_FALSE(matches(backward_euler, [](Level& l) { l.dt = 0.0; }));
    EXPECT_FALSE(matches(backward_euler, [](Level& l) { l.dt = -0.1; }));
    EXPECT_FALSE(matches(backward_euler, [&](Level& l) { l.dt = inf; }));
    EXPECT_FALSE(matches(backward_euler, [&](Level& l) { l.dt = nan; }));
    EXPECT_FALSE(matches(backward_euler, [&](Level& l) { l.state_time = l.step_end_time = inf; }));
    EXPECT_FALSE(matches(backward_euler, [&](Level& l) { l.state_time = l.step_end_time = nan; }));
    EXPECT_FALSE(matches(backward_euler, [](Level& l) { l.state_time = std::nextafter(l.step_end_time, 0.0); }));
    EXPECT_FALSE(matches(backward_euler, [](Level& l) { l.stage_fraction = std::nextafter(1.0, 0.0); }));
    EXPECT_FALSE(matches(backward_euler, [](Level& l) { l.rate_fraction = 0.5; }));
    EXPECT_TRUE(matches(backward_euler, [&](Level& l) {
        l.step_start_time = nan;
        l.rate_time = nan;
        l.rate_stencil_time = nan;
    }));
    EXPECT_TRUE(matches(backward_euler, [](Level& l) {
        l.state_time = 0.0;
        l.step_end_time = -0.0;
    }));
    // The law of another step.
    EXPECT_FALSE(ts::energyLawMatchesTimeLevel(lawOf(ts::SchemeKind::BackwardEuler, 1, 0.2), eligible));
    auto off = backward_euler;
    off.step = std::nextafter(off.step, 1.0);
    EXPECT_FALSE(ts::energyLawMatchesTimeLevel(off, eligible));

    // Generalized alpha: its law at its stage, not backward Euler's; backward Euler's law not at its stage; a rate
    // fraction or a state time one ulp off refused.
    for (const double rho_inf : {1.0, 0.5, 0.0}) {
        SCOPED_TRACE(rho_inf);
        const auto alpha = lawOf(ts::SchemeKind::GeneralizedAlpha, 1, 0.1, rho_inf);
        const auto level = ts_test::issuedParameterLevel(rho_inf);
        EXPECT_TRUE(ts::energyLawMatchesTimeLevel(alpha, level));
        EXPECT_FALSE(ts::energyLawMatchesTimeLevel(backward_euler, level));
        EXPECT_FALSE(ts::energyLawMatchesTimeLevel(alpha, eligible));
        auto moved_rate = level;
        moved_rate.rate_fraction = std::nextafter(moved_rate.rate_fraction, 2.0);
        EXPECT_FALSE(ts::energyLawMatchesTimeLevel(alpha, moved_rate));
        auto moved_time = level;
        moved_time.state_time = std::nextafter(moved_time.state_time, 2.0);
        EXPECT_FALSE(ts::energyLawMatchesTimeLevel(alpha, moved_time));
    }

    // The BDF2 starter: its law at the level with its two samples, not at a level without them, and not with other
    // weights; a one-term law is not sampled at two samples.
    const auto bdf2 = ts_test::schemeOptions(ts::SchemeKind::BDF2);
    const auto starter = lawOf(ts::SchemeKind::BDF2, 0, 0.1);
    auto starter_level = ts_test::issuedEndpointLevel(ts::SchemeKind::BDF2);
    starter_level.evaluation_samples = ts::stepIntegrationSource(bdf2).samples(starter_level, 0);
    ASSERT_EQ(starter_level.evaluation_samples.size(), 2u);
    EXPECT_TRUE(ts::energyLawMatchesTimeLevel(starter, starter_level));
    EXPECT_FALSE(ts::energyLawMatchesTimeLevel(starter, ts_test::issuedEndpointLevel(ts::SchemeKind::BDF2)));
    EXPECT_FALSE(ts::energyLawMatchesTimeLevel(backward_euler, starter_level));
    auto reweighted = starter_level;
    reweighted.evaluation_samples[0].weight = 0.25;
    reweighted.evaluation_samples[1].weight = 0.75;
    EXPECT_FALSE(ts::energyLawMatchesTimeLevel(starter, reweighted));
    auto moved_sample = starter_level;
    moved_sample.evaluation_samples[0].stage_fraction = std::nextafter(0.0, 1.0);
    EXPECT_FALSE(ts::energyLawMatchesTimeLevel(starter, moved_sample));
    EXPECT_TRUE(ts::energyLawMatchesTimeLevel(lawOf(ts::SchemeKind::BDF2, 1, 0.1),
                                              ts_test::issuedEndpointLevel(ts::SchemeKind::BDF2)));
}

// The state of a level is its attempt's end state exactly when its stage
// fraction is one bit for bit and its row rebuilds the stage from the endpoint
// states (no exact capture): the endpoint level of every row that does not
// require exact capture and the own sample of the BDF2 starter's level, but
// not a generalized-alpha stage (at alpha_f = 1 either, a captured stage), the
// starter's start sample, or a fraction one ulp below one.  Only the level is
// read: its record name, times and order are not.
TEST(TimeLevel, TheStateIsTheAttemptsEndStateAtFractionOneWithoutExactCapture)
{
    for (const auto scheme : ts_test::kSchemeKinds) {
        const auto level = ts_test::issuedEndpointLevel(scheme);
        EXPECT_EQ(ts::timeLevelStateIsAttemptEnd(level), !level.capabilities.exact_capture_required)
            << static_cast<int>(scheme);
        auto moved = level;
        moved.stage_fraction = std::nextafter(1.0, 0.0);
        EXPECT_FALSE(ts::timeLevelStateIsAttemptEnd(moved)) << static_cast<int>(scheme);
        auto unnamed = level;
        unnamed.scheme_name.clear();
        unnamed.temporal_order = 0;
        unnamed.state_time = std::numeric_limits<double>::quiet_NaN();
        EXPECT_EQ(ts::timeLevelStateIsAttemptEnd(unnamed), ts::timeLevelStateIsAttemptEnd(level));
    }
    for (const double rho_inf : {1.0, 0.5, 0.0}) {
        const auto level = ts_test::issuedParameterLevel(rho_inf);
        EXPECT_FALSE(ts::timeLevelStateIsAttemptEnd(level)) << rho_inf;
    }
    ASSERT_EQ(ts_test::issuedParameterLevel(0.0).stage_fraction, 1.0) << "the captured stage at alpha_f = 1";
    auto starter = ts_test::issuedEndpointLevel(ts::SchemeKind::BDF2);
    starter.evaluation_samples =
        ts::stepIntegrationSource(ts_test::schemeOptions(ts::SchemeKind::BDF2)).samples(starter, 0);
    ASSERT_EQ(starter.evaluation_samples.size(), 2u);
    EXPECT_FALSE(ts::timeLevelStateIsAttemptEnd(systems::operatorStageSampleLevel(starter, 0)));
    EXPECT_TRUE(ts::timeLevelStateIsAttemptEnd(systems::operatorStageSampleLevel(starter, 1)));
    EXPECT_EQ(systems::ownStageSampleIndex(starter), std::optional<std::size_t>{1u});
}

// Where the levels the run's integrator issues name a point whose state is not the attempt's end state, over every
// integrator and the steps 0-2: the source lists samples exactly where samples() returns some (the BDF2 starter's
// step), and a level names such a point exactly where its row requires exact capture (every generalized-alpha step)
// or the source lists samples (then its start sample is off the end state).  Every other issued level's state is the
// attempt's end state.  The run form holds where some step's does.  A default source lists none.
TEST(TimeLevel, TheIssuedLevelSamplesOffTheEndStateUnderExactCaptureOrListedSamples)
{
    for (const auto scheme : ts_test::kSchemeKinds) {
        const auto row = ts_test::issuedRow(scheme);
        SCOPED_TRACE(std::string(row.record_name));
        const auto& source = row.integration_source;
        const auto level = ts_test::issuedEndpointLevel(scheme);
        bool some_step_lists = false;
        bool some_step_samples_off_end = false;
        for (const int step_index : {0, 1, 2}) {
            const bool lists = source.listsSamples(step_index);
            EXPECT_EQ(lists, !source.samples(level, step_index).empty()) << "step " << step_index;
            EXPECT_EQ(lists, scheme == ts::SchemeKind::BDF2 && step_index == 0) << "step " << step_index;
            const bool off_end = ts::issuedLevelSamplesOffTheEndState(row.capabilities, source, step_index);
            EXPECT_EQ(off_end, row.capabilities.exact_capture_required || lists) << "step " << step_index;
            if (lists) {
                auto sampled = level;
                sampled.evaluation_samples = source.samples(level, step_index);
                EXPECT_FALSE(ts::timeLevelStateIsAttemptEnd(systems::operatorStageSampleLevel(sampled, 0)));
            } else if (!row.capabilities.exact_capture_required) {
                EXPECT_TRUE(ts::timeLevelStateIsAttemptEnd(level)) << "step " << step_index;
            }
            some_step_lists = some_step_lists || lists;
            some_step_samples_off_end = some_step_samples_off_end || off_end;
        }
        EXPECT_EQ(source.mayListSamples(), some_step_lists);
        EXPECT_EQ(ts::issuedLevelsMaySampleOffTheEndState(row.capabilities, source), some_step_samples_off_end);
    }
    EXPECT_TRUE(ts::issuedLevelSamplesOffTheEndState(ts_test::issuedParameterLevel(0.5).capabilities,
                                                     ts::StepIntegrationSource{}, 1));
    const ts::StepIntegrationSource none{};
    EXPECT_FALSE(none.mayListSamples());
    EXPECT_FALSE(none.listsSamples(0));
    EXPECT_FALSE(ts::issuedLevelsMaySampleOffTheEndState(ts_test::issuedRow(ts::SchemeKind::BackwardEuler).capabilities,
                                                         none));
}

// Resolution of the current attempt's level from the capabilities: an
// endpoint stage resolves to the attempt interval's endpoint level without a
// captured level, and to the captured level when that level belongs to the
// attempt and its row issued it (another row's level is unexpected, another
// attempt's stale); exact capture resolves to the captured level when it
// belongs to the attempt; anything else is missing.  Over every integrator,
// the level the run's row issues for the attempt and captures resolves to
// itself exactly when the row certifies a stage.
TEST(TimeLevel, ResolutionMapsEveryCase)
{
    using Status = ts::AttemptTimeLevelStatus;
    const auto history = historyAt(fromBits(kT12), 2, fromBits(kRemainder), fromBits(kT125));
    const auto ga = schemeOptions(ts::SchemeKind::GeneralizedAlpha, 0.5);
    const auto ga_capabilities = ts::operatorStageCapabilities(ga, 1);
    const auto params = ts::utils::generalizedAlphaFirstOrderForStep(0.5, 0.1, fromBits(kRemainder));
    const auto captured = ts::generalizedAlphaTimeLevel(ga_capabilities, ts::operatorStageRecordName(ga), params, 1,
                                                        3u, 1u, fromBits(kT12), fromBits(kT125), fromBits(kRemainder),
                                                        1.23, 1.24);
    for (const auto scheme : {ts::SchemeKind::BackwardEuler, ts::SchemeKind::BDF2, ts::SchemeKind::VSVO_BDF}) {
        const auto options = schemeOptions(scheme);
        const auto capabilities = ts::operatorStageCapabilities(options, 1);
        const auto name = ts::operatorStageRecordName(options);
        const auto resolved = ts::resolveAttemptTimeLevel(capabilities, name, 1, history, 1, nullptr);
        EXPECT_EQ(resolved.status, Status::Resolved);
        EXPECT_EQ(resolved.level, ts::endpointTimeLevel(capabilities, name, 1, history, 1));
        EXPECT_EQ(bits(resolved.level.state_time), kT125);
        EXPECT_EQ(ts::resolveAttemptTimeLevel(capabilities, name, 1, history, 1, &captured).status,
                  Status::UnexpectedCapture);
    }
    const auto name = ts::operatorStageRecordName(ga);
    const auto resolved = ts::resolveAttemptTimeLevel(ga_capabilities, name, 1, history, 1, &captured);
    EXPECT_EQ(resolved.status, Status::Resolved);
    EXPECT_EQ(resolved.level, captured);
    EXPECT_EQ(ts::resolveAttemptTimeLevel(ga_capabilities, name, 1, history, 1, nullptr).status,
              Status::MissingCapture);
    EXPECT_EQ(ts::resolveAttemptTimeLevel(ga_capabilities, name, 1, history, 2, &captured).status, Status::Stale);
    auto stale = captured;
    stale.step_start_time += 1.0e-3;
    EXPECT_EQ(ts::resolveAttemptTimeLevel(ga_capabilities, name, 1, history, 1, &stale).status, Status::Stale);
    // DG0 and the schemes without an observed level: missing, with or without a captured level.
    for (const auto scheme : {ts::SchemeKind::DG0, ts::SchemeKind::ThetaMethod, ts::SchemeKind::TRBDF2,
                              ts::SchemeKind::Newmark, ts::SchemeKind::CG}) {
        const auto options = schemeOptions(scheme);
        const auto capabilities = ts::operatorStageCapabilities(options, 1);
        EXPECT_EQ(ts::resolveAttemptTimeLevel(capabilities, ts::operatorStageRecordName(options), 1, history, 1,
                                              nullptr)
                      .status,
                  Status::MissingCapture);
        EXPECT_EQ(ts::resolveAttemptTimeLevel(capabilities, ts::operatorStageRecordName(options), 1, history, 1,
                                              &captured)
                      .status,
                  Status::MissingCapture);
    }

    // The level each integrator's row issues for the attempt (the endpoint level of a row without exact capture,
    // the captured parameter level otherwise), handed back as the captured level of the attempt.
    for (const auto scheme : ts_test::kSchemeKinds) {
        SCOPED_TRACE(std::string(ts::operatorStageRecordName(schemeOptions(scheme))));
        const auto options = schemeOptions(scheme, 0.5);
        const auto capabilities = ts::operatorStageCapabilities(options, 1);
        const auto row_name = ts::operatorStageRecordName(options);
        const auto issued = capabilities.exact_capture_required
                                ? captured
                                : ts::endpointTimeLevel(capabilities, row_name, 1, history, 1);
        const auto own = ts::resolveAttemptTimeLevel(capabilities, row_name, 1, history, 1, &issued);
        const bool certified = capabilities.endpoint_stage || capabilities.exact_capture_required;
        EXPECT_EQ(own.status, certified ? Status::Resolved : Status::MissingCapture);
        if (certified) {
            EXPECT_EQ(own.level, issued);
            EXPECT_EQ(realWords(own.level), realWords(issued));
            EXPECT_EQ(ts::resolveAttemptTimeLevel(capabilities, row_name, 1, history, 2, &issued).status,
                      Status::Stale)
                << "another attempt";
            EXPECT_EQ(ts::resolveAttemptTimeLevel(capabilities, row_name, 1, history, 0, &issued).status,
                      Status::Stale)
                << "an earlier attempt";
        }
        if (!capabilities.endpoint_stage) {
            continue;
        }
        // The captured level of an endpoint row also carries the observation's own members (its rate stencil),
        // which the endpoint level the row would build lacks: it resolves to the captured level as it is.
        auto observed = issued;
        observed.rate_stencil = svmp::FE::assembly::TimeDerivativeStencil{.order = 1, .a = {10.0, -10.0}};
        EXPECT_EQ(ts::resolveAttemptTimeLevel(capabilities, row_name, 1, history, 1, &observed).level, observed);
        // A level of the attempt that another row, record name or order issued, or one of another attempt's clock.
        auto other_name = issued;
        other_name.scheme_name += "_other";
        auto other_order = issued;
        other_order.temporal_order = 2;
        auto other_row = issued;
        other_row.capabilities.endpoint_work_eligible = !other_row.capabilities.endpoint_work_eligible;
        for (const Level* foreign : std::initializer_list<const Level*>{&captured, &other_name, &other_order,
                                                                         &other_row}) {
            EXPECT_EQ(ts::resolveAttemptTimeLevel(capabilities, row_name, 1, history, 1, foreign).status,
                      Status::UnexpectedCapture);
        }
        auto other_end = issued;
        other_end.step_end_time += 1.0e-3;
        EXPECT_EQ(ts::resolveAttemptTimeLevel(capabilities, row_name, 1, history, 1, &other_end).status,
                  Status::Stale)
            << "the attempt's clock is checked before the issuer";
        auto foreign_of_other_attempt = captured;
        foreign_of_other_attempt.prospective_attempt = 2u;
        EXPECT_EQ(ts::resolveAttemptTimeLevel(capabilities, row_name, 1, history, 1, &foreign_of_other_attempt).status,
                  Status::Stale);
    }
}

// The recorded-stage check reports each part: complete (finite times and a
// stage fraction in (0, 1]), shape, the stage time end - (1 - theta) step at
// the caller's factor (512 for records, 256 for the maintenance context), and
// parameter agreement with the accepted step.
TEST(TimeLevel, RecordedCheckReportsEachPart)
{
    const auto options = schemeOptions(ts::SchemeKind::GeneralizedAlpha, 0.5);
    const auto capabilities = ts::operatorStageCapabilities(options, 1);
    const auto name = ts::operatorStageRecordName(options);
    const double start = fromBits(kT12);
    const double end = fromBits(kT125);
    const double dt = fromBits(kRemainder);
    const auto params = ts::utils::generalizedAlphaFirstOrderForStep(0.5, 0.1, dt);
    const auto level = ts::generalizedAlphaTimeLevel(capabilities, name, params, 1, 3u, 0u, start, end, dt,
                                                     ts::utils::stageCoordinateTime(params.alpha_f, start, dt, end),
                                                     ts::utils::stageCoordinateTime(params.alpha_m, start, dt, end));
    const auto endpoint =
        ts::endpointTimeLevel(ts::operatorStageCapabilities(schemeOptions(ts::SchemeKind::BackwardEuler), 1),
                              "BackwardEuler", 1, 3u, 0u, start, end, dt);
    using Parts = std::array<bool, 6>;  // complete, shape, stage_time, family, stage fraction, step
    const auto parts = [](const ts::RecordedTimeLevelCheck& c) {
        return Parts{c.complete, c.shape, c.stage_time, c.parameters.family, c.parameters.stage_fraction,
                     c.parameters.step};
    };
    const Parts all{true, true, true, true, true, true};
    for (const double factor : {512.0, 256.0}) {
        SCOPED_TRACE(::testing::Message() << "factor " << factor);
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(level, end, dt, factor)), all);
        EXPECT_TRUE(ts::checkRecordedTimeLevel(level, end, dt, factor).all());
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(endpoint, end, dt, factor)), all);
        // A state no attempt produced, recorded at its own time with step 0.
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(ts::endpointTimeLevel(Real{0.5}), 0.5, 0.0, factor)), all);

        // Complete: a non-finite stage time or a stage fraction outside (0, 1].
        auto row = level;
        row.state_time = std::numeric_limits<double>::infinity();
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(row, end, dt, factor)), (Parts{false, true, false, true, true, true}));
        for (const double theta : {0.0, -0.25, 1.5, std::numeric_limits<double>::quiet_NaN()}) {
            row = endpoint;
            row.stage_fraction = theta;
            const auto check = ts::checkRecordedTimeLevel(row, end, dt, factor);
            EXPECT_FALSE(check.complete) << theta;
            EXPECT_FALSE(check.all()) << theta;
        }
        // Shape: a fraction below one without parameters.
        row = endpoint;
        row.stage_fraction = 0.5;
        row.state_time = end - 0.5 * dt;
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(row, end, dt, factor)), (Parts{true, false, true, true, true, true}));
        // Parameters: family, stage fraction and step, each on its own.
        row = level;
        row.integrator_parameters[2].second += 0.125;
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(row, end, dt, factor)), (Parts{true, true, true, false, true, true}));
        row = level;
        row.stage_fraction = 0.75;
        row.state_time = end - 0.25 * dt;
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(row, end, dt, factor)), (Parts{true, true, true, true, false, true}));
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(level, end, dt * 1.01, factor)),
                  (Parts{true, true, false, true, true, false}));
        // Non-finite accepted step and end time (the maintenance context's rows).
        const double inf = std::numeric_limits<double>::infinity();
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(endpoint, end, inf, factor)),
                  (Parts{true, true, false, true, true, true}));  // end - 0 * inf is NaN
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(level, end, inf, factor)),
                  (Parts{true, true, false, true, true, false}));
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(endpoint, inf, dt, factor)),
                  (Parts{true, true, false, true, true, true}));
    }

    // A level with evaluation samples (the theta step that starts a BDF2 run, on the remainder interval): the
    // issued level and the level of each sample pass every part against the accepted end and step.
    const auto bdf2 = schemeOptions(ts::SchemeKind::BDF2);
    auto starter = ts::endpointTimeLevel(ts::operatorStageCapabilities(bdf2, 1), ts::operatorStageRecordName(bdf2), 1,
                                         3u, 0u, start, end, dt);
    starter.evaluation_samples = ts::stepIntegrationSource(bdf2).samples(starter, 0);
    ASSERT_EQ(starter.evaluation_samples.size(), 2u);
    for (const auto& sampled : {starter, systems::operatorStageSampleLevel(starter, 0u),
                                systems::operatorStageSampleLevel(starter, 1u)}) {
        SCOPED_TRACE(::testing::Message() << "stage fraction " << sampled.stage_fraction);
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(sampled, end, dt, 512.0)), all);
        EXPECT_TRUE(systems::operatorStageTimeIdentities(sampled, 512.0).samples);
    }
    // Four malformed lists make samples and complete false: fractions out of order, a fraction outside [0, 1],
    // weights that do not sum to one, and a level whose own time and fraction are no sample's.
    const auto malformed = [&](const auto& change) {
        auto level_with = starter;
        change(level_with);
        const auto identities = systems::operatorStageTimeIdentities(level_with, 512.0);
        const auto check = ts::checkRecordedTimeLevel(level_with, end, dt, 512.0);
        return std::array<bool, 3>{identities.samples, check.complete, check.all()};
    };
    const std::array<bool, 3> refused{false, false, false};
    EXPECT_EQ(malformed([](Level& l) { std::swap(l.evaluation_samples[0], l.evaluation_samples[1]); }), refused);
    EXPECT_EQ(malformed([&](Level& l) {
                  l.evaluation_samples.insert(
                      l.evaluation_samples.begin(),
                      systems::OperatorStageSample{.state_time = start - dt, .stage_fraction = -1.0, .weight = 0.0});
              }),
              refused);
    EXPECT_EQ(malformed([](Level& l) { l.evaluation_samples[0].weight = 0.25; }), refused);
    EXPECT_EQ(malformed([](Level& l) { l.evaluation_samples[1].weight = -0.5; }), refused);
    EXPECT_EQ(malformed([&](Level& l) {
                  l.evaluation_samples[1].stage_fraction = 0.75;
                  l.evaluation_samples[1].state_time = end - 0.25 * dt;
              }),
              refused)
        << "the own stage is no sample";
    EXPECT_EQ(malformed([](Level& l) { l.evaluation_samples[0].state_time += 0.125; }), refused);
    // Two lists are admitted: a level whose own stage is an interior sample, with no sample at the step's end, and
    // one whose own stage is the first of three samples.  Neither needs its own stage to be the step's end.
    {
        auto interior = starter;
        interior.state_time = end - 0.5 * dt;
        interior.stage_fraction = 0.5;
        interior.evaluation_samples = {{.state_time = start, .stage_fraction = 0.0, .weight = 0.25},
                                       {.state_time = end - 0.5 * dt, .stage_fraction = 0.5, .weight = 0.75}};
        EXPECT_TRUE(systems::operatorStageTimeIdentities(interior, 512.0).samples);
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(interior, end, dt, 512.0)), all);
        EXPECT_EQ(systems::ownStageSampleIndex(interior), std::optional<std::size_t>{1u});
        auto first = starter;
        first.state_time = start;
        first.stage_fraction = 0.0;
        first.evaluation_samples = {{.state_time = start, .stage_fraction = 0.0, .weight = 0.5},
                                    {.state_time = end - 0.5 * dt, .stage_fraction = 0.5, .weight = 0.25},
                                    {.state_time = end, .stage_fraction = 1.0, .weight = 0.25}};
        EXPECT_TRUE(systems::operatorStageTimeIdentities(first, 512.0).samples);
        EXPECT_EQ(parts(ts::checkRecordedTimeLevel(first, end, dt, 512.0)), all);
        EXPECT_EQ(systems::ownStageSampleIndex(first), std::optional<std::size_t>{0u});
        EXPECT_EQ(systems::ownStageSampleIndex(systems::operatorStageSampleLevel(first, 2u)),
                  std::optional<std::size_t>{2u});
    }
    // Every level without samples has its own stage in no sample, and samples true.
    EXPECT_FALSE(systems::ownStageSampleIndex(level).has_value());
    EXPECT_FALSE(systems::ownStageSampleIndex(endpoint).has_value());
    EXPECT_TRUE(systems::operatorStageTimeIdentities(level, 512.0).samples);
    EXPECT_TRUE(systems::operatorStageTimeIdentities(endpoint, 512.0).samples);

    // The stage time off by 300 machine epsilons of its scale: rejected at 256,
    // accepted at 512.
    const double expected = end - (1.0 - level.stage_fraction) * dt;
    auto off = level;
    off.state_time = expected + 300.0 * std::numeric_limits<double>::epsilon() * std::abs(expected);
    const double scale = std::max({1.0, std::abs(off.state_time), std::abs(expected)});
    const double difference = std::abs(off.state_time - expected) / (std::numeric_limits<double>::epsilon() * scale);
    ASSERT_GT(difference, 256.0);
    ASSERT_LT(difference, 512.0);
    EXPECT_FALSE(ts::checkRecordedTimeLevel(off, end, dt, 256.0).stage_time);
    EXPECT_TRUE(ts::checkRecordedTimeLevel(off, end, dt, 512.0).stage_time);
}

// Two recorded levels name the same stage when their state times, stage
// fractions and integrator parameter lists are equal (+0 equals -0, NaN equals
// nothing); the attempt and the other members are not compared.
TEST(TimeLevel, SameRecordedLevelComparesTheStageTimeFractionAndParameters)
{
    const auto level = ts_test::issuedParameterLevel(0.5);
    auto same = level;
    same.prospective_attempt += 3u;
    same.step_start_time += 1.0;
    same.rate_time = -1.0;
    same.state_revision = 77u;
    same.scheme_name = "another record name";
    EXPECT_TRUE(ts::sameRecordedTimeLevel(level, same));
    EXPECT_TRUE(ts::sameRecordedTimeLevel(level, level));

    auto other = level;
    other.state_time += 0.125;
    EXPECT_FALSE(ts::sameRecordedTimeLevel(level, other));
    other = level;
    other.stage_fraction = 1.0;
    EXPECT_FALSE(ts::sameRecordedTimeLevel(level, other));
    other = level;
    other.integrator_parameters.back().second += 0.125;
    EXPECT_FALSE(ts::sameRecordedTimeLevel(level, other));
    other = level;
    other.integrator_parameters.front().first += "_renamed";
    EXPECT_FALSE(ts::sameRecordedTimeLevel(level, other));
    other = level;
    std::swap(other.integrator_parameters.front(), other.integrator_parameters.back());
    EXPECT_FALSE(ts::sameRecordedTimeLevel(level, other));
    other = level;
    other.integrator_parameters.pop_back();
    EXPECT_FALSE(ts::sameRecordedTimeLevel(level, other));

    // A level without parameters, and the signed zero and NaN of a state time.
    auto endpoint = ts_test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler);
    EXPECT_FALSE(ts::sameRecordedTimeLevel(level, endpoint));
    endpoint.state_time = 0.0;
    auto negative_zero = endpoint;
    negative_zero.state_time = -0.0;
    EXPECT_TRUE(ts::sameRecordedTimeLevel(endpoint, negative_zero));
    negative_zero.state_time = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(ts::sameRecordedTimeLevel(negative_zero, negative_zero));

    // The evaluation samples are compared in list order.
    const auto bdf2 = schemeOptions(ts::SchemeKind::BDF2);
    auto starter = ts_test::issuedEndpointLevel(ts::SchemeKind::BDF2);
    starter.evaluation_samples = ts::stepIntegrationSource(bdf2).samples(starter, 0);
    EXPECT_TRUE(ts::sameRecordedTimeLevel(starter, starter));
    EXPECT_FALSE(ts::sameRecordedTimeLevel(starter, ts_test::issuedEndpointLevel(ts::SchemeKind::BDF2)));
    auto reweighted = starter;
    reweighted.evaluation_samples[0].weight = 0.25;
    EXPECT_FALSE(ts::sameRecordedTimeLevel(starter, reweighted));
}
