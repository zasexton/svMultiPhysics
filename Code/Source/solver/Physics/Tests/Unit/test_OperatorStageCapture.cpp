/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"
#include "Physics/Tests/Support/FunctionalGroupRecordBuilder.h"

#include "FE/Backends/Interfaces/BackendFactory.h"
#include "FE/Backends/Interfaces/GenericVector.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/SummationRounding.h"
#include "FE/Tests/Support/QuadCutSnapshotFixture.h"
#include "FE/Tests/Unit/Systems/BoundaryReductionSparseReadVector.h"
#include "FE/Tests/Unit/Forms/FormsTestHelpers.h"
#include "FE/Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ts = svmp::FE::timestepping;
namespace interfaces = svmp::FE::interfaces;
using svmp::FE::Real;

namespace {

/// The four first-order generalized-alpha values a test builds a parameter
/// level from, in the order the integrator issues them.
struct Provenance {
    Real alpha_m{1.0};
    Real alpha_f{1.0};
    Real gamma{1.0};
    Real dt{0.0};
};

/// The parameter level of @p p for the attempt [start, start + p.dt] of step
/// 1, with the stage time @p state_time; the rate time is the stage time.
svmp::FE::systems::OperatorStageMeasurementMetadata parameterLevel(const Provenance& p, Real start, Real state_time)
{
    return ts::test::issuedParameterLevel({.alpha_m = p.alpha_m, .alpha_f = p.alpha_f, .gamma = p.gamma},
                                          {.step = 1u, .attempt = 0u, .start = start, .end = start + p.dt, .dt = p.dt},
                                          state_time, state_time);
}

/// The first-order generalized-alpha parameters of rho_inf = 0.5:
/// alpha_f = 1 / (1 + rho_inf), alpha_m = 2 alpha_f - 1/2, gamma = alpha_f.
Provenance rhoInfinityHalf(Real dt)
{
    const Real alpha_f = Real{1.0} / Real{1.5};
    return Provenance{
        .alpha_m = Real{2.0} * alpha_f - Real{0.5},
        .alpha_f = alpha_f,
        .gamma = alpha_f,
        .dt = dt,
    };
}

ts::CandidateStageObservation generalizedAlphaStage(
    const svmp::FE::backends::GenericVector* state,
    const svmp::FE::backends::GenericVector* rate)
{
    const auto provenance = rhoInfinityHalf(0.1);
    return ts::test::issuedObservation(
        ts::test::issuedParameterLevel(
            {.alpha_m = provenance.alpha_m, .alpha_f = provenance.alpha_f, .gamma = provenance.gamma},
            {.step = 3u, .attempt = 1u, .start = 0.2, .end = 0.2 + 0.1, .dt = 0.1}, 0.2 + provenance.alpha_f * 0.1,
            0.2 + provenance.alpha_m * 0.1),
        {}, state, rate,
        ts::CandidateStageMeshRevision{
            .geometry_revision = 11u,
            .topology_revision = 12u,
            .ownership_revision = 13u,
            .numbering_revision = 14u,
        });
}

/// The capture of @p observation on the contact-stage participant's capture
/// path: FE's attempt-stage participant with the contact stage's texts, on a
/// one-field system whose mesh carries the observation's stamp (what the
/// capture throws propagates).
ts::AttemptStageSnapshot captureOf(const ts::CandidateStageObservation& observation)
{
    auto run = ts::test::attemptStageRun(
        svmp::Physics::formulations::navier_stokes::free_surface::contactAttemptStageTexts,
        svmp::Physics::formulations::navier_stokes::free_surface::contactStageSliceTexts,
        observation.time_level.expected_stage_geometry.value_or(ts::CandidateStageMeshRevision{}));
    return ts::test::attemptStageSnapshotOf(run, observation);
}

/// The contact stage of the run's integrator @p scheme (its capability row
/// and record name) at temporal order one, for attempt
/// @p expected_attempt_index of @p history, after capturing @p issued when it
/// is given.
svmp::FE::systems::OperatorStageMeasurementMetadata resolveContactStage(
    ts::SchemeKind scheme, const ts::TimeHistory& history, int expected_attempt_index,
    const std::optional<ts::CandidateStageObservation>& issued)
{
    auto run = ts::test::attemptStageRun(
        svmp::Physics::formulations::navier_stokes::free_surface::contactAttemptStageTexts,
        svmp::Physics::formulations::navier_stokes::free_surface::contactStageSliceTexts,
        issued.has_value() ? issued->time_level.expected_stage_geometry.value_or(ts::CandidateStageMeshRevision{})
                           : ts::CandidateStageMeshRevision{});
    if (issued.has_value()) {
        (void)ts::test::attemptStageSnapshotOf(run, *issued);
    }
    const auto run_row = ts::test::issuedRow(scheme);
    return run.participant->attemptTimeLevel(run_row.capabilities, run_row.record_name, 1, history,
                                             expected_attempt_index);
}

} // namespace

TEST(OperatorStageCapture, GeneralizedAlphaProvenanceIsTheRhoInfinityFamily)
{
    using ts::generalizedAlphaFirstOrderFamilyContains;
    using svmp::FE::systems::finiteValuesAgree;
    const auto valid = rhoInfinityHalf(0.1);
    EXPECT_TRUE(generalizedAlphaFirstOrderFamilyContains(valid.alpha_m, valid.alpha_f, valid.gamma, valid.dt));

    auto other_alpha_m = valid;
    other_alpha_m.alpha_m += Real{1.0e-6};
    EXPECT_FALSE(generalizedAlphaFirstOrderFamilyContains(other_alpha_m.alpha_m, other_alpha_m.alpha_f,
                                                          other_alpha_m.gamma, other_alpha_m.dt));
    auto small_alpha_f = valid;
    small_alpha_f.alpha_f = Real{0.4};
    EXPECT_FALSE(generalizedAlphaFirstOrderFamilyContains(small_alpha_f.alpha_m, small_alpha_f.alpha_f,
                                                          small_alpha_f.gamma, small_alpha_f.dt));
    auto no_step = valid;
    no_step.dt = Real{0.0};
    EXPECT_FALSE(generalizedAlphaFirstOrderFamilyContains(no_step.alpha_m, no_step.alpha_f, no_step.gamma, no_step.dt));

    EXPECT_TRUE(finiteValuesAgree(1.0, 1.0 + 1.0e-14, Real{512.0}));
    EXPECT_FALSE(finiteValuesAgree(1.0, 1.0 + 1.0e-12, Real{512.0}));
    EXPECT_FALSE(finiteValuesAgree(1.0, std::numeric_limits<Real>::quiet_NaN(), Real{512.0}));
}

TEST(OperatorStageCapture, NonuniformGeneralizedAlphaStagesRequireOneConsistentStepRatio)
{
    const auto family_contains = [](const Provenance& stage) {
        return ts::generalizedAlphaFirstOrderFamilyContains(stage.alpha_m, stage.alpha_f, stage.gamma, stage.dt);
    };
    for (const auto stage : {
             Provenance{.alpha_m = 6.0/7, .alpha_f = 2.0/3, .gamma = 5.0/7, .dt = 0.1},
             Provenance{.alpha_m = 9.0/11, .alpha_f = 2.0/3, .gamma = 7.0/11, .dt = 0.2},
             Provenance{.alpha_m = 1.0, .alpha_f = 0.75, .gamma = 0.8, .dt = 0.1},
             Provenance{.alpha_m = 5.0/3, .alpha_f = 1.0, .gamma = 1.0, .dt = 0.2},
         }) {
        EXPECT_TRUE(family_contains(stage));
    }
    // Inconsistent coordinates, including a consistent straight-line extension
    // outside the positive step-ratio interval, and an invalid midpoint tuple.
    for (const auto stage : {
             Provenance{.alpha_m = 6.0/7, .alpha_f = 2.0/3, .gamma = 7.0/11, .dt = 0.1},
             Provenance{.alpha_m = 1.0, .alpha_f = 0.75, .gamma = 0.5, .dt = 0.1},
             Provenance{.alpha_m = 0.6, .alpha_f = 0.5, .gamma = 0.6, .dt = 0.1},
         }) {
        EXPECT_FALSE(family_contains(stage));
    }
}

TEST(OperatorStageCapture, AcceptedStageRevisionCoversItsInputsAndNotTheSignOfZero)
{
    using svmp::FE::systems::acceptedStageRevision;
    const std::vector<Real> solution{0.0, 1.5, -2.0};
    const std::vector<Real> negative_zero{-0.0, 1.5, -2.0};
    // A parameter level at stage fraction 1, unlike its alpha_f entry.
    auto with_parameters = parameterLevel(rhoInfinityHalf(0.1), 0.15, 0.25);
    with_parameters.stage_fraction = 1.0;
    const auto base = acceptedStageRevision(3u, 5u, 7u, ts::endpointTimeLevel(0.25), solution);
    EXPECT_NE(base, 0u);
    EXPECT_EQ(base, acceptedStageRevision(3u, 5u, 7u, ts::endpointTimeLevel(0.25), negative_zero));
    EXPECT_NE(base, acceptedStageRevision(3u, 6u, 7u, ts::endpointTimeLevel(0.25), solution));
    EXPECT_NE(base, acceptedStageRevision(3u, 5u, 7u, ts::endpointTimeLevel(0.5), solution));
    EXPECT_NE(base, acceptedStageRevision(3u, 5u, 7u, with_parameters, solution));
}

TEST(OperatorStageCapture, ObservesACompleteFirstOrderGeneralizedAlphaStage)
{
    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    const auto observation = generalizedAlphaStage(state.get(), rate.get());

    const auto captured = captureOf(observation);
    EXPECT_EQ(captured.time_level.prospective_accepted_step, 3u);
    EXPECT_EQ(captured.time_level.prospective_attempt, 1u);
    EXPECT_EQ(captured.stamp, *observation.time_level.expected_stage_geometry);
    EXPECT_DOUBLE_EQ(captured.time_level.integrator_parameters.at(3).second, 0.1);
    EXPECT_DOUBLE_EQ(captured.time_level.state_time, observation.time_level.state_time);
    // The capture path also takes the boundary fingerprint and the slices of
    // the captured fields (the run's one scalar field).
    EXPECT_EQ(captured.boundary_fingerprint, 1u);
    EXPECT_EQ(captured.slices.slices.size(), 1u);

    auto stale_time = observation;
    stale_time.time_level.state_time += 1.0e-3;
    EXPECT_THROW(
        (void)captureOf(stale_time),
        std::invalid_argument);
    const auto endpoint_scheme = ts::test::issuedObservation(
        ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler,
                                      {.step = 3u, .attempt = 1u, .start = 0.2, .end = 0.2 + 0.1, .dt = 0.1}),
        {}, state.get(), rate.get(), *observation.time_level.expected_stage_geometry);
    EXPECT_THROW(
        (void)captureOf(endpoint_scheme),
        std::invalid_argument);
    auto no_state = observation;
    no_state.state_vector = nullptr;
    EXPECT_THROW(
        (void)captureOf(no_state),
        std::invalid_argument);
}

TEST(OperatorStageCapture, ResolvesEndpointAndAuthenticGeneralizedAlphaStages)
{
    ts::TimeHistory history;
    history.setTime(0.2);
    history.setDt(0.1);
    history.setStepIndex(2);

    const auto endpoint = resolveContactStage(ts::SchemeKind::BDF2, history, 0, std::nullopt);
    EXPECT_DOUBLE_EQ(endpoint.state_time, 0.2 + 0.1);
    EXPECT_DOUBLE_EQ(endpoint.stage_fraction, 1.0);
    EXPECT_TRUE(endpoint.integrator_parameters.empty());

    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    const auto issued = generalizedAlphaStage(state.get(), rate.get());
    const auto observation = captureOf(issued);
    const auto stage = resolveContactStage(ts::SchemeKind::GeneralizedAlpha, history, 1, issued);
    EXPECT_DOUBLE_EQ(stage.state_time, observation.time_level.state_time);
    EXPECT_DOUBLE_EQ(stage.stage_fraction, observation.time_level.integrator_parameters.at(1).second);
    ASSERT_FALSE(stage.integrator_parameters.empty());
    EXPECT_DOUBLE_EQ(stage.integrator_parameters.at(0).second,
                     observation.time_level.integrator_parameters.at(0).second);

    // Another attempt, a missing observation, or an endpoint scheme with
    // generalized-alpha provenance are rejected.
    EXPECT_THROW(
        (void)resolveContactStage(ts::SchemeKind::GeneralizedAlpha, history, 2, issued),
        std::logic_error);
    EXPECT_THROW(
        (void)resolveContactStage(ts::SchemeKind::GeneralizedAlpha, history, 1, std::nullopt),
        std::logic_error);
    EXPECT_THROW(
        (void)resolveContactStage(ts::SchemeKind::BackwardEuler, history, 1, issued),
        std::logic_error);
}

namespace {

namespace free_surface = svmp::Physics::formulations::navier_stokes::free_surface;

Real fromBits(std::uint64_t bits)
{
    return std::bit_cast<Real>(bits);
}

std::uint64_t realBits(Real value)
{
    return std::bit_cast<std::uint64_t>(value);
}

// The clocks the time loop issues (FE TimeStepping test
// TimeLoopStageTimes.CandidateStageClockKeepsItsBits): from t = 1 to 1.25 with
// dt = 0.1, in steps of 0.1, 0.1 and 0.04999999999999982, and from 0.2 to the
// requested end 0.9 in one step of 0.7.
constexpr std::uint64_t kOne = 0x3ff0000000000000u;
constexpr std::uint64_t kT11 = 0x3ff199999999999au;
constexpr std::uint64_t kT12 = 0x3ff3333333333334u;
constexpr std::uint64_t kT125 = 0x3ff4000000000000u;
constexpr std::uint64_t kTenth = 0x3fb999999999999au;
constexpr std::uint64_t kRemainder = 0x3fa9999999999980u;
constexpr std::uint64_t kT02 = 0x3fc999999999999au;
constexpr std::uint64_t kT07 = 0x3fe6666666666666u;
constexpr std::uint64_t kT09 = 0x3feccccccccccccdu;
// The first-order generalized-alpha coordinates of rho_inf = 0.5.
constexpr std::uint64_t kAlphaFHalf = 0x3fe5555555555555u;
constexpr std::uint64_t kAlphaMHalf = 0x3feaaaaaaaaaaaabu;
constexpr std::uint64_t kGammaHalf = 0x3fe5555555555557u;

ts::TimeHistory attemptClock(std::uint64_t start,
                             std::uint64_t dt,
                             std::uint64_t end,
                             int step_index)
{
    ts::TimeHistory history;
    history.setTime(fromBits(start));
    history.setAttemptInterval(fromBits(dt), fromBits(end));
    history.setStepIndex(step_index);
    return history;
}

/// A declaration whose walls @p wall_markers (in this order) are evaluated at
/// the contact stage under a dynamic law, with no level-set or velocity field.
svmp::FE::level_set::FunctionalGroupDeclaration contactDeclaration(
    const std::vector<int>& wall_markers)
{
    svmp::Physics::test::FunctionalGroupDeclarationBuilder declaration(0, svmp::FE::INVALID_FIELD_ID, "", "");
    declaration.velocityField(svmp::FE::INVALID_FIELD_ID);
    for (const int marker : wall_markers) {
        declaration.contactWall(marker, 0.0, free_surface::FreeSurfaceContactLaw::DynamicRenE, 0.0, 0.0, 0.0);
    }
    return declaration.build();
}

} // namespace

// The stage of an endpoint scheme is the attempt's end time, bit for bit,
// with stage fraction 1 and no generalized-alpha coordinates: backward Euler,
// BDF2 on its Crank-Nicolson starter step and after it, and VSVO-BDF.  From
// 0.2 to 0.9 the attempt ends at 0.9, not at 0.2 + 0.7 = 0.8999999999999999.
TEST(OperatorStageCapture, EndpointContactStageTimeIsTheAttemptEndBitForBit)
{
    struct Row {
        const char* name;
        ts::SchemeKind scheme;
        std::uint64_t start;
        std::uint64_t dt;
        std::uint64_t end;
        int step_index;
    };
    const std::vector<Row> rows{
        {"backward Euler at t = 1", ts::SchemeKind::BackwardEuler, kOne, kTenth, kT11, 0},
        {"BDF2 Crank-Nicolson starter step", ts::SchemeKind::BDF2, kOne, kTenth, kT11, 0},
        {"BDF2 second step", ts::SchemeKind::BDF2, kT11, kTenth, kT12, 1},
        {"VSVO-BDF shorter third step", ts::SchemeKind::VSVO_BDF, kT12, kRemainder, kT125, 2},
        {"backward Euler from 0.2 to 0.9", ts::SchemeKind::BackwardEuler, kT02, kT07, kT09, 0},
    };
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        const auto history = attemptClock(row.start, row.dt, row.end, row.step_index);
        const auto stage = resolveContactStage(row.scheme, history, /*expected_attempt_index=*/0, std::nullopt);
        EXPECT_EQ(realBits(stage.state_time), row.end);
        EXPECT_EQ(realBits(stage.stage_fraction), kOne);
        EXPECT_TRUE(stage.integrator_parameters.empty());
    }
    EXPECT_NE(realBits(fromBits(kT02) + fromBits(kT07)), kT09);
}

// The stage of a first-order generalized-alpha attempt is the observed
// operator stage, bit for bit: its state time, alpha_f as the stage fraction,
// and the observed alpha_m, alpha_f, gamma and dt.  With alpha_f = 1 the
// coordinates are kept, so the stage still needs its captured state, and its
// time is the attempt end 0.9 rather than 0.2 + 1 * 0.7.
TEST(OperatorStageCapture, GeneralizedAlphaContactStageKeepsTheObservedBits)
{
    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    struct Row {
        const char* name;
        std::uint64_t start;
        std::uint64_t dt;
        std::uint64_t end;
        std::uint64_t state_time;
        std::uint64_t rate_time;
        std::uint64_t alpha_f;
        std::uint64_t alpha_m;
        std::uint64_t gamma;
        int step_index;
    };
    const std::vector<Row> rows{
        {"rho_inf = 0.5 at t = 1", kOne, kTenth, kT11, 0x3ff1111111111111u,
         0x3ff1555555555555u, kAlphaFHalf, kAlphaMHalf, kGammaHalf, 0},
        {"rho_inf = 0.5, shorter third step", kT12, kRemainder, kT125, 0x3ff3bbbbbbbbbbbcu,
         0x3ff3e2be2be2be2cu, kAlphaFHalf, 0x3feb6db6db6db6ddu, 0x3fe6db6db6db6db9u, 2},
        {"alpha_f = 1 from 0.2 to 0.9", kT02, kT07, kT09, kT09, 0x3ff3ffffffffffffu, kOne,
         0x3ff8000000000000u, kOne, 0},
    };
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        const auto observation = ts::test::issuedObservation(
            ts::test::issuedParameterLevel({.alpha_m = fromBits(row.alpha_m),
                                            .alpha_f = fromBits(row.alpha_f),
                                            .gamma = fromBits(row.gamma)},
                                           {.step = static_cast<std::uint64_t>(row.step_index + 1),
                                            .attempt = 0u,
                                            .start = fromBits(row.start),
                                            .end = fromBits(row.end),
                                            .dt = fromBits(row.dt)},
                                           fromBits(row.state_time), fromBits(row.rate_time)),
            {}, state.get(), rate.get());

        const auto history = attemptClock(row.start, row.dt, row.end, row.step_index);
        const auto stage =
            resolveContactStage(ts::SchemeKind::GeneralizedAlpha, history, /*expected_attempt_index=*/0, observation);
        EXPECT_EQ(realBits(stage.state_time), row.state_time);
        EXPECT_EQ(realBits(stage.stage_fraction), row.alpha_f);
        ASSERT_EQ(stage.integrator_parameters.size(), 4u);
        const auto& coordinates = stage.integrator_parameters;
        EXPECT_EQ(realBits(coordinates[0].second), row.alpha_m);
        EXPECT_EQ(realBits(coordinates[1].second), row.alpha_f);
        EXPECT_EQ(realBits(coordinates[2].second), row.gamma);
        EXPECT_EQ(realBits(coordinates[3].second), row.dt);
    }
}

// The composite revision of an accepted contact stage, bit for bit: the
// previous, endpoint and snapshot revisions, the stage time and fraction, the
// generalized-alpha presence word, then alpha_m, alpha_f, gamma and dt, then
// the stage solution, each real with -0 written as +0.  Binding the stages to
// the accepted endpoint recomputes each revision with the endpoint revision.
TEST(OperatorStageCapture, AcceptedStageRevisionGoldens)
{
    using svmp::FE::systems::acceptedStageRevision;
    const std::vector<Real> solution{0.0, 1.5, -2.0, -0.0};
    const std::vector<Real> flipped_zeros{-0.0, 1.5, -2.0, 0.0};
    const Provenance half{
        .alpha_m = fromBits(kAlphaMHalf),
        .alpha_f = fromBits(kAlphaFHalf),
        .gamma = fromBits(kGammaHalf),
        .dt = fromBits(kTenth),
    };
    const Real half_stage_time = fromBits(0x3ff1111111111111u);
    const auto half_level = parameterLevel(half, 1.0, half_stage_time);

    // Endpoint stage at the end 1.1 of a step from t = 1.
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, ts::endpointTimeLevel(fromBits(kT11)), solution),
              0x3d3a9521c2a9eca6u);
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, ts::endpointTimeLevel(fromBits(kT11)), flipped_zeros),
              0x3d3a9521c2a9eca6u);
    // Generalized-alpha stage of the same step.
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, half_level, solution), 0xeb79e65cd4de0f84u);
    auto swapped = half;
    swapped.alpha_m = half.alpha_f;
    swapped.alpha_f = half.alpha_m;
    auto swapped_level = parameterLevel(swapped, 1.0, half_stage_time);
    swapped_level.stage_fraction = half.alpha_f;
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, swapped_level, solution), 0x099ba52f54b1e240u);
    // alpha_f = 1 with its coordinates is not the endpoint stage of the
    // same clock.
    const Provenance unit{.alpha_m = 1.5, .alpha_f = 1.0, .gamma = 1.0, .dt = fromBits(kT07)};
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, parameterLevel(unit, 1.0, fromBits(kT09)), solution),
              0xa0af5c3f1719fceeu);
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, ts::endpointTimeLevel(fromBits(kT09)), solution),
              0xe84e32a196cc53b9u);
    // -0 is written as +0 in the stage time and in the coordinates.
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, ts::endpointTimeLevel(0.0), solution),
              0x59e11fc5fb37c0f4u);
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, ts::endpointTimeLevel(-0.0), solution),
              0x59e11fc5fb37c0f4u);
    auto zero_step = half;
    zero_step.dt = 0.0;
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, parameterLevel(zero_step, 1.0, half_stage_time), solution),
              0x91d1bfba855c1606u);
    zero_step.dt = -0.0;
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, parameterLevel(zero_step, 1.0, half_stage_time), solution),
              0x91d1bfba855c1606u);
    // One -0 at a time.  The words are mixed by xor and then a multiply by an
    // odd constant, so a sign flip changes only the top bit of the revision
    // and two flips cancel: the two rows above with a -0 time or step and the
    // -0 of `solution` would match without the normalization.  Each row below
    // has exactly one -0 (`solution` alone has one, in its last entry).
    const std::vector<Real> positive_zeros{0.0, 1.5, -2.0, 0.0};
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, ts::endpointTimeLevel(-0.0), positive_zeros),
              0x59e11fc5fb37c0f4u);
    EXPECT_EQ(acceptedStageRevision(3u, 5u, 7u, parameterLevel(zero_step, 1.0, half_stage_time),
                                    positive_zeros),
              0x91d1bfba855c1606u);

    // Before and after binding to the accepted endpoint revision 11.
    std::vector<svmp::FE::level_set::AcceptedInterfaceStage> stages(2u);
    stages[0].stage_level = ts::endpointTimeLevel(fromBits(kT11));
    stages[1].stage_level = half_level;
    for (auto& stage : stages) {
        stage.previous_state_revision = 3u;
        stage.endpoint_state_revision = 5u;
        stage.geometry_revision.snapshot_revision_key = 7u;
        stage.stage_state_revision = acceptedStageRevision(
            stage.previous_state_revision,
            stage.endpoint_state_revision,
            stage.geometry_revision.snapshot_revision_key,
            stage.stage_level,
            solution);
    }
    EXPECT_EQ(stages[0].stage_state_revision, 0x3d3a9521c2a9eca6u);
    EXPECT_EQ(stages[1].stage_state_revision, 0xeb79e65cd4de0f84u);
    svmp::FE::systems::bindAcceptedStagesToEndpointRevision(
        std::span(stages), 11u, solution, svmp::FE::systems::CollectiveCommunicator{},
        free_surface::acceptedContactStageTexts.binding);
    EXPECT_EQ(stages[0].endpoint_state_revision, 11u);
    EXPECT_EQ(stages[1].endpoint_state_revision, 11u);
    EXPECT_EQ(stages[0].previous_state_revision, 3u);
    EXPECT_EQ(stages[0].stage_state_revision, 0xf60ced4c5189dce4u);
    EXPECT_EQ(stages[1].stage_state_revision, 0x924372507709e4bau);
}

// The rank-local fingerprint of the boundary faces of the declared contact
// walls, bit for bit: a contract word, the number of distinct wall markers
// and, for each marker in increasing order, its face count and its sorted
// (face, parent cell) pairs.  A declared wall with no face on this rank
// still contributes its marker and a zero count.
TEST(OperatorStageCapture, WallBoundaryFingerprintGoldens)
{
    using svmp::FE::testing::quad_cut::SingleQuadBoundaryMesh;
    const SingleQuadBoundaryMesh one_face(/*marker=*/7);
    const std::vector<svmp::FE::level_set::FunctionalGroupDeclaration> one_wall{
        contactDeclaration({7})};
    EXPECT_EQ(svmp::FE::level_set::interfaceStageBoundaryFingerprint(one_face, one_wall, svmp::Physics::formulations::navier_stokes::free_surface::freeSurfaceFunctionalGroupTexts().stage_capture, {}),
              0x1ccd8e7184669dfdu);

    const SingleQuadBoundaryMesh two_faces(/*marker=*/7, /*rank=*/0, /*size=*/1,
                                           /*owner_rank=*/0, /*owned=*/true,
                                           svmp::FE::ElementType::Quad4, {},
                                           /*expose_opposite_face=*/true);
    const std::vector<svmp::FE::level_set::FunctionalGroupDeclaration> two_walls{
        contactDeclaration({9, 7}), contactDeclaration({7})};
    EXPECT_EQ(svmp::FE::level_set::interfaceStageBoundaryFingerprint(two_faces, two_walls, svmp::Physics::formulations::navier_stokes::free_surface::freeSurfaceFunctionalGroupTexts().stage_capture, {}),
              0x0f9dcd3c614c0d11u);
}

// The captured operator-stage slices of the declared level-set and vector
// fields keep their bits, -0 included, and the overlay writes exactly those
// slices into a stage solution interpolated from an edited endpoint: every
// other field keeps the interpolated bits.
TEST(OperatorStageCapture, OverlayWritesTheCapturedSlicesBitForBit)
{
    namespace systems = svmp::FE::systems;
    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    auto scalar = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Tetra4, 1);
    auto vector = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar, 3);
    systems::FESystem system(std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>());
    const auto level_set = system.addField(
        systems::FieldSpec{.name = "phi", .space = scalar, .components = 1});
    const auto transported = system.addField(
        systems::FieldSpec{.name = "u", .space = vector, .components = 3});
    const auto other = system.addField(
        systems::FieldSpec{.name = "q", .space = scalar, .components = 1});
    system.setup();
    auto declaration = contactDeclaration({1});
    declaration.interface.level_set_field = level_set;
    declaration.fields.front().requirement.field = transported;
    const std::vector<svmp::FE::level_set::FunctionalGroupDeclaration> declarations{
        declaration};

    const auto size = static_cast<std::size_t>(system.dofHandler().getNumDofs());
    const auto offset = [&](svmp::FE::FieldId field) {
        return static_cast<std::size_t>(system.fieldDofOffset(field));
    };
    const auto count = [&](svmp::FE::FieldId field) {
        return static_cast<std::size_t>(system.fieldDofHandler(field).getNumDofs());
    };
    const std::size_t level_set_offset = offset(level_set);
    const std::size_t level_set_count = count(level_set);
    const std::size_t transported_offset = offset(transported);
    const std::size_t transported_count = count(transported);
    ASSERT_EQ(level_set_count + transported_count + count(other), size);
    const auto retained = [&](std::size_t i) {
        return (i >= level_set_offset && i < level_set_offset + level_set_count) ||
               (i >= transported_offset && i < transported_offset + transported_count);
    };

    std::vector<Real> exact(size);
    std::vector<Real> previous(size);
    std::vector<Real> edited_endpoint(size);
    for (std::size_t i = 0u; i < size; ++i) {
        exact[i] = Real{0.25} + static_cast<Real>(i);
        previous[i] = Real{-0.75} + Real{0.5} * static_cast<Real>(i);
        edited_endpoint[i] = Real{1.0} / Real{3.0} + static_cast<Real>(i);
    }
    exact[level_set_offset + 1u] = -0.0;
    exact[transported_offset + 2u] = -0.0;
    const auto state = factory->createVector(static_cast<svmp::FE::GlobalIndex>(size));
    ts::test::setVectorByDof(*state, exact);

    const auto captured = systems::captureFieldSlicesCollectively(
        system, svmp::FE::level_set::interfaceStageCapturedFields(declarations, {}), *state, systems::CollectiveCommunicator{},
        free_surface::contactStageSliceTexts);
    ASSERT_EQ(captured.full_state_size, static_cast<svmp::FE::GlobalIndex>(size));
    ASSERT_EQ(captured.slices.size(), 2u);
    for (const auto& field : captured.slices) {
        EXPECT_TRUE(field.field == level_set || field.field == transported);
        for (std::size_t k = 0u; k < field.values.size(); ++k) {
            EXPECT_EQ(realBits(field.values[k]),
                      realBits(exact[static_cast<std::size_t>(field.offset) + k]));
        }
    }

    // The stage solution at alpha_f(rho_inf = 0.5), before the overlay.
    const Real theta = fromBits(kAlphaFHalf);
    std::vector<Real> stage(size);
    for (std::size_t i = 0u; i < size; ++i) {
        stage[i] = (Real{1.0} - theta) * previous[i] + theta * edited_endpoint[i];
    }
    const auto interpolated = stage;
    systems::overlayFieldSlices(system, svmp::FE::level_set::interfaceStageCapturedFields(declarations, {}), captured, stage,
                                free_surface::contactStageSliceTexts);
    for (std::size_t i = 0u; i < size; ++i) {
        SCOPED_TRACE(i);
        EXPECT_EQ(realBits(stage[i]), realBits(retained(i) ? exact[i] : interpolated[i]));
    }
    EXPECT_EQ(realBits(stage[level_set_offset + 1u]), 0x8000000000000000u);
    EXPECT_EQ(realBits(stage[transported_offset + 2u]), 0x8000000000000000u);
}

// The refusals of the slice capture and of the overlay keep their texts and
// kinds: a state that is not the system's full layout, declarations without a
// level-set/velocity pair, an invalid field, owned rows that are not ordered,
// a row of a captured field without an owner and a non-finite value at
// capture; a stage solution of another size, a captured field set that is not
// the declared one, and captured values of another count or not finite at
// overlay.
TEST(OperatorStageCapture, SliceCaptureAndOverlayRefusalsKeepTheirTexts)
{
    namespace systems = svmp::FE::systems;
    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    auto scalar = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Tetra4, 1);
    auto vector = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar, 3);
    systems::FESystem system(std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>());
    const auto level_set = system.addField(systems::FieldSpec{.name = "phi", .space = scalar, .components = 1});
    const auto transported = system.addField(systems::FieldSpec{.name = "u", .space = vector, .components = 3});
    (void)system.addField(systems::FieldSpec{.name = "q", .space = scalar, .components = 1});
    system.setup();
    auto declaration = contactDeclaration({1});
    declaration.interface.level_set_field = level_set;
    declaration.fields.front().requirement.field = transported;
    const std::vector<svmp::FE::level_set::FunctionalGroupDeclaration> declarations{declaration};
    const auto size = static_cast<std::size_t>(system.dofHandler().getNumDofs());
    std::vector<Real> values(size);
    for (std::size_t i = 0u; i < size; ++i) {
        values[i] = Real{0.5} + static_cast<Real>(i);
    }
    const systems::CollectiveCommunicator one_rank{};
    const auto capture = [&](std::span<const svmp::FE::level_set::FunctionalGroupDeclaration> fields,
                             const svmp::FE::backends::GenericVector& state) {
        try {
            (void)systems::captureFieldSlicesCollectively(system, svmp::FE::level_set::interfaceStageCapturedFields(fields, {}),
                                                          state, one_rank, free_surface::contactStageSliceTexts);
        } catch (const std::invalid_argument& error) {
            return std::string("invalid_argument: ") + error.what();
        } catch (const std::runtime_error& error) {
            return std::string("runtime_error: ") + error.what();
        }
        return std::string("captured");
    };

    const auto state = factory->createVector(static_cast<svmp::FE::GlobalIndex>(size));
    ts::test::setVectorByDof(*state, values);
    ASSERT_EQ(capture(declarations, *state), "captured");
    const auto other_size = factory->createVector(static_cast<svmp::FE::GlobalIndex>(size + 1u));
    EXPECT_EQ(capture(declarations, *other_size),
              "invalid_argument: Dynamic-contact operator-stage retention requires the current full FE state layout.");
    const std::vector<svmp::FE::level_set::FunctionalGroupDeclaration> without_contact{
        contactDeclaration({})};
    EXPECT_EQ(capture(without_contact, *state),
              "invalid_argument: Dynamic-contact operator-stage retention requires at least one declared "
              "level-set/velocity field pair.");
    auto invalid = declaration;
    invalid.fields.front().requirement.field = svmp::FE::INVALID_FIELD_ID;
    EXPECT_EQ(capture(std::vector<svmp::FE::level_set::FunctionalGroupDeclaration>{invalid}, *state),
              "invalid_argument: Dynamic-contact operator-stage retention found an invalid field.");

    // Owned rows through a sparse test vector: reversed, or without row 0 of
    // the level-set slice.
    const auto sparse = [&](std::vector<svmp::FE::GlobalIndex> rows) {
        std::unordered_map<svmp::FE::GlobalIndex, Real> local;
        for (const auto row : rows) {
            local.emplace(row, values[static_cast<std::size_t>(row)]);
        }
        auto vector = std::make_unique<systems::testing::BoundaryReductionSparseReadVector>(
            static_cast<svmp::FE::GlobalIndex>(size), std::move(local));
        vector->certifyOwnedRows(std::move(rows));
        return vector;
    };
    std::vector<svmp::FE::GlobalIndex> all_rows(size);
    std::iota(all_rows.begin(), all_rows.end(), svmp::FE::GlobalIndex{0});
    EXPECT_EQ(capture(declarations, *sparse(all_rows)), "captured");
    auto reversed_rows = all_rows;
    std::reverse(reversed_rows.begin(), reversed_rows.end());
    EXPECT_EQ(capture(declarations, *sparse(reversed_rows)),
              "runtime_error: Dynamic-contact operator-stage retention requires strictly ordered, unique, in-range "
              "backend-owned rows.");
    auto missing_rows = all_rows;
    missing_rows.erase(missing_rows.begin() + system.fieldDofOffset(level_set));
    EXPECT_EQ(capture(declarations, *sparse(missing_rows)),
              "runtime_error: [svMultiPhysics::Application] Dynamic-contact operator-stage retention requires every "
              "requested FE row to have exactly one backend owner.");
    auto not_finite = values;
    not_finite[static_cast<std::size_t>(system.fieldDofOffset(transported)) + 1u] =
        std::numeric_limits<Real>::quiet_NaN();
    const auto not_finite_state = factory->createVector(static_cast<svmp::FE::GlobalIndex>(size));
    ts::test::setVectorByDof(*not_finite_state, not_finite);
    EXPECT_EQ(capture(declarations, *not_finite_state),
              "runtime_error: [svMultiPhysics::Application] Dynamic-contact operator-stage retention reconstructed a "
              "non-finite owned value.");

    const auto captured =
        systems::captureFieldSlicesCollectively(system, svmp::FE::level_set::interfaceStageCapturedFields(declarations, {}), *state,
                                                one_rank, free_surface::contactStageSliceTexts);
    const auto overlay = [&](const auto& snapshot, std::size_t stage_size) {
        std::vector<Real> stage(stage_size, Real{0.0});
        try {
            systems::overlayFieldSlices(system, svmp::FE::level_set::interfaceStageCapturedFields(declarations, {}), snapshot, stage,
                                        free_surface::contactStageSliceTexts);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string("overlaid");
    };
    EXPECT_EQ(overlay(captured, size), "overlaid");
    EXPECT_EQ(overlay(captured, size + 1u),
              "Dynamic-contact operator-stage snapshot does not match the current full FE state size.");
    auto fewer = captured;
    fewer.slices.pop_back();
    EXPECT_EQ(overlay(fewer, size), "Dynamic-contact operator-stage snapshot has stale field coverage.");
    auto longer = captured;
    longer.slices.front().values.push_back(Real{1.0});
    EXPECT_EQ(overlay(longer, size),
              "Dynamic-contact operator-stage snapshot has stale field layout or invalid retained values.");
    auto infinite = captured;
    infinite.slices.back().values.front() = std::numeric_limits<Real>::infinity();
    EXPECT_EQ(overlay(infinite, size),
              "Dynamic-contact operator-stage snapshot has stale field layout or invalid retained values.");
}

namespace {

using Level = svmp::FE::systems::OperatorStageMeasurementMetadata;

// The texts of the capture and of the contact-stage resolver.
const std::string kIncompleteCapture =
    "Dynamic-contact generalized-alpha provenance requires one complete "
    "temporal-order-one candidate-stage observation.";
const std::string kInconsistentCapture =
    "Dynamic-contact generalized-alpha provenance has inconsistent scheme "
    "parameters or stage times.";
const std::string kUnexpectedCapture =
    "Endpoint contact-stage construction received generalized-alpha "
    "provenance.";
const std::string kMissingCapture =
    "Dynamic-contact generalized-alpha stage construction is missing its "
    "authentic candidate-stage provenance.";
const std::string kStaleCapture =
    "Dynamic-contact generalized-alpha stage provenance is stale for the "
    "current candidate step.";

/// A level whose parameter @p index is moved by @p delta.
Level withMovedParameter(Level level, std::size_t index, Real delta)
{
    level.integrator_parameters.at(index).second += delta;
    return level;
}

} // namespace

// The capture of an operator stage of a run whose row requires exact capture
// accepts exactly a complete stage of the run's row, at alpha_f = 1 too.  Every
// other observation is refused with one text (another row's endpoint level, a
// level of temporal order 2 with the row the integrator answers for that order,
// step 0, attempt -1, no state or rate vector, no stage stamp, a time that is
// not finite, a step of zero length, an exact-capture level without
// parameters), and a stage whose end, stage or rate time or parameters disagree
// with another is refused with a second text; both are std::invalid_argument.
TEST(OperatorStageCapture, CaptureRefusesAnIncompleteOrInconsistentStageWithItsText)
{
    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    const ts::test::IssuedAttempt attempt{
        .step = 3u, .attempt = 1u, .start = 0.2, .end = 0.2 + 0.1, .dt = 0.1};
    const auto observe = [&](Level level) {
        return ts::test::issuedObservation(
            std::move(level), {}, state.get(), rate.get(),
            ts::CandidateStageMeshRevision{.geometry_revision = 11u});
    };
    const auto generalized_alpha = [&](auto edit) {
        auto level = ts::test::issuedParameterLevel(0.5, attempt);
        edit(level);
        return observe(std::move(level));
    };
    const auto capture = [](const ts::CandidateStageObservation& observation) {
        try {
            (void)captureOf(observation);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string("captured");
    };
    const auto ready = generalized_alpha([](Level&) {});
    const Real nan = std::numeric_limits<Real>::quiet_NaN();

    std::vector<std::pair<std::string, ts::CandidateStageObservation>> incomplete;
    incomplete.emplace_back("backward-Euler level",
                            observe(ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler, attempt)));
    incomplete.emplace_back("DG0 level", observe(ts::test::issuedEndpointLevel(ts::SchemeKind::DG0, attempt)));
    incomplete.emplace_back("temporal order 2", generalized_alpha([](Level& level) {
                                level.temporal_order = 2;
                                level.capabilities = ts::test::issuedRow(ts::SchemeKind::GeneralizedAlpha, 2).capabilities;
                            }));
    incomplete.emplace_back("step 0",
                            generalized_alpha([](Level& level) { level.prospective_accepted_step = 0u; }));
    {
        auto observation = ready;
        // The word the time loop issues for an attempt of -1.
        observation.time_level.prospective_attempt = static_cast<std::uint64_t>(-1);
        incomplete.emplace_back("attempt -1", observation);
    }
    {
        auto observation = ready;
        observation.state_vector = nullptr;
        incomplete.emplace_back("no state vector", observation);
    }
    {
        auto observation = ready;
        observation.rate_vector = nullptr;
        incomplete.emplace_back("no rate vector", observation);
    }
    {
        auto observation = ready;
        observation.time_level.expected_stage_geometry.reset();
        incomplete.emplace_back("no stage stamp", observation);
    }
    incomplete.emplace_back("start time not finite",
                            generalized_alpha([&](Level& level) { level.step_start_time = nan; }));
    incomplete.emplace_back("stage time not finite",
                            generalized_alpha([&](Level& level) { level.state_time = nan; }));
    incomplete.emplace_back("step of zero length", generalized_alpha([](Level& level) { level.dt = 0.0; }));
    incomplete.emplace_back("exact-capture level without parameters", generalized_alpha([](Level& level) {
                                level.integrator_parameters.clear();
                            }));
    // The capture's readiness also refuses vectors of another size (with the
    // completeness text) and one vector for both state and rate.
    const auto other_size = factory->createVector(5);
    {
        auto observation = ready;
        observation.state_vector = other_size.get();
        incomplete.emplace_back("state vector of another size", observation);
    }
    {
        auto observation = ready;
        observation.rate_vector = observation.state_vector;
        incomplete.emplace_back("one vector for state and rate", observation);
    }
    for (const auto& [name, observation] : incomplete) {
        EXPECT_EQ(capture(observation), kIncompleteCapture) << name;
    }

    std::vector<std::pair<std::string, ts::CandidateStageObservation>> inconsistent;
    inconsistent.emplace_back("end time not start + dt",
                              generalized_alpha([](Level& level) { level.step_end_time += 1.0e-3; }));
    inconsistent.emplace_back("stage time moved", generalized_alpha([](Level& level) { level.state_time += 1.0e-3; }));
    inconsistent.emplace_back("rate time moved", generalized_alpha([](Level& level) { level.rate_time += 1.0e-3; }));
    inconsistent.emplace_back("gamma outside the family", generalized_alpha([](Level& level) {
                                  level = withMovedParameter(std::move(level), 2u, 0.125);
                              }));
    inconsistent.emplace_back("alpha_m outside the family", generalized_alpha([](Level& level) {
                                  level = withMovedParameter(std::move(level), 0u, 1.0e-6);
                              }));
    for (const auto& [name, observation] : inconsistent) {
        EXPECT_EQ(capture(observation), kInconsistentCapture) << name;
    }

    EXPECT_EQ(capture(ready), "captured");
    EXPECT_EQ(capture(observe(ts::test::issuedParameterLevel(0.0, attempt))),
              "captured")
        << "alpha_f = 1";
    const auto captured = captureOf(ready);
    EXPECT_EQ(captured.time_level, ready.time_level);
    EXPECT_EQ(captured.stamp, *ready.time_level.expected_stage_geometry);
}

// The contact stage of each integrator, with and without a captured stage: the
// attempt's endpoint for an integrator whose stage is the endpoint (backward
// Euler, BDF2, VSVO-BDF), refused when a captured stage is given; the captured
// stage for generalized-alpha, refused when none is given; refused for every
// other integrator.  A captured stage of another step, attempt, start, step
// length or end is stale.  Every refusal is std::logic_error with its text.
TEST(OperatorStageCapture, ResolverTakesTheEndpointOrTheCapturedStageOfEachIntegrator)
{
    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    const ts::test::IssuedAttempt attempt{
        .step = 3u, .attempt = 1u, .start = fromBits(kT12), .end = fromBits(kT125), .dt = fromBits(kRemainder)};
    const auto history = attemptClock(kT12, kRemainder, kT125, 2);
    const auto level = ts::test::issuedParameterLevel(0.5, attempt);
    const std::optional<ts::CandidateStageObservation> captured =
        ts::test::issuedObservation(level, {}, state.get(), rate.get());
    const std::optional<ts::CandidateStageObservation> none;
    const auto resolve = [&](ts::SchemeKind scheme, const ts::TimeHistory& clock, int attempt_index,
                             const std::optional<ts::CandidateStageObservation>& stage_capture) {
        try {
            const auto stage = resolveContactStage(scheme, clock, attempt_index, stage_capture);
            if (stage.integrator_parameters.empty()) {
                EXPECT_EQ(realBits(stage.state_time), realBits(clock.attemptEndTime()));
                EXPECT_EQ(realBits(stage.stage_fraction), kOne);
                // The attempt's endpoint level, with the integrator's row and name.
                const auto run_row = ts::test::issuedRow(scheme);
                EXPECT_EQ(stage, ts::endpointTimeLevel(run_row.capabilities, run_row.record_name, 1, clock,
                                                       attempt_index));
                return std::string("endpoint");
            }
            EXPECT_EQ(realBits(stage.state_time), realBits(level.state_time));
            EXPECT_EQ(realBits(stage.stage_fraction), realBits(level.stage_fraction));
            EXPECT_EQ(stage, stage_capture->time_level);
            return std::string("captured");
        } catch (const std::logic_error& error) {
            return std::string(error.what());
        }
    };
    for (const auto scheme : ts::test::kSchemeKinds) {
        SCOPED_TRACE(std::string(ts::test::issuedRow(scheme).record_name));
        const bool endpoint = scheme == ts::SchemeKind::BackwardEuler || scheme == ts::SchemeKind::BDF2 ||
                              scheme == ts::SchemeKind::VSVO_BDF;
        const bool exact = scheme == ts::SchemeKind::GeneralizedAlpha;
        EXPECT_EQ(resolve(scheme, history, 1, none), endpoint ? "endpoint" : kMissingCapture);
        EXPECT_EQ(resolve(scheme, history, 1, captured),
                  endpoint ? kUnexpectedCapture : exact ? std::string("captured") : kMissingCapture);
    }

    struct Clock {
        const char* name;
        Real start;
        Real dt;
        Real end;
        int step_index;
    };
    const Real start = fromBits(kT12);
    const Real dt = fromBits(kRemainder);
    const Real end = fromBits(kT125);
    const std::vector<Clock> stale{
        {"another step", start, dt, end, 3},
        {"another start", start + 1.0e-3, dt, end, 2},
        {"another step length", start, dt * 1.01, end, 2},
        {"another end", start, dt, end + 1.0e-3, 2},
    };
    for (const auto& row : stale) {
        ts::TimeHistory moved;
        moved.setTime(row.start);
        moved.setAttemptInterval(row.dt, row.end);
        moved.setStepIndex(row.step_index);
        EXPECT_EQ(resolve(ts::SchemeKind::GeneralizedAlpha, moved, 1, captured), kStaleCapture) << row.name;
    }
    EXPECT_EQ(resolve(ts::SchemeKind::GeneralizedAlpha, history, 2, captured), kStaleCapture) << "another attempt";
    EXPECT_EQ(resolve(ts::SchemeKind::GeneralizedAlpha, history, 0, captured), kStaleCapture) << "an earlier attempt";
}

// The provenance an accepted contact stage is evaluated with: a stage fraction
// in (0, 1], a finite stage time, a finite, nonnegative step length, nonzero
// state revisions and, with integrator parameters, parameters inside the
// integrator's family that agree with the stage fraction and the step length.
// Otherwise the evaluation refuses with one text before it reads any geometry;
// an admissible provenance reaches the geometry, which this system has none of.
TEST(OperatorStageCapture, StageEvaluationRefusesAnIncompleteProvenance)
{
    namespace systems = svmp::FE::systems;
    auto scalar = std::make_shared<svmp::FE::spaces::H1Space>(svmp::FE::ElementType::Tetra4, 1);
    auto vector = std::make_shared<svmp::FE::spaces::ProductSpace>(scalar, 3);
    systems::FESystem system(std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>());
    const auto level_set = system.addField(systems::FieldSpec{.name = "phi", .space = scalar, .components = 1});
    const auto transported = system.addField(systems::FieldSpec{.name = "u", .space = vector, .components = 3});
    system.setup();
    auto declaration = contactDeclaration({1});
    declaration.interface.level_set_field = level_set;
    declaration.fields.front().requirement.field = transported;
    const std::vector<svmp::FE::level_set::FunctionalGroupDeclaration> declarations{declaration};
    const std::vector<Real> solution(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);

    const std::string incomplete =
        "[svMultiPhysics::Application] Accepted contact-stage provenance is incomplete.";
    const std::string evaluated =
        "[svMultiPhysics::Application] Accepted contact-stage recording requires an authoritative geometry "
        "snapshot on every rank.";
    const auto evaluate = [&](const Level& level, Real step_length, std::uint64_t previous = 3u,
                              std::uint64_t endpoint = 5u) {
        try {
            const std::vector<ts::AttemptStageState> points{{.level = level, .state = solution}};
            (void)svmp::FE::level_set::evaluateAcceptedInterfaceStages(system, declarations, points, nullptr,
                                                                       step_length, previous, endpoint, {});
        } catch (const std::runtime_error& error) {
            return std::string(error.what());
        }
        return std::string("no geometry read");
    };
    const ts::test::IssuedAttempt attempt{.step = 2u, .attempt = 0u, .start = 0.05, .end = 0.1, .dt = 0.05};
    const auto generalized_alpha = ts::test::issuedParameterLevel(0.5, attempt);
    const auto endpoint = ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler, attempt);
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    const auto edited = [](Level level, auto edit) {
        edit(level);
        return level;
    };

    EXPECT_EQ(evaluate(generalized_alpha, 0.05), evaluated);
    EXPECT_EQ(evaluate(ts::test::issuedParameterLevel(0.0, attempt), 0.05), evaluated) << "alpha_f = 1";
    EXPECT_EQ(evaluate(endpoint, 0.05), evaluated);
    EXPECT_EQ(evaluate(ts::endpointTimeLevel(Real{0.1}), 0.0), evaluated) << "a state no attempt produced";
    EXPECT_EQ(evaluate(ts::endpointTimeLevel(Real{0.1}), 0.05), evaluated) << "a steady state";

    const std::vector<std::pair<std::string, std::pair<Level, Real>>> refused{
        {"stage fraction 0", {edited(endpoint, [](Level& level) { level.stage_fraction = 0.0; }), 0.05}},
        {"stage fraction above 1",
         {edited(endpoint, [](Level& level) { level.stage_fraction = std::nextafter(1.0, 2.0); }), 0.05}},
        {"stage fraction not finite", {edited(endpoint, [&](Level& level) { level.stage_fraction = nan; }), 0.05}},
        {"stage time not finite", {edited(endpoint, [&](Level& level) { level.state_time = nan; }), 0.05}},
        {"negative step length", {endpoint, -0.05}},
        {"step length not finite", {endpoint, nan}},
        {"parameters outside the family", {withMovedParameter(generalized_alpha, 2u, 0.125), 0.05}},
        {"stage fraction not the alpha_f parameter",
         {edited(generalized_alpha, [](Level& level) { level.stage_fraction += 1.0e-6; }), 0.05}},
        {"step length not the dt parameter", {generalized_alpha, 0.05 * 1.01}},
    };
    for (const auto& [name, row] : refused) {
        EXPECT_EQ(evaluate(row.first, row.second), incomplete) << name;
    }
    EXPECT_EQ(evaluate(endpoint, 0.05, 0u, 5u), incomplete) << "no previous state revision";
    EXPECT_EQ(evaluate(endpoint, 0.05, 3u, 0u), incomplete) << "no endpoint state revision";
    // The level's times are all finite on every level an evaluation receives;
    // a start time that is not is refused with the same text.
    EXPECT_EQ(evaluate(edited(endpoint, [&](Level& level) { level.step_start_time = nan; }), 0.05), incomplete)
        << "start time not finite";
}
