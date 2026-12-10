/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Physics/Formulations/NavierStokes/FreeSurface/ContactLineStageObservables.h"
#include "Physics/Formulations/NavierStokes/FreeSurface/ContactOperatorStageCapture.h"

#include "FE/Backends/Interfaces/BackendFactory.h"
#include "FE/Backends/Interfaces/GenericVector.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/SummationRounding.h"
#include "FE/Tests/Support/QuadCutSnapshotFixture.h"
#include "FE/Tests/Unit/Forms/FormsTestHelpers.h"
#include "FE/Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"

#include <gtest/gtest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ts = svmp::FE::timestepping;
namespace interfaces = svmp::FE::interfaces;
using svmp::FE::Real;
using Provenance =
    svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceFirstOrderGeneralizedAlphaProvenance;

namespace {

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
    ts::CandidateStageObservation observation;
    observation.scheme = ts::SchemeKind::GeneralizedAlpha;
    observation.temporal_order = 1;
    observation.step_index = 3;
    observation.attempt_index = 1;
    observation.step_start_time = 0.2;
    observation.dt = 0.1;
    observation.step_end_time = 0.2 + 0.1;
    observation.state_time = 0.2 + provenance.alpha_f * 0.1;
    observation.rate_time = 0.2 + provenance.alpha_m * 0.1;
    observation.generalized_alpha = ts::GeneralizedAlphaStageMetadata{
        .alpha_f = provenance.alpha_f,
        .alpha_m = provenance.alpha_m,
        .gamma = provenance.gamma,
    };
    observation.mesh_revision = ts::CandidateStageMeshRevision{
        .geometry_revision = 11u,
        .topology_revision = 12u,
        .ownership_revision = 13u,
        .numbering_revision = 14u,
    };
    observation.state_vector = state;
    observation.rate_vector = rate;
    return observation;
}

} // namespace

TEST(OperatorStageCapture, GeneralizedAlphaProvenanceIsTheRhoInfinityFamily)
{
    const auto valid = rhoInfinityHalf(0.1);
    EXPECT_TRUE(svmp::Physics::formulations::navier_stokes::free_surface::firstOrderGeneralizedAlphaContactProvenanceValid(valid));

    auto other_alpha_m = valid;
    other_alpha_m.alpha_m += Real{1.0e-6};
    EXPECT_FALSE(
        svmp::Physics::formulations::navier_stokes::free_surface::firstOrderGeneralizedAlphaContactProvenanceValid(other_alpha_m));
    auto small_alpha_f = valid;
    small_alpha_f.alpha_f = Real{0.4};
    EXPECT_FALSE(
        svmp::Physics::formulations::navier_stokes::free_surface::firstOrderGeneralizedAlphaContactProvenanceValid(small_alpha_f));
    auto no_step = valid;
    no_step.dt = Real{0.0};
    EXPECT_FALSE(svmp::Physics::formulations::navier_stokes::free_surface::firstOrderGeneralizedAlphaContactProvenanceValid(no_step));

    EXPECT_TRUE(svmp::Physics::formulations::navier_stokes::free_surface::contactStageRealValuesMatch(1.0, 1.0 + 1.0e-14));
    EXPECT_FALSE(svmp::Physics::formulations::navier_stokes::free_surface::contactStageRealValuesMatch(1.0, 1.0 + 1.0e-12));
    EXPECT_FALSE(svmp::Physics::formulations::navier_stokes::free_surface::contactStageRealValuesMatch(
        1.0, std::numeric_limits<Real>::quiet_NaN()));
}

// The contact-stage comparator is the shared FE comparator at factor 512, on
// finite, signed-zero and non-finite operands in both orders.
TEST(OperatorStageCapture, ContactStageComparatorIsTheSharedComparatorAtFactor512)
{
    using svmp::FE::systems::finiteValuesAgree;
    using svmp::Physics::formulations::navier_stokes::free_surface::contactStageRealValuesMatch;
    constexpr Real eps = std::numeric_limits<Real>::epsilon();
    constexpr Real inf = std::numeric_limits<Real>::infinity();
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    const std::vector<std::pair<Real, Real>> rows{
        {1.0, 1.0},
        {Real{0.0}, -Real{0.0}},
        {1.0, 1.0 + 511.0 * eps},
        {1.0, 1.0 + 513.0 * eps},
        {1024.0, 1024.0 + 513.0 * eps * 1024.0},
        {1.0e-20, -1.0e-20},
        {inf, inf},
        {-inf, -inf},
        {inf, 5.0},
        {nan, nan},
        {nan, 1.0},
    };
    for (const auto& [lhs, rhs] : rows) {
        SCOPED_TRACE(::testing::Message() << lhs << " and " << rhs);
        EXPECT_EQ(contactStageRealValuesMatch(lhs, rhs), finiteValuesAgree(lhs, rhs, Real{512.0}));
        EXPECT_EQ(contactStageRealValuesMatch(rhs, lhs), finiteValuesAgree(rhs, lhs, Real{512.0}));
    }
    EXPECT_TRUE(contactStageRealValuesMatch(1.0, 1.0 + 511.0 * eps));
    EXPECT_FALSE(contactStageRealValuesMatch(1.0, 1.0 + 513.0 * eps));
}

TEST(OperatorStageCapture, NonuniformGeneralizedAlphaStagesRequireOneConsistentStepRatio)
{
    using svmp::Physics::formulations::navier_stokes::free_surface::firstOrderGeneralizedAlphaContactProvenanceValid;
    for (const auto stage : {
             Provenance{.alpha_m = 6.0/7, .alpha_f = 2.0/3, .gamma = 5.0/7, .dt = 0.1},
             Provenance{.alpha_m = 9.0/11, .alpha_f = 2.0/3, .gamma = 7.0/11, .dt = 0.2},
             Provenance{.alpha_m = 1.0, .alpha_f = 0.75, .gamma = 0.8, .dt = 0.1},
             Provenance{.alpha_m = 5.0/3, .alpha_f = 1.0, .gamma = 1.0, .dt = 0.2},
         }) {
        EXPECT_TRUE(firstOrderGeneralizedAlphaContactProvenanceValid(stage));
    }
    // Inconsistent coordinates, including a consistent straight-line extension
    // outside the positive step-ratio interval, and an invalid midpoint tuple.
    for (const auto stage : {
             Provenance{.alpha_m = 6.0/7, .alpha_f = 2.0/3, .gamma = 7.0/11, .dt = 0.1},
             Provenance{.alpha_m = 1.0, .alpha_f = 0.75, .gamma = 0.5, .dt = 0.1},
             Provenance{.alpha_m = 0.6, .alpha_f = 0.5, .gamma = 0.6, .dt = 0.1},
         }) {
        EXPECT_FALSE(firstOrderGeneralizedAlphaContactProvenanceValid(stage));
    }
}

TEST(OperatorStageCapture, AcceptedStageRevisionCoversItsInputsAndNotTheSignOfZero)
{
    const std::vector<Real> solution{0.0, 1.5, -2.0};
    const std::vector<Real> negative_zero{-0.0, 1.5, -2.0};
    const auto base = svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageRevision(
        3u, 5u, 7u, 0.25, 1.0, solution);
    EXPECT_NE(base, 0u);
    EXPECT_EQ(base, svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageRevision(
                        3u, 5u, 7u, 0.25, 1.0, negative_zero));
    EXPECT_NE(base, svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageRevision(
                        3u, 6u, 7u, 0.25, 1.0, solution));
    EXPECT_NE(base, svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageRevision(
                        3u, 5u, 7u, 0.5, 1.0, solution));
    EXPECT_NE(base, svmp::Physics::formulations::navier_stokes::free_surface::acceptedContactStageRevision(
                        3u, 5u, 7u, 0.25, 1.0, solution, rhoInfinityHalf(0.1)));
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

    const auto captured =
        svmp::Physics::formulations::navier_stokes::free_surface::makeDynamicContactFirstOrderGeneralizedAlphaObservation(observation);
    EXPECT_EQ(captured.step_index, 3);
    EXPECT_EQ(captured.attempt_index, 1);
    EXPECT_EQ(captured.mesh_revision, *observation.mesh_revision);
    EXPECT_DOUBLE_EQ(captured.provenance.dt, 0.1);
    EXPECT_DOUBLE_EQ(captured.state_time, observation.state_time);
    EXPECT_EQ(captured.contact_wall_boundary_fingerprint, 0u);
    EXPECT_TRUE(captured.operator_stage_state.fields.empty());

    auto stale_time = observation;
    stale_time.state_time += 1.0e-3;
    EXPECT_THROW(
        (void)svmp::Physics::formulations::navier_stokes::free_surface::makeDynamicContactFirstOrderGeneralizedAlphaObservation(stale_time),
        std::invalid_argument);
    auto endpoint_scheme = observation;
    endpoint_scheme.scheme = ts::SchemeKind::BackwardEuler;
    EXPECT_THROW(
        (void)svmp::Physics::formulations::navier_stokes::free_surface::makeDynamicContactFirstOrderGeneralizedAlphaObservation(
            endpoint_scheme),
        std::invalid_argument);
    auto no_state = observation;
    no_state.state_vector = nullptr;
    EXPECT_THROW(
        (void)svmp::Physics::formulations::navier_stokes::free_surface::makeDynamicContactFirstOrderGeneralizedAlphaObservation(no_state),
        std::invalid_argument);
}

TEST(OperatorStageCapture, ResolvesEndpointAndAuthenticGeneralizedAlphaStages)
{
    ts::TimeHistory history;
    history.setTime(0.2);
    history.setDt(0.1);
    history.setStepIndex(2);

    const auto endpoint = svmp::Physics::formulations::navier_stokes::free_surface::resolveFreeSurfaceContactStageTemporalCoordinates(
        ts::SchemeKind::BDF2, history, 0, std::nullopt);
    EXPECT_DOUBLE_EQ(endpoint.stage_time, 0.2 + 0.1);
    EXPECT_DOUBLE_EQ(endpoint.stage_alpha_f, 1.0);
    EXPECT_FALSE(endpoint.first_order_generalized_alpha.has_value());

    const auto factory = ts::test::createTestFactory();
    if (!factory) {
        GTEST_SKIP() << "Requires a serial backend.";
    }
    const auto state = factory->createVector(4);
    const auto rate = factory->createVector(4);
    const auto observation =
        svmp::Physics::formulations::navier_stokes::free_surface::makeDynamicContactFirstOrderGeneralizedAlphaObservation(
            generalizedAlphaStage(state.get(), rate.get()));
    const auto stage = svmp::Physics::formulations::navier_stokes::free_surface::resolveFreeSurfaceContactStageTemporalCoordinates(
        ts::SchemeKind::GeneralizedAlpha, history, 1, observation);
    EXPECT_DOUBLE_EQ(stage.stage_time, observation.state_time);
    EXPECT_DOUBLE_EQ(stage.stage_alpha_f, observation.provenance.alpha_f);
    ASSERT_TRUE(stage.first_order_generalized_alpha.has_value());
    EXPECT_DOUBLE_EQ(stage.first_order_generalized_alpha->alpha_m,
                     observation.provenance.alpha_m);

    // Another attempt, a missing observation, or an endpoint scheme with
    // generalized-alpha provenance are rejected.
    EXPECT_THROW(
        (void)svmp::Physics::formulations::navier_stokes::free_surface::resolveFreeSurfaceContactStageTemporalCoordinates(
            ts::SchemeKind::GeneralizedAlpha, history, 2, observation),
        std::logic_error);
    EXPECT_THROW(
        (void)svmp::Physics::formulations::navier_stokes::free_surface::resolveFreeSurfaceContactStageTemporalCoordinates(
            ts::SchemeKind::GeneralizedAlpha, history, 1, std::nullopt),
        std::logic_error);
    EXPECT_THROW(
        (void)svmp::Physics::formulations::navier_stokes::free_surface::resolveFreeSurfaceContactStageTemporalCoordinates(
            ts::SchemeKind::BackwardEuler, history, 1, observation),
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

free_surface::FreeSurfaceDiscreteFunctionalDeclaration contactDeclaration(
    const std::vector<int>& wall_markers)
{
    free_surface::FreeSurfaceDiscreteFunctionalDeclaration declaration;
    for (const int marker : wall_markers) {
        declaration.parameters.dynamic_contact_coefficients.push_back(
            free_surface::FreeSurfaceDynamicContactCoefficient{.boundary_marker = marker});
    }
    return declaration;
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
        const auto stage = free_surface::resolveFreeSurfaceContactStageTemporalCoordinates(
            row.scheme, history, /*expected_attempt_index=*/0, std::nullopt);
        EXPECT_EQ(realBits(stage.stage_time), row.end);
        EXPECT_EQ(realBits(stage.stage_alpha_f), kOne);
        EXPECT_FALSE(stage.first_order_generalized_alpha.has_value());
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
        ts::CandidateStageObservation observation;
        observation.scheme = ts::SchemeKind::GeneralizedAlpha;
        observation.temporal_order = 1;
        observation.step_index = row.step_index + 1;
        observation.attempt_index = 0;
        observation.step_start_time = fromBits(row.start);
        observation.step_end_time = fromBits(row.end);
        observation.state_time = fromBits(row.state_time);
        observation.rate_time = fromBits(row.rate_time);
        observation.dt = fromBits(row.dt);
        observation.generalized_alpha = ts::GeneralizedAlphaStageMetadata{
            .alpha_f = fromBits(row.alpha_f),
            .alpha_m = fromBits(row.alpha_m),
            .gamma = fromBits(row.gamma),
        };
        observation.mesh_revision = ts::CandidateStageMeshRevision{};
        observation.state_vector = state.get();
        observation.rate_vector = rate.get();

        const auto captured =
            free_surface::makeDynamicContactFirstOrderGeneralizedAlphaObservation(observation);
        const auto history = attemptClock(row.start, row.dt, row.end, row.step_index);
        const auto stage = free_surface::resolveFreeSurfaceContactStageTemporalCoordinates(
            ts::SchemeKind::GeneralizedAlpha, history, /*expected_attempt_index=*/0, captured);
        EXPECT_EQ(realBits(stage.stage_time), row.state_time);
        EXPECT_EQ(realBits(stage.stage_alpha_f), row.alpha_f);
        ASSERT_TRUE(stage.first_order_generalized_alpha.has_value());
        const auto& coordinates = *stage.first_order_generalized_alpha;
        EXPECT_EQ(realBits(coordinates.alpha_m), row.alpha_m);
        EXPECT_EQ(realBits(coordinates.alpha_f), row.alpha_f);
        EXPECT_EQ(realBits(coordinates.gamma), row.gamma);
        EXPECT_EQ(realBits(coordinates.dt), row.dt);
    }
}

// The composite revision of an accepted contact stage, bit for bit: the
// previous, endpoint and snapshot revisions, the stage time and fraction, the
// generalized-alpha presence word, then alpha_m, alpha_f, gamma and dt, then
// the stage solution, each real with -0 written as +0.  Binding the stages to
// the accepted endpoint recomputes each revision with the endpoint revision.
TEST(OperatorStageCapture, AcceptedStageRevisionGoldens)
{
    using free_surface::acceptedContactStageRevision;
    const std::vector<Real> solution{0.0, 1.5, -2.0, -0.0};
    const std::vector<Real> flipped_zeros{-0.0, 1.5, -2.0, 0.0};
    const Provenance half{
        .alpha_m = fromBits(kAlphaMHalf),
        .alpha_f = fromBits(kAlphaFHalf),
        .gamma = fromBits(kGammaHalf),
        .dt = fromBits(kTenth),
    };
    const Real half_stage_time = fromBits(0x3ff1111111111111u);

    // Endpoint stage at the end 1.1 of a step from t = 1.
    EXPECT_EQ(acceptedContactStageRevision(3u, 5u, 7u, fromBits(kT11), 1.0, solution),
              0x3d3a9521c2a9eca6u);
    EXPECT_EQ(acceptedContactStageRevision(3u, 5u, 7u, fromBits(kT11), 1.0, flipped_zeros),
              0x3d3a9521c2a9eca6u);
    // Generalized-alpha stage of the same step.
    EXPECT_EQ(acceptedContactStageRevision(
                  3u, 5u, 7u, half_stage_time, half.alpha_f, solution, half),
              0xeb79e65cd4de0f84u);
    auto swapped = half;
    swapped.alpha_m = half.alpha_f;
    swapped.alpha_f = half.alpha_m;
    EXPECT_EQ(acceptedContactStageRevision(
                  3u, 5u, 7u, half_stage_time, half.alpha_f, solution, swapped),
              0x099ba52f54b1e240u);
    // alpha_f = 1 with its coordinates is not the endpoint stage of the
    // same clock.
    const Provenance unit{.alpha_m = 1.5, .alpha_f = 1.0, .gamma = 1.0, .dt = fromBits(kT07)};
    EXPECT_EQ(acceptedContactStageRevision(3u, 5u, 7u, fromBits(kT09), 1.0, solution, unit),
              0xa0af5c3f1719fceeu);
    EXPECT_EQ(acceptedContactStageRevision(3u, 5u, 7u, fromBits(kT09), 1.0, solution),
              0xe84e32a196cc53b9u);
    // -0 is written as +0 in the stage time and in the coordinates.
    EXPECT_EQ(acceptedContactStageRevision(3u, 5u, 7u, 0.0, 1.0, solution),
              0x59e11fc5fb37c0f4u);
    EXPECT_EQ(acceptedContactStageRevision(3u, 5u, 7u, -0.0, 1.0, solution),
              0x59e11fc5fb37c0f4u);
    auto zero_step = half;
    zero_step.dt = 0.0;
    EXPECT_EQ(acceptedContactStageRevision(
                  3u, 5u, 7u, half_stage_time, half.alpha_f, solution, zero_step),
              0x91d1bfba855c1606u);
    zero_step.dt = -0.0;
    EXPECT_EQ(acceptedContactStageRevision(
                  3u, 5u, 7u, half_stage_time, half.alpha_f, solution, zero_step),
              0x91d1bfba855c1606u);
    // One -0 at a time.  The words are mixed by xor and then a multiply by an
    // odd constant, so a sign flip changes only the top bit of the revision
    // and two flips cancel: the two rows above with a -0 time or step and the
    // -0 of `solution` would match without the normalization.  Each row below
    // has exactly one -0 (`solution` alone has one, in its last entry).
    const std::vector<Real> positive_zeros{0.0, 1.5, -2.0, 0.0};
    EXPECT_EQ(acceptedContactStageRevision(3u, 5u, 7u, -0.0, 1.0, positive_zeros),
              0x59e11fc5fb37c0f4u);
    EXPECT_EQ(acceptedContactStageRevision(
                  3u, 5u, 7u, half_stage_time, half.alpha_f, positive_zeros, zero_step),
              0x91d1bfba855c1606u);

    // Before and after binding to the accepted endpoint revision 11.
    std::vector<free_surface::FreeSurfaceAcceptedContactStageState> stages(2u);
    stages[0].stage_time = fromBits(kT11);
    stages[0].stage_alpha_f = 1.0;
    stages[1].stage_time = half_stage_time;
    stages[1].stage_alpha_f = half.alpha_f;
    stages[1].first_order_generalized_alpha = half;
    for (auto& stage : stages) {
        stage.previous_state_revision = 3u;
        stage.endpoint_state_revision = 5u;
        stage.geometry_revision.snapshot_revision_key = 7u;
        stage.stage_state_revision = acceptedContactStageRevision(
            stage.previous_state_revision,
            stage.endpoint_state_revision,
            stage.geometry_revision.snapshot_revision_key,
            stage.stage_time,
            stage.stage_alpha_f,
            solution,
            stage.first_order_generalized_alpha);
    }
    EXPECT_EQ(stages[0].stage_state_revision, 0x3d3a9521c2a9eca6u);
    EXPECT_EQ(stages[1].stage_state_revision, 0xeb79e65cd4de0f84u);
    free_surface::bindAcceptedFreeSurfaceContactStagesToEndpointRevision(
        stages, 11u, solution, svmp::FE::systems::CollectiveCommunicator{});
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
    const std::vector<free_surface::FreeSurfaceDiscreteFunctionalDeclaration> one_wall{
        contactDeclaration({7})};
    EXPECT_EQ(free_surface::dynamicContactWallBoundaryFingerprint(one_face, one_wall),
              0x1ccd8e7184669dfdu);

    const SingleQuadBoundaryMesh two_faces(/*marker=*/7, /*rank=*/0, /*size=*/1,
                                           /*owner_rank=*/0, /*owned=*/true,
                                           svmp::FE::ElementType::Quad4, {},
                                           /*expose_opposite_face=*/true);
    const std::vector<free_surface::FreeSurfaceDiscreteFunctionalDeclaration> two_walls{
        contactDeclaration({9, 7}), contactDeclaration({7})};
    EXPECT_EQ(free_surface::dynamicContactWallBoundaryFingerprint(two_faces, two_walls),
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
    declaration.level_set_field = level_set;
    declaration.velocity_field = transported;
    const std::vector<free_surface::FreeSurfaceDiscreteFunctionalDeclaration> declarations{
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

    const auto captured = free_surface::captureDynamicContactOperatorStageState(
        system, declarations, *state, systems::CollectiveCommunicator{});
    ASSERT_EQ(captured.full_state_size, static_cast<svmp::FE::GlobalIndex>(size));
    ASSERT_EQ(captured.fields.size(), 2u);
    for (const auto& field : captured.fields) {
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
    free_surface::overlayDynamicContactOperatorStageState(system, declarations, captured, stage);
    for (std::size_t i = 0u; i < size; ++i) {
        SCOPED_TRACE(i);
        EXPECT_EQ(realBits(stage[i]), realBits(retained(i) ? exact[i] : interpolated[i]));
    }
    EXPECT_EQ(realBits(stage[level_set_offset + 1u]), 0x8000000000000000u);
    EXPECT_EQ(realBits(stage[transported_offset + 2u]), 0x8000000000000000u);
}
