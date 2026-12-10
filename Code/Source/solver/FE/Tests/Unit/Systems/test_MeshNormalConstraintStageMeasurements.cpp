/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Core/FEException.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"
#include "Systems/FESystem.h"
#include "Systems/MeshBoundaryRecordSupport.h"
#include "Systems/MeshNormalConstraintStageMeasurements.h"
#include "TimeStepping/MeshNormalStageParticipant.h"
#include "TimeStepping/StepIntegration.h"

#include "Tests/Unit/Forms/FormsTestHelpers.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using svmp::FE::ElementType;
using svmp::FE::FieldId;
using svmp::FE::systems::FESystem;
using svmp::FE::systems::FieldSpec;
using svmp::FE::systems::MeshNormalConstraintStageMeasurementStore;
using svmp::FE::systems::meshNormalConstraintStageMeasurements;
using svmp::FE::timestepping::MeshNormalStageContext;
using svmp::FE::timestepping::MeshNormalStageParticipant;
using svmp::FE::timestepping::SchemeKind;
using svmp::FE::timestepping::StepHook;

std::shared_ptr<svmp::FE::forms::test::SingleTetraMeshAccess> tetraMesh()
{
    return std::make_shared<svmp::FE::forms::test::SingleTetraMeshAccess>();
}

// An FE system with a mesh-displacement and a velocity field and no
// mesh-normal constraint.
struct TwoVectorFields {
    std::shared_ptr<svmp::FE::spaces::H1Space> scalar =
        std::make_shared<svmp::FE::spaces::H1Space>(ElementType::Tetra4, /*order=*/1);
    std::shared_ptr<svmp::FE::spaces::ProductSpace> vector =
        std::make_shared<svmp::FE::spaces::ProductSpace>(scalar, /*components=*/3);
    FESystem system{tetraMesh()};
    FieldId displacement{};
    FieldId velocity{};

    TwoVectorFields()
    {
        displacement = system.addField(
            FieldSpec{.name = "mesh_displacement", .space = vector, .components = 3});
        velocity = system.addField(
            FieldSpec{.name = "u", .space = vector, .components = 3});
        system.setup();
    }
};

std::string invalidArgumentMessage(const std::function<void()>& call)
{
    try {
        call();
    } catch (const svmp::FE::InvalidArgumentException& error) {
        return error.what();
    }
    return {};
}

} // namespace

TEST(MeshNormalConstraintStageMeasurements, ReadOnlyAccessDoesNotCreateRecords)
{
    FESystem system(tetraMesh());
    const FESystem& const_system = system;
    const auto records = meshNormalConstraintStageMeasurements(const_system);
    EXPECT_TRUE(records.fittedALENormalOperatorStageMeasurementDeclarations().empty());
    EXPECT_TRUE(records.pendingFittedALENormalOperatorStageMeasurements().empty());
    EXPECT_TRUE(records.fittedALENormalOperatorStageMeasurementHistory().empty());
    EXPECT_EQ(system.findAttachment<MeshNormalConstraintStageMeasurementStore>(), nullptr);
}

TEST(MeshNormalConstraintStageMeasurements, RecordsAreOneAttachmentOfTheSystem)
{
    FESystem system(tetraMesh());
    auto records = meshNormalConstraintStageMeasurements(system);
    const auto* store = system.findAttachment<MeshNormalConstraintStageMeasurementStore>();
    ASSERT_NE(store, nullptr);
    EXPECT_TRUE(records.fittedALENormalOperatorStageMeasurementDeclarations().empty());
    records.discardPendingFittedALENormalOperatorStageMeasurements();
    EXPECT_TRUE(records.pendingFittedALENormalOperatorStageMeasurements().empty());
    (void)meshNormalConstraintStageMeasurements(system);
    EXPECT_EQ(system.findAttachment<MeshNormalConstraintStageMeasurementStore>(), store);
    EXPECT_FALSE(store->declarations_frozen);
    EXPECT_FALSE(store->transaction_active);
}

TEST(MeshNormalConstraintStageMeasurements, StageConsensusIncludesTheEffectiveGamma)
{
    namespace systems = svmp::FE::systems;
    namespace ts = svmp::FE::timestepping;
    const auto tokens = [](const auto& stage) {
        systems::record_support::MeshBoundaryConsensusTokens result;
        systems::record_support::appendOperatorStageMeasurementMetadata(result, stage);
        return result;
    };
    // Records of alpha_f = 0.75 and alpha_m = 1 as the parameter level body
    // issues them; the older record carries the gamma of the fallback,
    // 0.5 + alpha_m - alpha_f.
    const auto record = [](double gamma) {
        const auto options = ts::test::schemeOptions(SchemeKind::GeneralizedAlpha);
        return ts::generalizedAlphaTimeLevel(ts::operatorStageCapabilities(options),
                                             ts::operatorStageRecordName(options),
                                             {.alpha_m = 1.0, .alpha_f = 0.75, .gamma = gamma},
                                             /*temporal_order=*/0, /*step=*/0u, /*attempt=*/0u, /*start=*/0.0,
                                             /*end=*/0.0, /*dt=*/0.0, /*state_time=*/0.0, /*rate_time=*/0.0);
    };
    const auto old_record = record(0.5 + 1.0 - 0.75);
    auto new_record = record(0.75);
    EXPECT_EQ(old_record, new_record);
    EXPECT_EQ(tokens(old_record), tokens(new_record));

    new_record = record(0.8);
    EXPECT_NE(old_record, new_record);
    EXPECT_NE(tokens(old_record), tokens(new_record));
}

namespace {

using svmp::FE::Real;
using svmp::FE::timestepping::test::bits;
using svmp::FE::timestepping::test::fromBits;

// First-order generalized-alpha coordinates as the time loop issues them:
// rho_inf = 0.5 on equal steps, rho_inf = 0.5 on a step of
// 0.04999999999999982 after one of 0.1
// (TimeSteppingUtils::generalizedAlphaFirstOrderForStep), and rho_inf = 0
// (alpha_f = 1) on the same shorter step.
constexpr std::uint64_t kAlphaFHalf = 0x3fe5555555555555u;
constexpr std::uint64_t kAlphaMHalf = 0x3feaaaaaaaaaaaabu;
constexpr std::uint64_t kGammaHalf = 0x3fe5555555555557u;
constexpr std::uint64_t kAlphaMHalfShorter = 0x3feb6db6db6db6ddu;
constexpr std::uint64_t kGammaHalfShorter = 0x3fe6db6db6db6db9u;
constexpr std::uint64_t kAlphaMZeroShorter = 0x3ff5555555555552u;

// The clock of a run from t = 1 to 1.25 with dt = 0.1: steps of 0.1, 0.1 and
// the remainder 0.04999999999999982.
constexpr std::uint64_t kOne = 0x3ff0000000000000u;
constexpr std::uint64_t kOnePointOne = 0x3ff199999999999au;
constexpr std::uint64_t kStepTenth = 0x3fb999999999999au;
constexpr std::uint64_t kThirdStepStart = 0x3ff3333333333334u;
constexpr std::uint64_t kThirdStep = 0x3fa9999999999980u;
constexpr std::uint64_t kEnd = 0x3ff4000000000000u;

svmp::FE::systems::OperatorStageMeasurementMetadata endpointStage(
    std::uint64_t start, std::uint64_t end, std::uint64_t dt)
{
    svmp::FE::systems::OperatorStageMeasurementMetadata stage;
    stage.scheme_name = "BackwardEuler";
    stage.temporal_order = 1;
    stage.step_start_time = fromBits(start);
    stage.step_end_time = fromBits(end);
    stage.state_time = fromBits(end);
    stage.rate_time = fromBits(end);
    stage.dt = fromBits(dt);
    return stage;
}

svmp::FE::systems::OperatorStageMeasurementMetadata generalizedAlphaStage(
    std::uint64_t alpha_f,
    std::uint64_t alpha_m,
    std::optional<std::uint64_t> gamma,
    std::uint64_t dt)
{
    svmp::FE::systems::OperatorStageMeasurementMetadata stage;
    stage.scheme_name = "GeneralizedAlphaFirstOrder";
    stage.temporal_order = 1;
    stage.dt = fromBits(dt);
    stage.generalized_alpha = svmp::FE::systems::OperatorStageGeneralizedAlphaMetadata{
        .alpha_f = fromBits(alpha_f),
        .alpha_m = fromBits(alpha_m),
        .gamma = gamma.has_value() ? std::optional<Real>(fromBits(*gamma))
                                   : std::nullopt,
    };
    return stage;
}

// The level the integrator issues under the options of @p scheme for the
// attempt from t = 1 to 1.1 (step 1, attempt 0) at temporal order one, built
// by the endpoint body with the scheme's capability row and record name.
svmp::FE::systems::OperatorStageMeasurementMetadata issuedEndpointLevel(SchemeKind scheme)
{
    namespace ts = svmp::FE::timestepping;
    const auto options = ts::test::schemeOptions(scheme);
    return ts::endpointTimeLevel(ts::operatorStageCapabilities(options), ts::operatorStageRecordName(options), 1, 1u,
                                 0u, fromBits(kOne), fromBits(kOnePointOne), fromBits(kStepTenth));
}

// The level the integrator issues with the parameters @p p for the same
// attempt, built by the parameter body with the parameter scheme's capability
// row and record name; the stage and rate times are those of the time loop.
svmp::FE::systems::OperatorStageMeasurementMetadata
issuedParameterLevel(const svmp::FE::timestepping::utils::GeneralizedAlphaFirstOrderParams& p)
{
    namespace ts = svmp::FE::timestepping;
    const auto options = ts::test::schemeOptions(SchemeKind::GeneralizedAlpha);
    const double start = fromBits(kOne);
    const double dt = fromBits(kStepTenth);
    const double end = fromBits(kOnePointOne);
    return ts::generalizedAlphaTimeLevel(ts::operatorStageCapabilities(options), ts::operatorStageRecordName(options),
                                         p, 1, 1u, 0u, start, end, dt,
                                         ts::utils::stageCoordinateTime(p.alpha_f, start, dt, end),
                                         ts::utils::stageCoordinateTime(p.alpha_m, start, dt, end));
}

// The same, with the parameters of the spectral radius @p rho_inf on equal steps.
svmp::FE::systems::OperatorStageMeasurementMetadata issuedParameterLevel(double rho_inf)
{
    return issuedParameterLevel(svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(rho_inf));
}

// @p value moved by @p ulps machine epsilons of its scale, with the moved
// distance checked against the stores' factor of 64.
double movedByEpsilons(double value, double ulps)
{
    const double eps = std::numeric_limits<double>::epsilon();
    const double out = value + ulps * eps * std::max(1.0, std::abs(value));
    const double distance = std::abs(out - value) / (eps * std::max({1.0, std::abs(out), std::abs(value)}));
    EXPECT_EQ(distance > 64.0, ulps > 64.0) << value << " moved by " << ulps;
    return out;
}

} // namespace

// The time 1/|a_0| of the rate stencil at a recorded stage, bit for bit: the
// endpoint form state_time - step_start_time (not dt), and the
// generalized-alpha form effectiveGamma() * alpha_f * dt / alpha_m with its
// fallback gamma = 0.5 + alpha_m - alpha_f when no gamma was recorded.
TEST(OperatorStageMetadata, RateStencilTimeKeepsItsOperandsBitForBit)
{
    using svmp::FE::systems::operatorStageRateStencilTime;
    struct Row {
        const char* name;
        svmp::FE::systems::OperatorStageMeasurementMetadata stage;
        std::uint64_t rate_stencil_time;
    };
    const std::vector<Row> rows{
        // 1.1 - 1 = 0.10000000000000009, one rounding away from dt = 0.1.
        {"endpoint at t = 1, dt = 0.1",
         endpointStage(kOne, kOnePointOne, kStepTenth), 0x3fb99999999999a0u},
        {"endpoint, second step of 0.1",
         endpointStage(kOnePointOne, kThirdStepStart, kStepTenth), 0x3fb99999999999a0u},
        {"endpoint, shorter third step",
         endpointStage(kThirdStepStart, kEnd, kThirdStep), kThirdStep},
        // A step that ends at the requested end 0.9, while 0.2 + 0.7
        // rounds to 0.8999999999999999.
        {"endpoint from 0.2 to the requested end 0.9",
         endpointStage(0x3fc999999999999au, 0x3feccccccccccccdu, 0x3fe6666666666666u),
         0x3fe6666666666666u},
        {"generalized-alpha rho_inf = 0.5",
         generalizedAlphaStage(kAlphaFHalf, kAlphaMHalf, kGammaHalf, kStepTenth),
         0x3fab4e81b4e81b50u},
        {"generalized-alpha rho_inf = 0.5, fallback gamma",
         generalizedAlphaStage(kAlphaFHalf, kAlphaMHalf, std::nullopt, kStepTenth),
         0x3fab4e81b4e81b50u},
        {"generalized-alpha rho_inf = 0.5, shorter step",
         generalizedAlphaStage(kAlphaFHalf, kAlphaMHalfShorter, kGammaHalfShorter, kThirdStep),
         0x3f9c71c71c71c701u},
        // The fallback is the equal-step gamma, not the recorded
        // nonuniform one.
        {"generalized-alpha rho_inf = 0.5, shorter step, fallback gamma",
         generalizedAlphaStage(kAlphaFHalf, kAlphaMHalfShorter, std::nullopt, kThirdStep),
         0x3f9b7f0d4629b7d4u},
        // alpha_f = 1 is still a generalized-alpha stage: gamma dt / alpha_m,
        // not dt.
        {"generalized-alpha alpha_f = 1",
         generalizedAlphaStage(kOne, 0x3ff8000000000000u, kOne, kStepTenth),
         0x3fb1111111111111u},
        {"generalized-alpha alpha_f = 1, shorter step",
         generalizedAlphaStage(kOne, kAlphaMZeroShorter, kOne, kThirdStep),
         0x3fa3333333333323u},
    };
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        EXPECT_EQ(bits(operatorStageRateStencilTime(row.stage)), row.rate_stencil_time);
    }
    EXPECT_NE(bits(operatorStageRateStencilTime(rows[0].stage)), kStepTenth);
    EXPECT_NE(bits(operatorStageRateStencilTime(rows[8].stage)), kStepTenth);

    // The fallback gamma itself, on equal and on unequal steps.
    EXPECT_EQ(bits(rows[5].stage.generalized_alpha->effectiveGamma()), kGammaHalf);
    EXPECT_EQ(bits(rows[7].stage.generalized_alpha->effectiveGamma()), 0x3fe6186186186187u);
}

// The outcome of the mesh-boundary consensus of an operator-stage record:
// requireMeshBoundaryTokenConsensus agrees exactly when every rank encodes
// the same token words, so equal tokens mean agreement and any differing
// word means disagreement.  This pins which record members decide the
// outcome, not the order of their words.
TEST(OperatorStageMetadata, MeshBoundaryConsensusOutcomes)
{
    namespace systems = svmp::FE::systems;
    using Stage = systems::OperatorStageMeasurementMetadata;
    const auto agree = [](const Stage& lhs, const Stage& rhs) {
        systems::record_support::MeshBoundaryConsensusTokens left;
        systems::record_support::MeshBoundaryConsensusTokens right;
        systems::record_support::appendOperatorStageMeasurementMetadata(left, lhs);
        systems::record_support::appendOperatorStageMeasurementMetadata(right, rhs);
        return left == right;
    };
    const auto next = [](Real& value) {
        value = std::nextafter(value, std::numeric_limits<Real>::infinity());
    };

    // The generalized-alpha level as the parameter body issues it; its
    // parameters are (alpha_m, alpha_f, gamma, dt) in that order.
    namespace ts = svmp::FE::timestepping;
    const auto options = ts::test::schemeOptions(SchemeKind::GeneralizedAlpha);
    auto generalized_alpha = ts::generalizedAlphaTimeLevel(
        ts::operatorStageCapabilities(options), ts::operatorStageRecordName(options),
        {.alpha_m = fromBits(kAlphaMHalf), .alpha_f = fromBits(kAlphaFHalf), .gamma = fromBits(kGammaHalf)},
        /*temporal_order=*/1, /*step=*/3u, /*attempt=*/1u, fromBits(kOne), fromBits(kOnePointOne),
        fromBits(kStepTenth), fromBits(0x3ff1111111111111u), fromBits(0x3ff1555555555555u));
    constexpr std::size_t kAlphaM = 0;
    constexpr std::size_t kAlphaF = 1;
    constexpr std::size_t kGamma = 2;
    generalized_alpha.state_revision = 0x5151u;
    generalized_alpha.rate_revision = 0x5252u;
    generalized_alpha.derivative_fields = {1, 2};
    auto endpoint = endpointStage(kOne, kOnePointOne, kStepTenth);
    endpoint.prospective_accepted_step = 3u;
    endpoint.state_revision = 0x5151u;
    endpoint.rate_revision = 0x5252u;
    endpoint.derivative_fields = {1, 2};

    struct Row {
        const char* name;
        std::function<void(Stage&)> change;
        bool agrees;
        bool generalized_alpha_only;
    };
    const std::vector<Row> rows{
        {"identical record", [](Stage&) {}, true, false},
        {"rank-local geometry stamp",
         [](Stage& s) {
             s.expected_stage_geometry =
                 systems::OperatorStageGeometryMetadata{.geometry_revision = 11u};
         },
         true, false},
        {"gamma missing, equal to its fallback",
         [&](Stage& s) {
             auto& p = s.integrator_parameters;
             p[kGamma].second = Real{0.5} + p[kAlphaM].second - p[kAlphaF].second;
         },
         true, true},
        {"alpha_f", [&](Stage& s) { next(s.integrator_parameters[kAlphaF].second); }, false, true},
        {"alpha_m", [&](Stage& s) { next(s.integrator_parameters[kAlphaM].second); }, false, true},
        {"gamma", [&](Stage& s) { next(s.integrator_parameters[kGamma].second); }, false, true},
        {"no generalized-alpha coordinates",
         [](Stage& s) { s.integrator_parameters.clear(); }, false, true},
        {"dt", [&](Stage& s) { next(s.dt); }, false, false},
        {"step start time", [&](Stage& s) { next(s.step_start_time); }, false, false},
        {"step end time", [&](Stage& s) { next(s.step_end_time); }, false, false},
        {"state time", [&](Stage& s) { next(s.state_time); }, false, false},
        {"rate time", [&](Stage& s) { next(s.rate_time); }, false, false},
        {"state revision", [](Stage& s) { s.state_revision ^= 1u; }, false, false},
        {"rate revision", [](Stage& s) { s.rate_revision ^= 1u; }, false, false},
        {"accepted step", [](Stage& s) { ++s.prospective_accepted_step; }, false, false},
        {"attempt", [](Stage& s) { ++s.prospective_attempt; }, false, false},
    };
    for (const auto* base : {&generalized_alpha, &endpoint}) {
        for (const auto& row : rows) {
            if (row.generalized_alpha_only && base->integrator_parameters.empty()) {
                continue;
            }
            SCOPED_TRACE(base->scheme_name + ": " + row.name);
            auto changed = *base;
            row.change(changed);
            EXPECT_EQ(agree(*base, changed), row.agrees);
            EXPECT_EQ(agree(changed, *base), row.agrees);
        }
    }

    // A recorded gamma that differs from the fallback disagrees with a
    // record that carries the fallback.
    auto recorded = generalized_alpha;
    recorded.integrator_parameters[kGamma].second = fromBits(kAlphaFHalf);
    auto fallback = generalized_alpha;
    fallback.integrator_parameters[kGamma].second = Real{0.5} +
                                                    fallback.integrator_parameters[kAlphaM].second -
                                                    fallback.integrator_parameters[kAlphaF].second;
    EXPECT_FALSE(agree(recorded, fallback));
    EXPECT_FALSE(agree(fallback, recorded));
}

// The consensus words of a level carry the count of its integrator
// parameters and then each issued value in the issued order, the step entry
// included: equal levels give equal words, and a change of any one value or
// of the count gives different words.
TEST(OperatorStageMetadata, MeshBoundaryConsensusCoversEveryIssuedParameter)
{
    namespace systems = svmp::FE::systems;
    const auto tokens = [](const systems::OperatorStageMeasurementMetadata& level) {
        systems::record_support::MeshBoundaryConsensusTokens result;
        systems::record_support::appendOperatorStageMeasurementMetadata(result, level);
        return result;
    };
    const auto level = issuedParameterLevel(0.5);
    ASSERT_EQ(level.integrator_parameters.size(), 4u);
    EXPECT_EQ(tokens(level), tokens(issuedParameterLevel(0.5)));
    for (std::size_t entry = 0; entry < level.integrator_parameters.size(); ++entry) {
        SCOPED_TRACE(level.integrator_parameters[entry].first);
        auto changed = level;
        auto& value = changed.integrator_parameters[entry].second;
        value = std::nextafter(value, std::numeric_limits<Real>::infinity());
        EXPECT_NE(tokens(changed), tokens(level));
    }
    // A level without parameters encodes the count zero, as an endpoint level does.
    auto without = level;
    without.integrator_parameters.clear();
    EXPECT_NE(tokens(without), tokens(level));
    EXPECT_EQ(tokens(without).size() + level.integrator_parameters.size(), tokens(level).size());
}

TEST(MeshNormalConstraintStageMeasurements, RegistrationRequiresANormalRateRelation)
{
    TwoVectorFields f;
    const auto message = invalidArgumentMessage([&] {
        meshNormalConstraintStageMeasurements(f.system)
            .registerFittedALENormalOperatorStageMeasurement(f.displacement, /*marker=*/3);
    });
    EXPECT_NE(message.find("no matching mesh normal boundary constraint exists for the "
                           "fitted-ALE operator-stage measurement"),
              std::string::npos)
        << message;
    EXPECT_TRUE(meshNormalConstraintStageMeasurements(std::as_const(f.system))
                    .fittedALENormalOperatorStageMeasurementDeclarations()
                    .empty());
}

TEST(MeshNormalConstraintStageMeasurements, SchemeCoverageRequiresASupportedScheme)
{
    using svmp::FE::timestepping::requireMeshNormalStageSchemeCoverage;
    EXPECT_NO_THROW(requireMeshNormalStageSchemeCoverage(0u, false, "BDF2", 2));
    EXPECT_NO_THROW(requireMeshNormalStageSchemeCoverage(3u, true, "BackwardEuler", 1));
    try {
        requireMeshNormalStageSchemeCoverage(2u, false, "BDF2", 2);
        ADD_FAILURE() << "an unsupported scheme was accepted";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()),
                  "[svMultiPhysics::Application] Registered fitted-ALE operator-stage "
                  "normal measurements require a supported temporal-order-one scheme "
                  "before the transient TimeLoop starts; scheme='BDF2' temporal_order=2 "
                  "declaration_count=2. Supported schemes are BackwardEuler, DG0, and "
                  "first-order GeneralizedAlpha.");
    }
}

TEST(MeshNormalConstraintStageMeasurements, ParticipantWithoutMeasurementsHasNoHooks)
{
    TwoVectorFields f;
    MeshNormalStageContext context;
    context.system = &f.system;
    context.stage_capabilities = svmp::FE::timestepping::operatorStageCapabilities(
        svmp::FE::timestepping::test::schemeOptions(SchemeKind::BackwardEuler));
    context.scheme_name = "BackwardEuler";
    int fingerprints = 0;
    context.state_fingerprint = [&](const svmp::FE::backends::GenericVector&) {
        ++fingerprints;
        return std::uint64_t{0};
    };
    MeshNormalStageParticipant participant(context);
    EXPECT_FALSE(participant.evaluate_fitted_ale_operator_stage);
    EXPECT_EQ(participant.fitted_ale_operator_stage_state_size,
              f.system.dofHandler().getNumDofs());
    EXPECT_EQ(participant.hooks(), StepHook::None);
    participant.discardCandidate();
    EXPECT_EQ(fingerprints, 0);

    // Without measurements an unsupported scheme is not an error.
    context.stage_capabilities = svmp::FE::timestepping::operatorStageCapabilities(
        svmp::FE::timestepping::test::schemeOptions(SchemeKind::BDF2));
    context.scheme_name = "BDF2";
    MeshNormalStageParticipant bdf2(context);
    EXPECT_EQ(bdf2.hooks(), StepHook::None);
}

// The neutral identities of a time level, each reported on its own.  Every
// member holds on the backward-Euler, DG0 and generalized-alpha levels the
// integrator issues (also at alpha_f = 1).  Each perturbation turns its
// member false; a non-finite time or stage fraction also fails the identity
// it enters, because no comparison accepts a non-finite operand.
TEST(OperatorStageMetadata, TimeIdentitiesReportEachIdentity)
{
    namespace systems = svmp::FE::systems;
    using Level = systems::OperatorStageMeasurementMetadata;
    // finite_times, positive_step, stage_fraction, shape, end_time,
    // state_time, rate_time, rate_stencil_time
    using Answers = std::array<bool, 8>;
    const auto answers = [](const Level& level) {
        const auto i = systems::operatorStageTimeIdentities(level, 64.0);
        return Answers{i.finite_times, i.positive_step, i.stage_fraction, i.shape,
                       i.end_time,     i.state_time,    i.rate_time,      i.rate_stencil_time};
    };
    constexpr Answers all{true, true, true, true, true, true, true, true};
    const auto backward_euler = issuedEndpointLevel(SchemeKind::BackwardEuler);
    const auto dg0 = issuedEndpointLevel(SchemeKind::DG0);
    const auto rho_half = issuedParameterLevel(0.5);
    const auto alpha_f_one = issuedParameterLevel(0.0);
    ASSERT_EQ(alpha_f_one.stage_fraction, 1.0);
    for (const auto* level : {&backward_euler, &dg0, &rho_half, &alpha_f_one}) {
        SCOPED_TRACE(level->scheme_name + " stage fraction " + std::to_string(level->stage_fraction));
        EXPECT_EQ(answers(*level), all);
    }

    struct Row {
        const char* name;
        Level level;
        Answers expected;
    };
    std::vector<Row> rows;
    {
        auto level = rho_half;
        level.rate_time = std::numeric_limits<double>::infinity();
        rows.push_back({"a non-finite rate time", level, {false, true, true, true, true, true, false, true}});
    }
    {
        auto level = backward_euler;
        level.dt = 0.0;
        level.step_end_time = level.state_time = level.rate_time = level.step_start_time;
        rows.push_back({"dt = 0", level, {true, false, true, true, true, true, true, true}});
    }
    {
        auto level = rho_half;
        level.stage_fraction = 0.0;
        level.state_time = level.step_start_time;
        rows.push_back({"stage fraction 0, with its stage time", level, {true, true, false, true, true, true, true, true}});
    }
    {
        auto level = rho_half;
        level.stage_fraction = std::numeric_limits<double>::quiet_NaN();
        rows.push_back({"stage fraction NaN", level, {true, true, false, true, true, false, true, true}});
    }
    {
        auto level = backward_euler;
        level.integrator_parameters = rho_half.integrator_parameters;
        rows.push_back({"parameters on a level without exact capture", level,
                        {true, true, true, false, true, true, true, true}});
    }
    {
        auto level = backward_euler;
        level.capabilities.exact_capture_required = true;
        rows.push_back({"exact capture without parameters", level, {true, true, true, false, true, true, true, true}});
    }
    {
        auto level = backward_euler;
        level.rate_fraction = 0.5;
        rows.push_back({"rate fraction 1/2 without parameters", level, {true, true, true, false, true, true, true, true}});
    }
    {
        auto level = rho_half;
        level.step_end_time = movedByEpsilons(level.step_end_time, 65.0);
        rows.push_back({"end 65 epsilons off", level, {true, true, true, true, false, true, true, true}});
    }
    {
        auto level = rho_half;
        level.state_time = movedByEpsilons(level.state_time, 65.0);
        rows.push_back({"state time 65 epsilons off", level, {true, true, true, true, true, false, true, true}});
    }
    {
        auto level = rho_half;
        level.rate_time = movedByEpsilons(level.rate_time, 65.0);
        rows.push_back({"rate time 65 epsilons off", level, {true, true, true, true, true, true, false, true}});
    }
    {
        auto level = backward_euler;
        level.state_time = movedByEpsilons(level.state_time, 65.0);
        rows.push_back({"endpoint state time 65 epsilons off", level, {true, true, true, true, true, false, true, true}});
    }
    {
        auto level = rho_half;
        level.rate_stencil_time = 0.0;
        rows.push_back({"rate-stencil time 0", level, {true, true, true, true, true, true, true, false}});
    }
    {
        auto level = rho_half;
        level.step_end_time = movedByEpsilons(level.step_end_time, 60.0);
        level.state_time = movedByEpsilons(level.state_time, 60.0);
        level.rate_time = movedByEpsilons(level.rate_time, 60.0);
        rows.push_back({"every time 60 epsilons off", level, all});
    }
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        EXPECT_EQ(answers(row.level), row.expected);
    }
}

// The store's decisions on the levels the integrator issues: the
// backward-Euler, DG0 and generalized-alpha levels (also at alpha_f = 1) are
// accepted, DG0 although its level certifies neither an endpoint stage nor
// endpoint work, and an inconsistent level is rejected with the text of the
// branch it falls in.  A rejection text follows the parameter shape the
// integrator certifies, so a level whose parameters do not match its answers
// keeps the text of its integrator's branch.
TEST(MeshNormalConstraintStageMeasurements, StageAcceptsEveryObservedLevelAndKeepsItsRejectionTexts)
{
    using Level = svmp::FE::systems::OperatorStageMeasurementMetadata;
    TwoVectorFields f;
    // The level as a participant certifies it: nonzero state and rate
    // revisions and the derivative fields.
    const auto certified = [&](Level level) {
        level.state_revision = 0x5151u;
        level.rate_revision = 0x5252u;
        level.derivative_fields = {f.velocity, f.displacement};
        return level;
    };
    const auto stage = [&](const Level& level) {
        return invalidArgumentMessage([&] {
            meshNormalConstraintStageMeasurements(f.system).stageFittedALENormalOperatorStageMeasurements(
                svmp::FE::systems::SystemStateView{}, level);
        });
    };
    const auto backward_euler = certified(issuedEndpointLevel(SchemeKind::BackwardEuler));
    const auto dg0 = certified(issuedEndpointLevel(SchemeKind::DG0));
    const auto rho_half = certified(issuedParameterLevel(0.5));
    const auto alpha_f_one = certified(issuedParameterLevel(0.0));
    // The DG0 level is endpoint-shaped: no parameters, state = rate = end.
    ASSERT_EQ(dg0.scheme_name, "DG0");
    ASSERT_TRUE(dg0.integrator_parameters.empty());
    ASSERT_FALSE(dg0.capabilities.endpoint_stage);
    ASSERT_EQ(bits(dg0.state_time), bits(dg0.step_end_time));
    ASSERT_EQ(bits(dg0.rate_time), bits(dg0.step_end_time));
    ASSERT_EQ(alpha_f_one.stage_fraction, 1.0);
    for (const auto* level : {&backward_euler, &dg0, &rho_half, &alpha_f_one}) {
        SCOPED_TRACE(level->scheme_name + " stage fraction " + std::to_string(level->stage_fraction));
        EXPECT_EQ(stage(*level), "");
        // Every time within 64 epsilons of its identity is still accepted.
        auto near = *level;
        near.step_end_time = movedByEpsilons(near.step_end_time, 60.0);
        near.state_time = movedByEpsilons(near.state_time, 60.0);
        near.rate_time = movedByEpsilons(near.rate_time, 60.0);
        EXPECT_EQ(stage(near), "");
    }

    const std::string unsupported =
        "v1 requires BackwardEuler, DG0, or GeneralizedAlphaFirstOrder at temporal order one";
    const std::string parameters_invalid =
        "generalized-alpha coordinates must be finite and gamma must be positive";
    const std::string end_time = "step end time is inconsistent with start time plus dt";
    const std::string endpoint_branch =
        "BackwardEuler and DG0 require endpoint state/rate times and no generalized-alpha coordinates";
    const std::string parameters_missing = "GeneralizedAlphaFirstOrder requires alpha_f/alpha_m coordinates";
    const std::string parameter_branch =
        "generalized-alpha state/rate times do not match their alpha-derived operator coordinates";
    struct Row {
        std::string name;
        Level level;
        const std::string* text;
    };
    std::vector<Row> rows;
    const auto with = [&](const char* name, const Level& base, const std::string& text, auto&& edit) {
        auto level = base;
        edit(level);
        rows.push_back({name, std::move(level), &text});
    };
    const auto none = [](Level&) {};
    const auto with_gamma = [&](double gamma) {
        auto p = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
        p.gamma = gamma;
        return certified(issuedParameterLevel(p));
    };
    const double later = 1.0e-6;
    with("a scheme without observed levels", certified(issuedEndpointLevel(SchemeKind::BDF2)), unsupported, none);
    with("temporal order two", dg0, unsupported, [](Level& l) { l.temporal_order = 2; });
    with("prospective step 0", rho_half, unsupported, [](Level& l) { l.prospective_accepted_step = 0u; });
    with("a zero state revision", backward_euler, unsupported, [](Level& l) { l.state_revision = 0u; });
    with("a zero rate revision", rho_half, unsupported, [](Level& l) { l.rate_revision = 0u; });
    with("a non-finite rate time", rho_half, unsupported,
         [](Level& l) { l.rate_time = std::numeric_limits<double>::infinity(); });
    with("a negative gamma", with_gamma(-0.75), parameters_invalid, none);
    with("a NaN gamma", with_gamma(std::numeric_limits<double>::quiet_NaN()), parameters_invalid, none);
    with("an end time off the step", rho_half, end_time, [&](Level& l) { l.step_end_time += later; });
    with("an end time 65 epsilons off the step", rho_half, end_time,
         [](Level& l) { l.step_end_time = movedByEpsilons(l.step_end_time, 65.0); });
    with("DG0 with integrator parameters", dg0, endpoint_branch, [&](Level& l) {
        l.generalized_alpha = rho_half.generalized_alpha;
        l.integrator_parameters = rho_half.integrator_parameters;
    });
    with("a DG0 state time off the end", dg0, endpoint_branch, [&](Level& l) { l.state_time += later; });
    with("a backward-Euler rate time off the end", backward_euler, endpoint_branch,
         [&](Level& l) { l.rate_time += later; });
    with("generalized-alpha without parameters", rho_half, parameters_missing, [](Level& l) {
        l.generalized_alpha.reset();
        l.integrator_parameters.clear();
    });
    with("a generalized-alpha state time off the stage", rho_half, parameter_branch,
         [&](Level& l) { l.state_time += later; });
    with("a generalized-alpha state time 65 epsilons off the stage", rho_half, parameter_branch,
         [](Level& l) { l.state_time = movedByEpsilons(l.state_time, 65.0); });
    with("a DG0 rate time 65 epsilons off the end", dg0, endpoint_branch,
         [](Level& l) { l.rate_time = movedByEpsilons(l.rate_time, 65.0); });
    with("a rate time off the stage at alpha_f = 1", alpha_f_one, parameter_branch,
         [&](Level& l) { l.rate_time += later; });
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        const auto message = stage(row.level);
        EXPECT_NE(message.find(*row.text), std::string::npos) << message;
    }
    EXPECT_TRUE(meshNormalConstraintStageMeasurements(std::as_const(f.system))
                    .pendingFittedALENormalOperatorStageMeasurements()
                    .empty());
}

// The store checks the neutral identities of the level it receives, so a
// level whose stage fraction lies outside (0, 1] is refused with the first
// text even when its times agree with its parameters (a level the integrator
// never issues: its stage fraction is one or the alpha_f entry, in [1/2, 1]).
TEST(MeshNormalConstraintStageMeasurements, StageRefusesAStageFractionOutsideTheStep)
{
    TwoVectorFields f;
    for (const double stage_fraction : {0.0, -0.5, 1.5, std::numeric_limits<double>::quiet_NaN()}) {
        SCOPED_TRACE(stage_fraction);
        auto level = issuedParameterLevel(0.5);
        level.stage_fraction = stage_fraction;
        level.state_revision = 0x5151u;
        level.rate_revision = 0x5252u;
        const auto message = invalidArgumentMessage([&] {
            meshNormalConstraintStageMeasurements(f.system).stageFittedALENormalOperatorStageMeasurements(
                svmp::FE::systems::SystemStateView{}, level);
        });
        EXPECT_NE(message.find("v1 requires BackwardEuler, DG0, or GeneralizedAlphaFirstOrder at temporal order one"),
                  std::string::npos)
            << message;
    }
}

namespace {

// A candidate-stage observation as the time loop issues it under @p scheme
// with @p level: the loose members and the level hold the same values, with a
// complete stage stamp, the derivative fields @p fields and the state and
// rate vectors.
svmp::FE::timestepping::CandidateStageObservation issuedObservation(
    SchemeKind scheme,
    svmp::FE::systems::OperatorStageMeasurementMetadata level,
    const std::vector<FieldId>& fields,
    const svmp::FE::backends::GenericVector* state,
    const svmp::FE::backends::GenericVector* rate)
{
    svmp::FE::timestepping::CandidateStageObservation observation;
    observation.scheme = scheme;
    observation.temporal_order = level.temporal_order;
    observation.step_index = static_cast<int>(level.prospective_accepted_step);
    observation.attempt_index = static_cast<int>(level.prospective_attempt);
    observation.step_start_time = level.step_start_time;
    observation.step_end_time = level.step_end_time;
    observation.state_time = level.state_time;
    observation.rate_time = level.rate_time;
    observation.dt = level.dt;
    if (level.generalized_alpha.has_value()) {
        observation.generalized_alpha = svmp::FE::timestepping::GeneralizedAlphaStageMetadata{
            .alpha_f = level.generalized_alpha->alpha_f,
            .alpha_m = level.generalized_alpha->alpha_m,
            .gamma = *level.generalized_alpha->gamma,
        };
    }
    observation.time_derivative_fields = fields;
    observation.mesh_revision = svmp::FE::timestepping::CandidateStageMeshRevision{};
    observation.state_vector = state;
    observation.rate_vector = rate;
    level.expected_stage_geometry = observation.mesh_revision;
    level.derivative_fields = fields;
    observation.time_level = std::move(level);
    return observation;
}

} // namespace

// The participant stages an observation only when it carries a level of the
// run's own integrator that is observed, at temporal order one and in the
// parameter shape the integrator certifies, with distinct state and rate
// vectors of the system's size; otherwise every rank rejects it with the
// participant's readiness text before the store is reached.
TEST(MeshNormalConstraintStageMeasurements, ParticipantStagesOnlyTheLevelOfTheRunsIntegrator)
{
#if !defined(FE_HAS_EIGEN) || !FE_HAS_EIGEN
    GTEST_SKIP() << "the stage vectors need the Eigen backend (enable FE_ENABLE_EIGEN)";
#endif
    namespace ts = svmp::FE::timestepping;
    TwoVectorFields f;
    const auto factory = ts::test::createTestFactory();
    ASSERT_NE(factory, nullptr);
    const auto size = f.system.dofHandler().getNumDofs();
    const auto state = factory->createVector(size);
    const auto rate = factory->createVector(size);
    const std::vector<FieldId> fields{f.velocity, f.displacement};
    const auto stage = [&](SchemeKind run, const ts::CandidateStageObservation& observation) -> std::string {
        MeshNormalStageContext context;
        context.system = &f.system;
        context.stage_capabilities = ts::operatorStageCapabilities(ts::test::schemeOptions(run));
        context.state_fingerprint = [&](const svmp::FE::backends::GenericVector& vector) {
            return &vector == state.get() ? std::uint64_t{0x5151u} : std::uint64_t{0x5252u};
        };
        MeshNormalStageParticipant participant(context);
        try {
            participant.onCandidateStage(observation);
        } catch (const std::exception& error) {
            return error.what();
        }
        return {};
    };
    const auto observed = [&](SchemeKind scheme, const svmp::FE::systems::OperatorStageMeasurementMetadata& level) {
        return issuedObservation(scheme, level, fields, state.get(), rate.get());
    };
    const auto backward_euler = observed(SchemeKind::BackwardEuler, issuedEndpointLevel(SchemeKind::BackwardEuler));
    const auto dg0 = observed(SchemeKind::DG0, issuedEndpointLevel(SchemeKind::DG0));
    const auto rho_half = observed(SchemeKind::GeneralizedAlpha, issuedParameterLevel(0.5));
    const auto alpha_f_one = observed(SchemeKind::GeneralizedAlpha, issuedParameterLevel(0.0));
    EXPECT_EQ(stage(SchemeKind::BackwardEuler, backward_euler), "");
    EXPECT_EQ(stage(SchemeKind::DG0, dg0), "");
    EXPECT_EQ(stage(SchemeKind::GeneralizedAlpha, rho_half), "");
    EXPECT_EQ(stage(SchemeKind::GeneralizedAlpha, alpha_f_one), "");

    const std::string not_ready =
        "[svMultiPhysics::Application] Fitted-ALE operator-stage measurement requires matching "
        "temporal-order-one stage state/rate vectors, scheme coordinates, and a complete rank-local mesh "
        "revision stamp.";
    struct Row {
        const char* name;
        SchemeKind run;
        ts::CandidateStageObservation observation;
    };
    std::vector<Row> rows{
        {"a DG0 level in a backward-Euler run", SchemeKind::BackwardEuler, dg0},
        {"a backward-Euler level in a DG0 run", SchemeKind::DG0, backward_euler},
        {"a backward-Euler level in a generalized-alpha run", SchemeKind::GeneralizedAlpha, backward_euler},
        {"a generalized-alpha level in a backward-Euler run", SchemeKind::BackwardEuler, rho_half},
        {"a level without observations in its own run", SchemeKind::BDF2,
         observed(SchemeKind::BDF2, issuedEndpointLevel(SchemeKind::BDF2))},
    };
    const auto with = [&](const char* name, SchemeKind run, const ts::CandidateStageObservation& base,
                          auto&& edit) {
        auto observation = base;
        edit(observation);
        rows.push_back({name, run, std::move(observation)});
    };
    with("generalized-alpha without parameters", SchemeKind::GeneralizedAlpha, rho_half, [](auto& o) {
        o.generalized_alpha.reset();
        o.time_level.generalized_alpha.reset();
        o.time_level.integrator_parameters.clear();
    });
    with("backward Euler with parameters", SchemeKind::BackwardEuler, backward_euler, [&](auto& o) {
        o.generalized_alpha = rho_half.generalized_alpha;
        o.time_level.generalized_alpha = rho_half.time_level.generalized_alpha;
        o.time_level.integrator_parameters = rho_half.time_level.integrator_parameters;
    });
    with("temporal order two", SchemeKind::DG0, dg0, [](auto& o) {
        o.temporal_order = 2;
        o.time_level.temporal_order = 2;
    });
    with("the rate vector is the state vector", SchemeKind::BackwardEuler, backward_euler,
         [](auto& o) { o.rate_vector = o.state_vector; });
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        EXPECT_EQ(stage(row.run, row.observation), not_ready);
    }
}
