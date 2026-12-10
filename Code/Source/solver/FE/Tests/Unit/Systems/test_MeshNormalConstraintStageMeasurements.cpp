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
    const auto tokens = [](const auto& stage) {
        systems::record_support::MeshBoundaryConsensusTokens result;
        systems::record_support::appendOperatorStageMeasurementMetadata(result, stage);
        return result;
    };
    systems::OperatorStageMeasurementMetadata old_record;
    old_record.generalized_alpha = systems::OperatorStageGeneralizedAlphaMetadata{
        .alpha_f = 0.75, .alpha_m = 1.0};
    auto new_record = old_record;
    new_record.generalized_alpha->gamma = 0.75;
    EXPECT_EQ(old_record, new_record);
    EXPECT_EQ(tokens(old_record), tokens(new_record));

    new_record.generalized_alpha->gamma = 0.8;
    EXPECT_NE(old_record, new_record);
    EXPECT_NE(tokens(old_record), tokens(new_record));
}

namespace {

using svmp::FE::Real;

Real fromBits(std::uint64_t bits)
{
    return std::bit_cast<Real>(bits);
}

std::uint64_t realBits(Real value)
{
    return std::bit_cast<std::uint64_t>(value);
}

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
        EXPECT_EQ(realBits(operatorStageRateStencilTime(row.stage)), row.rate_stencil_time);
    }
    EXPECT_NE(realBits(operatorStageRateStencilTime(rows[0].stage)), kStepTenth);
    EXPECT_NE(realBits(operatorStageRateStencilTime(rows[8].stage)), kStepTenth);

    // The fallback gamma itself, on equal and on unequal steps.
    EXPECT_EQ(realBits(rows[5].stage.generalized_alpha->effectiveGamma()), kGammaHalf);
    EXPECT_EQ(realBits(rows[7].stage.generalized_alpha->effectiveGamma()), 0x3fe6186186186187u);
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

    auto generalized_alpha =
        generalizedAlphaStage(kAlphaFHalf, kAlphaMHalf, kGammaHalf, kStepTenth);
    generalized_alpha.prospective_accepted_step = 3u;
    generalized_alpha.prospective_attempt = 1u;
    generalized_alpha.step_start_time = fromBits(kOne);
    generalized_alpha.step_end_time = fromBits(kOnePointOne);
    generalized_alpha.state_time = fromBits(0x3ff1111111111111u);
    generalized_alpha.rate_time = fromBits(0x3ff1555555555555u);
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
         [](Stage& s) { s.generalized_alpha->gamma.reset(); }, true, true},
        {"alpha_f", [&](Stage& s) { next(s.generalized_alpha->alpha_f); }, false, true},
        {"alpha_m", [&](Stage& s) { next(s.generalized_alpha->alpha_m); }, false, true},
        {"gamma", [&](Stage& s) { next(*s.generalized_alpha->gamma); }, false, true},
        {"no generalized-alpha coordinates",
         [](Stage& s) { s.generalized_alpha.reset(); }, false, true},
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
            if (row.generalized_alpha_only && !base->generalized_alpha.has_value()) {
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
    // record that carries none.
    auto recorded = generalized_alpha;
    recorded.generalized_alpha->gamma = fromBits(kAlphaFHalf);
    auto fallback = generalized_alpha;
    fallback.generalized_alpha->gamma.reset();
    EXPECT_FALSE(agree(recorded, fallback));
    EXPECT_FALSE(agree(fallback, recorded));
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
    context.scheme = SchemeKind::BackwardEuler;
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
    context.scheme = SchemeKind::BDF2;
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
    namespace ts = svmp::FE::timestepping;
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
    const auto options = [](SchemeKind scheme, double rho_inf) {
        ts::TimeLoopOptions out;
        out.scheme = scheme;
        out.generalized_alpha_rho_inf = rho_inf;
        return out;
    };
    const auto endpoint_level = [&](SchemeKind scheme) {
        const auto o = options(scheme, 1.0);
        return ts::endpointTimeLevel(ts::operatorStageCapabilities(o), ts::operatorStageRecordName(o), 1, 1u, 0u,
                                     fromBits(kOne), fromBits(kOnePointOne), fromBits(kStepTenth));
    };
    const auto parameter_level = [&](double rho_inf) {
        const auto o = options(SchemeKind::GeneralizedAlpha, rho_inf);
        const auto p = ts::utils::generalizedAlphaFirstOrderFromRhoInf(rho_inf);
        const double start = fromBits(kOne);
        const double dt = fromBits(kStepTenth);
        const double end = fromBits(kOnePointOne);
        return ts::generalizedAlphaTimeLevel(ts::operatorStageCapabilities(o), ts::operatorStageRecordName(o), p, 1,
                                             1u, 0u, start, end, dt, ts::utils::stageCoordinateTime(p.alpha_f, start, dt, end),
                                             ts::utils::stageCoordinateTime(p.alpha_m, start, dt, end));
    };
    constexpr Answers all{true, true, true, true, true, true, true, true};
    const auto backward_euler = endpoint_level(SchemeKind::BackwardEuler);
    const auto dg0 = endpoint_level(SchemeKind::DG0);
    const auto rho_half = parameter_level(0.5);
    const auto alpha_f_one = parameter_level(0.0);
    ASSERT_EQ(alpha_f_one.stage_fraction, 1.0);
    for (const auto* level : {&backward_euler, &dg0, &rho_half, &alpha_f_one}) {
        SCOPED_TRACE(level->scheme_name + " stage fraction " + std::to_string(level->stage_fraction));
        EXPECT_EQ(answers(*level), all);
    }

    const double eps = std::numeric_limits<double>::epsilon();
    // value moved by ulps machine epsilons of its scale, with the moved distance checked
    const auto moved = [&](double value, double ulps) {
        const double out = value + ulps * eps * std::max(1.0, std::abs(value));
        const double distance = std::abs(out - value) / (eps * std::max({1.0, std::abs(out), std::abs(value)}));
        EXPECT_EQ(distance > 64.0, ulps > 64.0) << value << " moved by " << ulps;
        return out;
    };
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
        level.step_end_time = moved(level.step_end_time, 65.0);
        rows.push_back({"end 65 epsilons off", level, {true, true, true, true, false, true, true, true}});
    }
    {
        auto level = rho_half;
        level.state_time = moved(level.state_time, 65.0);
        rows.push_back({"state time 65 epsilons off", level, {true, true, true, true, true, false, true, true}});
    }
    {
        auto level = rho_half;
        level.rate_time = moved(level.rate_time, 65.0);
        rows.push_back({"rate time 65 epsilons off", level, {true, true, true, true, true, true, false, true}});
    }
    {
        auto level = backward_euler;
        level.state_time = moved(level.state_time, 65.0);
        rows.push_back({"endpoint state time 65 epsilons off", level, {true, true, true, true, true, false, true, true}});
    }
    {
        auto level = rho_half;
        level.rate_stencil_time = 0.0;
        rows.push_back({"rate-stencil time 0", level, {true, true, true, true, true, true, true, false}});
    }
    {
        auto level = rho_half;
        level.step_end_time = moved(level.step_end_time, 60.0);
        level.state_time = moved(level.state_time, 60.0);
        level.rate_time = moved(level.rate_time, 60.0);
        rows.push_back({"every time 60 epsilons off", level, all});
    }
    for (const auto& row : rows) {
        SCOPED_TRACE(row.name);
        EXPECT_EQ(answers(row.level), row.expected);
    }
}
