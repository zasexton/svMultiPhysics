/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/EnergyBalanceLedger.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace systems = svmp::FE::systems;
namespace ts = svmp::FE::timestepping;
using systems::EnergyBalanceAttemptMetadata;
using systems::EnergyBalanceCatalogue;
using systems::EnergyBalanceInput;
using systems::EnergyBalanceLedger;
using systems::EnergyBalanceRejectionReason;
using systems::EnergyBalanceSources;
using systems::EnergyBalanceValues;
using systems::EnergyChannelApplicability;
using systems::ChannelDeclaration;
using systems::ChannelIdentity;
using systems::EnergyChannelKind;
using systems::EnergyChannelSource;
using Rule = systems::ChannelIdentity::Rule;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

bool sameBits(double left, double right)
{
    return std::bit_cast<std::uint64_t>(left) == std::bit_cast<std::uint64_t>(right);
}

/// Two stored energies, one rate, two external works (one an identity), three
/// numerical works (two identities).
EnergyBalanceCatalogue catalogue()
{
    return EnergyBalanceCatalogue(
        "test energy",
        {{
            {{.name = "kinetic", .nonnegative = true}, {.name = "potential"}},
            {{.name = "viscous"}},
            {{.name = "body"},
             {.name = "pressure",
              .identity = {.rule = Rule::StepWork, .operands = {}, .input = "pressure_power"}}},
            {{.name = "transport",
              .identity = {.rule = Rule::StoredTransport,
                           .operands = {"kinetic", "potential"},
                           .input = "transport_power"}},
             {.name = "domain",
              .identity = {.rule = Rule::DomainTransport,
                           .operands = {"kinetic"},
                           .input = "kinetic_on_endpoint_domain"}},
             {.name = "stabilization"}},
        }});
}

EnergyBalanceAttemptMetadata metadata(std::uint64_t transaction_id,
                                      std::uint64_t step = 4u,
                                      double time_before = 0.75)
{
    const auto revision = 10u * step;
    return EnergyBalanceAttemptMetadata{
        .transaction_id = transaction_id,
        .step = step,
        .attempt = 1u,
        .time_before = time_before,
        .time_after = time_before + 0.25,
        .dt = 0.25,
        .stage_capabilities = ts::test::issuedRow(ts::SchemeKind::BackwardEuler).capabilities,
        .physical_evaluation_time = time_before + 0.25,
        .physical_evaluation_stage_fraction = 1.0,
        .algebraic_state_revision_before = revision + 1u,
        .physical_endpoint_algebraic_state_revision = revision + 12u,
        .algebraic_state_revision_after = revision + 11u,
        .snapshot_set_revision_before = revision + 2u,
        .physical_endpoint_snapshot_set_revision = revision + 12u,
        .snapshot_set_revision_after = revision + 12u,
        .mesh_topology_set_revision_before = 7u,
        .physical_endpoint_mesh_topology_set_revision = 7u,
        .mesh_topology_set_revision_after = 7u,
        .cut_topology_set_revision_before = 9u,
        .physical_endpoint_cut_topology_set_revision = 9u,
        .cut_topology_set_revision_after = 9u,
    };
}

EnergyBalanceSources produced(const EnergyBalanceCatalogue& declared)
{
    EnergyBalanceSources sources;
    for (const auto kind : systems::kEnergyChannelKinds) {
        for (const auto& channel : declared.channels(kind)) {
            sources[systems::energyChannelKindIndex(kind)].push_back(EnergyChannelSource{
                .applicability = EnergyChannelApplicability::Produced,
                .owner = "owner." + channel.name,
            });
        }
    }
    return sources;
}

EnergyBalanceValues values(std::vector<double> before, std::vector<double> after)
{
    return EnergyBalanceValues{
        .stored_before = std::move(before),
        .stored_physical_endpoint = after,
        .stored_after = after,
        .dissipation_rate = {0.5},
        .external_work = {0.125, kNaN},
        .numerical_work = {kNaN, kNaN, -0.0625},
    };
}

std::vector<EnergyBalanceInput> inputs()
{
    return {{.name = "pressure_power", .value = 0.3},
            {.name = "transport_power", .value = 1.7},
            {.name = "kinetic_on_endpoint_domain", .value = 2.25}};
}

TEST(EnergyBalanceLedger, EvaluatesDeclaredIdentitiesAndSumsEachKindInDeclarationOrder)
{
    EnergyBalanceLedger ledger(catalogue());
    ledger.beginAttempt(metadata(1u));
    // Values where the order of summation changes the rounded result.
    const std::vector<double> before{2.0, 1.0e16};
    const std::vector<double> after{3.0, -1.0e16 + 2.0};
    ledger.stageBalance(values(before, after), produced(ledger.catalogue()), inputs());
    ledger.commitAttempt();
    ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);
    const auto& record = ledger.acceptedAttempts().front();

    const double dt = 0.25;
    // StepWork, StoredTransport and DomainTransport, as the formulas read.
    EXPECT_TRUE(sameBits(record.values.external_work[1], dt * 0.3));
    EXPECT_TRUE(sameBits(record.values.numerical_work[0],
                         (((after[0] + after[1]) - before[0]) - before[1]) - dt * 1.7));
    EXPECT_TRUE(sameBits(record.values.numerical_work[1], 2.25 - before[0]));
    // Totals: each kind left to right, then the balance.
    const double energy_before = before[0] + before[1];
    const double energy_after = after[0] + after[1];
    EXPECT_TRUE(sameBits(record.stored_energy_before, energy_before));
    EXPECT_TRUE(sameBits(record.stored_energy_after, energy_after));
    EXPECT_TRUE(sameBits(record.integrated_physical_dissipation, dt * 0.5));
    const double external = 0.125 + dt * 0.3;
    const double numerical = (record.values.numerical_work[0] + record.values.numerical_work[1]) +
                             -0.0625;
    EXPECT_TRUE(sameBits(record.total_external_work, external));
    EXPECT_TRUE(sameBits(record.total_numerical_work, numerical));
    EXPECT_TRUE(sameBits(record.accepted_balance_residual,
                         (energy_after - energy_before) + dt * 0.5 - external - numerical));
}

// A balance is staged only at the endpoint evaluation of the attempt: the
// row of an integrator that certifies endpoint work (backward Euler), with
// evaluation time time_after and stage fraction one, is staged; the row of
// every other integrator and the row without capabilities, a stage fraction
// other than one, an evaluation time other than time_after, and NaN in
// either are refused with one text.
TEST(EnergyBalanceLedger, StagingRequiresTheEndpointEvaluationOfTheAttempt)
{
    const auto stage = [](const EnergyBalanceAttemptMetadata& attempt) {
        EnergyBalanceLedger ledger(catalogue());
        ledger.beginAttempt(attempt);
        try {
            ledger.stageBalance(values({1.0, 2.0}, {1.0, 2.0}), produced(ledger.catalogue()), inputs());
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string("staged");
    };
    const std::string refused =
        "A staged test energy balance requires explicit backward-Euler physical evaluation at the accepted "
        "endpoint.";
    EXPECT_EQ(stage(metadata(1u)), "staged");

    std::vector<std::pair<std::string, EnergyBalanceAttemptMetadata>> rows;
    {
        auto row = metadata(1u);
        row.stage_capabilities = {};
        rows.emplace_back("no capabilities", row);
    }
    for (const auto scheme : ts::test::kSchemeKinds) {
        if (scheme == ts::SchemeKind::BackwardEuler) {
            continue;
        }
        auto row = metadata(1u);
        const auto run_row = ts::test::issuedRow(scheme);
        row.stage_capabilities = run_row.capabilities;
        rows.emplace_back(std::string(run_row.record_name), row);
    }
    for (const double fraction : {0.5, std::nextafter(1.0, 0.0), kNaN}) {
        auto row = metadata(1u);
        row.physical_evaluation_stage_fraction = fraction;
        rows.emplace_back("stage fraction " + std::to_string(fraction), row);
    }
    for (const double time : {std::nextafter(1.0, 0.0), std::nextafter(1.0, 2.0), kNaN}) {
        auto row = metadata(1u);
        row.physical_evaluation_time = time;
        rows.emplace_back("evaluation time " + std::to_string(time), row);
    }
    for (const auto& [name, row] : rows) {
        EXPECT_EQ(stage(row), refused) << name;
    }
}

// The attempt's duration equals the difference of its endpoint times within
// 64 epsilons of the largest of the three magnitudes (one at least).
TEST(EnergyBalanceLedger, AttemptDurationIsTheDifferenceOfItsTimesWithinItsTolerance)
{
    const std::string refused =
        "Test energy-attempt envelope is incomplete or is not one positive endpoint interval.";
    const auto begin = [](double time_before, double dt) {
        EnergyBalanceLedger ledger(catalogue());
        auto attempt = metadata(1u, 4u, time_before);
        attempt.dt = dt;
        try {
            ledger.beginAttempt(attempt);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string("begun");
    };
    constexpr double eps = std::numeric_limits<double>::epsilon();
    constexpr double inf = std::numeric_limits<double>::infinity();
    // Times 0.75 -> 1.0 (scale one) and 3.0 -> 3.25 (scale 3.25); both
    // edges of 0.25 +- tolerance are representable.
    for (const auto& [time_before, scale] : {std::pair{0.75, 1.0}, std::pair{3.0, 3.25}}) {
        SCOPED_TRACE(time_before);
        const double tolerance = 64.0 * eps * scale;
        ASSERT_EQ((0.25 + tolerance) - 0.25, tolerance);
        EXPECT_EQ(begin(time_before, 0.25), "begun");
        EXPECT_EQ(begin(time_before, 0.25 + tolerance), "begun");
        EXPECT_EQ(begin(time_before, 0.25 - tolerance), "begun");
        EXPECT_EQ(begin(time_before, std::nextafter(0.25 + tolerance, inf)), refused);
        EXPECT_EQ(begin(time_before, std::nextafter(0.25 - tolerance, -inf)), refused);
    }
    EXPECT_EQ(begin(0.75, kNaN), refused);
    EXPECT_EQ(begin(0.75, inf), refused);
}

TEST(EnergyBalanceLedger, SumsAndIdentityHelpersFoldLeftToRight)
{
    const std::vector<double> terms{1.0e16, 1.0, -1.0e16, 1.0};
    EXPECT_TRUE(sameBits(systems::sumInOrder(terms), ((1.0e16 + 1.0) + -1.0e16) + 1.0));
    EXPECT_TRUE(sameBits(systems::sumInOrder({}), 0.0));
    const std::vector<double> negative_zero{-0.0};
    EXPECT_TRUE(std::signbit(systems::sumInOrder(negative_zero)));
    // Signs: the first value negated at -1, each later value subtracted at -1.
    const std::vector<double> cancelling{1.0e16, 1.0, 1.0e16};
    const std::vector<int> add_add_subtract{1, 1, -1};
    EXPECT_TRUE(sameBits(systems::sumInOrder(cancelling, add_add_subtract), (1.0e16 + 1.0) - 1.0e16));
    EXPECT_TRUE(sameBits(systems::sumInOrder(cancelling, add_add_subtract), 0.0));
    const std::vector<double> positive_zero{+0.0};
    const std::vector<int> subtract{-1};
    EXPECT_TRUE(std::signbit(systems::sumInOrder(positive_zero, subtract)));
    const std::vector<double> difference{0.7, 0.25 * 0.9};
    const std::vector<int> add_subtract{1, -1};
    EXPECT_TRUE(sameBits(systems::sumInOrder(difference, add_subtract), 0.7 - 0.25 * 0.9));
    const std::vector<int> all_added{1, 1, 1, 1};
    EXPECT_TRUE(sameBits(systems::sumInOrder(terms, all_added), systems::sumInOrder(terms)));
    const std::vector<double> after{0.1, 0.2};
    const std::vector<double> before{0.3};
    EXPECT_TRUE(sameBits(systems::energyChange(after, before), (0.1 + 0.2) - 0.3));
    EXPECT_TRUE(sameBits(systems::transportCouplingWork(0.7, 0.25, 0.9), 0.7 - 0.25 * 0.9));
}

TEST(EnergyBalanceLedger, IdentityChannelsAreEvaluatedOnlyByTheLedger)
{
    EnergyBalanceLedger ledger(catalogue());
    ledger.beginAttempt(metadata(1u));
    auto supplied = values({1.0, 2.0}, {1.0, 2.0});
    supplied.numerical_work[0] = 0.0;
    EXPECT_THROW(ledger.stageBalance(supplied, produced(ledger.catalogue()), inputs()),
                 std::invalid_argument);
    auto missing = inputs();
    missing.pop_back();
    try {
        ledger.stageBalance(values({1.0, 2.0}, {1.0, 2.0}), produced(ledger.catalogue()), missing);
        FAIL() << "a missing identity input must fail";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("kinetic_on_endpoint_domain"), std::string::npos);
    }
    ledger.stageBalance(values({1.0, 2.0}, {1.0, 2.0}), produced(ledger.catalogue()), inputs());
    EXPECT_NE(ledger.trialBalance(), nullptr);
}

TEST(EnergyBalanceLedger, CatalogueRejectsDuplicateNamesAndIncompleteIdentities)
{
    using Channels = std::array<std::vector<ChannelDeclaration>, 4>;
    EXPECT_THROW(EnergyBalanceCatalogue("e", Channels{{{{.name = "a"}, {.name = "a"}}, {}, {}, {}}}),
                 std::invalid_argument);
    EXPECT_THROW(EnergyBalanceCatalogue("", Channels{}), std::invalid_argument);
    EXPECT_THROW(
        EnergyBalanceCatalogue(
            "e",
            Channels{{{{.name = "a",
                        .identity = {.rule = Rule::StepWork, .operands = {}, .input = "p"}}},
                      {},
                      {},
                      {}}}),
        std::invalid_argument);
    EXPECT_THROW(
        EnergyBalanceCatalogue(
            "e",
            Channels{{{{.name = "a"}},
                      {},
                      {},
                      {{.name = "t",
                        .identity = {.rule = Rule::StoredTransport, .operands = {"b"}, .input = "p"}}}}}),
        std::invalid_argument);
    EXPECT_THROW(
        EnergyBalanceCatalogue(
            "e",
            Channels{{{{.name = "a"}, {.name = "b"}},
                      {},
                      {},
                      {{.name = "t",
                        .identity = {.rule = Rule::DomainTransport,
                                     .operands = {"a", "b"},
                                     .input = "p"}}}}}),
        std::invalid_argument);
    const auto declared = catalogue();
    EXPECT_EQ(declared.count(EnergyChannelKind::NumericalWork), 3u);
    EXPECT_EQ(declared.position(EnergyChannelKind::NumericalWork, "stabilization"), 2u);
    EXPECT_FALSE(declared.find(EnergyChannelKind::Stored, "stabilization").has_value());
    EXPECT_EQ(declared.qualifiedName(EnergyChannelKind::DissipationRate, 0u), "dissipation.viscous");
    EXPECT_THROW((void)declared.position(EnergyChannelKind::Stored, "absent"), std::out_of_range);
}

TEST(EnergyBalanceLedger, ChannelsRequireNamedOwnersFiniteValuesAndExactZeroWhenInapplicable)
{
    EnergyBalanceLedger ledger(catalogue());
    ledger.beginAttempt(metadata(1u));
    auto sources = produced(ledger.catalogue());
    sources[0][1].owner = " ";
    EXPECT_THROW(ledger.stageBalance(values({1.0, 2.0}, {1.0, 2.0}), sources, inputs()),
                 std::invalid_argument);
    sources = produced(ledger.catalogue());
    sources[2][0].applicability = EnergyChannelApplicability::NotApplicable;
    try {
        ledger.stageBalance(values({1.0, 2.0}, {1.0, 2.0}), sources, inputs());
        FAIL() << "an inapplicable nonzero channel must fail";
    } catch (const std::invalid_argument& error) {
        EXPECT_EQ(std::string(error.what()),
                  "Inapplicable test energy channel 'external.body' must be exactly zero.");
    }
    auto negative = values({1.0, 2.0}, {1.0, 2.0});
    negative.stored_after[0] = -1.0;
    negative.stored_physical_endpoint[0] = -1.0;
    EXPECT_THROW(ledger.stageBalance(negative, produced(ledger.catalogue()), inputs()),
                 std::invalid_argument);
    auto negative_rate = values({1.0, 2.0}, {1.0, 2.0});
    negative_rate.dissipation_rate[0] = -1.0;
    EXPECT_THROW(ledger.stageBalance(negative_rate, produced(ledger.catalogue()), inputs()),
                 std::invalid_argument);
    auto short_values = values({1.0, 2.0}, {1.0, 2.0});
    short_values.numerical_work.pop_back();
    EXPECT_THROW(ledger.stageBalance(short_values, produced(ledger.catalogue()), inputs()),
                 std::invalid_argument);
    ledger.stageBalance(values({1.0, 2.0}, {1.0, 2.0}), produced(ledger.catalogue()), inputs());
    ledger.commitAttempt();

    // Ownership is immutable within one history; the next step continues the
    // accepted endpoint and its stored values.
    ledger.beginAttempt(metadata(2u, 5u, 1.0));
    auto changed = produced(ledger.catalogue());
    changed[3][2].owner = "another.owner";
    EXPECT_THROW(ledger.stageBalance(values({1.0, 2.0}, {1.0, 2.0}), changed, inputs()),
                 std::invalid_argument);
    EXPECT_THROW(
        ledger.stageBalance(values({1.0, 2.5}, {1.0, 2.0}), produced(ledger.catalogue()), inputs()),
        std::invalid_argument);
    ledger.stageBalance(values({1.0, 2.0}, {1.0, 2.0}), produced(ledger.catalogue()), inputs());
    ledger.commitAttempt();
    EXPECT_EQ(ledger.acceptedAttempts().size(), 2u);
}

TEST(EnergyBalanceLedger, UnstagedRejectionKeepsOneUnavailableValuePerChannel)
{
    EnergyBalanceLedger ledger(catalogue());
    auto partial = metadata(1u);
    partial.physical_evaluation_time = kNaN;
    partial.physical_evaluation_stage_fraction = kNaN;
    partial.physical_endpoint_algebraic_state_revision = 0u;
    partial.algebraic_state_revision_after = 0u;
    ledger.beginAttempt(partial);
    ledger.rejectUnstagedAttempt(EnergyBalanceRejectionReason::NonlinearSolveFailure);
    ASSERT_EQ(ledger.rejectedAttempts().size(), 1u);
    const auto& rejected = ledger.rejectedAttempts().front();
    EXPECT_FALSE(rejected.balance_staged);
    EXPECT_EQ(rejected.values.stored_before.size(), 2u);
    EXPECT_EQ(rejected.values.numerical_work.size(), 3u);
    EXPECT_TRUE(std::isnan(rejected.values.external_work[0]));
    EXPECT_EQ(rejected.sources[3].size(), 3u);
    EXPECT_EQ(rejected.sources[3][0].applicability, EnergyChannelApplicability::Unspecified);
    EXPECT_TRUE(std::isnan(rejected.trial_balance_residual));
    EXPECT_EQ(rejected.accepted_balance_residual, 0.0);
    EXPECT_STREQ(systems::energyBalanceRejectionReasonName(rejected.rejection_reason),
                 "nonlinear_solve_failure");

    // The retry is the next attempt on the same starting endpoint.
    auto retry = metadata(2u);
    retry.attempt = 2u;
    ledger.beginAttempt(retry);
    ledger.stageBalance(values({1.0, 2.0}, {1.0, 2.0}), produced(ledger.catalogue()), inputs());
    ledger.commitAttempt();
    EXPECT_EQ(ledger.acceptedAttempts().front().metadata.attempt, 2u);
}

TEST(EnergyBalanceLedger, SourceLogEntriesNameApplicabilityAndQuotedOwner)
{
    std::ostringstream stream;
    systems::appendEnergyChannelSource(
        stream,
        "stored_kinetic",
        EnergyChannelSource{.applicability = EnergyChannelApplicability::NotApplicable,
                            .owner = "Owner.with \"quote\""});
    EXPECT_EQ(stream.str(),
              " stored_kinetic_applicability=not_applicable"
              " stored_kinetic_owner=\"Owner.with \\\"quote\\\"\"");
}

TEST(EnergyBalanceLedger, ResidualStepWorkIsMinusDtTimesThePairingInDeclaredOrder)
{
    const std::vector<std::string> channels{"convection", "weak_boundary", "ghost_penalty"};
    const std::vector<systems::ResidualWorkPairing> pairings{
        {.channel = "ghost_penalty", .produced = false, .owner_component = "owner.ghost"},
        {.channel = "convection",
         .produced = true,
         .owner_component = "owner.convection",
         .operator_tag = "residual",
         .residual_state_pairing = 0.3},
        {.channel = "weak_boundary",
         .produced = true,
         .owner_component = "owner.boundary",
         .operator_tag = "residual",
         .residual_state_pairing = -1.1},
    };
    const auto works = systems::evaluateResidualStepWork(pairings, channels, 0.25, "test work");
    ASSERT_EQ(works.size(), 3u);
    EXPECT_TRUE(sameBits(works[0], -0.25 * 0.3));
    EXPECT_TRUE(sameBits(works[1], -0.25 * -1.1));
    EXPECT_TRUE(sameBits(works[2], 0.0));

    auto duplicate = pairings;
    duplicate[0].channel = "convection";
    EXPECT_THROW((void)systems::evaluateResidualStepWork(duplicate, channels, 0.25, "test work"),
                 std::invalid_argument);
    auto unknown = pairings;
    unknown[0].channel = "pruning";
    EXPECT_THROW((void)systems::evaluateResidualStepWork(unknown, channels, 0.25, "test work"),
                 std::invalid_argument);
    auto untagged = pairings;
    untagged[1].operator_tag.clear();
    EXPECT_THROW((void)systems::evaluateResidualStepWork(untagged, channels, 0.25, "test work"),
                 std::invalid_argument);
    auto nonzero = pairings;
    nonzero[0].residual_state_pairing = 1.0;
    EXPECT_THROW((void)systems::evaluateResidualStepWork(nonzero, channels, 0.25, "test work"),
                 std::invalid_argument);
    EXPECT_THROW((void)systems::evaluateResidualStepWork(pairings, channels, 0.0, "test work"),
                 std::invalid_argument);
    EXPECT_THROW(
        (void)systems::evaluateResidualStepWork(
            std::span(pairings).first(2), channels, 0.25, "test work"),
        std::invalid_argument);
}

} // namespace
