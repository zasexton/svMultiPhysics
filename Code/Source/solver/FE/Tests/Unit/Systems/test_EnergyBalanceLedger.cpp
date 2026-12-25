/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/EnergyBalanceLedger.h"
#include "Core/LogRecord.h"
#include "Interfaces/SnapshotFieldEvaluator.h"
#include "Systems/SummationRounding.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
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

/// A term of the ledger's identities: the product of the staged values named.
systems::ChannelTerm termOfValues(std::vector<std::string> names)
{
    systems::ChannelTerm term;
    for (auto& name : names) {
        term.factors.push_back({.name = std::move(name)});
    }
    return term;
}

/// The three identities of the ledger's catalogues below, as rows: the step work of an input (dt P), the transport
/// of stored channels (their physical-endpoint values, less their values before, less dt P) and the domain
/// transport of one (P less its value before).
ChannelIdentity stepWork(std::string input)
{
    return {.rule = Rule::LinearCombination, .input = input, .terms = {termOfValues({"dt", input})}};
}
ChannelIdentity storedTransport(const std::vector<std::string>& stored, std::string input)
{
    ChannelIdentity row{.rule = Rule::LinearCombination, .input = input};
    for (const auto* state : {".physical_endpoint", ".before"}) {
        for (const auto& name : stored) {
            row.terms.push_back(termOfValues({"stored." + name + state}));
            row.signs.push_back(std::string_view(state) == ".before" ? -1 : 1);
        }
    }
    row.terms.push_back(termOfValues({"dt", input}));
    row.signs.push_back(-1);
    return row;
}
ChannelIdentity domainTransport(const std::string& stored, std::string input)
{
    return {.rule = Rule::LinearCombination,
            .input = input,
            .terms = {termOfValues({input}), termOfValues({"stored." + stored + ".before"})},
            .signs = {1, -1}};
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
            {{.name = "body"}, {.name = "pressure", .identity = stepWork("pressure_power")}},
            {{.name = "transport", .identity = storedTransport({"kinetic", "potential"}, "transport_power")},
             {.name = "domain", .identity = domainTransport("kinetic", "kinetic_on_endpoint_domain")},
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
        .evaluation_samples = {{.state_time = time_before + 0.25, .stage_fraction = 1.0, .weight = 1.0}},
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
    // The step work, the stored transport and the domain transport, as the formulas read.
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

// A balance is staged on the evaluation samples of the attempt: the samples
// decide, not the capability row, so the row of every integrator and the row
// without capabilities are staged on the fixture's sample, and so is an
// interior sample whose evaluation fields are its own; evaluation fields that
// are not the last sample's (a stage fraction other than the sample's, an
// evaluation time other than the sample's, NaN in either) are refused with
// one text.
TEST(EnergyBalanceLedger, StagingRequiresTheEvaluationSamplesOfTheAttempt)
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
    const std::string refused = "A staged test energy balance requires the evaluation samples of the attempt's energy law.";
    EXPECT_EQ(stage(metadata(1u)), "staged");
    {
        auto row = metadata(1u);
        row.stage_capabilities = {};
        EXPECT_EQ(stage(row), "staged") << "a row without capabilities is staged on its samples";
    }
    for (const auto scheme : ts::test::kSchemeKinds) {
        auto row = metadata(1u);
        const auto run_row = ts::test::issuedRow(scheme);
        row.stage_capabilities = run_row.capabilities;
        EXPECT_EQ(stage(row), "staged") << run_row.record_name;
    }
    {
        // An interior sample of the fixture's attempt [0.75, 1.0], with its own evaluation fields.
        const double fraction = 2.0 / 3.0;
        auto row = metadata(1u);
        row.evaluation_samples = {{.state_time = row.time_before + 0.25 * fraction, .stage_fraction = fraction, .weight = 1.0}};
        row.physical_evaluation_time = row.evaluation_samples.back().state_time;
        row.physical_evaluation_stage_fraction = fraction;
        EXPECT_EQ(stage(row), "staged") << "an interior sample";
    }

    std::vector<std::pair<std::string, EnergyBalanceAttemptMetadata>> rows;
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

// A balance is staged only on the evaluation samples of the energy law issued
// for the attempt, as data the level carried: no samples, weights that do not
// sum to one, a sample at fraction one away from time_after or at fraction
// zero away from time_before, a sample time outside the attempt, a weight that
// is not positive, a fraction outside [0, 1], and evaluation fields that are
// not the last sample's are each refused with the staging text; the two
// samples of a starting step whose last sample is the endpoint are staged.
TEST(EnergyBalanceLedger, StagingRequiresTheEvaluationSamplesOfAnIssuedLaw)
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
    const std::string refused = "A staged test energy balance requires the evaluation samples of the attempt's energy law.";
    using Sample = systems::OperatorStageSample;
    const auto with = [](std::vector<Sample> samples) {
        auto row = metadata(1u);
        row.evaluation_samples = std::move(samples);
        return row;
    };
    // The fixture's attempt: [0.75, 1.0].
    EXPECT_EQ(stage(metadata(1u)), "staged");
    EXPECT_EQ(stage(with({{.state_time = 0.75, .stage_fraction = 0.0, .weight = 0.5},
                          {.state_time = 1.0, .stage_fraction = 1.0, .weight = 0.5}})),
              "staged");
    const std::vector<std::pair<std::string, EnergyBalanceAttemptMetadata>> rows{
        {"no samples", with({})},
        {"weights summing to 0.75", with({{.state_time = 0.75, .stage_fraction = 0.0, .weight = 0.25},
                                          {.state_time = 1.0, .stage_fraction = 1.0, .weight = 0.5}})},
        {"a fraction-one sample away from time_after",
         with({{.state_time = std::nextafter(1.0, 0.0), .stage_fraction = 1.0, .weight = 1.0}})},
        {"a fraction-zero sample away from time_before",
         with({{.state_time = 0.8, .stage_fraction = 0.0, .weight = 0.5},
               {.state_time = 1.0, .stage_fraction = 1.0, .weight = 0.5}})},
        {"a sample time outside the attempt",
         with({{.state_time = 0.5, .stage_fraction = 0.5, .weight = 0.5},
               {.state_time = 1.0, .stage_fraction = 1.0, .weight = 0.5}})},
        {"a weight that is not positive",
         with({{.state_time = 0.75, .stage_fraction = 0.0, .weight = 0.0},
               {.state_time = 1.0, .stage_fraction = 1.0, .weight = 1.0}})},
        {"a fraction above one", with({{.state_time = 1.0, .stage_fraction = 1.5, .weight = 1.0}})},
        {"a NaN weight", with({{.state_time = 1.0, .stage_fraction = 1.0, .weight = kNaN}})},
        {"evaluation fields that are not the last sample's",
         with({{.state_time = 1.0, .stage_fraction = 1.0, .weight = 0.5},
               {.state_time = 0.875, .stage_fraction = 0.5, .weight = 0.5}})},
    };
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
    // A stored-energy change (after, after, before) and a transport-coupling
    // work (the change, then dt * power) are signed sums.
    const std::vector<double> change{0.1, 0.2, 0.3};
    EXPECT_TRUE(sameBits(systems::sumInOrder(change, add_add_subtract), (0.1 + 0.2) - 0.3));
    const std::vector<double> coupling{0.7, 0.25 * 0.9};
    EXPECT_TRUE(sameBits(systems::sumInOrder(coupling, add_subtract), 0.7 - 0.25 * 0.9));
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
    // A stored identity, an identity reading an undeclared stored channel, another identity's input or a value the
    // ledger does not stage, one without an input or without terms, with operands, with an input named as a staged
    // value, and with a sign count other than its term count.
    const auto declare = [](Channels channels) {
        try {
            (void)EnergyBalanceCatalogue("e", std::move(channels));
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string("accepted");
    };
    EXPECT_EQ(declare(Channels{{{{.name = "a", .identity = stepWork("p")}}, {}, {}, {}}}),
              "E channel 'stored.a' declares an incomplete identity.");
    EXPECT_EQ(declare(Channels{{{{.name = "a"}}, {}, {}, {{.name = "t", .identity = storedTransport({"b"}, "p")}}}}),
              "E channel 'numerical.t' reads 'stored.b.physical_endpoint', which is neither its input nor a value "
              "the ledger stages.");
    EXPECT_EQ(declare(Channels{{{{.name = "a"}},
                                {},
                                {},
                                {{.name = "t", .identity = stepWork("p")},
                                 {.name = "u",
                                  .identity = {.rule = Rule::LinearCombination,
                                               .input = "q",
                                               .terms = {termOfValues({"dt", "p"})}}}}}}),
              "E channel 'numerical.u' reads 'p', which is neither its input nor a value the ledger stages.");
    EXPECT_EQ(declare(Channels{{{{.name = "a"}},
                                {},
                                {},
                                {{.name = "t",
                                  .identity = {.rule = Rule::LinearCombination,
                                               .input = "p",
                                               .terms = {termOfValues({"stored.a.later"})}}}}}}),
              "E channel 'numerical.t' reads 'stored.a.later', which is neither its input nor a value the ledger "
              "stages.");
    auto without_input = stepWork("p");
    without_input.input.clear();
    auto without_terms = stepWork("p");
    without_terms.terms.clear();
    auto with_operands = domainTransport("a", "p");
    with_operands.operands = {"a"};
    auto staged_input = stepWork("p");
    staged_input.input = "stored.a.before";
    auto dt_input = stepWork("p");
    dt_input.input = "dt";
    for (const auto& identity : {without_input, without_terms, with_operands, staged_input, dt_input}) {
        EXPECT_EQ(declare(Channels{{{{.name = "a"}}, {}, {}, {{.name = "t", .identity = identity}}}}),
                  "E channel 'numerical.t' declares an incomplete identity.");
    }
    auto sign_count = domainTransport("a", "p");
    sign_count.signs = {1};
    EXPECT_EQ(declare(Channels{{{{.name = "a"}}, {}, {}, {{.name = "t", .identity = sign_count}}}}),
              "Channel 'numerical.t' declares a sign count other than its term count.");
    EXPECT_EQ(declare(Channels{{{{.name = "a"}}, {}, {}, {{.name = "t", .identity = domainTransport("a", "p")}}}}),
              "accepted");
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

/// The value named @p name in @p values as the alternative T (a failure, and
/// T{}, when there is no such value or it holds another alternative).
template <class T>
T namedValue(const svmp::FE::RecordValues& values, std::string_view name)
{
    const auto* value = values.find(name);
    const T* held = value == nullptr ? nullptr : std::get_if<T>(value);
    if (held == nullptr) {
        ADD_FAILURE() << "no value of the expected alternative named '" << name << "'";
        return T{};
    }
    return *held;
}

/// The real named @p name in @p values, or NaN with a failure.
double namedReal(const svmp::FE::RecordValues& values, std::string_view name)
{
    const auto real = values.real(name);
    if (!real.has_value()) {
        ADD_FAILURE() << "the real named '" << name << "' is absent";
        return kNaN;
    }
    return *real;
}

// The values of an attempt by name: each metadata member, the rejection
// reason, the staged flag and each total under its member's name; per kind
// the declared channel names; each channel's values, applicability and owner
// under its qualified name.  Words and reals keep their bits.
TEST(EnergyBalanceLedger, RecordValuesNameEveryValueOfAnAttempt)
{
    EnergyBalanceLedger ledger(catalogue());
    auto row = metadata(1u);
    row.extension_map_revision_before = 31u;
    row.physical_endpoint_extension_map_revision = 32u;
    row.extension_map_revision_after = 33u;
    row.level_record_name = "BackwardEuler";
    ledger.beginAttempt(row);
    ledger.stageBalance(values({1.0, 2.0}, {1.5, 2.25}), produced(ledger.catalogue()), inputs());
    ledger.commitAttempt();
    const auto& attempt = ledger.acceptedAttempts().back();
    const auto named = systems::energyBalanceRecordValues(ledger.catalogue(), attempt);

    const std::vector<std::pair<std::string, std::uint64_t>> words{
        {"transaction_id", row.transaction_id},
        {"step", row.step},
        {"attempt", row.attempt},
        {"algebraic_state_revision_before", row.algebraic_state_revision_before},
        {"physical_endpoint_algebraic_state_revision", row.physical_endpoint_algebraic_state_revision},
        {"algebraic_state_revision_after", row.algebraic_state_revision_after},
        {"snapshot_set_revision_before", row.snapshot_set_revision_before},
        {"physical_endpoint_snapshot_set_revision", row.physical_endpoint_snapshot_set_revision},
        {"snapshot_set_revision_after", row.snapshot_set_revision_after},
        {"mesh_topology_set_revision_before", row.mesh_topology_set_revision_before},
        {"physical_endpoint_mesh_topology_set_revision", row.physical_endpoint_mesh_topology_set_revision},
        {"mesh_topology_set_revision_after", row.mesh_topology_set_revision_after},
        {"cut_topology_set_revision_before", row.cut_topology_set_revision_before},
        {"physical_endpoint_cut_topology_set_revision", row.physical_endpoint_cut_topology_set_revision},
        {"cut_topology_set_revision_after", row.cut_topology_set_revision_after},
        {"extension_map_revision_before", 31u},
        {"physical_endpoint_extension_map_revision", 32u},
        {"extension_map_revision_after", 33u},
    };
    for (const auto& [name, word] : words) {
        EXPECT_EQ(namedValue<std::uint64_t>(named, name), word) << name;
    }
    const std::vector<std::pair<std::string, double>> reals{
        {"time_before", row.time_before},
        {"time_after", row.time_after},
        {"dt", row.dt},
        {"physical_evaluation_time", row.physical_evaluation_time},
        {"physical_evaluation_stage_fraction", row.physical_evaluation_stage_fraction},
        {"stored_energy_before", attempt.stored_energy_before},
        {"stored_energy_physical_endpoint_before_maintenance",
         attempt.stored_energy_physical_endpoint_before_maintenance},
        {"stored_energy_after", attempt.stored_energy_after},
        {"physical_stored_energy_change", attempt.physical_stored_energy_change},
        {"maintenance_stored_energy_change", attempt.maintenance_stored_energy_change},
        {"stored_energy_change", attempt.stored_energy_change},
        {"integrated_physical_dissipation", attempt.integrated_physical_dissipation},
        {"total_external_work", attempt.total_external_work},
        {"total_numerical_work", attempt.total_numerical_work},
        {"trial_balance_residual", attempt.trial_balance_residual},
        {"accepted_stored_energy_change", attempt.accepted_stored_energy_change},
        {"accepted_physical_stored_energy_change", attempt.accepted_physical_stored_energy_change},
        {"accepted_maintenance_stored_energy_change", attempt.accepted_maintenance_stored_energy_change},
        {"accepted_integrated_physical_dissipation", attempt.accepted_integrated_physical_dissipation},
        {"accepted_external_work", attempt.accepted_external_work},
        {"accepted_numerical_work", attempt.accepted_numerical_work},
        {"accepted_balance_residual", attempt.accepted_balance_residual},
    };
    for (const auto& [name, real] : reals) {
        EXPECT_TRUE(sameBits(namedReal(named, name), real)) << name;
    }
    EXPECT_NE(attempt.accepted_balance_residual, 0.0);
    EXPECT_EQ(namedValue<std::string>(named, "rejection_reason"), "none");
    EXPECT_TRUE(namedValue<bool>(named, "balance_staged"));
    // The record name of the level the residual work was evaluated at, as the attempt holds it.
    EXPECT_EQ(namedValue<std::string>(named, "level_record_name"), "BackwardEuler");

    for (const auto kind : systems::kEnergyChannelKinds) {
        const auto channels = ledger.catalogue().channels(kind);
        const auto names = named.names(systems::energyChannelKindPrefix(kind));
        ASSERT_EQ(names.size(), channels.size());
        const auto& sources = attempt.sources[systems::energyChannelKindIndex(kind)];
        for (std::size_t i = 0; i < channels.size(); ++i) {
            EXPECT_EQ(names[i], channels[i].name);
            const auto qualified = ledger.catalogue().qualifiedName(kind, i);
            if (kind == EnergyChannelKind::Stored) {
                EXPECT_TRUE(sameBits(namedReal(named, qualified + ".before"), attempt.values.stored_before[i]));
                EXPECT_TRUE(sameBits(namedReal(named, qualified + ".physical_endpoint"),
                                     attempt.values.stored_physical_endpoint[i]));
                EXPECT_TRUE(sameBits(namedReal(named, qualified + ".after"), attempt.values.stored_after[i]));
            } else {
                const auto suffix = kind == EnergyChannelKind::DissipationRate ? ".rate" : ".work";
                EXPECT_TRUE(sameBits(namedReal(named, qualified + suffix), attempt.values.values(kind)[i]))
                    << qualified;
            }
            EXPECT_EQ(namedValue<std::string>(named, qualified + ".applicability"), "produced");
            EXPECT_EQ(namedValue<std::string>(named, qualified + ".owner"), sources[i].owner);
        }
    }
    // The names the layouts read, spelled out once.
    EXPECT_TRUE(sameBits(namedReal(named, "stored.potential.after"), 2.25));
    EXPECT_TRUE(sameBits(namedReal(named, "dissipation.viscous.rate"), 0.5));
    EXPECT_TRUE(sameBits(namedReal(named, "external.body.work"), 0.125));
    EXPECT_TRUE(sameBits(namedReal(named, "numerical.stabilization.work"), -0.0625));
    EXPECT_EQ(namedValue<std::string>(named, "numerical.domain.owner"), "owner.domain");
}

// An unstaged rejection keeps its unavailable values by name: NaN channel
// values and totals, unspecified applicability, an empty owner and absent
// extension revisions.  An attempt without one value and one source for each
// declared channel is refused.
TEST(EnergyBalanceLedger, RecordValuesOfAnUnstagedRejectionKeepItsUnavailableValues)
{
    EnergyBalanceLedger ledger(catalogue());
    auto partial = metadata(1u);
    partial.physical_evaluation_time = kNaN;
    partial.physical_evaluation_stage_fraction = kNaN;
    partial.physical_endpoint_algebraic_state_revision = 0u;
    partial.algebraic_state_revision_after = 0u;
    ledger.beginAttempt(partial);
    ledger.rejectUnstagedAttempt(EnergyBalanceRejectionReason::NonlinearSolveFailure);
    const auto& rejected = ledger.rejectedAttempts().back();
    const auto named = systems::energyBalanceRecordValues(ledger.catalogue(), rejected);

    EXPECT_EQ(namedValue<std::string>(named, "rejection_reason"), "nonlinear_solve_failure");
    EXPECT_FALSE(namedValue<bool>(named, "balance_staged"));
    EXPECT_EQ(namedValue<std::uint64_t>(named, "algebraic_state_revision_after"), 0u);
    EXPECT_TRUE(std::isnan(namedReal(named, "physical_evaluation_time")));
    for (const auto* name : {"extension_map_revision_before", "physical_endpoint_extension_map_revision",
                             "extension_map_revision_after"}) {
        const auto* value = named.find(name);
        ASSERT_NE(value, nullptr) << name;
        EXPECT_TRUE(std::holds_alternative<std::monostate>(*value)) << name;
    }
    EXPECT_TRUE(std::isnan(namedReal(named, "trial_balance_residual")));
    EXPECT_TRUE(sameBits(namedReal(named, "accepted_balance_residual"), 0.0));
    EXPECT_TRUE(std::isnan(namedReal(named, "stored.kinetic.physical_endpoint")));
    EXPECT_TRUE(std::isnan(namedReal(named, "external.body.work")));
    EXPECT_EQ(namedValue<std::string>(named, "numerical.transport.applicability"), "unspecified");
    EXPECT_EQ(namedValue<std::string>(named, "numerical.transport.owner"), "");

    EXPECT_THROW(static_cast<void>(systems::energyBalanceRecordValues(ledger.catalogue(), {})),
                 std::invalid_argument);
    auto missing_source = rejected;
    missing_source.sources[systems::energyChannelKindIndex(EnergyChannelKind::NumericalWork)].pop_back();
    EXPECT_THROW(static_cast<void>(systems::energyBalanceRecordValues(ledger.catalogue(), missing_source)),
                 std::invalid_argument);
    auto missing_value = rejected;
    missing_value.values.stored_after.pop_back();
    EXPECT_THROW(static_cast<void>(systems::energyBalanceRecordValues(ledger.catalogue(), missing_value)),
                 std::invalid_argument);
}

// A channel's source prints through a layout of the attempt's values: the
// applicability by its name and the owner in double quotes (std::quoted), the
// text the ledger's own source writer printed before the layouts.
TEST(EnergyBalanceLedger, SourceLogEntriesNameApplicabilityAndQuotedOwner)
{
    namespace fe = svmp::FE;
    EnergyBalanceLedger ledger(catalogue());
    ledger.beginAttempt(metadata(1u));
    ledger.stageBalance(values({1.0, 2.0}, {1.0, 2.0}), produced(ledger.catalogue()), inputs());
    ledger.commitAttempt();
    auto attempt = ledger.acceptedAttempts().back();
    attempt.sources[systems::energyChannelKindIndex(EnergyChannelKind::Stored)].front() =
        EnergyChannelSource{.applicability = EnergyChannelApplicability::NotApplicable,
                            .owner = "Owner.with \"quote\""};
    const fe::RecordLayout layout{
        .owner = "Owner",
        .message = "channel sources",
        .entries = {fe::recordListInstances(
            "stored",
            {fe::recordField("stored_{}_applicability", fe::RecordFormat::Text, "stored.{}.applicability"),
             fe::recordField("stored_{}_owner", fe::RecordFormat::DoubleQuoted, "stored.{}.owner")})}};
    const auto line =
        fe::renderRecord(layout, systems::energyBalanceRecordValues(ledger.catalogue(), attempt));
    EXPECT_EQ(line.str(),
              "Owner: channel sources"
              " stored_kinetic_applicability=not_applicable"
              " stored_kinetic_owner=\"Owner.with \\\"quote\\\"\""
              " stored_potential_applicability=produced stored_potential_owner=\"owner.potential\"");
}

TEST(EnergyBalanceLedger, ResidualStepWorkIsMinusDtTimesThePairingInDeclaredOrder)
{
    const std::vector<std::string> channels{"convection", "weak_boundary", "ghost_penalty"};
    const auto produced = EnergyChannelApplicability::Produced;
    const std::vector<systems::ResidualWorkPairing> pairings{
        {.declaration = {.channel = "ghost_penalty",
                         .source = {.applicability = EnergyChannelApplicability::NotApplicable,
                                    .owner = "owner.ghost"}}},
        {.declaration = {.channel = "convection",
                         .source = {.applicability = produced, .owner = "owner.convection"},
                         .operator_tag = "residual"},
         .residual_state_pairing = 0.3},
        {.declaration = {.channel = "weak_boundary",
                         .source = {.applicability = produced, .owner = "owner.boundary"},
                         .operator_tag = "residual"},
         .residual_state_pairing = -1.1},
    };
    const auto works = systems::evaluateResidualStepWork(pairings, channels, 0.25, "test work");
    ASSERT_EQ(works.size(), 3u);
    EXPECT_TRUE(sameBits(works[0], -0.25 * 0.3));
    EXPECT_TRUE(sameBits(works[1], -0.25 * -1.1));
    EXPECT_TRUE(sameBits(works[2], 0.0));

    auto duplicate = pairings;
    duplicate[0].declaration.channel = "convection";
    EXPECT_THROW((void)systems::evaluateResidualStepWork(duplicate, channels, 0.25, "test work"),
                 std::invalid_argument);
    auto unknown = pairings;
    unknown[0].declaration.channel = "pruning";
    EXPECT_THROW((void)systems::evaluateResidualStepWork(unknown, channels, 0.25, "test work"),
                 std::invalid_argument);
    auto untagged = pairings;
    untagged[1].declaration.operator_tag.clear();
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

// A residual-work declaration is one value: equality compares every member,
// and a pairing that holds it is produced only when its applicability is.
TEST(EnergyBalanceLedger, ResidualWorkDeclarationIsOneValueAndThePairingReadsItsApplicability)
{
    const systems::ResidualWorkDeclaration declared{
        .channel = "convection",
        .source = {.applicability = EnergyChannelApplicability::Produced, .owner = "owner.convection"},
        .operator_tag = "residual"};
    EXPECT_EQ(declared, declared);
    auto other = declared;
    other.channel = "weak_boundary";
    EXPECT_NE(other, declared);
    other = declared;
    other.source.applicability = EnergyChannelApplicability::NotApplicable;
    EXPECT_NE(other, declared);
    other = declared;
    other.source.owner = "owner.other";
    EXPECT_NE(other, declared);
    other = declared;
    other.operator_tag = "other";
    EXPECT_NE(other, declared);

    const std::array<std::pair<EnergyChannelApplicability, bool>, 3> rows{{
        {EnergyChannelApplicability::Unspecified, false},
        {EnergyChannelApplicability::Produced, true},
        {EnergyChannelApplicability::NotApplicable, false},
    }};
    for (const auto& [applicability, produced] : rows) {
        systems::ResidualWorkPairing pairing{.declaration = declared, .residual_state_pairing = 0.5};
        pairing.declaration.source.applicability = applicability;
        EXPECT_EQ(pairing.produced(), produced) << systems::energyChannelApplicabilityName(applicability);
    }
}

// Each refusal of evaluateResidualStepWork reads the declaration the pairing
// holds and keeps its text; an unspecified applicability is read as
// inapplicable.
TEST(EnergyBalanceLedger, ResidualStepWorkRefusalsKeepTheirTexts)
{
    const std::vector<std::string> channels{"convection", "ghost_penalty"};
    const std::vector<systems::ResidualWorkPairing> pairings{
        {.declaration = {.channel = "convection",
                         .source = {.applicability = EnergyChannelApplicability::Produced,
                                    .owner = "owner.convection"},
                         .operator_tag = "residual"},
         .residual_state_pairing = 0.3},
        {.declaration = {.channel = "ghost_penalty",
                         .source = {.applicability = EnergyChannelApplicability::NotApplicable,
                                    .owner = "owner.ghost"}}},
    };
    const auto refusal = [&](const std::vector<systems::ResidualWorkPairing>& rows, double dt) {
        return ts::test::thrownText(
            [&] { (void)systems::evaluateResidualStepWork(rows, channels, dt, "test work"); });
    };
    EXPECT_EQ(refusal(pairings, 0.25), "none");
    EXPECT_EQ(refusal(pairings, 0.0), "Test work requires a finite positive duration.");
    EXPECT_EQ(refusal({pairings[0]}, 0.25), "Test work requires exactly 2 connected channel rows.");
    auto rows = pairings;
    rows[1].declaration.source.owner = " \t";
    EXPECT_EQ(refusal(rows, 0.25), "Test work requires one named channel owner.");
    rows = pairings;
    rows[0].residual_state_pairing = kNaN;
    EXPECT_EQ(refusal(rows, 0.25), "Test work requires a finite residual/state pairing.");
    rows = pairings;
    rows[0].declaration.operator_tag.clear();
    EXPECT_EQ(refusal(rows, 0.25), "A produced test work channel requires an operator tag.");
    rows = pairings;
    rows[1].declaration.operator_tag = "residual";
    EXPECT_EQ(refusal(rows, 0.25),
              "An inapplicable test work channel requires an empty operator and exact-zero pairing.");
    rows = pairings;
    rows[1].declaration.source.applicability = EnergyChannelApplicability::Unspecified;
    rows[1].residual_state_pairing = 1.0;
    EXPECT_EQ(refusal(rows, 0.25),
              "An inapplicable test work channel requires an empty operator and exact-zero pairing.");
    rows = pairings;
    rows[0].residual_state_pairing = std::numeric_limits<double>::max();
    EXPECT_EQ(refusal(rows, 4.0), "Test work step work is not finite.");
    rows = pairings;
    rows[1].declaration.channel = "pruning";
    EXPECT_EQ(refusal(rows, 0.25), "Test work contains an unknown connected channel 'pruning'.");
    rows = pairings;
    rows[1].declaration.channel = "convection";
    EXPECT_EQ(refusal(rows, 0.25), "Test work contains a duplicate channel 'convection'.");
}

// The coverage answers by name and fails closed: a channel it does not list
// is Unspecified and a fact it does not list is false; the first row of a
// name answers.
TEST(EnergyBalanceLedger, ExternalWorkCoverageAnswersByNameAndFailsClosed)
{
    const systems::ExternalWorkCoverage coverage{
        .channels = {{"traction", EnergyChannelApplicability::NotApplicable},
                     {"flux", EnergyChannelApplicability::Unspecified},
                     {"traction", EnergyChannelApplicability::Produced}},
        .facts = {{"closed", true}, {"fixed", false}, {"closed", false}},
        .owner = "owner.coverage"};
    EXPECT_EQ(coverage.applicability("traction"), EnergyChannelApplicability::NotApplicable);
    EXPECT_EQ(coverage.applicability("flux"), EnergyChannelApplicability::Unspecified);
    EXPECT_EQ(coverage.applicability("source"), EnergyChannelApplicability::Unspecified);
    EXPECT_EQ(coverage.applicability(""), EnergyChannelApplicability::Unspecified);
    EXPECT_TRUE(coverage.fact("closed"));
    EXPECT_FALSE(coverage.fact("fixed"));
    EXPECT_FALSE(coverage.fact("open"));

    const systems::ExternalWorkCoverage empty{};
    EXPECT_EQ(empty.applicability("traction"), EnergyChannelApplicability::Unspecified);
    EXPECT_FALSE(empty.fact("closed"));
    EXPECT_TRUE(empty.owner.empty());

    EXPECT_EQ(coverage, coverage);
    auto other = coverage;
    other.channels.front().second = EnergyChannelApplicability::Unspecified;
    EXPECT_NE(other, coverage);
    other = coverage;
    other.facts.pop_back();
    EXPECT_NE(other, coverage);
    other = coverage;
    other.owner = "owner.other";
    EXPECT_NE(other, coverage);
}

// An attempt rejected before a balance is staged takes its step, interval and
// capability row from its issued level and its "before" revisions from the
// accepted endpoint it starts from; every refusal names the catalogue's
// subject.
TEST(EnergyBalanceLedger, UnstagedAttemptMetadataTakesTheLevelAndTheStartingEndpoint)
{
    const auto ledger_catalogue = catalogue();
    const systems::EnergyBalanceEndpoint before{
        .accepted_step = 4u,
        .accepted_time = 1.0,
        .dt = 0.25,
        .pre_maintenance_endpoint_state_revision = 500u,
        .state_revision = 501u,
        .snapshot_set_revision = 601u,
        .mesh_topology_set_revision = 701u,
        .cut_topology_set_revision = 801u,
        .extension_map_revision = 901u};
    const auto level = ts::test::issuedEndpointLevel(
        ts::SchemeKind::BackwardEuler, {.step = 5u, .attempt = 1u, .start = 1.0, .end = 1.25, .dt = 0.25});
    const auto metadata = systems::unstagedAttemptMetadata(ledger_catalogue, 71u, 2u, level, before);
    EXPECT_EQ(metadata.transaction_id, 71u);
    EXPECT_EQ(metadata.step, 5u);
    EXPECT_EQ(metadata.attempt, 2u);
    EXPECT_TRUE(sameBits(metadata.time_before, 1.0));
    EXPECT_TRUE(sameBits(metadata.time_after, 1.25));
    EXPECT_TRUE(sameBits(metadata.dt, 0.25));
    EXPECT_EQ(metadata.stage_capabilities, level.capabilities);
    EXPECT_TRUE(std::isnan(metadata.physical_evaluation_time));
    EXPECT_TRUE(std::isnan(metadata.physical_evaluation_stage_fraction));
    EXPECT_EQ(metadata.algebraic_state_revision_before, 501u);
    EXPECT_EQ(metadata.snapshot_set_revision_before, 601u);
    EXPECT_EQ(metadata.mesh_topology_set_revision_before, 701u);
    EXPECT_EQ(metadata.cut_topology_set_revision_before, 801u);
    EXPECT_EQ(metadata.extension_map_revision_before, std::optional<std::uint64_t>(901u));
    EXPECT_EQ(metadata.physical_endpoint_algebraic_state_revision, 0u);
    EXPECT_EQ(metadata.algebraic_state_revision_after, 0u);
    EXPECT_EQ(metadata.snapshot_set_revision_after, 0u);
    EXPECT_FALSE(metadata.physical_endpoint_extension_map_revision.has_value());
    EXPECT_FALSE(metadata.extension_map_revision_after.has_value());

    const std::string endpoint =
        "An unstaged test energy attempt requires one complete matching accepted starting endpoint.";
    const std::string interval = "An unstaged test energy attempt requires one finite positive time interval.";
    const auto text = [&](std::uint64_t transaction,
                          std::uint64_t attempt,
                          const systems::OperatorStageMeasurementMetadata& attempt_level,
                          const systems::EnergyBalanceEndpoint& start) {
        return ts::test::thrownText([&] {
            (void)systems::unstagedAttemptMetadata(ledger_catalogue, transaction, attempt, attempt_level, start);
        });
    };
    EXPECT_EQ(text(71u, 2u, level, before), "none");
    EXPECT_EQ(text(0u, 2u, level, before), endpoint);
    EXPECT_EQ(text(71u, 0u, level, before), endpoint);
    const auto level_with = [&](auto change) {
        auto changed = level;
        change(changed);
        return changed;
    };
    using Level = systems::OperatorStageMeasurementMetadata;
    EXPECT_EQ(text(71u, 2u, level_with([](Level& l) { l.prospective_accepted_step = 0u; }), before), endpoint);
    EXPECT_EQ(text(71u, 2u, level_with([](Level& l) { l.prospective_accepted_step = 6u; }), before), endpoint);
    EXPECT_EQ(text(71u, 2u, level_with([](Level& l) { l.step_start_time = kNaN; }), before), endpoint);
    EXPECT_EQ(text(71u, 2u, level_with([](Level& l) { l.dt = 0.0; }), before), endpoint);
    EXPECT_EQ(text(71u, 2u, level_with([](Level& l) { l.dt = -0.25; }), before), endpoint);
    EXPECT_EQ(text(71u, 2u, level_with([](Level& l) { l.dt = std::numeric_limits<double>::infinity(); }), before),
              endpoint);
    const auto endpoint_with = [&](auto change) {
        auto changed = before;
        change(changed);
        return changed;
    };
    using Endpoint = systems::EnergyBalanceEndpoint;
    EXPECT_EQ(text(71u, 2u, level,
                   endpoint_with([](Endpoint& e) { e.accepted_step = std::numeric_limits<std::uint64_t>::max(); })),
              endpoint);
    EXPECT_EQ(text(71u, 2u, level, endpoint_with([](Endpoint& e) { e.accepted_time = kNaN; })), endpoint);
    EXPECT_EQ(text(71u, 2u, level, endpoint_with([](Endpoint& e) { e.state_revision = 0u; })), endpoint);
    EXPECT_EQ(text(71u, 2u, level, endpoint_with([](Endpoint& e) { e.snapshot_set_revision = 0u; })), endpoint);
    EXPECT_EQ(text(71u, 2u, level, endpoint_with([](Endpoint& e) { e.mesh_topology_set_revision = 0u; })),
              endpoint);
    EXPECT_EQ(text(71u, 2u, level, endpoint_with([](Endpoint& e) { e.cut_topology_set_revision = 0u; })), endpoint);
    EXPECT_EQ(text(71u, 2u, level, endpoint_with([](Endpoint& e) { e.extension_map_revision = 0u; })), endpoint);
    // Unread: the endpoint's own step length and its revision before maintenance.
    EXPECT_EQ(text(71u, 2u, level, endpoint_with([](Endpoint& e) {
                  e.extension_map_revision.reset();
                  e.dt = kNaN;
                  e.pre_maintenance_endpoint_state_revision = 0u;
              })),
              "none");
    EXPECT_EQ(text(71u, 2u, level_with([](Level& l) { l.step_end_time = kNaN; }), before), interval);
    EXPECT_EQ(text(71u, 2u, level_with([](Level& l) { l.step_end_time = l.step_start_time; }), before), interval);
    EXPECT_EQ(text(71u, 2u, level_with([](Level& l) { l.step_end_time = std::nextafter(1.25, 2.0); }), before),
              interval);
}

// The level's start time agrees with the endpoint's time within 64 epsilon of
// their scale (finiteValuesAgree), on both sides, and not one step beyond.
TEST(EnergyBalanceLedger, UnstagedAttemptMetadataStartAgreesWithinSixtyFourEpsilon)
{
    const auto ledger_catalogue = catalogue();
    const systems::EnergyBalanceEndpoint before{.accepted_step = 4u,
                                                .accepted_time = 1.0,
                                                .dt = 0.25,
                                                .state_revision = 501u,
                                                .snapshot_set_revision = 601u,
                                                .mesh_topology_set_revision = 701u,
                                                .cut_topology_set_revision = 801u};
    const double eps = std::numeric_limits<double>::epsilon();
    const auto starting_at = [&](double start) {
        return ts::test::thrownText([&] {
            (void)systems::unstagedAttemptMetadata(
                ledger_catalogue, 71u, 1u,
                ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler,
                                              {.step = 5u, .attempt = 0u, .start = start, .end = start + 0.25,
                                               .dt = 0.25}),
                before);
        });
    };
    const std::string endpoint =
        "An unstaged test energy attempt requires one complete matching accepted starting endpoint.";
    const double above = 1.0 + 64.0 * eps;  // scale 1 + 64 eps
    const double below = 1.0 - 64.0 * eps;  // scale 1
    EXPECT_TRUE(systems::finiteValuesAgree(1.0, above, 64.0));
    EXPECT_TRUE(systems::finiteValuesAgree(1.0, below, 64.0));
    EXPECT_EQ(starting_at(above), "none");
    EXPECT_EQ(starting_at(below), "none");
    EXPECT_EQ(starting_at(std::nextafter(above, 2.0)), endpoint);
    EXPECT_EQ(starting_at(std::nextafter(below, 0.0)), endpoint);
}

// The ledger catalogue refuses each member of the channel model it does not
// evaluate, one at a time; a vocabulary rule with default members is still an
// incomplete identity there.
TEST(EnergyBalanceLedger, CatalogueRefusesMembersTheLedgerDoesNotEvaluate)
{
    using Channels = std::array<std::vector<ChannelDeclaration>, 4>;
    const auto declare = [](ChannelDeclaration numerical) {
        try {
            const EnergyBalanceCatalogue declared(
                "test energy", Channels{{{{.name = "kinetic"}}, {}, {}, {std::move(numerical)}}});
            (void)declared;
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string("accepted");
    };
    const std::string refused =
        "Test energy channel 'numerical.n' declares a member the ledger does not evaluate.";
    using systems::ChannelPresence;
    using systems::ChannelTerm;
    using Tolerance = systems::ChannelTolerance::Kind;
    const std::vector<std::pair<std::string, ChannelDeclaration>> cases{
        {"components", {.name = "n", .components = 2u}},
        {"positive", {.name = "n", .positive = true}},
        {"finite", {.name = "n", .finite = false}},
        {"presence", {.name = "n", .presence = ChannelPresence::Optional}},
        {"terms", {.name = "n", .identity = {.terms = {ChannelTerm{}}}}},
        {"signs", {.name = "n", .identity = {.signs = {1}}}},
        {"tolerance", {.name = "n", .identity = {.tolerance = {.kind = Tolerance::Agree, .factor = 1.0}}}},
        {"identity components", {.name = "n", .identity = {.components = 3u}}},
        {"failure", {.name = "n", .identity = {.failure = "text"}}},
        {"step mean", {.name = "n", .step_mean = true}},
        {"functional read", {.name = "n", .functional_read = systems::FunctionalValueRead::Sum}},
    };
    for (const auto& [member, channel] : cases) {
        EXPECT_EQ(declare(channel), refused) << member;
    }
    EXPECT_EQ(declare({.name = "n"}), "accepted");
    EXPECT_EQ(declare({.name = "n", .identity = {.rule = Rule::MomentBound}}),
              "Test energy channel 'numerical.n' declares an incomplete identity.");
}

// ---------------------------------------------------------------------------
// The channel model over one table of named values: flags, check rows and
// derives (deriveChannels, firstChannelCheckFailure)
// ---------------------------------------------------------------------------

using svmp::FE::Real;
using svmp::FE::RecordValues;
using systems::ChannelFactor;
using systems::ChannelPresence;
using systems::ChannelTerm;
using systems::ChannelTolerance;
using Read = ChannelFactor::Read;
using Tolerance = ChannelTolerance::Kind;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr std::string_view kCallText = "the call's text";

ChannelFactor valueOf(std::string name)
{
    return ChannelFactor{.name = std::move(name)};
}

ChannelFactor componentOf(std::string name)
{
    return ChannelFactor{.name = std::move(name), .read = Read::Component};
}

ChannelFactor squaredNormOf(std::string name)
{
    return ChannelFactor{.name = std::move(name), .read = Read::SquaredNorm};
}

ChannelTerm termOf(std::vector<ChannelFactor> factors,
                   std::vector<ChannelFactor> divisors = {},
                   double scale = 1.0)
{
    return ChannelTerm{.scale = scale, .factors = std::move(factors), .divisors = std::move(divisors)};
}

/// A derive of @p terms with @p signs on the channel @p name.
ChannelDeclaration derived(std::string name, std::vector<ChannelTerm> terms, std::vector<int> signs = {})
{
    return ChannelDeclaration{
        .name = std::move(name),
        .identity = {.rule = Rule::LinearCombination, .terms = std::move(terms), .signs = std::move(signs)},
    };
}

/// The text of the first failure, or "holds".
std::string checked(std::span<const ChannelDeclaration> channels,
                    std::span<const ChannelIdentity> checks,
                    const RecordValues& values,
                    std::span<const std::string_view> instances = {})
{
    const auto failure = systems::firstChannelCheckFailure(channels, checks, values, kCallText, instances);
    return failure.has_value() ? std::string(*failure) : std::string("holds");
}

bool rowHolds(const ChannelIdentity& row, const RecordValues& values)
{
    return checked({}, std::span<const ChannelIdentity>(&row, 1u), values) == "holds";
}

/// The value derived for @p channel over @p values (absent: std::nullopt).
std::optional<Real> derive(const ChannelDeclaration& channel, RecordValues values)
{
    systems::deriveChannels(std::span<const ChannelDeclaration>(&channel, 1u), values);
    return values.real(channel.name);
}

TEST(ChannelModel, PresenceDecidesAnAbsentValue)
{
    const std::vector<ChannelDeclaration> always{{.name = "a"}};
    const std::vector<ChannelDeclaration> optional{{.name = "a", .presence = ChannelPresence::Optional}};
    RecordValues values;
    values.setAbsent("a");
    EXPECT_EQ(checked(always, {}, values), kCallText);
    EXPECT_EQ(checked(optional, {}, values), "holds");
    values.set("a", 1.0);
    EXPECT_EQ(checked(always, {}, values), "holds");
    EXPECT_EQ(checked(optional, {}, values), "holds");
    // A present value of an Optional channel meets its flags.
    values.set("a", kNaN);
    EXPECT_EQ(checked(optional, {}, values), kCallText);
}

TEST(ChannelModel, FiniteFlagChecksEveryComponent)
{
    const std::vector<ChannelDeclaration> finite{{.name = "v", .components = 3u}};
    const std::vector<ChannelDeclaration> unchecked{{.name = "v", .components = 3u, .finite = false}};
    for (const double bad : {kNaN, kInf, -kInf}) {
        RecordValues values;
        values.set("v", std::vector<Real>{1.0, -2.0, bad});
        EXPECT_EQ(checked(finite, {}, values), kCallText) << bad;
        EXPECT_EQ(checked(unchecked, {}, values), "holds") << bad;
    }
    RecordValues values;
    values.set("v", std::vector<Real>{1.0, -2.0, 3.0});
    EXPECT_EQ(checked(finite, {}, values), "holds");
}

TEST(ChannelModel, NonnegativeFlagRefusesOnlyNegativeValues)
{
    const std::vector<ChannelDeclaration> nonnegative{{.name = "x", .nonnegative = true}};
    const std::vector<ChannelDeclaration> sign_only{{.name = "x", .nonnegative = true, .finite = false}};
    const auto with = [](auto value) {
        RecordValues values;
        values.set("x", value);
        return values;
    };
    EXPECT_EQ(checked(nonnegative, {}, with(-1.0)), kCallText);
    EXPECT_EQ(checked(nonnegative, {}, with(-0.0)), "holds");
    EXPECT_EQ(checked(nonnegative, {}, with(0.0)), "holds");
    // NaN is not negative: it passes this flag and fails the finite flag.
    EXPECT_EQ(checked(sign_only, {}, with(kNaN)), "holds");
    EXPECT_EQ(checked(nonnegative, {}, with(kNaN)), kCallText);
    EXPECT_EQ(checked(nonnegative, {}, with(std::int64_t{-1})), kCallText);
    EXPECT_EQ(checked(nonnegative, {}, with(std::int64_t{0})), "holds");
}

TEST(ChannelModel, PositiveFlagRefusesZeroNegativeZeroAndNaN)
{
    const std::vector<ChannelDeclaration> positive{{.name = "x", .positive = true, .finite = false}};
    const auto with = [](auto value) {
        RecordValues values;
        values.set("x", value);
        return values;
    };
    EXPECT_EQ(checked(positive, {}, with(0.0)), kCallText);
    EXPECT_EQ(checked(positive, {}, with(-0.0)), kCallText);
    EXPECT_EQ(checked(positive, {}, with(kNaN)), kCallText);
    EXPECT_EQ(checked(positive, {}, with(-1.0)), kCallText);
    EXPECT_EQ(checked(positive, {}, with(1.0)), "holds");
    EXPECT_EQ(checked(positive, {}, with(std::numeric_limits<double>::denorm_min())), "holds");
    // An unsigned count is read as its real: zero fails, one holds.
    EXPECT_EQ(checked(positive, {}, with(std::size_t{0})), kCallText);
    EXPECT_EQ(checked(positive, {}, with(std::size_t{1})), "holds");
}

// A term is ((scale * f1) * f2 * ...) / d1 / ..., left to right; a squared
// norm sums from +0.0 in ascending component order.
TEST(ChannelModel, TermsEvaluateLeftToRight)
{
    const auto product = derived("t", {termOf({valueOf("a"), valueOf("b")}, {valueOf("c"), valueOf("d")}, 2.0)});
    const std::vector<double> grid{0.1, -0.3, 3.0, 7.0 / 3.0, 1.0e-300, 1.0e300, -0.0, 0.0};
    std::size_t compared = 0u;
    for (const double a : grid) {
        for (const double b : grid) {
            for (const double c : grid) {
                for (const double d : grid) {
                    RecordValues values;
                    values.set("a", a).set("b", b).set("c", c).set("d", d);
                    const auto t = derive(product, values);
                    ASSERT_TRUE(t.has_value());
                    EXPECT_TRUE(sameBits(*t, ((2.0 * a) * b) / c / d)) << a << " " << b << " " << c << " " << d;
                    ++compared;
                }
            }
        }
    }
    EXPECT_EQ(compared, 4096u);

    const auto norm = derived("n", {termOf({squaredNormOf("v")})});
    RecordValues values;
    values.set("v", std::vector<Real>{1.0e8, 1.0, 1.0});
    // Ascending: (1e16 + 1) + 1 rounds to 1e16; descending would give 1e16 + 2.
    EXPECT_TRUE(sameBits(*derive(norm, values), ((0.0 + 1.0e16) + 1.0) + 1.0));
    EXPECT_TRUE(sameBits(*derive(norm, values), 1.0e16));
    values.set("v", std::vector<Real>{-0.0, -0.0});
    EXPECT_FALSE(std::signbit(*derive(norm, values)));
    values.set("v", std::vector<Real>{});
    EXPECT_TRUE(sameBits(*derive(norm, values), 0.0));
}

TEST(ChannelModel, LinearCombinationDerivesInDeclaredOrder)
{
    RecordValues values;
    values.set("a", 1.0e16).set("b", 1.0).set("c", -1.0e16).set("d", 1.0e16);
    // (1e16 + 1) + -1e16 is 0, not 1.
    EXPECT_TRUE(sameBits(*derive(derived("t", {termOf({valueOf("a")}), termOf({valueOf("b")}),
                                               termOf({valueOf("c")})}),
                                 values),
                         0.0));
    EXPECT_TRUE(sameBits(*derive(derived("t",
                                         {termOf({valueOf("a")}), termOf({valueOf("b")}), termOf({valueOf("d")})},
                                         {1, 1, -1}),
                                 values),
                         (1.0e16 + 1.0) - 1.0e16));
    // A first sign -1 negates the first term.
    EXPECT_TRUE(std::signbit(*derive(derived("t", {termOf({valueOf("a")})}, {-1}), values)));

    // An absent value makes the derived value absent; later derives read
    // earlier ones, in declared order.
    values.setAbsent("e");
    const std::vector<ChannelDeclaration> chain{
        derived("t", {termOf({valueOf("a")}), termOf({valueOf("b")})}, {1, -1}),
        derived("u", {termOf({valueOf("t")}, {}, 2.0)}),
        derived("w", {termOf({valueOf("a")}), termOf({valueOf("e")})}),
        derived("z", {termOf({valueOf("w")})}),
    };
    auto table = values;
    systems::deriveChannels(chain, table);
    EXPECT_TRUE(sameBits(*table.real("t"), 1.0e16 - 1.0));
    EXPECT_TRUE(sameBits(*table.real("u"), 2.0 * (1.0e16 - 1.0)));
    EXPECT_FALSE(table.real("w").has_value());
    EXPECT_FALSE(table.real("z").has_value());
    // A supplied channel is not derived.
    auto supplied = values;
    const std::vector<ChannelDeclaration> plain{{.name = "a"}};
    systems::deriveChannels(plain, supplied);
    EXPECT_TRUE(sameBits(*supplied.real("a"), 1.0e16));
    // A derived name the table already holds is refused.
    EXPECT_THROW(systems::deriveChannels(chain, table), std::invalid_argument);
}

// The finite agreement: Agree is finiteValuesAgree of the observed value and
// the sum; Exact is ==; an absent observed value holds.
TEST(ChannelModel, LinearCombinationChecksCompareTheObservedValue)
{
    const ChannelIdentity agree{
        .rule = Rule::LinearCombination,
        .operands = {"o"},
        .terms = {termOf({valueOf("a")}), termOf({valueOf("b")})},
        .signs = {1, -1},
        .tolerance = {.kind = Tolerance::Agree, .factor = 1024.0},
    };
    const auto holds = [&agree](double o, double a, double b) {
        RecordValues values;
        values.set("o", o).set("a", a).set("b", b);
        return rowHolds(agree, values);
    };
    // 4 - 1 = 3; below 3 the scale is 3, and 3 - 1024 * eps * 3 is representable.
    const double tolerance = 1024.0 * kEps * 3.0;
    const double edge = 3.0 - tolerance;
    ASSERT_EQ(3.0 - edge, tolerance);
    EXPECT_TRUE(holds(3.0, 4.0, 1.0));
    EXPECT_TRUE(holds(edge, 4.0, 1.0));
    EXPECT_FALSE(holds(std::nextafter(edge, -kInf), 4.0, 1.0));
    EXPECT_FALSE(holds(kNaN, 4.0, 1.0));
    EXPECT_FALSE(holds(3.0, kInf, 1.0));
    // Equal to finiteValuesAgree on a grid.
    const std::vector<double> grid{0.0, -0.0, 1.0, -1.0, 3.0, edge, std::nextafter(edge, -kInf), 1.0e16,
                                   1.0e300, -1.0e300, std::numeric_limits<double>::max(), kInf, kNaN};
    for (const double o : grid) {
        for (const double a : grid) {
            for (const double b : grid) {
                EXPECT_EQ(holds(o, a, b), systems::finiteValuesAgree(o, a - b, 1024.0)) << o << " " << a << " " << b;
            }
        }
    }

    ChannelIdentity exact{
        .rule = Rule::LinearCombination,
        .operands = {"o"},
        .terms = {termOf({valueOf("a")})},
        .tolerance = {.kind = Tolerance::Exact},
    };
    RecordValues values;
    values.set("o", 0.0).set("a", -0.0);
    EXPECT_TRUE(rowHolds(exact, values));
    values.set("o", kNaN).set("a", kNaN);
    EXPECT_FALSE(rowHolds(exact, values));
    values.set("o", 1.0).set("a", std::nextafter(1.0, 2.0));
    EXPECT_FALSE(rowHolds(exact, values));
    // An absent observed value holds; an absent term with a present observed
    // value fails.
    values.setAbsent("o");
    EXPECT_TRUE(rowHolds(exact, values));
    values.set("o", 1.0).setAbsent("a");
    EXPECT_FALSE(rowHolds(exact, values));
}

// Rows of today's identity shapes evaluate their expression trees as the
// checks they replace, written inline as they read: near (factor 1024),
// bounded_moment and near_difference (factor 2048).
TEST(ChannelModel, RowsDecideAsTheChecksWrittenInline)
{
    const auto near = [](Real lhs, Real rhs) {
        if (!std::isfinite(lhs) || !std::isfinite(rhs)) {
            return false;
        }
        const Real scale = std::max({Real{1.0}, std::abs(lhs), std::abs(rhs)});
        return std::abs(lhs - rhs) <= Real{1024.0} * std::numeric_limits<Real>::epsilon() * scale;
    };
    const auto bounded_moment = [](Real moment_squared, Real bound) {
        const Real scale = std::max({Real{1.0}, std::abs(moment_squared), std::abs(bound)});
        return std::isfinite(moment_squared) && std::isfinite(bound) &&
               moment_squared <= bound + Real{2048.0} * std::numeric_limits<Real>::epsilon() * scale;
    };
    const auto near_difference = [](Real observed, Real negative, Real positive) {
        if (!std::isfinite(observed) || !std::isfinite(negative) || !std::isfinite(positive)) {
            return false;
        }
        const Real scale =
            std::max({Real{1.0}, std::abs(observed), std::abs(negative), std::abs(positive)});
        return std::abs(observed - (negative - positive)) <=
               Real{2048.0} * std::numeric_limits<Real>::epsilon() * scale;
    };
    const auto squared_norm = [](const std::vector<Real>& values) {
        Real result{0.0};
        for (const auto value : values) {
            result += value * value;
        }
        return result;
    };
    const ChannelTolerance agree{.kind = Tolerance::Agree, .factor = 1024.0};
    const ChannelTolerance bound{.kind = Tolerance::MomentBound, .factor = 2048.0};
    const ChannelTolerance difference{.kind = Tolerance::DifferenceIdentity, .factor = 2048.0};
    const auto check = [](std::vector<std::string> operands, std::vector<ChannelTerm> terms, std::vector<int> signs,
                          ChannelTolerance tolerance, std::size_t components) {
        const Rule rule = tolerance.kind == Tolerance::MomentBound          ? Rule::MomentBound
                          : tolerance.kind == Tolerance::DifferenceIdentity ? Rule::DifferenceIdentity
                                                                            : Rule::LinearCombination;
        return ChannelIdentity{.rule = rule,
                               .operands = std::move(operands),
                               .terms = std::move(terms),
                               .signs = std::move(signs),
                               .tolerance = tolerance,
                               .components = components};
    };
    const std::vector<ChannelIdentity> rows{
        // 0: o ~ a + b; 1: o ~ a - b; 2: o ~ c * a; 3: o ~ a / m
        check({"o"}, {termOf({valueOf("a")}), termOf({valueOf("b")})}, {1, 1}, agree, 0u),
        check({"o"}, {termOf({valueOf("a")}), termOf({valueOf("b")})}, {1, -1}, agree, 0u),
        check({"o"}, {termOf({valueOf("c"), valueOf("a")})}, {}, agree, 0u),
        check({"o"}, {termOf({valueOf("a")}, {valueOf("m")})}, {}, agree, 0u),
        // 4: (a * a) <= (m * b); 5: |v|^2 <= (m * b); 6: (2 * a) / c <= (m * b) * b; 7: |v|^2 <= (2 * m) * a
        check({}, {termOf({valueOf("a"), valueOf("a")}), termOf({valueOf("m"), valueOf("b")})}, {}, bound, 0u),
        check({}, {termOf({squaredNormOf("v")}), termOf({valueOf("m"), valueOf("b")})}, {}, bound, 0u),
        check({}, {termOf({valueOf("a")}, {valueOf("c")}, 2.0), termOf({valueOf("m"), valueOf("b"), valueOf("b")})},
              {}, bound, 0u),
        check({}, {termOf({squaredNormOf("v")}), termOf({valueOf("m"), valueOf("a")}, {}, 2.0)}, {}, bound, 0u),
        // 8: v[k] ~ (c * m) * w[k]; 9: v[k] ~ (c * w[k]) * m; 10: v[k] vs w[k] - x[k]
        check({"v"}, {termOf({valueOf("c"), valueOf("m"), componentOf("w")})}, {}, agree, 3u),
        check({"v"}, {termOf({valueOf("c"), componentOf("w"), valueOf("m")})}, {}, agree, 3u),
        check({"v", "w", "x"}, {}, {}, difference, 3u),
    };
    std::mt19937_64 generator(20261214u);
    std::uniform_real_distribution<Real> exponent(Real{-6.0}, Real{6.0});
    std::uniform_real_distribution<Real> offset(Real{-2.0}, Real{2.0});
    std::bernoulli_distribution negative(0.3);
    const auto random = [&] {
        return (negative(generator) ? Real{-1.0} : Real{1.0}) * std::pow(Real{10.0}, exponent(generator));
    };
    // A value placed within a few tolerances of @p target.
    const auto near_to = [&](Real target, Real factor) {
        return target + offset(generator) * factor * kEps * std::max(Real{1.0}, std::abs(target));
    };
    std::array<std::size_t, 11> holding{};
    std::array<std::size_t, 11> failing{};
    for (int sample = 0; sample < 4000; ++sample) {
        const Real a = random();
        const Real b = std::abs(random());
        const Real c = random();
        const Real m = std::abs(random());
        std::vector<Real> w{random(), random(), random()};
        std::vector<Real> x{random(), random(), random()};
        const int shape = sample % 11;
        // The observed values sit near each row's expected value so that both
        // decisions occur.
        Real o = 0.0;
        std::vector<Real> v(3u);
        Real a_row = a;
        Real b_row = b;
        switch (shape) {
            case 0: o = near_to(a + b, 1024.0); break;
            case 1: o = near_to(a - b, 1024.0); break;
            case 2: o = near_to(c * a, 1024.0); break;
            case 3: o = near_to(a / m, 1024.0); break;
            case 4: b_row = near_to(a * a, 2048.0) / m; break;
            case 5: v = {random(), random(), random()}; b_row = near_to(squared_norm(v), 2048.0) / m; break;
            case 6: a_row = std::abs(a); b_row = std::sqrt(std::abs(near_to(2.0 * a_row / c, 2048.0) / m)); break;
            case 7: v = {random(), random(), random()}; a_row = near_to(squared_norm(v), 2048.0) / (2.0 * m); break;
            case 8:
                for (std::size_t k = 0; k < 3u; ++k) {
                    v[k] = near_to(c * m * w[k], 1024.0);
                }
                break;
            case 9:
                for (std::size_t k = 0; k < 3u; ++k) {
                    v[k] = near_to(c * w[k] * m, 1024.0);
                }
                break;
            default:
                for (std::size_t k = 0; k < 3u; ++k) {
                    v[k] = near_to(w[k] - x[k], 2048.0);
                }
                break;
        }
        RecordValues values;
        values.set("o", o).set("a", a_row).set("b", b_row).set("c", c).set("m", m).set("v", v).set("w", w).set("x", x);
        bool expected = false;
        switch (shape) {
            case 0: expected = near(o, a_row + b_row); break;
            case 1: expected = near(o, a_row - b_row); break;
            case 2: expected = near(o, c * a_row); break;
            case 3: expected = near(o, a_row / m); break;
            case 4: expected = bounded_moment(a_row * a_row, m * b_row); break;
            case 5: expected = bounded_moment(squared_norm(v), m * b_row); break;
            case 6: expected = bounded_moment(Real{2.0} * a_row / c, m * b_row * b_row); break;
            case 7: expected = bounded_moment(squared_norm(v), Real{2.0} * m * a_row); break;
            case 8:
            case 9:
            default:
                expected = true;
                for (std::size_t k = 0; k < 3u; ++k) {
                    const bool component_holds = shape == 8   ? near(v[k], c * m * w[k])
                                                 : shape == 9 ? near(v[k], c * w[k] * m)
                                                              : near_difference(v[k], w[k], x[k]);
                    expected = expected && component_holds;
                }
                break;
        }
        const bool holds = rowHolds(rows[static_cast<std::size_t>(shape)], values);
        EXPECT_EQ(holds, expected) << "row " << shape << " sample " << sample;
        (holds ? holding : failing)[static_cast<std::size_t>(shape)] += 1u;
    }
    for (std::size_t shape = 0; shape < 11u; ++shape) {
        EXPECT_GT(holding[shape], 20u) << "row " << shape;
        EXPECT_GT(failing[shape], 20u) << "row " << shape;
    }
}

TEST(ChannelModel, MomentBoundRowsUseTheMomentBound)
{
    const ChannelIdentity row{
        .rule = Rule::MomentBound,
        .terms = {termOf({valueOf("m")}), termOf({valueOf("b")})},
        .tolerance = {.kind = Tolerance::MomentBound, .factor = 2048.0},
    };
    const double edge = 4.0 + 2048.0 * kEps * 4.0;
    const std::vector<double> grid{0.0, -0.0, 1.0, 4.0, edge, std::nextafter(edge, kInf), 1.0e300,
                                   std::numeric_limits<double>::max(), -1.0, kInf, -kInf, kNaN};
    for (const double m : grid) {
        for (const double b : grid) {
            RecordValues values;
            values.set("m", m).set("b", b);
            EXPECT_EQ(rowHolds(row, values), systems::momentBoundHolds(m, b, 2048.0)) << m << " " << b;
        }
    }
    // Any absent value fails a moment bound.
    RecordValues values;
    values.set("m", 0.0).setAbsent("b");
    EXPECT_FALSE(rowHolds(row, values));
    values.setAbsent("m").set("b", 1.0);
    EXPECT_FALSE(rowHolds(row, values));
}

TEST(ChannelModel, DifferenceIdentityRowsHoldPerComponentAndAreNotSymmetric)
{
    const ChannelIdentity row{
        .rule = Rule::DifferenceIdentity,
        .operands = {"o", "m", "s"},
        .tolerance = {.kind = Tolerance::DifferenceIdentity, .factor = 2048.0},
        .components = 3u,
    };
    const ChannelIdentity swapped{
        .rule = Rule::DifferenceIdentity,
        .operands = {"o", "s", "m"},
        .tolerance = {.kind = Tolerance::DifferenceIdentity, .factor = 2048.0},
        .components = 3u,
    };
    RecordValues values;
    values.set("o", std::vector<Real>{3.0, -1.0, 0.0}).set("m", std::vector<Real>{4.0, 1.0, 2.0});
    values.set("s", std::vector<Real>{1.0, 2.0, 2.0});
    EXPECT_TRUE(rowHolds(row, values));
    EXPECT_FALSE(rowHolds(swapped, values));
    const std::vector<double> grid{0.0, 1.0, -1.0, 3.0, 4.0, 3.0 + 2048.0 * kEps * 4.0,
                                   std::nextafter(3.0 + 2048.0 * kEps * 4.0, kInf), 1.0e300, kInf, kNaN};
    for (const double o : grid) {
        for (const double m : grid) {
            for (const double s : grid) {
                // The second component carries the grid; the others hold.
                values.set("o", std::vector<Real>{3.0, o, 0.0});
                values.set("m", std::vector<Real>{4.0, m, 2.0});
                values.set("s", std::vector<Real>{1.0, s, 2.0});
                EXPECT_EQ(rowHolds(row, values), systems::differenceIdentityHolds(o, m, s, 2048.0))
                    << o << " " << m << " " << s;
            }
        }
    }
    // An absent observed value holds; an absent minuend fails.
    values.setAbsent("o");
    EXPECT_TRUE(rowHolds(row, values));
    values.set("o", std::vector<Real>{3.0, 1.0, 0.0}).setAbsent("m");
    EXPECT_FALSE(rowHolds(row, values));
}

TEST(ChannelModel, PresentIffComparesPresenceWithItsConditions)
{
    const ChannelIdentity row{.rule = Rule::PresentIff, .operands = {"o", "switch"}};
    const auto holds = [&row](std::optional<double> observed, auto condition) {
        RecordValues values;
        values.set("o", observed).set("switch", condition);
        return rowHolds(row, values);
    };
    EXPECT_TRUE(holds(1.0, true));
    EXPECT_FALSE(holds(std::nullopt, true));
    EXPECT_FALSE(holds(1.0, false));
    EXPECT_TRUE(holds(std::nullopt, false));
    // A present real is on, even at 0.0; an absent condition is off.
    EXPECT_TRUE(holds(1.0, 0.0));
    EXPECT_FALSE(holds(std::nullopt, 0.0));
    EXPECT_TRUE(holds(std::nullopt, std::optional<double>{}));
    EXPECT_FALSE(holds(2.0, std::optional<double>{}));
    // Any of two conditions; a real array is on.
    const ChannelIdentity any{.rule = Rule::PresentIff, .operands = {"o", "c1", "c2"}};
    RecordValues values;
    values.set("o", 1.0).setAbsent("c1").set("c2", std::vector<Real>{0.0, 0.0, 0.0});
    EXPECT_TRUE(rowHolds(any, values));
    values.setAbsent("c2");
    EXPECT_FALSE(rowHolds(any, values));
    values.setAbsent("o");
    EXPECT_TRUE(rowHolds(any, values));
    // Presence of every value type: an integer, a text and named reals are
    // present, and a present one of them as a condition is on, even at zero.
    RecordValues typed;
    typed.set("o", std::uint64_t{0u}).set("switch", std::int64_t{0});
    EXPECT_TRUE(rowHolds(row, typed));
    typed.set("o", std::string("text")).setAbsent("switch");
    EXPECT_FALSE(rowHolds(row, typed));
    typed.set("o", std::string("text")).set("switch", std::uint64_t{0u});
    EXPECT_TRUE(rowHolds(row, typed));
    typed.setAbsent("o");
    EXPECT_FALSE(rowHolds(row, typed));
}

// Consecutive rows with the same component count are evaluated component by
// component: the first failing component decides, then the declared order.
TEST(ChannelModel, ComponentRunsEvaluateComponentByComponent)
{
    const auto row = [](std::string observed, std::string failure, std::size_t components) {
        return ChannelIdentity{
            .rule = Rule::DifferenceIdentity,
            .operands = {std::move(observed), "m", "s"},
            .tolerance = {.kind = Tolerance::DifferenceIdentity, .factor = 2048.0},
            .components = components,
            .failure = std::move(failure),
        };
    };
    // m - s = {1, 1, 1}; "good" holds at every component.
    RecordValues values;
    values.set("m", std::vector<Real>{2.0, 2.0, 2.0}).set("s", std::vector<Real>{1.0, 1.0, 1.0});
    values.set("good", std::vector<Real>{1.0, 1.0, 1.0});
    values.set("fails_at_0", std::vector<Real>{5.0, 1.0, 1.0});
    values.set("fails_at_1", std::vector<Real>{1.0, 5.0, 1.0});
    const std::vector<ChannelIdentity> late_then_early{row("fails_at_1", "first", 3u), row("fails_at_0", "second", 3u)};
    EXPECT_EQ(checked({}, late_then_early, values), "second");
    const std::vector<ChannelIdentity> same_component{row("fails_at_0", "first", 3u), row("fails_at_0", "second", 3u)};
    EXPECT_EQ(checked({}, same_component, values), "first");
    // A row with another component count ends the run.
    const std::vector<ChannelIdentity> broken{row("fails_at_1", "first", 3u), row("good", "between", 2u),
                                              row("fails_at_0", "second", 3u)};
    EXPECT_EQ(checked({}, broken, values), "first");
    const std::vector<ChannelIdentity> holding{row("good", "first", 3u), row("good", "second", 3u)};
    EXPECT_EQ(checked({}, holding, values), "holds");
}

// "{}" takes each instance name in order; the checks of one instance all run
// before those of the next.
TEST(ChannelModel, InstancesSubstituteNamesInOrder)
{
    const auto equal = [](std::string observed, std::string expected, std::string failure) {
        return ChannelIdentity{
            .rule = Rule::LinearCombination,
            .operands = {std::move(observed)},
            .terms = {termOf({valueOf(std::move(expected))})},
            .tolerance = {.kind = Tolerance::Exact},
            .failure = std::move(failure),
        };
    };
    const std::vector<ChannelIdentity> rows{equal("{}.a", "shared", "A"), equal("{}.b", "{}.c", "B")};
    const std::vector<ChannelDeclaration> channels{{.name = "{}.a"}};
    RecordValues values;
    values.set("shared", 1.0);
    values.set("first.a", 1.0).set("first.b", 1.0).set("first.c", 2.0);   // B fails
    values.set("second.a", 2.0).set("second.b", 1.0).set("second.c", 1.0); // A fails
    const std::vector<std::string_view> forward{"first", "second"};
    const std::vector<std::string_view> backward{"second", "first"};
    EXPECT_EQ(checked(channels, rows, values, forward), "B");
    EXPECT_EQ(checked(channels, rows, values, backward), "A");
    values.set("first.c", 1.0).set("second.a", 1.0);
    EXPECT_EQ(checked(channels, rows, values, forward), "holds");
    // An instance's channel flags run before its rows.
    values.set("second.a", kNaN).set("first.c", 2.0);
    EXPECT_EQ(checked(channels, rows, values, backward), kCallText);
    // Without instances a name keeps its "{}".
    RecordValues plain;
    plain.set("{}.a", 1.0).set("shared", 2.0);
    EXPECT_EQ(checked(channels, std::span<const ChannelIdentity>(rows).first(1u), plain), "A");
}

TEST(ChannelModel, FlagsRunBeforeRowsAndARowTextWins)
{
    const std::vector<ChannelDeclaration> channels{{.name = "x"}};
    ChannelIdentity row{
        .rule = Rule::LinearCombination,
        .operands = {"o"},
        .terms = {termOf({valueOf("a")})},
        .tolerance = {.kind = Tolerance::Exact},
        .failure = "the row's text",
    };
    std::vector<ChannelIdentity> rows{row};
    RecordValues values;
    values.set("x", kNaN).set("o", 1.0).set("a", 2.0);
    EXPECT_EQ(checked(channels, rows, values), kCallText);
    values.set("x", 0.0);
    EXPECT_EQ(checked(channels, rows, values), "the row's text");
    rows.front().failure.clear();
    EXPECT_EQ(checked(channels, rows, values), kCallText);
    values.set("a", 1.0);
    EXPECT_EQ(checked(channels, rows, values), "holds");
}

// A value the table does not hold, or holds in a form its read does not take,
// is a defect of the producer: std::logic_error.
TEST(ChannelModel, ProducerDefectsThrowLogicError)
{
    const ChannelIdentity equal{
        .rule = Rule::LinearCombination,
        .operands = {"o"},
        .terms = {termOf({valueOf("a")})},
        .tolerance = {.kind = Tolerance::Exact},
    };
    const ChannelIdentity per_component{
        .rule = Rule::LinearCombination,
        .operands = {"v"},
        .terms = {termOf({componentOf("w")})},
        .tolerance = {.kind = Tolerance::Exact},
        .components = 3u,
    };
    const ChannelIdentity norm{
        .rule = Rule::MomentBound,
        .terms = {termOf({squaredNormOf("w")}), termOf({valueOf("a")}, {}, 4.0)},
        .tolerance = {.kind = Tolerance::MomentBound, .factor = 2048.0},
    };
    const ChannelIdentity condition{.rule = Rule::PresentIff, .operands = {"o", "c"}};
    const std::vector<ChannelDeclaration> scalar{{.name = "x"}};
    const std::vector<ChannelDeclaration> vector3{{.name = "x", .components = 3u}};
    const auto table = [] {
        RecordValues values;
        values.set("o", 1.0).set("a", 1.0).set("x", 1.0).set("c", true);
        values.set("v", std::vector<Real>{1.0, 1.0, 1.0}).set("w", std::vector<Real>{1.0, 1.0, 1.0});
        return values;
    };
    ASSERT_EQ(checked(scalar, std::vector<ChannelIdentity>{equal, per_component, norm, condition}, table()),
              "holds");
    const auto throws = [](auto&& call) {
        try {
            call();
        } catch (const std::logic_error& error) {
            return dynamic_cast<const std::invalid_argument*>(&error) == nullptr;
        }
        return false;
    };
    const auto rows = [](const ChannelIdentity& one) { return std::vector<ChannelIdentity>{one}; };
    // A missing name: a channel, an operand, a factor.
    for (const auto* name : {"x", "o", "a"}) {
        RecordValues missing;
        for (const auto* kept : {"x", "o", "a", "c"}) {
            if (std::string_view(kept) != name) {
                missing.set(kept, 1.0);
            }
        }
        EXPECT_TRUE(throws([&] { (void)checked(scalar, rows(equal), missing); })) << name;
    }
    // A channel's component count, a component read beyond the array, and
    // reads of the wrong type.
    EXPECT_TRUE(throws([&] { (void)checked(vector3, {}, table()); }));
    auto values = table();
    values.set("x", std::vector<Real>{1.0, 2.0});
    EXPECT_TRUE(throws([&] { (void)checked(scalar, {}, values); }));
    values = table();
    values.set("w", std::vector<Real>{1.0, 1.0});
    EXPECT_TRUE(throws([&] { (void)checked({}, rows(per_component), values); }));
    for (const auto& form : {RecordValues().set("x", "text"), RecordValues().set("x", true),
                             RecordValues().set("x", std::vector<std::pair<std::string, Real>>{{"n", 1.0}})}) {
        EXPECT_TRUE(throws([&] { (void)checked(scalar, {}, form); }));
    }
    values = table();
    values.set("a", std::int64_t{1});
    EXPECT_TRUE(throws([&] { (void)checked({}, rows(equal), values); }));
    values.set("a", true);
    EXPECT_TRUE(throws([&] { (void)checked({}, rows(equal), values); }));
    values.set("a", std::vector<Real>{1.0});
    EXPECT_TRUE(throws([&] { (void)checked({}, rows(equal), values); }));
    values = table();
    values.set("w", 1.0);
    EXPECT_TRUE(throws([&] { (void)checked({}, rows(norm), values); }));
    // A condition the table does not hold (a present value of any type is on).
    values = RecordValues();
    values.set("o", 1.0);
    EXPECT_TRUE(throws([&] { (void)checked({}, rows(condition), values); }));
    // The same defects in a derive.
    RecordValues derive_values;
    derive_values.set("a", "text");
    EXPECT_TRUE(throws([&] { systems::deriveChannels(std::vector{derived("t", {termOf({valueOf("a")})})}, derive_values); }));
    EXPECT_TRUE(throws([&] { systems::deriveChannels(std::vector{derived("t", {termOf({valueOf("b")})})}, derive_values); }));
}

// A declaration outside the vocabulary is refused with std::invalid_argument
// before any value is read.
TEST(ChannelModel, DeclarationDefectsThrowInvalidArgument)
{
    const ChannelTolerance agree{.kind = Tolerance::Agree, .factor = 1024.0};
    const ChannelTolerance bound{.kind = Tolerance::MomentBound, .factor = 2048.0};
    const ChannelTolerance difference{.kind = Tolerance::DifferenceIdentity, .factor = 2048.0};
    const std::vector<ChannelTerm> one{termOf({valueOf("a")})};
    const std::vector<ChannelTerm> two{termOf({valueOf("a")}), termOf({valueOf("b")})};
    const std::vector<std::pair<std::string, ChannelIdentity>> bad_rows{
        {"derive as a check", {.rule = Rule::LinearCombination, .operands = {"o"}, .terms = one}},
        {"linear combination with a moment bound",
         {.rule = Rule::LinearCombination, .operands = {"o"}, .terms = one, .tolerance = bound}},
        {"moment bound with agree", {.rule = Rule::MomentBound, .terms = two, .tolerance = agree}},
        {"difference identity with exact",
         {.rule = Rule::DifferenceIdentity, .operands = {"o", "m", "s"}, .tolerance = {.kind = Tolerance::Exact}}},
        {"presence with agree", {.rule = Rule::PresentIff, .operands = {"o", "c"}, .tolerance = agree}},
        {"supplied", {}},
        {"ledger identity", {.rule = Rule::LinearCombination, .input = "p", .terms = one}},
        {"sign count", {.rule = Rule::LinearCombination, .operands = {"o"}, .terms = two, .signs = {1}, .tolerance = agree}},
        {"sign value", {.rule = Rule::LinearCombination, .operands = {"o"}, .terms = one, .signs = {2}, .tolerance = agree}},
        {"combination without operand", {.rule = Rule::LinearCombination, .terms = one, .tolerance = agree}},
        {"combination with two operands",
         {.rule = Rule::LinearCombination, .operands = {"o", "p"}, .terms = one, .tolerance = agree}},
        {"combination without terms", {.rule = Rule::LinearCombination, .operands = {"o"}, .tolerance = agree}},
        {"moment bound with an operand", {.rule = Rule::MomentBound, .operands = {"o"}, .terms = two, .tolerance = bound}},
        {"moment bound with one term", {.rule = Rule::MomentBound, .terms = one, .tolerance = bound}},
        {"moment bound with signs", {.rule = Rule::MomentBound, .terms = two, .signs = {1, 1}, .tolerance = bound}},
        {"difference identity with two operands",
         {.rule = Rule::DifferenceIdentity, .operands = {"o", "m"}, .tolerance = difference}},
        {"difference identity with a term",
         {.rule = Rule::DifferenceIdentity, .operands = {"o", "m", "s"}, .terms = one, .tolerance = difference}},
        {"presence without a condition", {.rule = Rule::PresentIff, .operands = {"o"}}},
        {"presence with components", {.rule = Rule::PresentIff, .operands = {"o", "c"}, .components = 3u}},
        {"component read in a scalar row",
         {.rule = Rule::LinearCombination, .operands = {"o"}, .terms = {termOf({componentOf("w")})}, .tolerance = agree}},
        {"input", {.rule = Rule::LinearCombination, .operands = {"o"}, .input = "p", .terms = one, .tolerance = agree}},
        {"negative factor",
         {.rule = Rule::LinearCombination, .operands = {"o"}, .terms = one, .tolerance = {.kind = Tolerance::Agree, .factor = -1.0}}},
        {"nan factor",
         {.rule = Rule::MomentBound, .terms = two, .tolerance = {.kind = Tolerance::MomentBound, .factor = kNaN}}},
        {"factor on exact",
         {.rule = Rule::LinearCombination, .operands = {"o"}, .terms = one, .tolerance = {.kind = Tolerance::Exact, .factor = 1.0}}},
    };
    const RecordValues empty;
    for (const auto& [name, row] : bad_rows) {
        EXPECT_THROW((void)systems::firstChannelCheckFailure({}, std::vector<ChannelIdentity>{row}, empty, kCallText),
                     std::invalid_argument)
            << name;
    }
    const std::vector<std::pair<std::string, ChannelDeclaration>> bad_channels{
        {"no component", {.name = "x", .components = 0u}},
        {"check rule as a derive",
         {.name = "x", .identity = {.rule = Rule::LinearCombination, .operands = {"o"}, .terms = one, .tolerance = agree}}},
        {"moment bound as a derive", {.name = "x", .identity = {.rule = Rule::MomentBound, .terms = two, .tolerance = bound}}},
        {"presence as a derive", {.name = "x", .identity = {.rule = Rule::PresentIff, .operands = {"o", "c"}}}},
        {"ledger identity", {.name = "x", .identity = {.rule = Rule::LinearCombination, .input = "p", .terms = one}}},
        {"supplied with an operand", {.name = "x", .identity = {.operands = {"o"}}}},
        {"derive with an operand",
         {.name = "x", .identity = {.rule = Rule::LinearCombination, .operands = {"o"}, .terms = one}}},
        {"derive without terms", {.name = "x", .identity = {.rule = Rule::LinearCombination}}},
        {"derive with components", {.name = "x", .identity = {.rule = Rule::LinearCombination, .terms = one, .components = 3u}}},
        {"derive with a text", {.name = "x", .identity = {.rule = Rule::LinearCombination, .terms = one, .failure = "text"}}},
        {"derive reading a component",
         {.name = "x", .identity = {.rule = Rule::LinearCombination, .terms = {termOf({componentOf("w")})}}}},
        {"derive with a sign count", {.name = "x", .identity = {.rule = Rule::LinearCombination, .terms = two, .signs = {1}}}},
        {"functional read and a derive",
         {.name = "x", .identity = {.rule = Rule::LinearCombination, .terms = one},
          .functional_read = systems::FunctionalValueRead::Sum}},
        {"functional read and a readout",
         {.name = "x", .readout = systems::ChannelReadout{.record = "r", .channel = "c"},
          .functional_read = systems::FunctionalValueRead::Max}},
    };
    for (const auto& [name, channel] : bad_channels) {
        const std::vector<ChannelDeclaration> channels{channel};
        EXPECT_THROW((void)systems::firstChannelCheckFailure(channels, {}, empty, kCallText), std::invalid_argument)
            << name;
        RecordValues values;
        EXPECT_THROW(systems::deriveChannels(channels, values), std::invalid_argument) << name;
    }
}

TEST(ChannelModel, AChannelTakesItsValueFromOneSource)
{
    using systems::FunctionalValueRead;
    const auto refusal = [](ChannelDeclaration channel) {
        const std::vector<ChannelDeclaration> channels{std::move(channel)};
        RecordValues values;
        try {
            systems::deriveChannels(channels, values);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string("accepted");
    };
    const std::vector<ChannelTerm> one{termOf({valueOf("a")})};
    // A channel read from a declared functional, of any member, is a plain channel to the rest of the model.
    for (const auto read : {FunctionalValueRead::Sum, FunctionalValueRead::Max, FunctionalValueRead::Count,
                            FunctionalValueRead::CountAbove, FunctionalValueRead::CountBelow,
                            FunctionalValueRead::CountNeither}) {
        EXPECT_EQ(refusal({.name = "x", .components = 3u, .functional_read = read}), "accepted");
    }
    const std::string both = "Channel 'x' takes its value from a declared functional and from a readout or a derive.";
    EXPECT_EQ(refusal({.name = "x", .identity = {.rule = Rule::LinearCombination, .terms = one},
                       .functional_read = FunctionalValueRead::Sum}),
              both);
    EXPECT_EQ(refusal({.name = "x", .readout = systems::ChannelReadout{.record = "r", .channel = "c"},
                       .functional_read = FunctionalValueRead::Count}),
              both);
    EXPECT_EQ(refusal({.name = "x", .identity = {.rule = Rule::LinearCombination, .terms = one},
                       .functional_read = FunctionalValueRead::CountNeither}),
              both);
    // The member takes part in equality.
    const ChannelDeclaration sum{.name = "x", .functional_read = FunctionalValueRead::Sum};
    ChannelDeclaration max = sum;
    max.functional_read = FunctionalValueRead::Max;
    ChannelDeclaration plain = sum;
    plain.functional_read.reset();
    EXPECT_EQ(sum, sum);
    EXPECT_NE(sum, max);
    EXPECT_NE(sum, plain);
}

// ---------------------------------------------------------------------------
// Readouts: the channels of a reader read from the rows of a source record
// (readChannels)
// ---------------------------------------------------------------------------

using systems::ChannelReadout;
using systems::RecordCatalogue;
using Row = std::vector<std::optional<Real>>;

ChannelReadout readsFrom(std::string record, std::string channel, bool negate = false, std::string failure = {})
{
    return ChannelReadout{
        .record = std::move(record), .channel = std::move(channel), .negate = negate, .failure = std::move(failure)};
}

/// A source record of three one-component channels.
RecordCatalogue sourceRecord()
{
    return RecordCatalogue{.subject = "source record", .channels = {{.name = "a"}, {.name = "b"}, {.name = "c"}}};
}

/// x reads b (with its own failure text), y reads a negated, z reads nothing and w reads another record.
RecordCatalogue readerRecord()
{
    return RecordCatalogue{
        .subject = "reader record",
        .channels = {{.name = "x", .readout = readsFrom("source record", "b", false, "x reads one row")},
                     {.name = "y", .readout = readsFrom("source record", "a", true)},
                     {.name = "z"},
                     {.name = "w", .readout = readsFrom("other record", "q")}},
    };
}

constexpr Real kUntouched = 42.0;

/// The reader row after reading @p rows of sourceRecord() into a row of untouched entries.
Row readRows(const RecordCatalogue& reader, std::vector<Row> rows)
{
    Row reader_row(reader.channels.size(), kUntouched);
    systems::readChannels(reader, sourceRecord(), rows, reader_row);
    return reader_row;
}

/// The text of the std::invalid_argument readChannels throws, or "read".
std::string refusal(const RecordCatalogue& reader, const RecordCatalogue& source, std::vector<Row> rows)
{
    Row reader_row(reader.channels.size(), kUntouched);
    try {
        systems::readChannels(reader, source, rows, reader_row);
    } catch (const std::invalid_argument& error) {
        EXPECT_EQ(reader_row, Row(reader.channels.size(), kUntouched)) << "no entry is written before a refusal";
        return error.what();
    }
    return "read";
}

TEST(ChannelReadout, SingleCopiesTheOneRowAndNegateFlipsItsSign)
{
    const auto read = readRows(readerRecord(), {Row{1.5, -0.0, 7.0}});
    ASSERT_EQ(read.size(), 4u);
    ASSERT_TRUE(read[0].has_value());
    EXPECT_TRUE(sameBits(*read[0], -0.0)) << "-0.0 is copied bit for bit";
    ASSERT_TRUE(read[1].has_value());
    EXPECT_TRUE(sameBits(*read[1], -1.5));
    EXPECT_EQ(read[2], kUntouched) << "a channel without a readout is left as it is";
    EXPECT_EQ(read[3], kUntouched) << "a readout of another record is left as it is";

    const auto zero = readRows(readerRecord(), {Row{+0.0, 2.0, 7.0}});
    ASSERT_TRUE(zero[1].has_value());
    EXPECT_TRUE(sameBits(*zero[1], -0.0)) << "negating +0.0 gives -0.0";
    EXPECT_TRUE(sameBits(*zero[0], 2.0));

    const auto absent = readRows(readerRecord(), {Row{std::nullopt, std::nullopt, 7.0}});
    EXPECT_FALSE(absent[0].has_value()) << "an absent value stays absent";
    EXPECT_FALSE(absent[1].has_value()) << "an absent value stays absent when negated";
    EXPECT_EQ(absent[2], kUntouched);
}

TEST(ChannelReadout, SingleRefusesZeroOrSeveralRowsWithItsFailureText)
{
    EXPECT_EQ(refusal(readerRecord(), sourceRecord(), {}), "x reads one row");
    EXPECT_EQ(refusal(readerRecord(), sourceRecord(), {Row{1.0, 2.0, 3.0}, Row{4.0, 5.0, 6.0}}), "x reads one row");
    const RecordCatalogue unnamed_failure{
        .subject = "reader record", .channels = {{.name = "z"}, {.name = "y", .readout = readsFrom("source record", "a")}}};
    EXPECT_EQ(refusal(unnamed_failure, sourceRecord(), {Row{1.0, 2.0, 3.0}, Row{4.0, 5.0, 6.0}}),
              "Reader record channel 'y' reads one row of 'source record', which has 2.");
    EXPECT_EQ(refusal(unnamed_failure, sourceRecord(), {}),
              "Reader record channel 'y' reads one row of 'source record', which has 0.");
}

TEST(ChannelReadout, DeclarationsAreRefusedBeforeAnyRowIsRead)
{
    const auto reader = [](ChannelDeclaration channel) {
        return RecordCatalogue{.subject = "reader record", .channels = {{.name = "z"}, std::move(channel)}};
    };
    auto two_components = sourceRecord();
    two_components.channels[0].components = 2u;
    const RecordCatalogue other{.subject = "other record", .channels = {{.name = "r"}}};
    const std::vector<std::vector<Row>> row_sets{{}, {Row{1.0, 2.0, 3.0}}, {Row{1.0, 2.0, 3.0}, Row{4.0, 5.0, 6.0}}};
    for (const auto& rows : row_sets) {
        EXPECT_EQ(refusal(reader({.name = "x", .readout = readsFrom("source record", "missing", false, "rows")}),
                          sourceRecord(), rows),
                  "Reader record channel 'x' reads 'missing', which 'source record' does not declare.")
            << rows.size() << " rows";
        EXPECT_EQ(refusal(reader({.name = "x", .readout = readsFrom("source record", "a", false, "rows")}),
                          two_components, rows),
                  "Reader record channel 'x' reads 'a' of 'source record', and one of the two has more than one "
                  "component.")
            << rows.size() << " rows";
        EXPECT_EQ(refusal(reader({.name = "x", .components = 3u, .readout = readsFrom("source record", "a")}),
                          sourceRecord(), rows),
                  "Reader record channel 'x' reads 'a' of 'source record', and one of the two has more than one "
                  "component.")
            << rows.size() << " rows";
        EXPECT_EQ(refusal(readerRecord(), other, rows), "Reader record channel 'w' reads 'q', which 'other record' "
                                                        "does not declare.")
            << rows.size() << " rows";
        EXPECT_EQ(refusal(reader({.name = "x"}), sourceRecord(), rows),
                  "Reader record reads no channel of 'source record'.")
            << rows.size() << " rows";
    }
}

TEST(ChannelReadout, ProducerDefectsThrowLogicError)
{
    Row short_reader_row(3u);
    const std::vector<Row> one_row{Row{1.0, 2.0, 3.0}};
    EXPECT_THROW(systems::readChannels(readerRecord(), sourceRecord(), one_row, short_reader_row), std::logic_error);
    Row reader_row(4u);
    const std::vector<Row> short_row{Row{1.0, 2.0}};
    EXPECT_THROW(systems::readChannels(readerRecord(), sourceRecord(), short_row, reader_row), std::logic_error);
    EXPECT_EQ(reader_row, Row(4u)) << "nothing is written";
}

// ---------------------------------------------------------------------------
// The ledger catalogue as one record catalogue, and the candidate builder
// ---------------------------------------------------------------------------

using systems::EnergyBalanceCandidateBuilder;
using systems::EnergyBalanceRecordState;

/// catalogue() with a stored channel without readout (reserve) and readouts: the stored energies, the rate and the
/// pressure power, transport power (inputs) from the endpoint record; body and the domain input from the work record;
/// stabilization has none.
EnergyBalanceCatalogue readCatalogue()
{
    const auto endpoint = [](std::string channel) { return readsFrom("endpoint record", std::move(channel)); };
    const auto work = [](std::string channel) { return readsFrom("work record", std::move(channel)); };
    return EnergyBalanceCatalogue(
        "test energy",
        {{
            {{.name = "kinetic", .nonnegative = true, .readout = endpoint("k")},
             {.name = "potential", .readout = endpoint("p")},
             {.name = "reserve"}},
            {{.name = "viscous", .readout = endpoint("rate")}},
            {{.name = "body", .readout = work("body")},
             {.name = "pressure", .identity = stepWork("pressure_power"), .readout = endpoint("pressure_power")}},
            {{.name = "transport",
              .identity = storedTransport({"kinetic", "potential"}, "transport_power"),
              .readout = endpoint("transport_power")},
             {.name = "domain",
              .identity = domainTransport("kinetic", "kinetic_on_endpoint_domain"),
              .readout = work("kinetic_on_endpoint_domain")},
             {.name = "stabilization"}},
        }});
}

RecordCatalogue endpointRecord()
{
    return RecordCatalogue{
        .subject = "endpoint record",
        .channels = {{.name = "k"}, {.name = "p"}, {.name = "rate"}, {.name = "pressure_power"}, {.name = "transport_power"}},
    };
}

RecordCatalogue workRecord()
{
    return RecordCatalogue{.subject = "work record",
                           .channels = {{.name = "body"}, {.name = "kinetic_on_endpoint_domain"}, {.name = "loss"}}};
}

EnergyChannelSource producedBy(std::string owner)
{
    return EnergyChannelSource{.applicability = EnergyChannelApplicability::Produced, .owner = std::move(owner)};
}

/// The declarations of @p declared, kind by kind, as its constructor takes them.
std::array<std::vector<ChannelDeclaration>, 4> declarationsOf(const EnergyBalanceCatalogue& declared)
{
    auto channels = std::array<std::vector<ChannelDeclaration>, 4>{};
    for (const auto kind : systems::kEnergyChannelKinds) {
        const auto declared_channels = declared.channels(kind);
        channels[systems::energyChannelKindIndex(kind)].assign(declared_channels.begin(), declared_channels.end());
    }
    return channels;
}

/// The builder of readCatalogue() after reading the records of one attempt and setting every source.
void readAttempt(EnergyBalanceCandidateBuilder& build, Row physical_endpoint, Row work)
{
    const std::vector<Row> before{Row{2.0, 3.0, 99.0, 98.0, 97.0}};
    const std::vector<Row> physical{std::move(physical_endpoint)};
    const std::vector<Row> after{Row{2.25, 3.25, 77.0, 76.0, 75.0}};
    const std::vector<Row> works{std::move(work)};
    build.read(EnergyBalanceRecordState::Before, endpointRecord(), before)
        .read(EnergyBalanceRecordState::PhysicalEndpoint, endpointRecord(), physical)
        .read(EnergyBalanceRecordState::After, endpointRecord(), after)
        .read(EnergyBalanceRecordState::PhysicalEndpoint, workRecord(), works);
    for (const auto kind : systems::kEnergyChannelKinds) {
        for (const auto& channel : build.catalogue().channels(kind)) {
            build.set(kind, channel.name, producedBy("owner." + channel.name));
        }
    }
}

TEST(EnergyBalanceCatalogue, HoldsItsChannelsAsOneRecordCatalogueKindByKind)
{
    const auto declared = readCatalogue();
    const auto& record = declared.recordCatalogue();
    EXPECT_EQ(record.subject, "test energy");
    std::vector<std::string> names;
    for (const auto& channel : record.channels) {
        names.push_back(channel.name);
    }
    EXPECT_EQ(names, (std::vector<std::string>{"kinetic", "potential", "reserve", "viscous", "body", "pressure",
                                               "transport", "domain", "stabilization"}));
    std::size_t position = 0;
    for (const auto kind : systems::kEnergyChannelKinds) {
        const auto channels = declared.channels(kind);
        ASSERT_EQ(channels.size(), declared.count(kind));
        for (const auto& channel : channels) {
            EXPECT_EQ(channel, record.channels[position++]) << channel.name;
        }
    }
    EXPECT_EQ(position, record.channels.size());
    EXPECT_EQ(declared.channels(EnergyChannelKind::Stored)[1].readout, readsFrom("endpoint record", "p"))
        << "the catalogue keeps a readout";
    EXPECT_EQ(declared.qualifiedName(EnergyChannelKind::NumericalWork, 2u), "numerical.stabilization");
    EXPECT_THROW((void)declared.qualifiedName(EnergyChannelKind::DissipationRate, 1u), std::out_of_range);
    EXPECT_EQ(declared, readCatalogue());
    auto channels = declarationsOf(declared);
    channels[0][1].readout.reset();
    EXPECT_FALSE(declared == EnergyBalanceCatalogue("test energy", channels)) << "a readout is part of its declaration";
}

// An identity's input binds by name equality: the readout of an identity channel names the channel of the input's
// name.  A supplied channel reads a channel of any name, an identity channel may have no readout, and the refusal
// comes after the catalogue's other checks.
TEST(EnergyBalanceCatalogue, AnIdentityReadsItsInputFromTheChannelOfItsName)
{
    const auto declare = [](std::array<std::vector<ChannelDeclaration>, 4> channels) {
        try {
            const EnergyBalanceCatalogue declared("test energy", std::move(channels));
            (void)declared;
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string("accepted");
    };
    const auto channels = declarationsOf(readCatalogue());
    ASSERT_EQ(channels[2][1].identity.input, "pressure_power");
    ASSERT_EQ(channels[3][1].identity.input, "kinetic_on_endpoint_domain");
    EXPECT_EQ(declare(channels), "accepted") << "supplied channels read channels of other names";

    auto external = channels;
    external[2][1].readout = readsFrom("endpoint record", "transport_power");
    EXPECT_EQ(declare(external),
              "Test energy channel 'external.pressure' names the input 'pressure_power' but reads the channel "
              "'transport_power'.");
    auto numerical = channels;
    numerical[3][1].readout = readsFrom("work record", "body");
    EXPECT_EQ(declare(numerical),
              "Test energy channel 'numerical.domain' names the input 'kinetic_on_endpoint_domain' but reads the "
              "channel 'body'.");

    auto without_readout = channels;
    without_readout[3][1].readout.reset();
    EXPECT_EQ(declare(without_readout), "accepted");

    auto later_defect = external;
    later_defect[3][1].identity.terms.back() = termOfValues({"stored.absent.before"});
    EXPECT_EQ(declare(later_defect),
              "Test energy channel 'numerical.domain' reads 'stored.absent.before', which is neither its input nor a "
              "value the ledger stages.")
        << "the catalogue's other checks come first";
}

TEST(EnergyBalanceCandidateBuilder, ReportsTheMissingRequirementsSortedEachOnce)
{
    const auto declared = readCatalogue();
    EnergyBalanceCandidateBuilder build(declared);
    EXPECT_TRUE(build.complete());
    EXPECT_TRUE(build.missingRequirements().empty());
    EXPECT_NO_THROW((void)build.candidate(metadata(1u)));
    build.require(true, "held").require(false, "zeta").require(false, "alpha").require(false, "zeta");
    EXPECT_FALSE(build.complete());
    EXPECT_EQ(build.missingRequirements(), (std::vector<std::string>{"alpha", "zeta"}));
    EXPECT_THROW((void)build.candidate(metadata(1u)), std::logic_error);
}

TEST(EnergyBalanceCandidateBuilder, ReadsEachRecordForTheStateItDescribes)
{
    const auto declared = readCatalogue();
    EnergyBalanceCandidateBuilder build(declared);
    readAttempt(build, Row{2.5, 3.5, 0.5, 0.3, 1.7}, Row{0.125, 2.25, 55.0});
    build.set(EnergyChannelKind::Stored, "reserve", producedBy("owner.reserve"), 0.0)
        .set(EnergyChannelKind::NumericalWork, "stabilization", producedBy("owner.stabilization"), -0.0625);
    const auto built = build.candidate(metadata(1u));

    const auto& values = built.values;
    EXPECT_EQ(values.stored_before, (std::vector<double>{2.0, 3.0, 0.0}));
    EXPECT_EQ(values.stored_physical_endpoint, (std::vector<double>{2.5, 3.5, 0.0}));
    EXPECT_EQ(values.stored_after, (std::vector<double>{2.25, 3.25, 0.0}));
    EXPECT_EQ(values.dissipation_rate, (std::vector<double>{0.5})) << "rates are read for the physical endpoint only";
    ASSERT_EQ(values.external_work.size(), 2u);
    EXPECT_EQ(values.external_work[0], 0.125);
    EXPECT_TRUE(std::isnan(values.external_work[1])) << "the ledger evaluates an identity channel";
    ASSERT_EQ(values.numerical_work.size(), 3u);
    EXPECT_TRUE(std::isnan(values.numerical_work[0]));
    EXPECT_TRUE(std::isnan(values.numerical_work[1]));
    EXPECT_TRUE(sameBits(values.numerical_work[2], -0.0625));

    ASSERT_EQ(built.inputs.size(), 3u) << "one input per identity channel, in catalogue order";
    EXPECT_EQ(built.inputs[0].name, "pressure_power");
    EXPECT_TRUE(sameBits(built.inputs[0].value, 0.3));
    EXPECT_EQ(built.inputs[1].name, "transport_power");
    EXPECT_TRUE(sameBits(built.inputs[1].value, 1.7));
    EXPECT_EQ(built.inputs[2].name, "kinetic_on_endpoint_domain");
    EXPECT_TRUE(sameBits(built.inputs[2].value, 2.25));
    EXPECT_EQ(built.sources[systems::energyChannelKindIndex(EnergyChannelKind::NumericalWork)][1].owner,
              "owner.domain");

    EnergyBalanceLedger ledger(declared);
    ledger.beginAttempt(built.metadata);
    ledger.stageBalance(built.values, built.sources, built.inputs);
    ledger.commitAttempt();
    ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);
    const auto& staged = ledger.acceptedAttempts().front().values;
    EXPECT_TRUE(sameBits(staged.external_work[1], 0.25 * 0.3));
    EXPECT_TRUE(sameBits(staged.numerical_work[1], 2.25 - 2.0));
}

TEST(EnergyBalanceCandidateBuilder, AnAbsentValueLeavesItsChannelUnavailableAndItsInputMissing)
{
    const auto declared = readCatalogue();
    EnergyBalanceCandidateBuilder build(declared);
    readAttempt(build, Row{2.5, std::nullopt, std::nullopt, std::nullopt, 1.7}, Row{std::nullopt, 2.25, 55.0});
    const auto built = build.candidate(metadata(1u));
    EXPECT_TRUE(std::isnan(built.values.stored_physical_endpoint[1]));
    EXPECT_TRUE(std::isnan(built.values.dissipation_rate[0]));
    EXPECT_TRUE(std::isnan(built.values.external_work[0]));
    EXPECT_TRUE(std::isnan(built.values.stored_before[2])) << "a channel without readout or value stays unavailable";
    ASSERT_EQ(built.inputs.size(), 2u);
    EXPECT_EQ(built.inputs[0].name, "transport_power");
    EXPECT_EQ(built.inputs[1].name, "kinetic_on_endpoint_domain");
}

TEST(EnergyBalanceCandidateBuilder, SetRefusesAValueTheReadoutOrTheLedgerGives)
{
    const auto declared = readCatalogue();
    EnergyBalanceCandidateBuilder build(declared);
    const auto refused = [&](EnergyChannelKind kind, std::string_view name) {
        try {
            build.set(kind, name, producedBy("owner"), 1.0);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string("set");
    };
    EXPECT_EQ(refused(EnergyChannelKind::Stored, "kinetic"),
              "Test energy channel 'stored.kinetic' takes its value from its readout or its identity.");
    EXPECT_EQ(refused(EnergyChannelKind::ExternalWork, "pressure"),
              "Test energy channel 'external.pressure' takes its value from its readout or its identity.");
    EXPECT_EQ(refused(EnergyChannelKind::NumericalWork, "stabilization"), "set");
    EXPECT_THROW(build.set(EnergyChannelKind::NumericalWork, "absent", producedBy("owner")), std::out_of_range);
    EXPECT_NO_THROW(build.set(EnergyChannelKind::Stored, "kinetic", producedBy("owner.kinetic")));
    const auto built = build.candidate(metadata(1u));
    EXPECT_EQ(built.sources[0][0], producedBy("owner.kinetic"));
    EXPECT_EQ(built.sources[0][1], EnergyChannelSource{}) << "a source not set stays unspecified";
    EXPECT_EQ(built.values.numerical_work[2], 1.0);
}


// ---------------------------------------------------------------------------
// The vocabulary rules a record family's checks add: bounds per measure, the
// sign census, bounded differences, presence against a positive value, sums
// over instances, integer sums, the summation tolerance, row selection and
// rows that run alone (firstChannelCheckFailure, deriveChannels)
// ---------------------------------------------------------------------------

ChannelTerm constantTerm(double value)
{
    return ChannelTerm{.scale = value};
}

ChannelIdentity rangeRow(double lower, double upper, std::string failure = "range")
{
    return ChannelIdentity{
        .rule = Rule::RangePerMeasure,
        .operands = {"x", "A"},
        .terms = {constantTerm(lower), constantTerm(upper)},
        .tolerance = {.kind = Tolerance::Agree, .factor = 1024.0},
        .failure = std::move(failure),
    };
}

RecordValues measured(double x, double measure)
{
    RecordValues values;
    values.set("x", x).set("A", measure);
    return values;
}

// The range of x over a measure A: an exact zero bound, a tolerance
// (f * eps) * max(1, A) on every other bound; NaN holds.
TEST(ChannelVocabulary, RangePerMeasureBoundsEachSideAsTheInlineCheck)
{
    constexpr double pi = 3.141592653589793238462643383279502884;
    const auto inline_angle = [&](double x, double a) {
        const double t = 1024.0 * kEps * std::max(1.0, a);
        return !(x < 0.0 || x > pi * a + t);
    };
    const auto inline_cosine = [&](double x, double a) {
        const double t = 1024.0 * kEps * std::max(1.0, a);
        return !(std::abs(x) > a + t);
    };
    const auto angle = rangeRow(0.0, pi);
    const auto cosine = rangeRow(-1.0, 1.0);
    const std::vector<double> measures{0.0, 0.25, 1.0, 3.0, 1.0e6};
    std::size_t compared = 0u;
    for (const double a : measures) {
        const double t = 1024.0 * kEps * std::max(1.0, a);
        for (const double x : {-t, -0.5 * t, -0.0, 0.0, 0.5 * a, pi * a, pi * a + 0.5 * t, pi * a + 2.0 * t,
                               -a - 2.0 * t, -a - 0.5 * t, -a, a, a + 0.5 * t, a + 2.0 * t, kNaN}) {
            EXPECT_EQ(rowHolds(angle, measured(x, a)), inline_angle(x, a)) << x << " " << a;
            EXPECT_EQ(rowHolds(cosine, measured(x, a)), inline_cosine(x, a)) << x << " " << a;
            ++compared;
        }
    }
    EXPECT_EQ(compared, measures.size() * 15u);
    // The zero bound takes no tolerance; the nonzero one does.
    EXPECT_FALSE(rowHolds(angle, measured(-std::numeric_limits<double>::denorm_min(), 1.0)));
    EXPECT_TRUE(rowHolds(cosine, measured(-1.0 - 0.5 * 1024.0 * kEps, 1.0)));
    // An absent observed value holds; an absent measure fails.
    RecordValues absent;
    absent.setAbsent("x").set("A", 1.0);
    EXPECT_TRUE(rowHolds(angle, absent));
    absent.set("x", 1.0).setAbsent("A");
    EXPECT_FALSE(rowHolds(angle, absent));
}

TEST(ChannelVocabulary, UnitVectorPerMeasureBoundsTheNorm)
{
    const ChannelIdentity row{
        .rule = Rule::UnitVectorPerMeasure,
        .operands = {"v", "A"},
        .tolerance = {.kind = Tolerance::Agree, .factor = 1024.0},
    };
    const auto inline_check = [](const std::vector<double>& v, double a) {
        double norm_squared = 0.0;
        for (const double x : v) {
            norm_squared += x * x;
        }
        return !(std::sqrt(norm_squared) > a + 1024.0 * kEps * std::max(1.0, a));
    };
    for (const double a : {0.0, 0.5, 2.0}) {
        const std::vector<std::vector<double>> vectors{
            {0.0, 0.0, 0.0}, {0.3, -0.4, 0.0}, {a, 0.0, 0.0}, {0.6 * a, 0.8 * a, 1e-13}, {a, a, 0.0},
            {0.0, 0.0, -a - 1e-12}};
        for (const auto& v : vectors) {
            RecordValues values;
            values.set("v", v).set("A", a);
            EXPECT_EQ(rowHolds(row, values), inline_check(v, a)) << a;
        }
    }
    RecordValues values;
    values.set("v", std::vector<double>{3.0, 4.0, 0.0}).set("A", 5.0);
    EXPECT_TRUE(rowHolds(row, values));
    values.set("A", 4.999);
    EXPECT_FALSE(rowHolds(row, values));
}

TEST(ChannelVocabulary, SignCensusLabelIsTheCensusOfTheCounts)
{
    namespace interfaces = svmp::FE::interfaces;
    using Census = interfaces::SignCensus;
    const ChannelIdentity row{
        .rule = Rule::SignCensusLabel,
        .operands = {"label", "A", "above", "below"},
        .failure = "census",
    };
    struct Case {
        double measure;
        std::uint64_t above;
        std::uint64_t below;
        Census census;
    };
    for (const auto& c : {Case{0.0, 3u, 2u, Census::Absent}, Case{-0.0, 0u, 0u, Census::Absent},
                          Case{1.0, 0u, 0u, Census::Zero}, Case{1.0, 2u, 0u, Census::Positive},
                          Case{1.0, 0u, 5u, Census::Negative}, Case{2.0, 1u, 1u, Census::Mixed}}) {
        EXPECT_EQ(interfaces::signCensusOf(c.measure, c.above, c.below), c.census);
        RecordValues values;
        values.set("A", c.measure).set("above", c.above).set("below", c.below);
        values.set("label", static_cast<std::uint64_t>(c.census));
        EXPECT_TRUE(rowHolds(row, values)) << c.measure;
        values.set("label", static_cast<std::uint64_t>(c.census) == 4u ? std::uint64_t{0} : std::uint64_t{4});
        EXPECT_FALSE(rowHolds(row, values)) << c.measure;
    }
}

TEST(ChannelVocabulary, BoundedDifferenceIsTheInlineCauchyBound)
{
    // s2 * A - s1 * s1 < -1024 eps max{1, |s2 * A|, s1 * s1} fails, as the inline check.
    const ChannelIdentity row{
        .rule = Rule::BoundedDifference,
        .terms = {termOf({valueOf("s2"), valueOf("A")}), termOf({valueOf("s1"), valueOf("s1")}),
                  ChannelTerm{.factors = {valueOf("s2"), valueOf("A")}, .absolute = true},
                  termOf({valueOf("s1"), valueOf("s1")})},
        .tolerance = {.kind = Tolerance::Agree, .factor = 1024.0},
    };
    const auto inline_check = [](double s2, double a, double s1) {
        const double scale = std::max({1.0, std::abs(s2 * a), s1 * s1});
        return !(s2 * a - s1 * s1 < -1024.0 * kEps * scale);
    };
    std::size_t compared = 0u;
    for (const double s2 : {0.0, 1.0, 4.0, 1.0e8, -1.0}) {
        for (const double a : {0.0, 0.5, 1.0, 3.0}) {
            for (const double s1 : {0.0, 1.0, 2.0, 1.0e4, std::sqrt(4.0 * 3.0) * (1.0 + 4.0 * kEps)}) {
                RecordValues values;
                values.set("s2", s2).set("A", a).set("s1", s1);
                EXPECT_EQ(rowHolds(row, values), inline_check(s2, a, s1)) << s2 << " " << a << " " << s1;
                ++compared;
            }
        }
    }
    EXPECT_EQ(compared, 100u);
    // Each scale term can be the largest; NaN holds.
    RecordValues values;
    values.set("s2", 1.0e8).set("A", 1.0).set("s1", 1.0e4 * (1.0 + 300.0 * kEps));
    EXPECT_TRUE(rowHolds(row, values));
    values.set("s1", 1.0e4 * (1.0 + 2000.0 * kEps));
    EXPECT_FALSE(rowHolds(row, values));
    values.set("s2", kNaN);
    EXPECT_TRUE(rowHolds(row, values));
}

TEST(ChannelVocabulary, PresentIffPositiveReadsPresenceOrASign)
{
    // {a, b}: "a present" equals "b positive"; b an integer or a real.
    const ChannelIdentity presence{.rule = Rule::PresentIffPositive, .operands = {"mean", "count"}};
    // {b} and one term: "the term positive" equals "b positive".
    const ChannelIdentity sign{.rule = Rule::PresentIffPositive, .operands = {"count"}, .terms = {termOf({valueOf("A")})}};
    const auto with = [](std::optional<double> mean, auto count, double a) {
        RecordValues values;
        values.set("mean", mean).set("count", count).set("A", a);
        return values;
    };
    EXPECT_TRUE(rowHolds(presence, with(-0.5, std::uint64_t{3}, 1.0)));
    EXPECT_TRUE(rowHolds(presence, with(std::nullopt, std::uint64_t{0}, 0.0)));
    EXPECT_FALSE(rowHolds(presence, with(std::nullopt, std::uint64_t{3}, 1.0)));
    EXPECT_FALSE(rowHolds(presence, with(0.0, std::uint64_t{0}, 0.0)));
    EXPECT_TRUE(rowHolds(presence, with(1.0, 2.0, 0.0)));
    EXPECT_FALSE(rowHolds(presence, with(1.0, -2.0, 0.0)));
    EXPECT_TRUE(rowHolds(sign, with(std::nullopt, std::uint64_t{4}, 0.5)));
    EXPECT_TRUE(rowHolds(sign, with(std::nullopt, std::uint64_t{0}, 0.0)));
    EXPECT_TRUE(rowHolds(sign, with(std::nullopt, std::uint64_t{0}, -0.0)));
    EXPECT_FALSE(rowHolds(sign, with(std::nullopt, std::uint64_t{0}, 0.5)));
    EXPECT_FALSE(rowHolds(sign, with(std::nullopt, std::uint64_t{1}, 0.0)));
    EXPECT_FALSE(rowHolds(sign, with(std::nullopt, std::int64_t{1}, kNaN)));
}

TEST(ChannelVocabulary, IntegerSumComparesExactly)
{
    const ChannelIdentity sum{.rule = Rule::IntegerSum, .operands = {"n", "a", "b", "c"}};
    const ChannelIdentity zero{.rule = Rule::IntegerSum, .operands = {"n"}};
    const ChannelIdentity same{.rule = Rule::IntegerSum, .operands = {"r", "s"}};
    RecordValues values;
    values.set("n", std::uint64_t{7}).set("a", std::uint64_t{3}).set("b", std::int64_t{4}).set("c", false);
    EXPECT_TRUE(rowHolds(sum, values));
    values.set("c", true);
    EXPECT_FALSE(rowHolds(sum, values));
    values.setAbsent("c");
    EXPECT_FALSE(rowHolds(sum, values));
    values.setAbsent("n");
    EXPECT_TRUE(rowHolds(sum, values));
    values.set("n", std::uint64_t{0});
    EXPECT_TRUE(rowHolds(zero, values));
    values.set("n", std::uint64_t{1});
    EXPECT_FALSE(rowHolds(zero, values));
    // Two revisions above 2^53 that differ in the last bit differ; as reals they would not.
    values.set("r", std::uint64_t{10040642133661320134u}).set("s", std::uint64_t{10040642133661320135u});
    EXPECT_FALSE(rowHolds(same, values));
    values.set("s", std::uint64_t{10040642133661320134u});
    EXPECT_TRUE(rowHolds(same, values));
    // A real operand is a defect of the producer.
    values.set("s", 1.0);
    EXPECT_THROW((void)rowHolds(same, values), std::logic_error);
}

// Two sums of nonnegative terms, each with its own term count.
TEST(ChannelVocabulary, SummationReadsEachSidesTermCount)
{
    const ChannelIdentity row{
        .rule = Rule::LinearCombination,
        .operands = {"observed"},
        .terms = {termOf({valueOf("expected")})},
        .tolerance = {.kind = Tolerance::Summation, .term_counts = {"n_observed", "n_expected"}},
        .failure = "summation",
    };
    const auto with = [](double observed, double expected, std::uint64_t n_o, std::uint64_t n_e) {
        RecordValues values;
        values.set("observed", observed).set("expected", expected).set("n_observed", n_o).set("n_expected", n_e);
        return values;
    };
    EXPECT_TRUE(rowHolds(row, with(1.0, 1.0 + 256.0 * kEps, 1u, 1001u)));
    EXPECT_EQ(rowHolds(row, with(1.0, 1.0 + 256.0 * kEps, 1u, 1001u)),
              systems::nonnegativeSummationsAgree(1.0, 1u, 1.0 + 256.0 * kEps, 1001u));
    EXPECT_FALSE(rowHolds(row, with(1.0, 1.0 + 256.0 * kEps, 1u, 1u)));
    EXPECT_FALSE(rowHolds(row, with(1.0, 1.0 + 1024.0 * kEps, 1u, 1001u)));
    // An absent observed value holds; an absent count fails.
    RecordValues absent = with(1.0, 1.0, 1u, 1u);
    absent.setAbsent("observed");
    EXPECT_TRUE(rowHolds(row, absent));
    absent.set("observed", 1.0).setAbsent("n_expected");
    EXPECT_FALSE(rowHolds(row, absent));
    // Over instances, the counts read like any other value.
    const ChannelIdentity total{
        .rule = Rule::SumOverInstances,
        .operands = {"total"},
        .input = "rows",
        .terms = {termOf({valueOf("{}measure")})},
        .tolerance = {.kind = Tolerance::Summation, .term_counts = {"row_count", "row_count"}},
    };
    RecordValues rows;
    rows.setNames("rows", {"r0.", "r1.", "r2."});
    rows.set("r0.measure", 0.1).set("r1.measure", 0.2).set("r2.measure", 0.3).set("row_count", std::uint64_t{3});
    rows.set("total", 0.1 + 0.2 + 0.3);
    EXPECT_TRUE(rowHolds(total, rows));
    rows.set("total", 0.7);
    EXPECT_FALSE(rowHolds(total, rows));
}

TEST(ChannelVocabulary, SumOverInstancesAddsFromZeroInListOrder)
{
    const ChannelIdentity row{
        .rule = Rule::SumOverInstances,
        .operands = {"total"},
        .input = "rows",
        .terms = {termOf({valueOf("{}x")})},
        .tolerance = {.kind = Tolerance::Exact},
    };
    RecordValues values;
    values.set("a.x", 1.0).set("b.x", 1.0e16).set("c.x", -1.0e16).set("total", 0.0);
    values.setNames("rows", {"a.", "b.", "c."});
    EXPECT_TRUE(rowHolds(row, values));   // ((0 + 1) + 1e16) - 1e16 = 0
    values.setNames("rows", {"b.", "c.", "a."});
    EXPECT_FALSE(rowHolds(row, values));  // ((0 + 1e16) - 1e16) + 1 = 1
    values.set("total", 1.0);
    EXPECT_TRUE(rowHolds(row, values));
    values.setNames("rows", {});
    values.set("total", 0.0);
    EXPECT_TRUE(rowHolds(row, values));
    // A missing list is a producer defect.
    RecordValues no_list;
    no_list.set("total", 0.0);
    EXPECT_THROW((void)rowHolds(row, no_list), std::logic_error);
}

// A selected row: on when its value is present and the boolean true or a
// number above zero; an unselected check row holds and an unselected derive
// is exactly +0.0 without reading its terms.
TEST(ChannelVocabulary, RowsAreSelectedByWhenAndWhenNot)
{
    ChannelIdentity row{
        .rule = Rule::LinearCombination,
        .operands = {"o"},
        .terms = {termOf({valueOf("e")})},
        .tolerance = {.kind = Tolerance::Exact},
        .when = "selector",
    };
    RecordValues values;
    values.set("o", 1.0).set("e", 2.0);
    for (const auto& [on, setter] : std::vector<std::pair<bool, std::function<void(RecordValues&)>>>{
             {true, [](RecordValues& v) { v.set("selector", true); }},
             {false, [](RecordValues& v) { v.set("selector", false); }},
             {false, [](RecordValues& v) { v.setAbsent("selector"); }},
             {true, [](RecordValues& v) { v.set("selector", 0.5); }},
             {false, [](RecordValues& v) { v.set("selector", 0.0); }},
             {false, [](RecordValues& v) { v.set("selector", -1.0); }},
             {true, [](RecordValues& v) { v.set("selector", std::uint64_t{2}); }},
             {false, [](RecordValues& v) { v.set("selector", std::uint64_t{0}); }},
             {false, [](RecordValues& v) { v.set("selector", std::int64_t{-3}); }}}) {
        setter(values);
        row.when = "selector";
        row.when_not.clear();
        EXPECT_EQ(rowHolds(row, values), !on);   // the row fails whenever it runs
        row.when.clear();
        row.when_not = "selector";
        EXPECT_EQ(rowHolds(row, values), on);
    }
    values.set("selector", std::string("text"));
    EXPECT_THROW((void)rowHolds(row, values), std::logic_error);

    // An unselected derive is +0.0 and does not read its absent term.
    const ChannelDeclaration selected{
        .name = "d",
        .identity = {.rule = Rule::LinearCombination, .terms = {termOf({valueOf("t")})}, .signs = {-1},
                     .when = "selector"},
    };
    RecordValues derive_values;
    derive_values.set("selector", false).setAbsent("t");
    systems::deriveChannels(std::span<const ChannelDeclaration>(&selected, 1u), derive_values);
    ASSERT_TRUE(derive_values.real("d").has_value());
    EXPECT_TRUE(sameBits(*derive_values.real("d"), 0.0));
    RecordValues on_values;
    on_values.set("selector", true).set("t", 0.0);
    systems::deriveChannels(std::span<const ChannelDeclaration>(&selected, 1u), on_values);
    EXPECT_TRUE(sameBits(*on_values.real("d"), -0.0));
}

// A row that runs alone ends a component run: its components all run before
// the next row's.
TEST(ChannelVocabulary, ARowThatRunsAloneIsItsOwnRun)
{
    const auto absent_row = [](std::string observed, std::string failure, bool alone) {
        return ChannelIdentity{
            .rule = Rule::LinearCombination,
            .operands = {std::move(observed)},
            .terms = {ChannelTerm{.scale = 0.0}},
            .tolerance = {.kind = Tolerance::Agree, .factor = 512.0},
            .components = 3u,
            .failure = std::move(failure),
            .separate_run = alone,
        };
    };
    RecordValues values;
    values.set("p", std::vector<Real>{0.0, 0.0, 1.0}).set("q", std::vector<Real>{0.0, 1.0, 0.0});
    const std::vector<ChannelIdentity> together{absent_row("p", "first", false), absent_row("q", "second", false)};
    EXPECT_EQ(checked({}, together, values), "second");
    const std::vector<ChannelIdentity> alone{absent_row("p", "first", true), absent_row("q", "second", true)};
    EXPECT_EQ(checked({}, alone, values), "first");
    const std::vector<ChannelIdentity> first_alone{absent_row("p", "first", true), absent_row("q", "second", false)};
    EXPECT_EQ(checked({}, first_alone, values), "first");
}

// (mu / l) * s with one leading factor, |s2 * A| with absolute, the norm and
// the cosine reads: each the bits of the inline expression.
TEST(ChannelVocabulary, TermsWithLeadingFactorsAbsoluteValuesNormsAndCosines)
{
    const auto quotient = derived("q", {ChannelTerm{.factors = {valueOf("mu"), valueOf("s")},
                                                    .divisors = {valueOf("l")},
                                                    .leading_factors = 1u}});
    const auto magnitude = derived("m", {ChannelTerm{.factors = {valueOf("a"), valueOf("b")}, .absolute = true}});
    const auto norm = derived("n", {termOf({ChannelFactor{.name = "v", .read = Read::Norm},
                                            ChannelFactor{.name = "v", .read = Read::Norm}})});
    const auto cosine_product =
        derived("y", {termOf({valueOf("g"), ChannelFactor{.name = "theta", .read = Read::Cosine}, valueOf("A")})},
                {-1});
    const std::vector<double> grid{0.1, 7.0 / 3.0, -0.3, 1.0e-200, 3.0e150, 2.0};
    for (const double x : grid) {
        for (const double y : grid) {
            for (const double z : grid) {
                RecordValues values;
                values.set("mu", x).set("s", y).set("l", z).set("a", x).set("b", y);
                values.set("v", std::vector<Real>{x, y, z}).set("g", x).set("theta", y).set("A", z);
                EXPECT_TRUE(sameBits(*derive(quotient, values), x / z * y));
                EXPECT_TRUE(sameBits(*derive(magnitude, values), std::abs(x * y)));
                const double norm_value = std::sqrt(((0.0 + x * x) + y * y) + z * z);
                EXPECT_TRUE(sameBits(*derive(norm, values), norm_value * norm_value));
                EXPECT_TRUE(sameBits(*derive(cosine_product, values), -x * std::cos(y) * z));
            }
        }
    }
    // More leading factors than factors is a declaration defect.
    const auto too_many = derived("t", {ChannelTerm{.factors = {valueOf("a")}, .leading_factors = 2u}});
    RecordValues values;
    values.set("a", 1.0);
    EXPECT_THROW(systems::deriveChannels(std::span<const ChannelDeclaration>(&too_many, 1u), values),
                 std::invalid_argument);
}

TEST(ChannelVocabulary, DerivesRunOncePerInstanceOrOnce)
{
    const std::vector<ChannelDeclaration> derives{
        derived("{}twice", {termOf({valueOf("{}x"), valueOf("scale")})}),
        derived("total", {termOf({valueOf("a.twice")}), termOf({valueOf("b.twice")})}),
    };
    RecordValues values;
    values.set("scale", 2.0).set("a.x", 1.5).set("b.x", -4.0);
    const std::vector<std::string_view> instances{"a.", "b."};
    systems::deriveChannels(derives, values, instances);
    EXPECT_EQ(values.real("a.twice"), std::optional<Real>(3.0));
    EXPECT_EQ(values.real("b.twice"), std::optional<Real>(-8.0));
    EXPECT_EQ(values.real("total"), std::optional<Real>(-5.0));
    EXPECT_EQ(values.find("{}twice"), nullptr);
    // Without instances the names keep their "{}", as before.
    RecordValues plain;
    plain.set("{}x", 1.0).set("scale", 2.0).set("a.twice", 0.0).set("b.twice", 0.0);
    systems::deriveChannels(derives, plain);
    EXPECT_EQ(plain.real("{}twice"), std::optional<Real>(2.0));
    // A derived instance name the table holds is a defect.
    EXPECT_THROW(systems::deriveChannels(derives, values, instances), std::invalid_argument);
}

// A derive that replaces overwrites the value of its name, which the checks
// read before it; any other derive refuses a name the table holds, and one
// that replaces refuses a name the table does not hold.  A selected-off
// derive that replaces writes exactly +0.0.
TEST(ChannelVocabulary, ADeriveThatReplacesOverwritesTheValueOfItsName)
{
    auto replacing = derived("{}y", {termOf({valueOf("{}x")}, {valueOf("scale")})});
    replacing.identity.replaces = true;
    replacing.identity.when = "{}on";
    RecordValues values;
    values.set("scale", 4.0).set("a.x", 3.0).set("a.y", 99.0).set("a.on", true);
    values.set("b.x", 5.0).set("b.y", -1.0).set("b.on", false);
    const std::vector<std::string_view> instances{"a.", "b."};
    systems::deriveChannels(std::span(&replacing, 1u), values, instances);
    EXPECT_EQ(values.real("a.y"), std::optional<Real>(0.75));
    const auto off = values.real("b.y");
    ASSERT_TRUE(off.has_value());
    EXPECT_EQ(std::bit_cast<std::uint64_t>(*off), std::bit_cast<std::uint64_t>(Real{0.0})) << "exactly +0.0";
    // Replacing again is replacing the derived values.
    systems::deriveChannels(std::span(&replacing, 1u), values, instances);
    EXPECT_EQ(values.real("a.y"), std::optional<Real>(0.75));
    RecordValues missing;
    missing.set("scale", 4.0).set("a.x", 3.0).set("a.on", true).set("b.x", 5.0).set("b.y", 1.0).set("b.on", true);
    EXPECT_THROW(systems::deriveChannels(std::span(&replacing, 1u), missing, instances), std::invalid_argument)
        << "nothing to replace";
    // A check row does not replace, and neither does an energy channel.
    ChannelIdentity row{.rule = Rule::LinearCombination, .operands = {"a.y"}, .terms = {termOf({valueOf("a.x")})},
                        .tolerance = {.kind = Tolerance::Exact}};
    row.replaces = true;
    EXPECT_THROW((void)systems::firstChannelCheckFailure({}, std::vector<ChannelIdentity>{row}, values, kCallText),
                 std::invalid_argument);
    using Channels = std::array<std::vector<ChannelDeclaration>, 4>;
    EXPECT_THROW((void)EnergyBalanceCatalogue("test energy",
                                              Channels{{{{.name = "kinetic"}},
                                                        {},
                                                        {},
                                                        {{.name = "n", .identity = ChannelIdentity{.replaces = true}}}}}),
                 std::invalid_argument);
}

// A sum over instances derives its table channel: +0.0, then each instance's
// terms in list order (as its check row expects); an absent term makes it
// absent, and no instance gives +0.0.  It needs its name list, and a
// combination names none.
TEST(ChannelVocabulary, ASumOverInstancesDerivesItsTableChannel)
{
    ChannelDeclaration sum{.name = "total",
                           .identity = {.rule = Rule::SumOverInstances,
                                        .input = "rows",
                                        .terms = {termOf({valueOf("{}x")})}}};
    RecordValues values;
    values.set("a.x", 0.1).set("b.x", 0.2).set("c.x", -0.0);
    values.setNames("rows", {"a.", "b.", "c."});
    systems::deriveChannels(std::span(&sum, 1u), values);
    EXPECT_EQ(values.real("total"), std::optional<Real>(((0.0 + 0.1) + 0.2) + -0.0));
    RecordValues empty_list;
    empty_list.setNames("rows", {});
    systems::deriveChannels(std::span(&sum, 1u), empty_list);
    const auto zero = empty_list.real("total");
    ASSERT_TRUE(zero.has_value());
    EXPECT_EQ(std::bit_cast<std::uint64_t>(*zero), std::bit_cast<std::uint64_t>(Real{0.0}));
    RecordValues absent;
    absent.set("a.x", 1.0).setAbsent("b.x");
    absent.setNames("rows", {"a.", "b."});
    systems::deriveChannels(std::span(&sum, 1u), absent);
    EXPECT_EQ(absent.real("total"), std::nullopt);
    auto without_list = sum;
    without_list.identity.input.clear();
    EXPECT_THROW(systems::deriveChannels(std::span(&without_list, 1u), values), std::invalid_argument);
    auto combination_with_list = derived("other", {termOf({valueOf("a.x")})});
    combination_with_list.identity.input = "rows";
    EXPECT_THROW(systems::deriveChannels(std::span(&combination_with_list, 1u), values), std::invalid_argument);
}

TEST(ChannelVocabulary, NewRulesRefuseShapesTheyDoNotTake)
{
    const ChannelTolerance agree{.kind = Tolerance::Agree, .factor = 1024.0};
    const std::vector<ChannelTerm> two{constantTerm(0.0), constantTerm(1.0)};
    const std::vector<std::pair<std::string, ChannelIdentity>> bad_rows{
        {"range without tolerance", {.rule = Rule::RangePerMeasure, .operands = {"x", "A"}, .terms = two}},
        {"range with one bound", {.rule = Rule::RangePerMeasure, .operands = {"x", "A"}, .terms = {constantTerm(1.0)},
                                  .tolerance = agree}},
        {"range with components",
         {.rule = Rule::RangePerMeasure, .operands = {"x", "A"}, .terms = two, .tolerance = agree, .components = 3u}},
        {"unit vector with a term",
         {.rule = Rule::UnitVectorPerMeasure, .operands = {"v", "A"}, .terms = two, .tolerance = agree}},
        {"census with three operands", {.rule = Rule::SignCensusLabel, .operands = {"l", "A", "p"}}},
        {"bounded difference with an operand",
         {.rule = Rule::BoundedDifference, .operands = {"o"}, .terms = two, .tolerance = agree}},
        {"presence with two terms",
         {.rule = Rule::PresentIffPositive, .operands = {"b"}, .terms = two}},
        {"presence with a term and two operands",
         {.rule = Rule::PresentIffPositive, .operands = {"a", "b"}, .terms = {constantTerm(1.0)}}},
        {"sum without a list",
         {.rule = Rule::SumOverInstances, .operands = {"o"}, .terms = two, .tolerance = agree}},
        {"integer sum with a tolerance", {.rule = Rule::IntegerSum, .operands = {"n"}, .tolerance = agree}},
        {"summation with one count",
         {.rule = Rule::LinearCombination, .operands = {"o"}, .terms = two,
          .tolerance = {.kind = Tolerance::Summation, .term_counts = {"n"}}}},
        {"counts on agree",
         {.rule = Rule::LinearCombination, .operands = {"o"}, .terms = two,
          .tolerance = {.kind = Tolerance::Agree, .factor = 1.0, .term_counts = {"n", "m"}}}},
        {"alone without components",
         {.rule = Rule::LinearCombination, .operands = {"o"}, .terms = two, .tolerance = agree, .separate_run = true}},
    };
    const RecordValues empty;
    for (const auto& [name, row] : bad_rows) {
        EXPECT_THROW((void)systems::firstChannelCheckFailure({}, std::vector<ChannelIdentity>{row}, empty, kCallText),
                     std::invalid_argument)
            << name;
    }
    // A row the vocabulary already had keeps the order of its texts: a presence
    // condition with components and one operand names its components first.
    const auto defect = [&](const ChannelIdentity& row) -> std::string {
        try {
            (void)systems::firstChannelCheckFailure({}, std::vector<ChannelIdentity>{row}, empty, kCallText);
        } catch (const std::invalid_argument& error) {
            return error.what();
        }
        return "accepted";
    };
    const auto presence = defect({.rule = Rule::PresentIff, .operands = {"o"}, .components = 3u});
    EXPECT_NE(presence.find("declares components for a presence condition"), std::string::npos) << presence;
    const auto range = defect({.rule = Rule::RangePerMeasure, .operands = {"x"}, .terms = two, .tolerance = agree,
                               .components = 3u});
    EXPECT_NE(range.find("declares an operand count its rule does not take"), std::string::npos) << range;
    // The ledger's catalogue refuses the selection and the run members.
    using Channels = std::array<std::vector<ChannelDeclaration>, 4>;
    for (const auto& identity : {ChannelIdentity{.when = "w"}, ChannelIdentity{.when_not = "w"},
                                 ChannelIdentity{.separate_run = true}}) {
        EXPECT_THROW((void)EnergyBalanceCatalogue("test energy",
                                                  Channels{{{{.name = "kinetic"}}, {}, {}, {{.name = "n", .identity = identity}}}}),
                     std::invalid_argument);
    }
}

// ---------------------------------------------------------------------------
// The vocabulary of a reduced group's derivations and checks: the root of a
// maximum, a dot product of two arrays, a derive per component and a
// tolerance scaled by an expansion's terms (firstChannelCheckFailure,
// deriveChannels)
// ---------------------------------------------------------------------------

std::uint64_t bitsOf(double value)
{
    return std::bit_cast<std::uint64_t>(value);
}

ChannelFactor dotOf(std::string name, std::string paired)
{
    return ChannelFactor{.name = std::move(name), .read = Read::Dot, .paired = std::move(paired)};
}

// sqrt(max(+0.0, x)) of one term, in that order: a negative or NaN term gives +0.0.
TEST(ChannelVocabulary, RootOfMaximumDerivesTheRootOfItsTermOrZero)
{
    const ChannelDeclaration root{.name = "r", .identity = {.rule = Rule::RootOfMaximum, .terms = {termOf({valueOf("m")})}}};
    const auto rooted = [&](double m) {
        RecordValues values;
        values.set("m", m);
        return derive(root, values);
    };
    const double m = 0.3 * 0.3 + 1.0e-17;
    ASSERT_TRUE(rooted(m).has_value());
    EXPECT_EQ(bitsOf(*rooted(m)), bitsOf(std::sqrt(std::max(0.0, m))));
    EXPECT_EQ(rooted(6.25), std::optional<Real>(2.5));
    for (const double below : {-1.0e-300, -0.0, kNaN}) {
        const auto value = rooted(below);
        ASSERT_TRUE(value.has_value());
        EXPECT_EQ(bitsOf(*value), bitsOf(0.0)) << below;
    }
    EXPECT_EQ(bitsOf(*rooted(kInf)), bitsOf(kInf));
    RecordValues absent;
    absent.setAbsent("m");
    EXPECT_EQ(derive(root, absent), std::nullopt);
    // One unsigned term, as a derive only.
    auto two_terms = root;
    two_terms.identity.terms.push_back(termOf({valueOf("m")}));
    auto signed_term = root;
    signed_term.identity.signs = {-1};
    RecordValues values;
    values.set("m", 1.0);
    for (const auto& defect : {two_terms, signed_term}) {
        EXPECT_THROW(systems::deriveChannels(std::span(&defect, 1u), values), std::invalid_argument);
    }
    const ChannelIdentity as_check{.rule = Rule::RootOfMaximum, .operands = {"m"}, .terms = {termOf({valueOf("m")})}};
    EXPECT_THROW((void)systems::firstChannelCheckFailure({}, std::vector<ChannelIdentity>{as_check}, values, kCallText),
                 std::invalid_argument);
}

// s = +0.0, then s + x_k y_k in ascending k: the bits of the loop written out.
TEST(ChannelVocabulary, ADotReadSumsTheProductsFromZeroInComponentOrder)
{
    const std::vector<Real> x{0.1, -0.7, 1.0e-3};
    const std::vector<Real> y{3.0, 0.25, -11.0};
    double expected = 0.0;
    for (std::size_t k = 0; k < 3; ++k) {
        expected = expected + x[k] * y[k];
    }
    RecordValues values;
    values.set("x", x).set("y", y).set("negative", std::vector<Real>{-0.0, -0.0}).set("zero",
                                                                                         std::vector<Real>{0.0, 0.0});
    const auto dot = derive(derived("d", {termOf({dotOf("x", "y")})}), values);
    ASSERT_TRUE(dot.has_value());
    EXPECT_EQ(bitsOf(*dot), bitsOf(expected));
    // From +0.0: a sum of negative zeros is +0.0.
    const auto signed_zero = derive(derived("z", {termOf({dotOf("negative", "zero")})}), values);
    ASSERT_TRUE(signed_zero.has_value());
    EXPECT_EQ(bitsOf(*signed_zero), bitsOf(0.0));
    // In a term, (scale * (x . y)) * f as every factor.
    values.set("f", 3.0);
    const auto scaled = derive(derived("s", {termOf({dotOf("x", "y"), valueOf("f")}, {}, -2.0)}), values);
    EXPECT_EQ(bitsOf(*scaled), bitsOf((-2.0 * expected) * 3.0));
    // A check row that reads a dot product holds and fails as written.
    const ChannelIdentity row{.rule = Rule::LinearCombination, .operands = {"o"}, .terms = {termOf({dotOf("x", "y")})},
                              .tolerance = {.kind = Tolerance::Exact}};
    values.set("o", expected);
    EXPECT_TRUE(rowHolds(row, values));
    values.set("o", std::nextafter(expected, 1.0));
    EXPECT_FALSE(rowHolds(row, values));
    // An absent array makes the term absent.
    values.setAbsent("y");
    EXPECT_EQ(derive(derived("a", {termOf({dotOf("x", "y")})}), values), std::nullopt);
    // Arrays of two lengths, or a value that is no array, are producer defects; a
    // dot without its pair, or a pair on another read, a declaration defect.
    values.set("y", std::vector<Real>{1.0, 2.0}).set("scalar", 1.0);
    EXPECT_THROW((void)derive(derived("l", {termOf({dotOf("x", "y")})}), values), std::logic_error);
    EXPECT_THROW((void)derive(derived("n", {termOf({dotOf("x", "scalar")})}), values), std::logic_error);
    const ChannelFactor unpaired{.name = "x", .read = Read::Dot};
    const ChannelFactor stray{.name = "x", .read = Read::SquaredNorm, .paired = "y"};
    for (const auto& factor : {unpaired, stray}) {
        EXPECT_THROW((void)derive(derived("e", {termOf({factor})}), values), std::invalid_argument);
    }
}

// A combination with components derives a real array, component k from the
// terms read at k; selected off it is +0.0 in every component; any absent
// read makes the whole array absent.  Its channel declares the same count.
TEST(ChannelVocabulary, ADeriveWithComponentsDerivesEachComponent)
{
    ChannelDeclaration product{.name = "m",
                               .identity = {.rule = Rule::LinearCombination,
                                            .terms = {termOf({valueOf("c"), componentOf("v")})},
                                            .components = 3u},
                               .components = 3u};
    RecordValues values;
    values.set("c", 0.1).set("v", std::vector<Real>{1.0, -3.0, 0.7});
    systems::deriveChannels(std::span(&product, 1u), values);
    const auto* derived_value = std::get_if<std::vector<Real>>(values.find("m"));
    ASSERT_NE(derived_value, nullptr);
    ASSERT_EQ(derived_value->size(), 3u);
    for (std::size_t k = 0; k < 3; ++k) {
        EXPECT_EQ(bitsOf((*derived_value)[k]), bitsOf((1.0 * 0.1) * std::vector<Real>{1.0, -3.0, 0.7}[k])) << k;
    }
    // Two signed terms per component, as a scalar combination.
    ChannelDeclaration difference{.name = "d",
                                  .identity = {.rule = Rule::LinearCombination,
                                               .terms = {termOf({componentOf("v")}), termOf({componentOf("w")})},
                                               .signs = {1, -1},
                                               .components = 3u},
                                  .components = 3u};
    values.set("w", std::vector<Real>{0.5, 0.5, 0.5});
    systems::deriveChannels(std::span(&difference, 1u), values);
    EXPECT_EQ(*std::get_if<std::vector<Real>>(values.find("d")), (std::vector<Real>{0.5, -3.5, 0.7 - 0.5}));
    // Selected off: +0.0 in every component.
    auto off = product;
    off.name = "off";
    off.identity.when = "never";
    values.set("never", false);
    systems::deriveChannels(std::span(&off, 1u), values);
    const auto* zeros = std::get_if<std::vector<Real>>(values.find("off"));
    ASSERT_NE(zeros, nullptr);
    ASSERT_EQ(zeros->size(), 3u);
    for (const Real zero : *zeros) {
        EXPECT_EQ(bitsOf(zero), bitsOf(0.0));
    }
    // An absent read: the array is absent.
    auto partial = product;
    partial.name = "p";
    values.setAbsent("c");
    systems::deriveChannels(std::span(&partial, 1u), values);
    EXPECT_TRUE(std::holds_alternative<std::monostate>(*values.find("p")));
    // A channel of another component count, or a sum over instances or a root
    // with components, is a declaration defect.
    auto mismatched = product;
    mismatched.name = "x";
    mismatched.components = 2u;
    auto rooted = ChannelDeclaration{.name = "y",
                                     .identity = {.rule = Rule::RootOfMaximum,
                                                  .terms = {termOf({componentOf("v")})},
                                                  .components = 3u},
                                     .components = 3u};
    values.set("c", 0.1);
    for (const auto& defect : {mismatched, rooted}) {
        EXPECT_THROW(systems::deriveChannels(std::span(&defect, 1u), values), std::invalid_argument);
    }
}

// An expansion compared with its observed value: Rule scales with
// {observed, result} (finiteValuesAgree); ObservedAndTerms with the observed
// value and each term; ObservedResultAndTerms with the result as well, the
// operand lists of the inline checks they replace.  Every operand must be
// finite.
TEST(ChannelVocabulary, AnExpansionScalesItsToleranceWithItsTerms)
{
    // o = a - b + c with large cancelling terms and a tiny result.
    const double a = 1.0e6;
    const double b = 2.0e6;
    const double c = 1.0e6 + 4.0;
    const double result = (a - b) + c;
    const auto row = [](ChannelTolerance::Scale scale) {
        return ChannelIdentity{.rule = Rule::LinearCombination,
                               .operands = {"o"},
                               .terms = {termOf({valueOf("a")}), termOf({valueOf("b")}), termOf({valueOf("c")})},
                               .signs = {1, -1, 1},
                               .tolerance = {.kind = Tolerance::Agree, .factor = 2048.0, .scale = scale}};
    };
    const auto holds = [&](ChannelTolerance::Scale scale, double observed) {
        RecordValues values;
        values.set("o", observed).set("a", a).set("b", b).set("c", c);
        return rowHolds(row(scale), values);
    };
    using Scale = ChannelTolerance::Scale;
    // The inline expansion tolerance: 2048 eps max(1, |o|, |a|, |b|, |c|).
    const double terms_tolerance = 2048.0 * kEps * std::max({1.0, std::abs(a), std::abs(b), std::abs(c)});
    const double inside = result + 0.5 * terms_tolerance;
    const double outside = result + 2.0 * terms_tolerance;
    EXPECT_TRUE(holds(Scale::ObservedAndTerms, inside));
    EXPECT_FALSE(holds(Scale::ObservedAndTerms, outside));
    EXPECT_FALSE(holds(Scale::Rule, inside)) << "scaled by {observed, result} alone";
    EXPECT_TRUE(svmp::FE::systems::finiteResidualWithin(inside - result, {inside, a, b, c}, 2048.0));
    EXPECT_FALSE(svmp::FE::systems::finiteResidualWithin(outside - result, {outside, a, b, c}, 2048.0));
    // With the result among the operands: a result larger than every term widens it.
    const auto widened = [&](double observed, double big) {
        RecordValues values;
        values.set("o", observed).set("a", big).set("b", 0.0).set("c", big);
        return rowHolds(row(Scale::ObservedResultAndTerms), values) ==
               svmp::FE::systems::finiteResidualWithin(observed - ((big - 0.0) + big),
                                                         {observed, (big - 0.0) + big, big, 0.0, big}, 2048.0);
    };
    EXPECT_TRUE(widened(2.0e6 + 1.0, 1.0e6));
    EXPECT_TRUE(widened(2.0e6, 1.0e6));
    // A non-finite operand fails the expansion forms; an absent observed value holds.
    RecordValues overflowed;
    overflowed.set("o", 0.0).set("a", kInf).set("b", kInf).set("c", 0.0);
    EXPECT_FALSE(rowHolds(row(Scale::ObservedAndTerms), overflowed));
    RecordValues absent;
    absent.setAbsent("o").set("a", a).set("b", b).set("c", c);
    EXPECT_TRUE(rowHolds(row(Scale::ObservedAndTerms), absent));
    // Only an Agree combination scales with its terms.
    auto exact = row(Scale::ObservedAndTerms);
    exact.tolerance.kind = Tolerance::Exact;
    exact.tolerance.factor = 0.0;
    RecordValues values;
    values.set("o", result).set("a", a).set("b", b).set("c", c);
    EXPECT_THROW((void)systems::firstChannelCheckFailure({}, std::vector<ChannelIdentity>{exact}, values, kCallText),
                 std::invalid_argument);
    const ChannelIdentity bound{.rule = Rule::MomentBound,
                                .terms = {termOf({valueOf("a")}), termOf({valueOf("b")})},
                                .tolerance = {.kind = Tolerance::MomentBound, .factor = 2048.0,
                                              .scale = Scale::ObservedAndTerms}};
    EXPECT_THROW((void)systems::firstChannelCheckFailure({}, std::vector<ChannelIdentity>{bound}, values, kCallText),
                 std::invalid_argument);
}

// ---------------------------------------------------------------------------
// The record catalogue: coefficient admissibility, the one positional/named
// row conversion, replay equality and the ordered checks
// ---------------------------------------------------------------------------

namespace params = svmp::FE::params;
using svmp::FE::RecordValue;
using systems::CheckStep;
using systems::ConditionalSpec;

constexpr std::uint32_t kEvaluated = 1u;
constexpr std::uint32_t kConstrained = 2u;

/// An angle in (0, 3) required; a rate present (0, inf) only under both bits, absent otherwise, default 0.
std::vector<params::Spec> boundarySpecs()
{
    return {
        params::Spec{.key = "angle", .type = params::ValueType::Real, .lower_bound = 0.0, .upper_bound = 3.0,
                     .lower_bound_open = true, .upper_bound_open = true, .require_finite = true},
        params::Spec{.key = "rate", .type = params::ValueType::Real, .required = false,
                     .default_value = params::Value{0.0}},
    };
}

std::vector<ConditionalSpec> boundaryConditions()
{
    return {
        ConditionalSpec{.key = "rate", .when = kEvaluated | kConstrained,
                        .spec = params::Spec{.key = "rate", .type = params::ValueType::Real, .lower_bound = 0.0,
                                             .lower_bound_open = true, .require_finite = true}},
        ConditionalSpec{.key = "rate", .when = 0u, .spec = std::nullopt},
    };
}

TEST(RecordCatalogueAdmission, TheFirstMatchingConditionDecidesTheSpec)
{
    const auto specs = boundarySpecs();
    const auto conditions = boundaryConditions();
    EXPECT_EQ(systems::effectiveSpec(specs, conditions, "angle", 0u), specs[0]);
    const auto constrained = systems::effectiveSpec(specs, conditions, "rate", kEvaluated | kConstrained);
    ASSERT_TRUE(constrained.has_value());
    EXPECT_TRUE(constrained->lower_bound_open);
    EXPECT_FALSE(systems::effectiveSpec(specs, conditions, "rate", kEvaluated).has_value());
    EXPECT_FALSE(systems::effectiveSpec(specs, conditions, "rate", 0u).has_value());
    // Without conditions the base spec decides; an unknown key is a defect.
    EXPECT_EQ(systems::effectiveSpec(specs, {}, "rate", 3u), specs[1]);
    EXPECT_THROW((void)systems::effectiveSpec(specs, conditions, "unknown", 0u), std::invalid_argument);
}

// The one lookup of a coefficient's spec by its key: its position, the first
// of a repeated key, none for an undeclared one.
TEST(RecordCatalogueAdmission, ACoefficientSpecIsFoundByItsKey)
{
    auto specs = boundarySpecs();
    ASSERT_EQ(specs.size(), 2u);
    EXPECT_EQ(systems::coefficientSpecIndex(specs, "angle"), std::optional<std::size_t>(0u));
    EXPECT_EQ(systems::coefficientSpecIndex(specs, "rate"), std::optional<std::size_t>(1u));
    EXPECT_FALSE(systems::coefficientSpecIndex(specs, "unknown").has_value());
    EXPECT_FALSE(systems::coefficientSpecIndex({}, "angle").has_value());
    specs.push_back(params::Spec{.key = "angle", .type = params::ValueType::Int});
    EXPECT_EQ(systems::coefficientSpecIndex(specs, "angle"), std::optional<std::size_t>(0u));
    EXPECT_EQ(systems::effectiveSpec(specs, {}, "angle", 0u), specs[0]);
}

TEST(RecordCatalogueAdmission, TheFirstInadmissibleSlotIsReportedInSpecOrder)
{
    const auto specs = boundarySpecs();
    const auto conditions = boundaryConditions();
    using Values = std::vector<std::optional<params::Value>>;
    const auto first = [&](std::uint32_t tags, Values values) {
        return systems::firstInadmissibleCoefficient(specs, conditions, tags, values, 2);
    };
    EXPECT_FALSE(first(0u, Values{params::Value{1.0}, std::nullopt}).has_value());
    EXPECT_FALSE(first(kEvaluated | kConstrained, Values{params::Value{1.0}, params::Value{0.5}}).has_value());
    // Each rule of the spec, then each condition.
    EXPECT_EQ(first(0u, Values{std::nullopt, std::nullopt}), std::optional<std::size_t>(0u));      // required
    EXPECT_EQ(first(0u, Values{params::Value{0.0}, std::nullopt}), std::optional<std::size_t>(0u));  // open lower
    EXPECT_EQ(first(0u, Values{params::Value{3.0}, std::nullopt}), std::optional<std::size_t>(0u));  // open upper
    EXPECT_EQ(first(0u, Values{params::Value{kNaN}, std::nullopt}), std::optional<std::size_t>(0u)); // finite
    EXPECT_EQ(first(0u, Values{params::Value{1}, std::nullopt}), std::optional<std::size_t>(0u));    // type
    EXPECT_EQ(first(kEvaluated, Values{params::Value{1.0}, params::Value{0.0}}),
              std::optional<std::size_t>(1u)); // must be absent
    EXPECT_EQ(first(kEvaluated | kConstrained, Values{params::Value{1.0}, std::nullopt}),
              std::optional<std::size_t>(1u)); // required under the condition
    EXPECT_EQ(first(kEvaluated | kConstrained, Values{params::Value{1.0}, params::Value{0.0}}),
              std::optional<std::size_t>(1u)); // open lower under the condition
    // The first failing slot wins.
    EXPECT_EQ(first(kEvaluated, Values{params::Value{0.0}, params::Value{1.0}}), std::optional<std::size_t>(0u));
    EXPECT_THROW((void)first(0u, Values{params::Value{1.0}}), std::invalid_argument);
}

/// A catalogue of three table channels and two instance channels.
RecordCatalogue rowCatalogue()
{
    return RecordCatalogue{
        .subject = "test record",
        .channels = {{.name = "measure"}, {.name = "{}area"}, {.name = "count"}, {.name = "{}mean", .components = 3u},
                     {.name = "revision"}},
        .replay_exclusions = {"count"},
    };
}

TEST(RecordCatalogueRows, ATableRowAndAnInstanceRowRoundTripByName)
{
    const auto catalogue = rowCatalogue();
    EXPECT_EQ(systems::catalogueRowSize(catalogue), 3u);
    EXPECT_EQ(systems::catalogueRowSize(catalogue, true), 2u);
    std::vector<bool> instance_channels;
    for (const auto& channel : catalogue.channels) {
        instance_channels.push_back(systems::isInstanceChannel(channel));
    }
    EXPECT_EQ(instance_channels, (std::vector<bool>{false, true, false, true, false}));
    const std::vector<RecordValue> table{RecordValue(0.25), RecordValue(std::uint64_t{1000000}),
                                         RecordValue(std::uint64_t{10040642133661320134u})};
    const std::vector<RecordValue> instance{RecordValue(-0.0), RecordValue(std::vector<Real>{1.0, 2.0, 3.0})};
    const std::vector<RecordValue> absent_instance{RecordValue{}, RecordValue{}};
    RecordValues values;
    systems::setRowValues(values, catalogue, table);
    systems::setRowValues(values, catalogue, table, "copy.");
    systems::setRowValues(values, catalogue, instance, {}, "row.0.");
    systems::setRowValues(values, catalogue, absent_instance, {}, "row.1.");
    systems::setRowValues(values.addRow("rows"), catalogue, instance, {}, "");
    EXPECT_EQ(std::get<std::uint64_t>(*values.find("revision")), 10040642133661320134u);
    EXPECT_EQ(std::get<std::uint64_t>(*values.find("copy.count")), 1000000u);
    EXPECT_TRUE(std::signbit(std::get<Real>(*values.find("row.0.area"))));
    EXPECT_TRUE(std::holds_alternative<std::monostate>(*values.find("row.1.mean")));
    EXPECT_NE(values.rows("rows").front().find("area"), nullptr);
    EXPECT_EQ(systems::rowFromValues<RecordValue>(catalogue, values), table);
    EXPECT_EQ(systems::rowFromValues<RecordValue>(catalogue, values, "copy."), table);
    EXPECT_EQ(systems::rowFromValues<RecordValue>(catalogue, values, {}, "row.0."), instance);
    EXPECT_EQ(systems::rowFromValues<RecordValue>(catalogue, values, {}, "row.1."), absent_instance);
    EXPECT_EQ(systems::rowFromValues<RecordValue>(catalogue, values.rows("rows").front(), {}, ""), instance);
    // A row of another size and a missing name are producer defects.
    EXPECT_THROW(systems::setRowValues(values, catalogue, instance), std::logic_error);
    try {
        systems::setRowValues(values, catalogue, instance);
    } catch (const std::logic_error& error) {
        EXPECT_STREQ(error.what(), "A row of test record holds 2 entries for 3 channels.");
    }
    try {
        (void)systems::rowFromValues<RecordValue>(catalogue, values, {}, "row.2.");
        ADD_FAILURE() << "a missing name is read";
    } catch (const std::logic_error& error) {
        EXPECT_STREQ(error.what(), "The channel value 'row.2.area' is not in the table.");
    }
    // RecordValues::set enters a RecordValue as it is.
    RecordValues direct;
    direct.set("v", RecordValue(std::uint64_t{7}));
    EXPECT_EQ(std::get<std::uint64_t>(*direct.find("v")), 7u);
}

// catalogueEntryName: the prefix, then the name with its first "{}" taking the instance (a name without one is kept,
// the empty instance removes it), then ".<k>" for component k; setRowValues enters entry j of a row under the name of
// the row's channel j composed so, with and without a prefix and an instance.
TEST(RecordCatalogueRows, OneCompositionNamesEveryRowEntryAndComponent)
{
    EXPECT_EQ(systems::catalogueEntryName("measure"), "measure");
    EXPECT_EQ(systems::catalogueEntryName("measure", "g.7."), "g.7.measure");
    EXPECT_EQ(systems::catalogueEntryName("{}.volume", {}, "negative"), "negative.volume");
    EXPECT_EQ(systems::catalogueEntryName("{}.volume", "g.7.", "negative"), "g.7.negative.volume");
    EXPECT_EQ(systems::catalogueEntryName("{}.volume", "g.7.", ""), "g.7..volume");
    EXPECT_EQ(systems::catalogueEntryName("a{}b{}", {}, "x"), "axb{}");
    EXPECT_EQ(systems::catalogueEntryName("measure", {}, "x"), "measure");
    EXPECT_EQ(systems::catalogueEntryName("{}.velocity", {}, "positive", 2u), "positive.velocity.2");
    EXPECT_EQ(systems::catalogueEntryName("normal", "g.7.", std::nullopt, 0u), "g.7.normal.0");
    EXPECT_EQ(systems::catalogueEntryName("", "g.", std::nullopt, 11u), "g..11");

    const auto catalogue = rowCatalogue();
    const std::vector<RecordValue> table{RecordValue(0.25), RecordValue(std::uint64_t{3}), RecordValue(std::uint64_t{4})};
    const std::vector<RecordValue> instance{RecordValue(1.0), RecordValue(std::vector<Real>{1.0, 2.0, 3.0})};
    for (const std::string_view prefix : {std::string_view{}, std::string_view{"copy."}}) {
        for (const std::optional<std::string_view> name : {std::optional<std::string_view>{},
                                                          std::optional<std::string_view>{"row.0."},
                                                          std::optional<std::string_view>{""}}) {
            SCOPED_TRACE(std::string(prefix) + "|" + (name ? std::string(*name) : std::string("table")));
            RecordValues values;
            if (name.has_value()) {
                systems::setRowValues(values, catalogue, instance, prefix, name);
            } else {
                systems::setRowValues(values, catalogue, table, prefix);
            }
            const auto& row = name.has_value() ? instance : table;
            const auto positions = systems::catalogueRowChannels(catalogue, name.has_value());
            ASSERT_EQ(positions.size(), row.size());
            for (std::size_t j = 0; j < positions.size(); ++j) {
                const auto entry = systems::catalogueEntryName(catalogue.channels[positions[j]].name, prefix, name);
                const RecordValue* value = values.find(entry);
                ASSERT_NE(value, nullptr) << entry;
                EXPECT_EQ(*value, row[j]) << entry;
            }
        }
    }
}

// catalogueRowChannels: each row form lists its channels' catalogue positions in declared order, as many as
// catalogueRowSize counts, and the two forms partition the channels.
TEST(RecordCatalogueRows, EachRowFormListsItsChannelsInDeclaredOrder)
{
    const auto catalogue = rowCatalogue();
    const auto table = systems::catalogueRowChannels(catalogue);
    const auto instance = systems::catalogueRowChannels(catalogue, true);
    EXPECT_EQ(table, (std::vector<std::size_t>{0u, 2u, 4u}));
    EXPECT_EQ(instance, (std::vector<std::size_t>{1u, 3u}));
    EXPECT_EQ(table.size(), systems::catalogueRowSize(catalogue));
    EXPECT_EQ(instance.size(), systems::catalogueRowSize(catalogue, true));
    std::vector<std::size_t> both(table.begin(), table.end());
    both.insert(both.end(), instance.begin(), instance.end());
    std::sort(both.begin(), both.end());
    EXPECT_EQ(both, (std::vector<std::size_t>{0u, 1u, 2u, 3u, 4u}));
    for (const auto position : table) {
        EXPECT_FALSE(systems::isInstanceChannel(catalogue.channels[position]));
    }
    for (const auto position : instance) {
        EXPECT_TRUE(systems::isInstanceChannel(catalogue.channels[position]));
    }
    EXPECT_TRUE(systems::catalogueRowChannels(systems::RecordCatalogue{}).empty());
}

// catalogueChannelPosition: a declared name gives its position in catalogue.channels (an instance channel by its
// "{}" spelling), a repeated name its first position, and a name the catalogue does not declare none.
TEST(RecordCatalogueRows, AChannelNameGivesItsFirstCataloguePosition)
{
    auto catalogue = rowCatalogue();
    for (std::size_t i = 0; i < catalogue.channels.size(); ++i) {
        EXPECT_EQ(systems::catalogueChannelPosition(catalogue, catalogue.channels[i].name),
                  std::optional<std::size_t>(i));
    }
    EXPECT_EQ(systems::catalogueChannelPosition(catalogue, "{}mean"), std::optional<std::size_t>(3u));
    EXPECT_EQ(systems::catalogueChannelPosition(catalogue, "mean"), std::nullopt);
    EXPECT_EQ(systems::catalogueChannelPosition(catalogue, ""), std::nullopt);
    EXPECT_EQ(systems::catalogueChannelPosition(systems::RecordCatalogue{}, "measure"), std::nullopt);
    catalogue.channels.push_back({.name = "count"});
    EXPECT_EQ(systems::catalogueChannelPosition(catalogue, "count"), std::optional<std::size_t>(2u));
}

TEST(RecordCatalogueRows, ReplayEqualityComparesEveryEntryButTheExcluded)
{
    const auto catalogue = rowCatalogue();
    const std::vector<RecordValue> a{RecordValue(0.0), RecordValue(std::uint64_t{1}), RecordValue(std::uint64_t{9})};
    auto b = a;
    EXPECT_TRUE(systems::catalogueRowsEqualForReplay(catalogue, a, b));
    b[1] = RecordValue(std::uint64_t{2});   // "count" is excluded
    EXPECT_TRUE(systems::catalogueRowsEqualForReplay(catalogue, a, b));
    b[0] = RecordValue(-0.0);               // +0 equals -0
    EXPECT_TRUE(systems::catalogueRowsEqualForReplay(catalogue, a, b));
    b[2] = RecordValue(std::uint64_t{8});
    EXPECT_FALSE(systems::catalogueRowsEqualForReplay(catalogue, a, b));
    b = a;
    b[0] = RecordValue(kNaN);
    EXPECT_FALSE(systems::catalogueRowsEqualForReplay(catalogue, b, b));   // NaN equals nothing
    b[0] = RecordValue(Real{9.0});
    b[2] = RecordValue(Real{9.0});                                          // another kind
    EXPECT_FALSE(systems::catalogueRowsEqualForReplay(catalogue, a, b));
    const std::vector<RecordValue> i{RecordValue(1.0), RecordValue(std::vector<Real>{1.0, 2.0, 3.0})};
    auto j = i;
    EXPECT_TRUE(systems::catalogueRowsEqualForReplay(catalogue, i, j, true));
    j[1] = RecordValue{};
    EXPECT_FALSE(systems::catalogueRowsEqualForReplay(catalogue, i, j, true));
    EXPECT_THROW((void)systems::catalogueRowsEqualForReplay(catalogue, a, i), std::logic_error);
}

/// Two steps: step 0 flags "x" and has one row of its own text; step 1 flags
/// "y" per instance of "rows", with the step's text.
RecordCatalogue steppedCatalogue()
{
    return RecordCatalogue{
        .subject = "test record",
        .channels = {{.name = "x"}, {.name = "{}y"}, {.name = "z"}},
        .checks = {ChannelIdentity{.rule = Rule::LinearCombination, .operands = {"z"}, .terms = {termOf({valueOf("x")})},
                                   .tolerance = {.kind = Tolerance::Exact}, .failure = "z is not x"}},
        .check_steps = {CheckStep{.flags = {"x"}, .rows = 1u, .failure = "x is not finite"},
                        CheckStep{.flags = {"{}y"}, .instances = "rows", .failure = "a y is not finite"}},
    };
}

TEST(RecordCatalogueChecks, StepsRunInOrderAndTheirOrderDecidesTheFirstFailure)
{
    const auto catalogue = steppedCatalogue();
    const auto step_flags = systems::gatherCheckStepFlags(catalogue);
    ASSERT_EQ(step_flags.size(), 2u);
    EXPECT_EQ(step_flags[0].front().name, "x");
    EXPECT_EQ(step_flags[1].front().name, "{}y");
    RecordValues values;
    values.set("x", 1.0).set("z", 2.0).set("a.y", kNaN).set("b.y", 0.0);
    values.setNames("rows", {"a.", "b."});
    const auto text = [&](const RecordValues& table) {
        const auto failure = systems::firstCatalogueCheckFailure(catalogue, step_flags, table);
        return failure.has_value() ? std::string(*failure) : std::string("holds");
    };
    // The row of step 0 and the flag of step 1 both fail: step 0's text.  One call over
    // every flag and every row would return the flag's text first.
    EXPECT_EQ(text(values), "z is not x");
    const std::vector<ChannelDeclaration> every_flag{{.name = "x"}, {.name = "a.y"}};
    EXPECT_EQ(std::string(*systems::firstChannelCheckFailure(every_flag, catalogue.checks, values, "one call")),
              "one call");
    values.set("z", 1.0);
    EXPECT_EQ(text(values), "a y is not finite");
    values.set("a.y", 0.0);
    EXPECT_EQ(text(values), "holds");
    // A step over an entered empty list checks nothing; the inline gather gives the same text.
    values.set("x", kInf).setNames("rows", {});
    EXPECT_EQ(text(values), "x is not finite");
    EXPECT_EQ(*systems::firstCatalogueCheckFailure(catalogue, systems::gatherCheckStepFlags(catalogue), values),
              "x is not finite");
    values.set("x", 1.0);
    EXPECT_EQ(text(values), "holds");
}

// A finite-only step checks the finiteness of the channels it flags and
// nothing else, before a later step checks their other flags under its own
// text: the order of two texts over one set of values.
TEST(RecordCatalogueChecks, AFiniteOnlyStepChecksOnlyFinitenessAndAPresentValue)
{
    const RecordCatalogue catalogue{
        .subject = "test record",
        .channels = {{.name = "n", .nonnegative = true, .components = 2u},
                     {.name = "p", .positive = true},
                     {.name = "o", .presence = ChannelPresence::Optional}},
        .check_steps = {CheckStep{.flags = {"n", "p", "o"}, .failure = "not finite", .finite_only = true},
                        CheckStep{.flags = {"n", "p", "o"}, .failure = "signs"}},
    };
    const auto step_flags = systems::gatherCheckStepFlags(catalogue);
    ASSERT_EQ(step_flags.size(), 2u);
    for (const auto& flag : step_flags[0]) {
        EXPECT_FALSE(flag.nonnegative) << flag.name;
        EXPECT_FALSE(flag.positive) << flag.name;
        EXPECT_TRUE(flag.finite) << flag.name;
        EXPECT_EQ(flag.presence, ChannelPresence::Optional) << flag.name;
    }
    EXPECT_EQ(step_flags[0][0].components, 2u);
    EXPECT_EQ(step_flags[1][0], catalogue.channels[0]) << "a full step gathers the declaration as it is";
    const auto text = [&](const RecordValues& table) {
        const auto failure = systems::firstCatalogueCheckFailure(catalogue, step_flags, table);
        return failure.has_value() ? std::string(*failure) : std::string("holds");
    };
    RecordValues values;
    values.set("n", std::vector<Real>{1.0, 2.0}).set("p", 1.0).setAbsent("o");
    EXPECT_EQ(text(values), "holds");
    // A negative n and a zero p pass the finite-only step and fail the next.
    values.set("n", std::vector<Real>{-1.0, 2.0}).set("p", 0.0);
    EXPECT_EQ(text(values), "signs");
    // A non-finite value fails the finite-only step first, whatever its sign.
    values.set("o", kInf);
    EXPECT_EQ(text(values), "not finite");
    values.set("o", 1.0).set("n", std::vector<Real>{-1.0, kNaN});
    EXPECT_EQ(text(values), "not finite");
    // An absent Always value holds the finite-only step and fails the full one.
    values.set("n", std::vector<Real>{1.0, 2.0}).set("p", 1.0).setAbsent("p");
    EXPECT_EQ(text(values), "signs");
}

TEST(RecordCatalogueChecks, CatalogueAndCallDefectsAreRefusedBeforeAnyStep)
{
    auto no_steps = steppedCatalogue();
    no_steps.check_steps.clear();
    EXPECT_THROW((void)systems::gatherCheckStepFlags(no_steps), std::invalid_argument);
    auto unknown_flag = steppedCatalogue();
    unknown_flag.check_steps[1].flags = {"{}w"};
    EXPECT_THROW((void)systems::gatherCheckStepFlags(unknown_flag), std::invalid_argument);
    auto rows_left = steppedCatalogue();
    rows_left.check_steps[0].rows = 0u;
    EXPECT_THROW((void)systems::gatherCheckStepFlags(rows_left), std::invalid_argument);
    auto rows_missing = steppedCatalogue();
    rows_missing.check_steps[1].rows = 1u;
    EXPECT_THROW((void)systems::gatherCheckStepFlags(rows_missing), std::invalid_argument);

    const auto catalogue = steppedCatalogue();
    auto step_flags = systems::gatherCheckStepFlags(catalogue);
    RecordValues values;
    values.set("x", kNaN).set("z", 0.0);
    values.setNames("rows", {});
    // Flags of another shape: a step count, then a step's flag count.
    auto fewer_steps = step_flags;
    fewer_steps.pop_back();
    EXPECT_THROW((void)systems::firstCatalogueCheckFailure(catalogue, fewer_steps, values), std::invalid_argument);
    auto more_flags = step_flags;
    more_flags[0].push_back({.name = "z"});
    EXPECT_THROW((void)systems::firstCatalogueCheckFailure(catalogue, more_flags, values), std::invalid_argument);
    // A name list the table does not hold.
    RecordValues no_list;
    no_list.set("x", kNaN).set("z", 0.0);
    EXPECT_THROW((void)systems::firstCatalogueCheckFailure(catalogue, step_flags, no_list), std::invalid_argument);
    EXPECT_EQ(*systems::firstCatalogueCheckFailure(catalogue, step_flags, values), "x is not finite");
}

// The leading steps of a catalogue run alone: a later step's failure is not
// reached, a leading step's is; no count is every step; a count beyond the
// steps is a defect; only the name lists of the steps that run are needed.
TEST(RecordCatalogueChecks, TheLeadingStepsRunAloneOnATableOfTheirValues)
{
    const auto catalogue = steppedCatalogue();
    const auto step_flags = systems::gatherCheckStepFlags(catalogue);
    const auto text = [&](const RecordValues& table, std::optional<std::size_t> steps) {
        const auto failure = systems::firstCatalogueCheckFailure(catalogue, step_flags, table, steps);
        return failure.has_value() ? std::string(*failure) : std::string("holds");
    };
    // Step 0 holds and step 1 fails.
    RecordValues values;
    values.set("x", 1.0).set("z", 1.0).set("a.y", kNaN);
    values.setNames("rows", {"a."});
    EXPECT_EQ(text(values, 1u), "holds") << "accepting: the leading step alone";
    EXPECT_EQ(text(values, 0u), "holds") << "no step runs";
    EXPECT_EQ(text(values, 2u), "a y is not finite");
    EXPECT_EQ(text(values, std::nullopt), "a y is not finite") << "no count: every step";
    // A leading step that fails.
    values.set("z", 2.0);
    EXPECT_EQ(text(values, 1u), "z is not x") << "rejecting: the leading step's own row";
    // A table of the leading step's values alone: no name list.
    RecordValues leading;
    leading.set("x", 1.0).set("z", 1.0);
    EXPECT_EQ(text(leading, 1u), "holds");
    leading.set("x", kInf);
    EXPECT_EQ(text(leading, 1u), "x is not finite");
    EXPECT_THROW((void)text(leading, 2u), std::invalid_argument) << "a step that runs reads a list the table lacks";
    // A count beyond the catalogue's steps.
    try {
        (void)text(values, 3u);
        ADD_FAILURE() << "three steps of two run";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "Test record checks are run for 3 steps of 2.");
    }
}

// ---------------------------------------------------------------------------
// The summing and owner reductions of a readout, the words of a catalogue row
// and the row of reals of the positional-named conversion
// ---------------------------------------------------------------------------

using Reduction = systems::ChannelReadout::Reduction;
using systems::ChannelPresence;

ChannelReadout reduces(std::string channel, Reduction reduction, std::string failure = {},
                       std::string non_finite = {})
{
    return ChannelReadout{.record = "rows record",
                          .channel = std::move(channel),
                          .reduction = reduction,
                          .failure = std::move(failure),
                          .non_finite = std::move(non_finite)};
}

/// A source record of a value every row holds, two values a row may lack and
/// two values at most one row holds.
RecordCatalogue rowsRecord()
{
    return RecordCatalogue{
        .subject = "rows record",
        .channels = {{.name = "always"},
                     {.name = "maybe", .presence = ChannelPresence::Optional},
                     {.name = "also_maybe", .presence = ChannelPresence::Optional},
                     {.name = "owned", .presence = ChannelPresence::SingleOwner},
                     {.name = "also_owned", .presence = ChannelPresence::SingleOwner}},
    };
}

/// sum reads always, complete reads maybe, a reads owned, b reads also_owned.
RecordCatalogue reductionReader()
{
    return RecordCatalogue{
        .subject = "reduction reader",
        .channels = {{.name = "sum", .readout = reduces("always", Reduction::SumOverRows, "a row lacks always",
                                                        "sum is not finite")},
                     {.name = "complete", .readout = reduces("maybe", Reduction::SumIfComplete, {},
                                                             "complete is not finite")},
                     {.name = "a", .readout = reduces("owned", Reduction::OwnerValue, "a has two owners")},
                     {.name = "b", .readout = reduces("also_owned", Reduction::OwnerValue, "b has two owners")}},
    };
}

Row reduceRows(const RecordCatalogue& reader, std::vector<Row> rows)
{
    Row reader_row(reader.channels.size(), kUntouched);
    systems::readChannels(reader, rowsRecord(), rows, reader_row);
    return reader_row;
}

TEST(ChannelReadout, SumOverRowsAddsEveryRowFromPositiveZeroInRecordOrder)
{
    const auto none = reduceRows(reductionReader(), {});
    ASSERT_TRUE(none[0].has_value());
    EXPECT_TRUE(sameBits(*none[0], +0.0)) << "no rows: +0.0";
    const auto one = reduceRows(reductionReader(), {Row{2.5, 1.0, {}, {}, {}}});
    EXPECT_TRUE(sameBits(*one[0], 2.5));
    const auto negative_zero = reduceRows(reductionReader(), {Row{-0.0, 1.0, {}, {}, {}}});
    EXPECT_TRUE(sameBits(*negative_zero[0], +0.0)) << "a lone -0.0 row gives +0.0, as +0.0 + -0.0";
    const auto ordered = reduceRows(reductionReader(), {Row{1e16, 1.0, {}, {}, {}}, Row{1.0, 1.0, {}, {}, {}},
                                                        Row{-1e16, 1.0, {}, {}, {}}});
    EXPECT_TRUE(sameBits(*ordered[0], 0.0)) << "((0 + 1e16) + 1) + -1e16 is 0, not 1: rows in record order";
    EXPECT_EQ(refusal(reductionReader(), rowsRecord(),
                      {Row{1.0, 1.0, {}, {}, {}}, Row{std::nullopt, 1.0, {}, {}, {}}}),
              "a row lacks always");
    const RecordCatalogue unnamed{
        .subject = "reduction reader",
        .channels = {{.name = "sum", .readout = reduces("always", Reduction::SumOverRows, {}, "sum overflows")}}};
    EXPECT_EQ(refusal(unnamed, rowsRecord(), {Row{1.0, 1.0, {}, {}, {}}, Row{std::nullopt, 1.0, {}, {}, {}}}),
              "Reduction reader channel 'sum' sums 'always' over every row of 'rows record', and row 1 has none.");
}

TEST(ChannelReadout, SumIfCompleteIsAbsentWhenARowLacksTheValue)
{
    const auto complete = reduceRows(reductionReader(), {Row{0.0, 1.5, {}, {}, {}}, Row{0.0, 0.25, {}, {}, {}}});
    ASSERT_TRUE(complete[1].has_value());
    EXPECT_TRUE(sameBits(*complete[1], 1.75));
    const auto incomplete =
        reduceRows(reductionReader(), {Row{0.0, 1.5, {}, {}, {}}, Row{0.0, std::nullopt, {}, {}, {}}});
    EXPECT_FALSE(incomplete[1].has_value());
    const auto empty = reduceRows(reductionReader(), {});
    ASSERT_TRUE(empty[1].has_value());
    EXPECT_TRUE(sameBits(*empty[1], +0.0)) << "no rows: +0.0, complete";
}

TEST(ChannelReadout, OwnerValueCopiesTheOneOwnerAndRefusesASecond)
{
    const auto none = reduceRows(reductionReader(), {Row{0.0, 0.0, {}, {}, {}}, Row{0.0, 0.0, {}, {}, {}}});
    EXPECT_FALSE(none[2].has_value()) << "no owner: absent";
    const auto one = reduceRows(reductionReader(), {Row{0.0, 0.0, {}, {}, {}}, Row{0.0, 0.0, {}, -0.0, {}}});
    ASSERT_TRUE(one[2].has_value());
    EXPECT_TRUE(sameBits(*one[2], -0.0)) << "the owner's value is copied bit for bit";
    EXPECT_EQ(refusal(reductionReader(), rowsRecord(), {Row{0.0, 0.0, {}, 1.0, {}}, Row{0.0, 0.0, {}, 2.0, {}}}),
              "a has two owners");
    const RecordCatalogue unnamed{
        .subject = "reduction reader",
        .channels = {{.name = "a", .readout = reduces("owned", Reduction::OwnerValue)}}};
    EXPECT_EQ(refusal(unnamed, rowsRecord(),
                      {Row{0.0, 0.0, {}, 1.0, {}}, Row{0.0, 0.0, {}, {}, {}}, Row{0.0, 0.0, {}, 2.0, {}}}),
              "Reduction reader channel 'a' reads 'owned' of the one row of 'rows record' that holds it, and rows 0 "
              "and 2 hold it.");
}

TEST(ChannelReadout, TheEarliestRowDecidesThenTheReaderOrder)
{
    // a reads owned, declared before b, which reads also_owned.
    EXPECT_EQ(refusal(reductionReader(), rowsRecord(),
                      {Row{0.0, 0.0, {}, 1.0, 1.0}, Row{0.0, 0.0, {}, {}, 2.0}, Row{0.0, 0.0, {}, 3.0, {}}}),
              "b has two owners")
        << "b's duplicate is in row 1, a's in row 2";
    EXPECT_EQ(refusal(reductionReader(), rowsRecord(),
                      {Row{0.0, 0.0, {}, 1.0, 1.0}, Row{0.0, 0.0, {}, 2.0, {}}, Row{0.0, 0.0, {}, {}, 3.0}}),
              "a has two owners")
        << "a's duplicate is in row 1, b's in row 2";
    EXPECT_EQ(refusal(reductionReader(), rowsRecord(), {Row{0.0, 0.0, {}, 1.0, 1.0}, Row{0.0, 0.0, {}, 2.0, 2.0}}),
              "a has two owners")
        << "both in row 1: the reader's declared order";
}

TEST(ChannelReadout, ASumThatIsNotFiniteThrowsAfterTheRowsCompleteOrNot)
{
    const auto overflow = [](std::vector<Row> rows) -> std::string {
        Row reader_row(4u, kUntouched);
        try {
            systems::readChannels(reductionReader(), rowsRecord(), rows, reader_row);
        } catch (const std::overflow_error& error) {
            EXPECT_EQ(reader_row, Row(4u, kUntouched)) << "nothing is written";
            return error.what();
        }
        return "read";
    };
    EXPECT_EQ(overflow({Row{0.0, 1e308, {}, {}, {}}, Row{0.0, std::nullopt, {}, {}, {}},
                        Row{0.0, 1e308, {}, {}, {}}}),
              "complete is not finite")
        << "an incomplete sum that overflows throws; it is not absent";
    EXPECT_EQ(overflow({Row{1e308, 0.0, {}, {}, {}}, Row{1e308, 0.0, {}, {}, {}}}), "sum is not finite");
    EXPECT_EQ(refusal(reductionReader(), rowsRecord(), {Row{1e308, 0.0, {}, 1.0, {}}, Row{1e308, 0.0, {}, 2.0, {}}}),
              "a has two owners")
        << "a second owner throws in the row loop, before the sums";
}

TEST(ChannelReadout, AReductionMustTakeItsSourcePresenceAndASumItsText)
{
    const auto reader = [](ChannelReadout readout) {
        return RecordCatalogue{.subject = "reduction reader", .channels = {{.name = "x", .readout = readout}}};
    };
    const std::vector<std::vector<Row>> row_sets{{}, {Row{0.0, 0.0, {}, {}, {}}}};
    for (const auto& rows : row_sets) {
        EXPECT_EQ(refusal(reader(reduces("maybe", Reduction::SumOverRows, {}, "x")), rowsRecord(), rows),
                  "Reduction reader channel 'x' reads 'maybe' of 'rows record' by a reduction its presence does "
                  "not take.");
        EXPECT_EQ(refusal(reader(reduces("always", Reduction::SumIfComplete, {}, "x")), rowsRecord(), rows),
                  "Reduction reader channel 'x' reads 'always' of 'rows record' by a reduction its presence does "
                  "not take.");
        EXPECT_EQ(refusal(reader(reduces("maybe", Reduction::OwnerValue)), rowsRecord(), rows),
                  "Reduction reader channel 'x' reads 'maybe' of 'rows record' by a reduction its presence does "
                  "not take.");
        EXPECT_EQ(refusal(reader(reduces("always", Reduction::SumOverRows)), rowsRecord(), rows),
                  "Reduction reader channel 'x' reads 'always' of 'rows record' by a sum without its non-finite "
                  "text.");
        EXPECT_EQ(refusal(reader(reduces("owned", Reduction::OwnerValue, {}, "x")), rowsRecord(), rows),
                  "Reduction reader channel 'x' reads 'owned' of 'rows record' with a non-finite text, which only "
                  "a sum takes.");
        EXPECT_EQ(refusal(reader(reduces("owned", Reduction::Single, {}, "x")), rowsRecord(), rows),
                  "Reduction reader channel 'x' reads 'owned' of 'rows record' with a non-finite text, which only "
                  "a sum takes.");
    }
}

TEST(ChannelModel, TheFlagsOfAnAbsentSingleOwnerValueHold)
{
    const std::vector<ChannelDeclaration> channels{
        {.name = "owned", .nonnegative = true, .presence = ChannelPresence::SingleOwner},
        {.name = "always", .nonnegative = true}};
    RecordValues values;
    values.setAbsent("owned").set("always", 1.0);
    EXPECT_FALSE(systems::firstChannelCheckFailure(channels, {}, values, "flags").has_value());
    values.set("owned", -1.0);
    EXPECT_EQ(systems::firstChannelCheckFailure(channels, {}, values, "flags"), std::optional<std::string_view>("flags"));
    values.set("owned", 1.0).setAbsent("always");
    EXPECT_EQ(systems::firstChannelCheckFailure(channels, {}, values, "flags"), std::optional<std::string_view>("flags"));
}

/// Four channels that are always present and four that may be absent, as an
/// interface row of a maintenance ledger declares them.
RecordCatalogue wordsCatalogue(svmp::FE::OptionalWordForm form)
{
    return RecordCatalogue{
        .subject = "words record",
        .channels = {{.name = "a"},
                     {.name = "b"},
                     {.name = "c"},
                     {.name = "d"},
                     {.name = "e", .presence = ChannelPresence::SingleOwner},
                     {.name = "f", .presence = ChannelPresence::Optional},
                     {.name = "g", .presence = ChannelPresence::Optional},
                     {.name = "h", .presence = ChannelPresence::SingleOwner}},
        .optional_words = form,
    };
}

TEST(RecordCatalogueRows, RowWordsAreTheHandWrittenFixedAndVariableSequences)
{
    using svmp::FE::CanonicalWords;
    using svmp::FE::OptionalWordForm;
    const Row row{-0.0, 1.0, std::numeric_limits<double>::max(), std::numeric_limits<double>::denorm_min(),
                  std::nullopt, -0.0, 2.5, std::nullopt};
    // The fixed sequence, written as the encoders of the maintenance ledger
    // write it: each real, then for each optional a presence word and the
    // value or zero.
    CanonicalWords fixed;
    for (std::size_t j = 0; j < 4u; ++j) {
        svmp::FE::appendCanonicalReal(fixed, *row[j]);
    }
    for (std::size_t j = 4u; j < row.size(); ++j) {
        svmp::FE::appendCanonicalFixedOptional(fixed, row[j], 0.0);
    }
    CanonicalWords words{77u};
    systems::appendCatalogueRowWords(words, wordsCatalogue(OptionalWordForm::Fixed), row);
    ASSERT_EQ(words.size(), fixed.size() + 1u);
    EXPECT_EQ(words.front(), 77u) << "the words are appended";
    EXPECT_TRUE(std::equal(fixed.begin(), fixed.end(), words.begin() + 1));

    CanonicalWords variable;
    for (std::size_t j = 0; j < 4u; ++j) {
        svmp::FE::appendCanonicalReal(variable, *row[j]);
    }
    for (std::size_t j = 4u; j < row.size(); ++j) {
        svmp::FE::appendCanonicalBool(variable, row[j].has_value());
        if (row[j].has_value()) {
            svmp::FE::appendCanonicalReal(variable, *row[j]);
        }
    }
    CanonicalWords variable_words;
    systems::appendCatalogueRowWords(variable_words, wordsCatalogue(OptionalWordForm::Variable), row);
    EXPECT_EQ(variable_words, variable);
    EXPECT_EQ(variable_words.size(), 4u + 4u + 2u);

    // Producer and declaration defects.
    EXPECT_THROW(systems::appendCatalogueRowWords(words, wordsCatalogue(OptionalWordForm::Fixed), Row(7u, 1.0)),
                 std::logic_error);
    auto absent_always = row;
    absent_always[1].reset();
    try {
        systems::appendCatalogueRowWords(words, wordsCatalogue(OptionalWordForm::Fixed), absent_always);
        ADD_FAILURE() << "an absent value of an Always channel is written";
    } catch (const std::logic_error& error) {
        EXPECT_STREQ(error.what(), "The channel value 'b' is absent, and its channel is always present.");
    }
    auto vector_channel = wordsCatalogue(OptionalWordForm::Fixed);
    vector_channel.channels[2].components = 3u;
    EXPECT_THROW(systems::appendCatalogueRowWords(words, vector_channel, row), std::invalid_argument);
}

// A row of record values: each value's kind, then its contents; a real array
// of its channel's components; the presence words of a row of reals, an
// absent Fixed value written as a zero of its channel's components.
TEST(RecordCatalogueRows, RecordValueRowWordsAreEachKindThenItsContents)
{
    using svmp::FE::CanonicalWords;
    using svmp::FE::OptionalWordForm;
    namespace fe = svmp::FE;
    constexpr std::uint64_t kUnsigned = 3u;   // RecordValue's index of std::uint64_t
    constexpr std::uint64_t kReal = 4u;       // of Real
    constexpr std::uint64_t kArray = 6u;      // of std::vector<Real>
    ASSERT_EQ(RecordValue(std::uint64_t{1}).index(), kUnsigned);
    ASSERT_EQ(RecordValue(Real{1.0}).index(), kReal);
    ASSERT_EQ(RecordValue(std::vector<Real>{}).index(), kArray);
    // The table row and the instance row of rowCatalogue.
    const auto catalogue = rowCatalogue();
    const std::vector<RecordValue> table{RecordValue(0.25), RecordValue(std::uint64_t{1000000}),
                                         RecordValue(std::uint64_t{10040642133661320134u})};
    const std::vector<RecordValue> instance{RecordValue(-0.0), RecordValue(std::vector<Real>{1.0, -2.0, 3.0})};
    CanonicalWords expected{77u};
    fe::appendCanonicalWord(expected, kReal);
    fe::appendCanonicalReal(expected, 0.25);
    fe::appendCanonicalWord(expected, kUnsigned);
    fe::appendCanonicalWord(expected, 1000000u);
    fe::appendCanonicalWord(expected, kUnsigned);
    fe::appendCanonicalWord(expected, 10040642133661320134u);
    fe::appendCanonicalWord(expected, kReal);
    fe::appendCanonicalReal(expected, -0.0);
    fe::appendCanonicalWord(expected, kArray);
    fe::appendCanonicalWord(expected, 3u);
    for (const Real x : {1.0, -2.0, 3.0}) {
        fe::appendCanonicalReal(expected, x);
    }
    CanonicalWords words{77u};
    systems::appendCatalogueRowWords(words, catalogue, table);
    systems::appendCatalogueRowWords(words, catalogue, instance, true);
    EXPECT_EQ(words, expected);

    // Optional array channels: a presence word, then the value (Variable) or
    // the value or zeros (Fixed).
    RecordCatalogue optional{
        .subject = "optional record",
        .channels = {{.name = "v", .components = 2u, .presence = ChannelPresence::Optional},
                     {.name = "s", .presence = ChannelPresence::SingleOwner}},
    };
    const std::vector<RecordValue> absent{RecordValue{}, RecordValue{}};
    const std::vector<RecordValue> present{RecordValue(std::vector<Real>{0.5, 1.5}), RecordValue(-1.0)};
    CanonicalWords variable;
    systems::appendCatalogueRowWords(variable, optional, absent);
    systems::appendCatalogueRowWords(variable, optional, present);
    CanonicalWords variable_expected;
    fe::appendCanonicalBool(variable_expected, false);
    fe::appendCanonicalBool(variable_expected, false);
    fe::appendCanonicalBool(variable_expected, true);
    fe::appendCanonicalWord(variable_expected, kArray);
    fe::appendCanonicalWord(variable_expected, 2u);
    fe::appendCanonicalReal(variable_expected, 0.5);
    fe::appendCanonicalReal(variable_expected, 1.5);
    fe::appendCanonicalBool(variable_expected, true);
    fe::appendCanonicalWord(variable_expected, kReal);
    fe::appendCanonicalReal(variable_expected, -1.0);
    EXPECT_EQ(variable, variable_expected);
    optional.optional_words = OptionalWordForm::Fixed;
    CanonicalWords fixed;
    systems::appendCatalogueRowWords(fixed, optional, absent);
    CanonicalWords fixed_expected;
    fe::appendCanonicalBool(fixed_expected, false);
    fe::appendCanonicalWord(fixed_expected, kArray);
    fe::appendCanonicalWord(fixed_expected, 2u);
    fe::appendCanonicalReal(fixed_expected, 0.0);
    fe::appendCanonicalReal(fixed_expected, 0.0);
    fe::appendCanonicalBool(fixed_expected, false);
    fe::appendCanonicalWord(fixed_expected, kReal);
    fe::appendCanonicalReal(fixed_expected, 0.0);
    EXPECT_EQ(fixed, fixed_expected);

    // Producer defects: an array of another length, a real in an array
    // channel, an absent Always value, a row of another size.
    const auto refusal = [&](const std::vector<RecordValue>& row, bool instance_row) {
        try {
            CanonicalWords out;
            systems::appendCatalogueRowWords(out, catalogue, row, instance_row);
        } catch (const std::logic_error& error) {
            return std::string(error.what());
        }
        return std::string("written");
    };
    EXPECT_EQ(refusal({RecordValue(1.0), RecordValue(std::vector<Real>{1.0, 2.0})}, true),
              "The channel value '{}mean' holds 2 components where its channel declares 3.");
    EXPECT_EQ(refusal({RecordValue(1.0), RecordValue(1.0)}, true),
              "The channel value '{}mean' holds 1 components where its channel declares 3.");
    EXPECT_EQ(refusal({RecordValue(std::vector<Real>{1.0, 2.0}), RecordValue(std::vector<Real>{1.0, 2.0, 3.0})},
                      true),
              "The channel value '{}area' holds 2 components where its channel declares 1.");
    EXPECT_EQ(refusal({RecordValue(0.25), RecordValue{}, RecordValue(std::uint64_t{1})}, false),
              "The channel value 'count' is absent, and its channel is always present.");
    EXPECT_EQ(refusal(table, true), "A row of test record holds 3 entries for 2 channels.");
}

TEST(RecordCatalogueRows, ARowOfRealsRoundTripsByNameAndRefusesOtherTypes)
{
    const RecordCatalogue catalogue{
        .subject = "reals record",
        .channels = {{.name = "measure"}, {.name = "energy", .presence = ChannelPresence::Optional},
                     {.name = "owner_energy", .presence = ChannelPresence::SingleOwner}, {.name = "power"}},
    };
    const Row row{0.75, std::nullopt, -0.0, 1e-300};
    RecordValues values;
    systems::setRowValues(values, catalogue, row, "before.");
    EXPECT_TRUE(std::holds_alternative<std::monostate>(*values.find("before.energy")))
        << "an absent entry is entered as the absent value";
    EXPECT_TRUE(std::signbit(std::get<Real>(*values.find("before.owner_energy"))));
    const auto read = systems::rowFromValues<std::optional<Real>>(catalogue, values, "before.");
    ASSERT_EQ(read.size(), 4u);
    EXPECT_TRUE(sameBits(*read[0], 0.75));
    EXPECT_FALSE(read[1].has_value()) << "the absent value is read as std::nullopt";
    EXPECT_TRUE(sameBits(*read[2], -0.0));
    EXPECT_TRUE(sameBits(*read[3], 1e-300));

    // A count and a text are not reals.
    for (const auto& [value, name] : {std::pair{RecordValue(std::uint64_t{3}), "count"},
                                      std::pair{RecordValue(std::string("text")), "text"}}) {
        RecordValues other = values;
        other.set("before.measure", value);
        try {
            (void)systems::rowFromValues<std::optional<Real>>(catalogue, other, "before.");
            ADD_FAILURE() << "a " << name << " is read as a real";
        } catch (const std::logic_error& error) {
            EXPECT_STREQ(error.what(), "The channel value 'before.measure' is read as a real and holds another type.")
                << name;
        }
    }
    // A row of another size is a producer defect with the conversion's text.
    try {
        systems::setRowValues(values, catalogue, Row{1.0, 2.0});
        ADD_FAILURE() << "a short row is entered";
    } catch (const std::logic_error& error) {
        EXPECT_STREQ(error.what(), "A row of reals record holds 2 entries for 4 channels.");
    }
}

// ---------------------------------------------------------------------------
// A readout's kept rows (ChannelReadout::rows_with)
// ---------------------------------------------------------------------------

/// owner_rate reads maybe in the rows that hold owned; present_sum sums also_maybe in the rows that hold it; owned_sum
/// sums always in the rows that hold owned.
RecordCatalogue keptRowsReader()
{
    auto owner_rate = reduces("maybe", Reduction::OwnerValue, "two owner rows");
    owner_rate.rows_with = "owned";
    auto present_sum = reduces("also_maybe", Reduction::SumIfComplete, {}, "present sum is not finite");
    present_sum.rows_with = "also_maybe";
    auto owned_sum = reduces("always", Reduction::SumOverRows, "an owner row lacks always", "owned sum is not finite");
    owned_sum.rows_with = "owned";
    return RecordCatalogue{.subject = "kept rows reader",
                           .channels = {{.name = "owner_rate", .readout = owner_rate},
                                        {.name = "present_sum", .readout = present_sum},
                                        {.name = "owned_sum", .readout = owned_sum}}};
}

TEST(ChannelReadout, RowsWithReadsOnlyTheRowsThatHoldItsChannel)
{
    // Row 1 alone holds owned: its maybe is the owner value though rows 0 and 2 hold maybe too; also_maybe is the sum
    // of the rows that hold it, complete though row 1 lacks it; always is summed over the owner row only.
    const auto read = reduceRows(keptRowsReader(), {Row{1.0, 7.0, 0.5, {}, {}}, Row{2.0, 3.0, {}, 4.0, {}},
                                                    Row{4.0, 9.0, 0.25, {}, {}}});
    ASSERT_TRUE(read[0].has_value());
    EXPECT_TRUE(sameBits(*read[0], 3.0));
    ASSERT_TRUE(read[1].has_value());
    EXPECT_TRUE(sameBits(*read[1], 0.5 + 0.25));
    ASSERT_TRUE(read[2].has_value());
    EXPECT_TRUE(sameBits(*read[2], 2.0));
    // No kept row: the owner value is absent and each sum is +0.0, complete.
    const auto none = reduceRows(keptRowsReader(), {Row{1.0, 7.0, {}, {}, {}}});
    EXPECT_FALSE(none[0].has_value());
    ASSERT_TRUE(none[1].has_value());
    EXPECT_TRUE(sameBits(*none[1], +0.0));
    ASSERT_TRUE(none[2].has_value());
    EXPECT_TRUE(sameBits(*none[2], +0.0));
    // A second kept row with the value is refused with the readout's text; a kept row without a value every kept row
    // must hold, with its own.
    EXPECT_EQ(refusal(keptRowsReader(), rowsRecord(), {Row{1.0, 7.0, {}, 4.0, {}}, Row{1.0, 3.0, {}, 5.0, {}}}),
              "two owner rows");
    EXPECT_EQ(refusal(keptRowsReader(), rowsRecord(), {Row{std::nullopt, {}, {}, 4.0, {}}}),
              "an owner row lacks always");
}

TEST(ChannelReadout, RowsWithIsRefusedOnASingleReadoutOrAnUndeclaredChannel)
{
    auto owner_of_optional = reduces("maybe", Reduction::OwnerValue);
    owner_of_optional.rows_with = "also_maybe";
    EXPECT_EQ(refusal(RecordCatalogue{.subject = "kept rows reader", .channels = {{.name = "x", .readout = owner_of_optional}}},
                      rowsRecord(), {}),
              "Kept rows reader channel 'x' reads 'maybe' of 'rows record' by a reduction its presence does not take.")
        << "an owner value of a channel that is not SingleOwner keeps the rows of a SingleOwner channel";
    auto undeclared = reduces("maybe", Reduction::SumIfComplete, {}, "nf");
    undeclared.rows_with = "absent";
    EXPECT_EQ(refusal(RecordCatalogue{.subject = "kept rows reader", .channels = {{.name = "x", .readout = undeclared}}},
                      rowsRecord(), {}),
              "Kept rows reader channel 'x' reads 'maybe' in the rows that hold 'absent', which 'rows record' does not "
              "declare.");
    auto single = reduces("maybe", Reduction::Single);
    single.rows_with = "owned";
    EXPECT_EQ(refusal(RecordCatalogue{.subject = "kept rows reader", .channels = {{.name = "x", .readout = single}}},
                      rowsRecord(), {Row{1.0, 1.0, {}, 1.0, {}}}),
              "Kept rows reader channel 'x' reads 'maybe' of the one row of 'rows record' and names the rows it keeps.");
}

// ---------------------------------------------------------------------------
// A balance between two accepted endpoints (EnergyBalanceCandidateBuilder::endpointBalance)
// ---------------------------------------------------------------------------

using systems::DeclaredChannelSource;
using systems::EndpointBalanceFacts;
using systems::EndpointBalanceRequirements;
using systems::EndpointRecordRead;
using systems::EnergyBalanceEndpoint;

DeclaredChannelSource declaredSource(std::string owner, std::string fact = {}, std::string otherwise = {})
{
    return DeclaredChannelSource{
        .source = {.applicability = EnergyChannelApplicability::Produced, .owner = std::move(owner)},
        .fact = std::move(fact),
        .source_otherwise = {.applicability = EnergyChannelApplicability::NotApplicable, .owner = std::move(otherwise)}};
}

DeclaredChannelSource inapplicableSource(std::string owner)
{
    return DeclaredChannelSource{
        .source = {.applicability = EnergyChannelApplicability::NotApplicable, .owner = std::move(owner)}};
}

/// readCatalogue() with declared sources (viscous keyed by the fact "keyed", aggregation by "aggregated"), body and
/// stabilization read from the residual record, and traction and aggregation without readouts.
EnergyBalanceCatalogue sourcedCatalogue()
{
    const auto endpoint = [](std::string channel) { return readsFrom("endpoint record", std::move(channel)); };
    const auto work = [](std::string channel) { return readsFrom("work record", std::move(channel)); };
    const auto residual = [](std::string channel) { return readsFrom("residual record", std::move(channel)); };
    return EnergyBalanceCatalogue(
        "test energy",
        {{
            {{.name = "kinetic", .nonnegative = true, .readout = endpoint("k"), .source = declaredSource("o.k")},
             {.name = "potential", .readout = endpoint("p"), .source = declaredSource("o.p")},
             {.name = "reserve", .source = inapplicableSource("o.reserve")}},
            {{.name = "viscous", .readout = endpoint("rate"), .source = declaredSource("o.rate", "keyed", "o.none")}},
            {{.name = "body", .readout = residual("body")},
             {.name = "pressure",
              .identity = stepWork("pressure_power"),
              .readout = endpoint("pressure_power"),
              .source = declaredSource("o.pressure")},
             {.name = "traction"}},
            {{.name = "transport",
              .identity = storedTransport({"kinetic", "potential"}, "transport_power"),
              .readout = endpoint("transport_power"),
              .source = declaredSource("o.transport")},
             {.name = "domain",
              .identity = domainTransport("kinetic", "kinetic_on_endpoint_domain"),
              .readout = work("kinetic_on_endpoint_domain"),
              .source = declaredSource("o.domain")},
             {.name = "stabilization", .readout = residual("stabilization")},
             {.name = "aggregation", .source = declaredSource("o.neutral", "aggregated", "o.projection")}},
        }});
}

RecordCatalogue residualRecord()
{
    return RecordCatalogue{.subject = "residual record", .channels = {{.name = "body"}, {.name = "stabilization"}}};
}

EndpointBalanceRequirements balanceRequirements()
{
    return EndpointBalanceRequirements{
        .labels = {.transaction = "transaction", .attempt = "attempt", .preceding_history = "preceding",
                   .consecutive_steps = "steps", .positive_step = "positive", .consecutive_times = "times",
                   .nonzero_revisions = "revisions", .residual_stage = "stage", .common_endpoint = "common",
                   .fixed_topology = "topology", .extension_map = "extension", .pruning = "pruning",
                   .numerical_maintenance = "maintenance", .rootless_aggregation = "rootless",
                   .aggregation_neutrality = "neutrality", .coverage_owner = "coverage", .residual_count = "count",
                   .residual_work_suffix = "_work", .residual_owner_prefix = "owner_"},
        .after_channels = {{.record = "endpoint record", .channel = "rate", .label = "rate_available"},
                           {.record = "work record", .channel = "kinetic_on_endpoint_domain",
                            .label = "work_available"}},
        .inapplicable_coverage = {{"traction", "traction_inapplicable"}},
        .coverage_facts = {{"closed", "closed_holds"}},
        .aggregation_fact = "aggregated",
    };
}

/// The inputs of one balance, every requirement holding: steps 4 and 5 at times 1 and 1.25.
struct BalanceInputs {
    EndpointBalanceFacts facts{
        .transaction_id = 71u, .attempt = 1u, .preceding_history_complete = true,
        .residual_work_state_revision = 502u,
        .residual_work_level = {.state_time = 1.25,
                                .stage_fraction = 1.0,
                                .capabilities = ts::test::issuedRow(ts::SchemeKind::BackwardEuler).capabilities},
        .evaluation_samples = {{.state_time = 1.25, .stage_fraction = 1.0, .weight = 1.0}},
        .numerical_maintenance_absent = true, .aggregation_neutral = true, .aggregation_rootless = false};
    EnergyBalanceEndpoint before{.accepted_step = 4u, .accepted_time = 1.0, .dt = 0.25,
                                 .pre_maintenance_endpoint_state_revision = 501u, .state_revision = 501u,
                                 .snapshot_set_revision = 601u, .mesh_topology_set_revision = 701u,
                                 .cut_topology_set_revision = 801u};
    EnergyBalanceEndpoint after{.accepted_step = 5u, .accepted_time = 1.25, .dt = 0.25,
                                .pre_maintenance_endpoint_state_revision = 502u, .state_revision = 502u,
                                .snapshot_set_revision = 602u, .mesh_topology_set_revision = 701u,
                                .cut_topology_set_revision = 801u};
    std::vector<Row> before_rows{Row{2.0, 3.0, 99.0, 98.0, 97.0}};
    std::vector<Row> after_rows{Row{2.5, 3.5, 0.5, 0.3, 1.7}};
    std::vector<Row> work_rows{Row{0.125, 2.25, 55.0}};
    std::vector<Row> residual_rows{Row{0.125, -0.0625}};
    std::vector<systems::ResidualWorkDeclaration> declarations{
        {.channel = "body", .source = {.applicability = EnergyChannelApplicability::Produced, .owner = "r.body"}},
        {.channel = "stabilization",
         .source = {.applicability = EnergyChannelApplicability::Unspecified, .owner = "r.stabilization"}}};
    std::optional<systems::ExternalWorkCoverage> coverage{systems::ExternalWorkCoverage{
        .channels = {{"traction", EnergyChannelApplicability::NotApplicable}},
        .facts = {{"closed", true}},
        .owner = "boundary"}};
    RecordValues facts_table = RecordValues{}.set("keyed", true).set("aggregated", true);

    std::optional<systems::EnergyBalanceCandidate> build(EnergyBalanceCandidateBuilder& builder) const
    {
        const auto endpoint = endpointRecord();
        const auto work = workRecord();
        const auto residual = residualRecord();
        const std::array<EndpointRecordRead, 5> reads{{
            {EnergyBalanceRecordState::Before, &endpoint, before_rows},
            {EnergyBalanceRecordState::PhysicalEndpoint, &endpoint, after_rows},
            {EnergyBalanceRecordState::After, &endpoint, after_rows},
            {EnergyBalanceRecordState::PhysicalEndpoint, &work, work_rows},
            {EnergyBalanceRecordState::PhysicalEndpoint, &residual, residual_rows},
        }};
        return builder.endpointBalance(balanceRequirements(), facts, before, after, reads, residual, declarations,
                                       coverage, facts_table);
    }
    std::vector<std::string> missing() const
    {
        const auto declared = sourcedCatalogue();
        EnergyBalanceCandidateBuilder builder(declared);
        const auto built = build(builder);
        EXPECT_EQ(built.has_value(), builder.complete());
        return builder.missingRequirements();
    }
};

std::vector<std::string> sourceWords(const systems::EnergyBalanceCandidate& candidate)
{
    std::vector<std::string> words;
    for (const auto& kind : candidate.sources) {
        for (const auto& source : kind) {
            words.push_back(std::string(systems::energyChannelApplicabilityName(source.applicability)) + " " +
                            source.owner);
        }
    }
    return words;
}

TEST(EnergyBalanceCandidateBuilder, EndpointBalanceReadsTheRecordsAndGivesEachChannelOneSource)
{
    const BalanceInputs inputs;
    const auto declared = sourcedCatalogue();
    EnergyBalanceCandidateBuilder builder(declared);
    const auto built = inputs.build(builder);
    ASSERT_TRUE(built.has_value());
    EXPECT_TRUE(builder.missingRequirements().empty());
    EXPECT_EQ(sourceWords(*built),
              (std::vector<std::string>{"produced o.k", "produced o.p", "not_applicable o.reserve", "produced o.rate",
                                        "produced r.body", "produced o.pressure", "not_applicable boundary.traction",
                                        "produced o.transport", "produced o.domain",
                                        "not_applicable r.stabilization", "produced o.neutral"}));
    const auto& values = built->values;
    EXPECT_EQ(values.stored_before, (std::vector<double>{2.0, 3.0, 0.0}));
    EXPECT_EQ(values.stored_physical_endpoint, (std::vector<double>{2.5, 3.5, 0.0}));
    EXPECT_EQ(values.dissipation_rate, (std::vector<double>{0.5}));
    ASSERT_EQ(values.external_work.size(), 3u);
    EXPECT_TRUE(sameBits(values.external_work[0], 0.125));
    EXPECT_TRUE(std::isnan(values.external_work[1]));
    EXPECT_TRUE(sameBits(values.external_work[2], 0.0));
    ASSERT_EQ(values.numerical_work.size(), 4u);
    EXPECT_TRUE(std::isnan(values.numerical_work[0]));
    EXPECT_TRUE(std::isnan(values.numerical_work[1]));
    EXPECT_TRUE(sameBits(values.numerical_work[2], -0.0625));
    EXPECT_TRUE(sameBits(values.numerical_work[3], 0.0));
    const auto& metadata = built->metadata;
    EXPECT_EQ(metadata.transaction_id, 71u);
    EXPECT_EQ(metadata.step, 5u);
    EXPECT_EQ(metadata.attempt, 1u);
    EXPECT_TRUE(sameBits(metadata.time_before, 1.0));
    EXPECT_TRUE(sameBits(metadata.time_after, 1.25));
    EXPECT_TRUE(sameBits(metadata.physical_evaluation_time, 1.25));
    EXPECT_TRUE(sameBits(metadata.physical_evaluation_stage_fraction, 1.0));
    EXPECT_EQ(metadata.stage_capabilities, inputs.facts.residual_work_level.capabilities);
    EXPECT_EQ(metadata.algebraic_state_revision_before, 501u);
    EXPECT_EQ(metadata.physical_endpoint_algebraic_state_revision, 502u);
    EXPECT_EQ(metadata.snapshot_set_revision_before, 601u);
    EXPECT_EQ(metadata.snapshot_set_revision_after, 602u);
    EXPECT_EQ(metadata.cut_topology_set_revision_after, 801u);
    EXPECT_FALSE(metadata.extension_map_revision_after.has_value());

    // The keyed sources follow their facts.
    BalanceInputs off;
    off.facts_table.set("keyed", false).set("aggregated", false);
    EnergyBalanceCandidateBuilder off_builder(declared);
    const auto off_built = off.build(off_builder);
    ASSERT_TRUE(off_built.has_value());
    const auto words = sourceWords(*off_built);
    EXPECT_EQ(words[3], "not_applicable o.none");
    EXPECT_EQ(words.back(), "not_applicable o.projection");
}

// The endpoint balance's metadata takes the physical evaluation from the level
// of the residual work and the samples its participant states: the level's
// state time, stage fraction and record name, and the facts' evaluation
// samples, element by element.
TEST(EnergyBalanceCandidateBuilder, EndpointBalanceCarriesTheLevelAndSamplesOfTheResidualWork)
{
    BalanceInputs inputs;
    inputs.facts.residual_work_level.state_time = std::nextafter(1.25, 0.0);
    inputs.facts.residual_work_level.scheme_name = "a record name";
    inputs.facts.evaluation_samples = {{.state_time = 1.0, .stage_fraction = 0.0, .weight = 0.5},
                                       {.state_time = 1.25, .stage_fraction = 1.0, .weight = 0.5}};
    const auto declared = sourcedCatalogue();
    EnergyBalanceCandidateBuilder builder(declared);
    const auto built = inputs.build(builder);
    ASSERT_TRUE(built.has_value());
    const auto& metadata = built->metadata;
    EXPECT_TRUE(sameBits(metadata.physical_evaluation_time, std::nextafter(1.25, 0.0)));
    EXPECT_TRUE(sameBits(metadata.physical_evaluation_stage_fraction, 1.0));
    EXPECT_EQ(metadata.level_record_name, "a record name");
    EXPECT_EQ(metadata.evaluation_samples, inputs.facts.evaluation_samples);
}

TEST(EnergyBalanceCandidateBuilder, EndpointBalanceReportsEachMissingRequirementAlone)
{
    EXPECT_TRUE(BalanceInputs{}.missing().empty());
    std::vector<std::pair<std::string, std::function<void(BalanceInputs&)>>> cases{
        {"transaction", [](BalanceInputs& in) { in.facts.transaction_id = 0u; }},
        {"attempt", [](BalanceInputs& in) { in.facts.attempt = 0u; }},
        {"preceding", [](BalanceInputs& in) { in.facts.preceding_history_complete = false; }},
        {"steps", [](BalanceInputs& in) { in.after.accepted_step = 6u; }},
        {"positive", [](BalanceInputs& in) {
             in.after.dt = -0.25;
             in.before.accepted_time = 1.5;
         }},
        {"times", [](BalanceInputs& in) { in.before.accepted_time = 1.0 + 1e-12; }},
        {"revisions", [](BalanceInputs& in) { in.before.state_revision = 0u; }},
        {"common", [](BalanceInputs& in) { in.after.pre_maintenance_endpoint_state_revision = 503u; }},
        {"topology", [](BalanceInputs& in) { in.after.cut_topology_set_revision = 802u; }},
        {"extension", [](BalanceInputs& in) { in.before.extension_map_revision = 9u; }},
        {"pruning", [](BalanceInputs& in) { in.after.pruning_occurred = true; }},
        {"maintenance", [](BalanceInputs& in) { in.facts.numerical_maintenance_absent = false; }},
        {"rootless", [](BalanceInputs& in) { in.facts.aggregation_rootless = true; }},
        {"neutrality", [](BalanceInputs& in) { in.facts.aggregation_neutral = false; }},
        {"rate_available", [](BalanceInputs& in) { in.after_rows.front()[2].reset(); }},
        {"work_available", [](BalanceInputs& in) { in.work_rows.front()[1].reset(); }},
        {"coverage", [](BalanceInputs& in) { in.coverage.reset(); }},
        {"traction_inapplicable",
         [](BalanceInputs& in) { in.coverage->channels.front().second = EnergyChannelApplicability::Produced; }},
        {"closed_holds", [](BalanceInputs& in) { in.coverage->facts.clear(); }},
        {"body_work", [](BalanceInputs& in) {
             in.residual_rows.front()[0] = std::numeric_limits<double>::infinity();
         }},
        {"stabilization_work", [](BalanceInputs& in) { in.residual_rows.front()[1].reset(); }},
    };
    for (const auto& [label, change] : cases) {
        BalanceInputs inputs;
        change(inputs);
        EXPECT_EQ(inputs.missing(), std::vector<std::string>{label}) << label;
    }
    // One declaration fewer than the record's channels: the count and the channel without one.
    BalanceInputs undeclared;
    undeclared.declarations.pop_back();
    EXPECT_EQ(undeclared.missing(), (std::vector<std::string>{"count", "owner_stabilization"}));
    // The neutrality rule keys on the aggregation fact: off, a projection that is not neutral is no requirement.
    BalanceInputs off;
    off.facts.aggregation_neutral = false;
    off.facts_table.set("aggregated", false);
    EXPECT_TRUE(off.missing().empty());
}

TEST(EnergyBalanceCandidateBuilder, EndpointBalanceRefusesAMissingFactBeforeAnyRuleAndAChannelWithoutASource)
{
    const auto declared = sourcedCatalogue();
    BalanceInputs missing_fact;
    missing_fact.facts.transaction_id = 0u;
    missing_fact.facts_table = RecordValues{}.set("keyed", true);
    EnergyBalanceCandidateBuilder builder(declared);
    try {
        (void)missing_fact.build(builder);
        FAIL() << "a fact the table does not hold is a defect";
    } catch (const std::logic_error& error) {
        EXPECT_STREQ(error.what(), "The channel value 'aggregated' is not in the table.");
    }
    EXPECT_TRUE(builder.complete()) << "no rule ran before the facts were looked up";

    auto channels = declarationsOf(declared);
    channels[1][0].source.reset();
    const EnergyBalanceCatalogue unsourced("test energy", channels);
    EnergyBalanceCandidateBuilder unsourced_builder(unsourced);
    try {
        (void)BalanceInputs{}.build(unsourced_builder);
        FAIL() << "a channel without a source is a declaration defect";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "Test energy channel 'dissipation.viscous' has no source.");
    }
}

} // namespace
