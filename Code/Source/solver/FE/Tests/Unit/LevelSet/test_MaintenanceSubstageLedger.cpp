/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

// The maintenance substage ledger on a schema of its own: two measures and
// their potential on every interface, an owner pair and its account on at
// most one interface, one optional channel, and one channel that at most one
// interface holds apart from the account.

#include "LevelSet/Maintenance/MaintenanceSubstageLedger.h"

#include "Systems/SystemCollectives.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace {

namespace ls = svmp::FE::level_set;
namespace systems = svmp::FE::systems;
using svmp::FE::Real;
using Row = std::vector<std::optional<Real>>;
using Rule = systems::ChannelIdentity::Rule;
using Tolerance = systems::ChannelTolerance::Kind;
using Reduction = systems::ChannelReadout::Reduction;
using Status = systems::EnergyBalanceAttemptStatus;

// Positions in the interface row.
enum : std::size_t { kA, kB, kP, kX, kY, kZ, kQ, kD, kCount };

// Positions in the endpoint row.
enum : std::size_t { kSumA, kOwnX, kSumQ, kOwnD, kEndZ, kEndCount };

systems::ChannelTerm term(const char* channel)
{
    return systems::ChannelTerm{.factors = {{channel}}};
}

ls::MaintenanceLedgerSchema testSchema()
{
    constexpr auto kOwner = systems::ChannelPresence::SingleOwner;
    constexpr auto kOptional = systems::ChannelPresence::Optional;
    ls::MaintenanceLedgerSchema schema;
    schema.interface_channels = systems::RecordCatalogue{
        .subject = "test interface",
        .channels = {{.name = "a", .nonnegative = true},
                     {.name = "b"},
                     {.name = "p"},
                     {.name = "x", .nonnegative = true, .presence = kOwner},
                     {.name = "y", .presence = kOwner},
                     {.name = "z", .finite = false, .presence = kOwner},
                     {.name = "q", .presence = kOptional},
                     {.name = "d", .nonnegative = true, .presence = kOwner}},
        .checks = {{.rule = Rule::LinearCombination, .operands = {"p"}, .terms = {term("a"), term("b")},
                    .tolerance = {Tolerance::Agree, 64.0}, .failure = "p is open"},
                   {.rule = Rule::PresentIff, .operands = {"y", "x"}, .failure = "owner pair apart"},
                   {.rule = Rule::PresentIff, .operands = {"z", "x"}, .failure = "owner pair apart"},
                   {.rule = Rule::LinearCombination, .operands = {"z"},
                    .terms = {term("x"), term("y"), term("a"), term("b")}, .tolerance = {Tolerance::Agree, 64.0},
                    .failure = "z is open"}},
        .check_steps = {{.flags = {"a", "b", "p"}, .rows = 3u, .failure = "values invalid"},
                        {.flags = {"x", "y"}, .rows = 1u, .failure = "owner invalid"},
                        {.flags = {"q"}, .failure = "q invalid"},
                        {.flags = {"d"}, .failure = "d invalid"}},
        .optional_words = svmp::FE::OptionalWordForm::Fixed,
    };
    schema.endpoint = systems::RecordCatalogue{
        .subject = "test endpoint",
        .channels = {{.name = "sum_a",
                      .readout = systems::ChannelReadout{.record = "test interface", .channel = "a",
                                                         .reduction = Reduction::SumOverRows,
                                                         .non_finite = "sums not finite"}},
                     {.name = "own_x",
                      .presence = kOptional,
                      .readout = systems::ChannelReadout{.record = "test interface", .channel = "x",
                                                         .reduction = Reduction::OwnerValue,
                                                         .failure = "two owners"}},
                     {.name = "sum_q",
                      .presence = kOptional,
                      .readout = systems::ChannelReadout{.record = "test interface", .channel = "q",
                                                         .reduction = Reduction::SumIfComplete,
                                                         .non_finite = "sums not finite"}},
                     {.name = "own_d",
                      .presence = kOptional,
                      .readout = systems::ChannelReadout{.record = "test interface", .channel = "d",
                                                         .reduction = Reduction::OwnerValue,
                                                         .failure = "two d owners"}},
                     {.name = "z", .presence = kOptional}},
    };
    schema.potential_channel = "p";
    schema.account_channel = "z";
    schema.texts = ls::MaintenanceLedgerTexts{
        .values_invalid = "values invalid",
        .several_account_owners = "several owners",
        .account_owners_multiple = "owners while summing",
        .account_total_not_finite = "account not finite",
        .row_ownership_changed = "ownership changed",
        .row_account_owner_changed = "account owner changed",
        .row_account_change_not_finite = "account change not finite",
        .empty_substage_publishes_account = "empty substage",
        .substage_account_availability_differs = "availability differs",
        .substage_account_values_differ = "values differ",
        .numerical_maintenance_total_differs = "total differs",
        .aggregate_account_availability_differs = "aggregate availability differs",
        .aggregate_account_values_differ = "aggregate values differ",
        .residual_without_endpoints = "residual without endpoints",
        .transport_residual_too_large = "transport residual",
        .numerical_maintenance_residual_too_large = "maintenance residual",
        .substage_account_sum_not_finite = "substage sum not finite",
    };
    return schema;
}

std::shared_ptr<const ls::MaintenanceLedgerSchema> sharedSchema()
{
    return std::make_shared<const ls::MaintenanceLedgerSchema>(testSchema());
}

/// One interface: a and b with their potential, no owner.
ls::InterfaceChannelValues value(int marker, std::uint64_t snapshot, Real a, Real b)
{
    ls::InterfaceChannelValues result{.interface_marker = marker,
                                      .snapshot_revision = snapshot,
                                      .mesh_topology_revision = 3u,
                                      .cut_topology_revision = 5u,
                                      .values = Row(kCount)};
    result.values[kA] = a;
    result.values[kB] = b;
    result.values[kP] = a + b;
    return result;
}

/// As value, and the owner of x and y with their account.
ls::InterfaceChannelValues owner(int marker, std::uint64_t snapshot, Real a, Real b, Real x, Real y)
{
    auto result = value(marker, snapshot, a, b);
    result.values[kX] = x;
    result.values[kY] = y;
    result.values[kZ] = ((x + y) + a) + b;
    return result;
}

ls::MaintenanceLedgerTransaction transaction(std::uint64_t id,
                                             ls::LevelSetMaintenanceScheduleStage stage =
                                                 ls::LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep)
{
    return ls::MaintenanceLedgerTransaction{
        .transaction_id = id, .step = 4u, .attempt = 1u, .time = 0.5, .dt = 0.125, .declared_stage = stage};
}

std::string stagingText(const ls::InterfaceChannelValues& before, const ls::InterfaceChannelValues& after)
{
    ls::MaintenanceSubstageLedger ledger(sharedSchema());
    ledger.beginTransaction(transaction(1u));
    try {
        ledger.stageRow(ls::MaintenanceSubstage::Reinitialization, 11u, 12u, {before}, {after});
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    return "staged";
}

TEST(MaintenanceSubstageLedger, CommitAndRejectionPublishTheirRowsAndAttempts)
{
    ls::MaintenanceSubstageLedger ledger(sharedSchema());
    const auto mark = ledger.mark();
    ledger.beginTransaction(transaction(7u));
    ledger.stageRow(ls::MaintenanceSubstage::Limiting, 21u, 22u, {owner(2, 31u, 1.0, 0.5, 2.0, 0.25)},
                    {owner(2, 32u, 1.25, 0.5, 2.0, 0.25)});
    ASSERT_EQ(ledger.trialRows().size(), 1u);
    EXPECT_EQ(ledger.trialRows().front().numerical_work, 0.25) << "the potential's change";
    ASSERT_TRUE(ledger.trialRows().front().modeled_energy_numerical_work.has_value());
    EXPECT_EQ(*ledger.trialRows().front().modeled_energy_numerical_work, 0.25) << "the account's change";
    ledger.commitTransaction();
    ASSERT_EQ(ledger.acceptedRows().size(), 1u);
    EXPECT_EQ(ledger.acceptedRows().front().status, Status::Accepted);
    EXPECT_EQ(ledger.acceptedRows().front().accepted_numerical_work, 0.25);
    ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);
    EXPECT_EQ(ledger.acceptedAttempts().front().modeled_energy_breakdown.limiting.row_count, 1u);

    ledger.beginTransaction(transaction(8u));
    ledger.stageRow(ls::MaintenanceSubstage::Reinitialization, 22u, 23u, {owner(2, 32u, 1.25, 0.5, 2.0, 0.25)},
                    {owner(2, 33u, 1.5, 0.5, 2.0, 0.25)});
    ledger.rejectTransaction();
    ASSERT_EQ(ledger.rejectedRows().size(), 1u);
    EXPECT_EQ(ledger.rejectedRows().front().accepted_numerical_work, 0.0);
    EXPECT_EQ(ledger.rejectedRows().front().accepted_modeled_energy_numerical_work, std::optional<Real>(0.0));
    EXPECT_EQ(ledger.mark().accepted_rows, mark.accepted_rows + 1u);
    EXPECT_EQ(ledger.mark().rejected_attempts, mark.rejected_attempts + 1u);
}

TEST(MaintenanceSubstageLedger, ValuesAreCheckedByTheSchemaStepsInOrder)
{
    const auto good = owner(2, 31u, 1.0, 0.5, 2.0, 0.25);
    EXPECT_EQ(stagingText(good, good), "staged");
    auto v = good;
    v.snapshot_revision = 0u;
    EXPECT_EQ(stagingText(v, good), "values invalid") << "the provenance, before every step";
    v = good;
    v.values[kA] = -1.0;
    v.values[kP] = -0.5;
    EXPECT_EQ(stagingText(v, good), "values invalid") << "the first step's flags";
    v = good;
    v.values[kP] = 2.0;
    EXPECT_EQ(stagingText(v, good), "p is open") << "the first step's identity row";
    v = good;
    v.values[kY].reset();
    EXPECT_EQ(stagingText(v, good), "owner pair apart") << "the first step's presence rows";
    v = good;
    v.values[kX] = -2.0;
    v.values[kZ] = ((-2.0 + 0.25) + 1.0) + 0.5;
    EXPECT_EQ(stagingText(v, good), "owner invalid") << "the second step's flags";
    v = good;
    v.values[kZ] = 1e300;
    EXPECT_EQ(stagingText(v, good), "z is open") << "the second step's identity row";
    v = good;
    v.values[kQ] = std::numeric_limits<Real>::infinity();
    EXPECT_EQ(stagingText(v, good), "q invalid") << "the third step's flags";
    v = good;
    v.values[kD] = -1.0;
    EXPECT_EQ(stagingText(v, good), "d invalid") << "the fourth step's flags";
    // At most one value of a list holds the account channel.
    ls::MaintenanceSubstageLedger ledger(sharedSchema());
    ledger.beginTransaction(transaction(1u));
    try {
        ledger.stageRow(ls::MaintenanceSubstage::Reinitialization, 11u, 12u,
                        {good, owner(3, 41u, 1.0, 0.5, 2.0, 0.25)}, {good, owner(3, 41u, 1.0, 0.5, 2.0, 0.25)});
        ADD_FAILURE() << "two account owners are staged";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "several owners");
    }
    // The presence of an owner channel does not change within a row.
    EXPECT_EQ(stagingText(good, value(2, 32u, 1.0, 0.5)), "ownership changed");
}

TEST(MaintenanceSubstageLedger, TheAccountAddsTheOwnerPartToTheInterfacesInOrder)
{
    const auto schema = testSchema();
    // The interfaces' a + b are 1e17, 1 and -1e17, summed from +0.0 in marker
    // order: (1e17 + 1) rounds to 1e17, so the interfaces add 0, not 1.
    const std::vector<ls::InterfaceChannelValues> values{owner(1, 11u, 0.0, 1e17, 2.0, 0.5), value(2, 12u, 1.0, 0.0),
                                                         value(3, 13u, 0.0, -1e17)};
    const auto total = ls::interfaceAccountTotal(schema, values);
    ASSERT_TRUE(total.has_value());
    EXPECT_EQ(*total, 2.5);
    EXPECT_FALSE(ls::interfaceAccountTotal(schema, std::vector{value(1, 11u, 1.0, 2.0)}).has_value());
}

TEST(MaintenanceSubstageLedger, TheEndpointReadsEachChannelByItsReadout)
{
    ls::MaintenanceSubstageLedger ledger(sharedSchema());
    ledger.beginTransaction(transaction(9u));
    auto first = owner(1, 11u, 1.0, 0.5, 2.0, 0.25);
    first.values[kQ] = 0.75;
    first.values[kD] = 0.125;
    const auto second = value(2, 12u, 3.0, -1.0);
    const auto second_after = value(2, 13u, 3.5, -1.0);
    ledger.stageRow(ls::MaintenanceSubstage::Reinitialization, 31u, 32u, {first, second}, {first, second_after});
    ledger.commitTransaction();
    const auto account =
        ls::accumulateMaintenanceStepAccount(testSchema(), ledger.acceptedAttempts(), ledger.acceptedRows());
    ASSERT_TRUE(account.has_value());
    ASSERT_TRUE(account->maintenance_start.has_value());
    ASSERT_TRUE(account->maintenance_end.has_value());
    const auto& start = account->maintenance_start->values;
    const auto& end = account->maintenance_end->values;
    ASSERT_EQ(start.size(), std::size_t{kEndCount});
    EXPECT_EQ(start[kSumA], std::optional<Real>(4.0)) << "the sum of a over the interfaces";
    EXPECT_EQ(start[kOwnX], std::optional<Real>(2.0)) << "the owner's x";
    EXPECT_FALSE(start[kSumQ].has_value()) << "q is incomplete: the second interface lacks it";
    EXPECT_EQ(start[kOwnD], std::optional<Real>(0.125)) << "the one interface's d";
    EXPECT_EQ(start[kEndZ], std::optional<Real>(5.75)) << "the account total (2 + 0.25) + ((0 + 1.5) + 2)";
    EXPECT_EQ(end[kSumA], std::optional<Real>(4.5));
    EXPECT_EQ(end[kEndZ], std::optional<Real>(6.25));
    ASSERT_TRUE(account->numerical_maintenance_endpoint_residual.has_value());
    EXPECT_EQ(*account->numerical_maintenance_endpoint_residual, 0.0);
}

/// The type and text of the refusal to account for one accepted row that
/// stages @p values on both sides, or "accepted".
std::pair<std::string, std::string> accountRefusal(const std::vector<ls::InterfaceChannelValues>& values)
{
    ls::MaintenanceSubstageLedger ledger(sharedSchema());
    ledger.beginTransaction(transaction(9u));
    ledger.stageRow(ls::MaintenanceSubstage::Reinitialization, 31u, 32u, values, values);
    ledger.commitTransaction();
    try {
        (void)ls::accumulateMaintenanceStepAccount(testSchema(), ledger.acceptedAttempts(), ledger.acceptedRows());
    } catch (const std::invalid_argument& error) {
        return {"invalid_argument", error.what()};
    } catch (const std::overflow_error& error) {
        return {"overflow_error", error.what()};
    } catch (const std::exception& error) {
        return {"another type", error.what()};
    }
    return {"accepted", ""};
}

TEST(MaintenanceSubstageLedger, TheEndpointRefusesASecondOwnerThenASumThatIsNotFinite)
{
    using Refusal = std::pair<std::string, std::string>;
    // The values' checks count the account channel's owners only, so two
    // interfaces may each hold d: the endpoint's owner readout refuses them.
    auto first = value(1, 11u, 1.0, 0.5);
    auto second = value(2, 12u, 3.0, -1.0);
    first.values[kD] = 0.25;
    second.values[kD] = 0.5;
    EXPECT_EQ(accountRefusal({first, second}), (Refusal{"invalid_argument", "two d owners"}));

    // No interface holds the account channel, so the account total is absent
    // before its sum is checked, and the interfaces' a sum past the largest
    // real: the readout's text, after the rows.
    constexpr Real kLargest = std::numeric_limits<Real>::max();
    auto large_first = value(1, 11u, kLargest, 0.0);
    auto large_second = value(2, 12u, kLargest, 0.0);
    EXPECT_EQ(accountRefusal({large_first, large_second}), (Refusal{"overflow_error", "sums not finite"}));

    // Both on one row side: the second owner, found within the rows, comes
    // before the sum's check after them.
    large_first.values[kD] = 0.25;
    large_second.values[kD] = 0.5;
    EXPECT_EQ(accountRefusal({large_first, large_second}), (Refusal{"invalid_argument", "two d owners"}));
}

/// testSchema with the endpoint channels of an account: their inputs (a
/// Transport endpoint, a positive duration, a finite optional preceding a),
/// the change of sum_a since the preceding value and the work dt * sum_q
/// (nonnegative), and a residual-work record of two channels whose works the
/// values name.
ls::MaintenanceLedgerSchema endpointSchema()
{
    constexpr auto kOptional = systems::ChannelPresence::Optional;
    auto schema = testSchema();
    schema.texts.endpoint_inputs_invalid = "endpoint inputs invalid";
    schema.texts.endpoint_channels_invalid = "endpoint channels invalid";
    schema.endpoint_inputs = {{.name = "post_transport.algebraic_state_revision", .finite = false},
                              {.name = "dt", .positive = true},
                              {.name = "preceding_a", .presence = kOptional}};
    schema.endpoint_channels = {
        {.name = "a_change",
         .identity = {.rule = Rule::LinearCombination,
                      .terms = {term("post_transport.sum_a"), term("preceding_a")},
                      .signs = {1, -1}},
         .presence = kOptional},
        {.name = "q_work",
         .nonnegative = true,
         .identity = {.rule = Rule::LinearCombination,
                      .terms = {systems::ChannelTerm{.factors = {{"dt"}, {"post_transport.sum_q"}}}}},
         .presence = kOptional}};
    schema.residual_work_record =
        systems::RecordCatalogue{.subject = "test work", .channels = {{.name = "m"}, {.name = "n"}}};
    schema.residual_work_suffix = "_w";
    schema.residual_work_list = "works";
    return schema;
}

/// An account over dt 0.25 whose Transport endpoint holds sum_a 4 and sum_q
/// 0.5; its start and end endpoints are absent (the channels read neither).
ls::MaintenanceStepAccount transportEndpointAccount()
{
    ls::MaintenanceStepAccount account{.step = 4u, .attempt = 1u, .time = 0.5, .dt = 0.25};
    account.post_transport = ls::MaintenanceStepAccount::Endpoint{.algebraic_state_revision = 12u,
                                                                  .snapshot_set_revision = 21u,
                                                                  .mesh_topology_set_revision = 3u,
                                                                  .cut_topology_set_revision = 5u,
                                                                  .values = Row(kEndCount)};
    account.post_transport->values[kSumA] = 4.0;
    account.post_transport->values[kSumQ] = 0.5;
    return account;
}

/// The real entered under @p name, std::nullopt for the absent value.
std::optional<Real> enteredReal(const svmp::FE::RecordValues& values, std::string_view name)
{
    const auto* value = values.find(name);
    if (value == nullptr) {
        ADD_FAILURE() << "no value is entered under " << name;
        return std::nullopt;
    }
    if (std::holds_alternative<std::monostate>(*value)) {
        return std::nullopt;
    }
    return std::get<Real>(*value);
}

/// The endpoint channels of @p account against the preceding value @p preceding_a.
svmp::FE::RecordValues endpointChannels(const ls::MaintenanceStepAccount& account, std::optional<Real> preceding_a)
{
    const std::vector<std::pair<std::string, std::optional<Real>>> preceding{{"preceding_a", preceding_a}};
    return ls::maintenanceStepEndpointChannels(endpointSchema(), account, preceding);
}

/// The type and text of the refusal of endpointChannels, or "derived".
std::pair<std::string, std::string> endpointRefusal(const ls::MaintenanceStepAccount& account,
                                                    std::optional<Real> preceding_a)
{
    try {
        (void)endpointChannels(account, preceding_a);
    } catch (const std::invalid_argument& error) {
        return {"invalid_argument", error.what()};
    } catch (const std::overflow_error& error) {
        return {"overflow_error", error.what()};
    } catch (const std::exception& error) {
        return {"another type", error.what()};
    }
    return {"derived", ""};
}

TEST(MaintenanceSubstageLedger, EndpointChannelsDeriveFromTheAccountAndThePrecedingValuesAndNameTheWorks)
{
    const auto values = endpointChannels(transportEndpointAccount(), 1.5);
    EXPECT_EQ(enteredReal(values, "preceding_a"), std::optional<Real>(1.5)) << "the preceding value by its name";
    EXPECT_EQ(enteredReal(values, "a_change"), std::optional<Real>(2.5)) << "4 - 1.5";
    EXPECT_EQ(enteredReal(values, "q_work"), std::optional<Real>(0.125)) << "the duration times the rate";
    EXPECT_FALSE(enteredReal(values, "m_w").has_value()) << "the work of each residual-work channel, absent";
    EXPECT_FALSE(enteredReal(values, "n_w").has_value());
    const auto works = values.names("works");
    EXPECT_EQ(std::vector<std::string>(works.begin(), works.end()), (std::vector<std::string>{"m_w", "n_w"}))
        << "the work names in the record's order, under the schema's list";

    // An absent preceding value leaves the change that reads it absent.
    const auto partial = endpointChannels(transportEndpointAccount(), std::nullopt);
    EXPECT_FALSE(enteredReal(partial, "a_change").has_value());
    EXPECT_EQ(enteredReal(partial, "q_work"), std::optional<Real>(0.125));
}

TEST(MaintenanceSubstageLedger, EndpointChannelsCheckTheirInputsBeforeTheDeriveAndTheChannelsAfter)
{
    using Refusal = std::pair<std::string, std::string>;
    const Refusal inputs{"invalid_argument", "endpoint inputs invalid"};
    const Refusal channels{"overflow_error", "endpoint channels invalid"};
    constexpr Real kLargest = std::numeric_limits<Real>::max();
    EXPECT_EQ(endpointRefusal(transportEndpointAccount(), 1.5), (Refusal{"derived", ""}));
    auto account = transportEndpointAccount();
    account.post_transport.reset();
    EXPECT_EQ(endpointRefusal(account, 1.5), inputs) << "no Transport endpoint";
    EXPECT_EQ(endpointRefusal(transportEndpointAccount(), std::numeric_limits<Real>::infinity()), inputs)
        << "a preceding value that is not finite";
    account = transportEndpointAccount();
    account.dt = 0.0;
    EXPECT_EQ(endpointRefusal(account, 1.5), inputs) << "a duration that is not positive";
    account.post_transport->values[kSumQ] = -0.5;
    EXPECT_EQ(endpointRefusal(account, 1.5), inputs) << "the inputs, before a negative work is derived";
    account.dt = 0.25;
    EXPECT_EQ(endpointRefusal(account, 1.5), channels) << "a negative work: a derived channel's flag";
    account = transportEndpointAccount();
    account.post_transport->values[kSumA] = kLargest;
    EXPECT_EQ(endpointRefusal(account, -kLargest), channels) << "a change past the largest real";
}

TEST(MaintenanceSubstageLedger, InterfaceWordsAreTheProvenanceThenTheCatalogueRow)
{
    const auto schema = testSchema();
    auto v = owner(-3, 11u, 1.0, -0.0, 2.0, 0.25);
    v.values[kQ].reset();
    svmp::FE::CanonicalWords words;
    ls::appendInterfaceChannelWords(words, schema, v);
    svmp::FE::CanonicalWords expected;
    svmp::FE::appendCanonicalSignExtended(expected, -3);
    svmp::FE::appendCanonicalWord(expected, 11u);
    svmp::FE::appendCanonicalWord(expected, 3u);
    svmp::FE::appendCanonicalWord(expected, 5u);
    for (const auto position : {kA, kB, kP}) {
        svmp::FE::appendCanonicalReal(expected, *v.values[position]);
    }
    for (const auto position : {kX, kY, kZ, kQ, kD}) {
        svmp::FE::appendCanonicalFixedOptional(expected, v.values[position], 0.0);
    }
    EXPECT_EQ(words, expected);
}

TEST(MaintenanceSubstageLedger, OneRankCommitsAnActiveTransactionWhoseInvariantsHold)
{
    ls::MaintenanceSubstageLedger ledger(sharedSchema());
    const systems::CollectiveCommunicator serial{};
    EXPECT_EQ(ls::collectiveLevelSetMaintenanceTransactionDecision(ledger, true, serial),
              ls::LevelSetMaintenanceTransactionDecision::Reject)
        << "no active transaction";
    ledger.beginTransaction(transaction(3u));
    EXPECT_EQ(ls::collectiveLevelSetMaintenanceTransactionDecision(ledger, true, serial),
              ls::LevelSetMaintenanceTransactionDecision::Commit);
    EXPECT_EQ(ls::collectiveLevelSetMaintenanceTransactionDecision(ledger, false, serial),
              ls::LevelSetMaintenanceTransactionDecision::Reject);
}

TEST(MaintenanceSubstageLedger, InitializationStagesAndMalformedSchemasAreRefused)
{
    ls::MaintenanceSubstageLedger ledger(sharedSchema());
    for (const auto stage : {ls::LevelSetMaintenanceScheduleStage::SteadyInitialization,
                             ls::LevelSetMaintenanceScheduleStage::TransientInitialization}) {
        try {
            ledger.beginTransaction(transaction(5u, stage));
            ADD_FAILURE() << "an initialization stage begins a transaction";
        } catch (const std::invalid_argument& error) {
            EXPECT_STREQ(error.what(), "Level-set maintenance work transaction metadata is incomplete.");
        }
    }
    const auto construction_text = [](const ls::MaintenanceLedgerSchema& schema) -> std::string {
        try {
            (void)ls::MaintenanceSubstageLedger(std::make_shared<const ls::MaintenanceLedgerSchema>(schema));
        } catch (const std::invalid_argument& error) {
            return error.what();
        }
        return "constructed";
    };
    auto unknown_flag = testSchema();
    unknown_flag.interface_channels.check_steps[0].flags.push_back("w");
    EXPECT_EQ(construction_text(unknown_flag), "Test interface check step flags the undeclared channel 'w'.");
    auto no_account_sum = testSchema();
    no_account_sum.account_channel = "q";
    EXPECT_EQ(construction_text(no_account_sum),
              "The maintenance ledger schema declares no unconditional sum that observes its account channel 'q'.");
}

} // namespace
