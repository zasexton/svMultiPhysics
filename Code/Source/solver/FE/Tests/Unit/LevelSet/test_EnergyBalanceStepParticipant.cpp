/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

// The balance endpoint of an accepted group of declared interface records
// (acceptedGroupBalanceEndpoint): each readout form on hand-built records of
// a test catalogue, accepted and refused with its text and type, and the
// order of two defects.

#include "LevelSet/EnergyBalanceStepParticipant.h"

#include "Core/WordDigest.h"

#include <gtest/gtest.h>

#include <bit>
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

using namespace svmp::FE;
using namespace svmp::FE::level_set;
using systems::ChannelDeclaration;
using systems::ChannelPresence;
using systems::ChannelReadout;
using systems::RecordCatalogue;
using Reduction = systems::ChannelReadout::Reduction;
using Row = std::vector<std::optional<Real>>;

constexpr auto kOptional = ChannelPresence::Optional;
constexpr const char* kOwnerText = "one owner";
constexpr const char* kInconsistentText = "inconsistent";
constexpr const char* kInadmissibleText = "inadmissible";

bool sameBits(Real a, Real b)
{
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

/// A record's table row: two values every record holds, an owner value with
/// its optional rate, two rates, an exterior power and an owner's work pair.
std::shared_ptr<const RecordCatalogue> recordCatalogue()
{
    static const auto catalogue = std::make_shared<const RecordCatalogue>(RecordCatalogue{
        .subject = "test group",
        .channels = {{.name = "surface"}, {.name = "wall"}, {.name = "owned", .presence = kOptional},
                     {.name = "owned_rate", .presence = kOptional}, {.name = "rate_a", .presence = kOptional},
                     {.name = "rate_b", .presence = kOptional}, {.name = "exterior", .presence = kOptional},
                     {.name = "work_before", .presence = kOptional}, {.name = "work_loss", .presence = kOptional}}});
    return catalogue;
}

/// A stage block's table row: two dissipations.
std::shared_ptr<const RecordCatalogue> stageCatalogue()
{
    static const auto catalogue = std::make_shared<const RecordCatalogue>(
        RecordCatalogue{.subject = "test stage", .channels = {{.name = "slip"}, {.name = "friction"}}});
    return catalogue;
}

/// The source of one record: the values read, and the two rates' sum.
const RecordCatalogue& groupSource()
{
    static const RecordCatalogue source{
        .subject = "test source",
        .channels = {{.name = "surface"}, {.name = "wall"},
                     {.name = "owned", .presence = ChannelPresence::SingleOwner},
                     {.name = "owned_rate", .presence = kOptional}, {.name = "exterior", .presence = kOptional},
                     {.name = "work_before", .presence = kOptional}, {.name = "work_loss", .presence = kOptional},
                     {.name = "slip", .presence = kOptional}, {.name = "friction", .presence = kOptional},
                     {.name = "power",
                      .identity = {.rule = systems::ChannelIdentity::Rule::LinearCombination,
                                   .terms = {systems::ChannelTerm{.factors = {{"rate_a"}}},
                                             systems::ChannelTerm{.factors = {{"rate_b"}}}}},
                      .presence = kOptional}}};
    return source;
}

ChannelReadout owner(const char* channel, const char* rows_with = "")
{
    return ChannelReadout{.record = "test source", .channel = channel, .reduction = Reduction::OwnerValue,
                          .failure = kOwnerText, .rows_with = rows_with};
}

ChannelReadout sum(const char* channel, Reduction reduction, const char* rows_with = "")
{
    return ChannelReadout{.record = "test source", .channel = channel, .reduction = reduction,
                          .failure = reduction == Reduction::SumOverRows ? kInconsistentText : "",
                          .non_finite = kInadmissibleText, .rows_with = rows_with};
}

/// The endpoint: the owner's value and rate, the two sums every record holds,
/// the rates' sum and the exterior power when every record has them, and the
/// stage dissipations over the records with a stage.
const RecordCatalogue& endpointRecord()
{
    static const RecordCatalogue record{
        .subject = "test endpoint",
        .channels = {{.name = "owned", .nonnegative = true, .readout = owner("owned")},
                     {.name = "surface", .nonnegative = true, .readout = sum("surface", Reduction::SumOverRows)},
                     {.name = "wall", .readout = sum("wall", Reduction::SumOverRows)},
                     {.name = "power", .presence = kOptional, .readout = sum("power", Reduction::SumIfComplete)},
                     {.name = "owned_rate", .nonnegative = true, .presence = kOptional,
                      .readout = owner("owned_rate", "owned")},
                     {.name = "exterior", .presence = kOptional, .readout = sum("exterior", Reduction::SumIfComplete)},
                     {.name = "slip", .nonnegative = true, .readout = sum("slip", Reduction::SumIfComplete, "slip")},
                     {.name = "friction", .nonnegative = true,
                      .readout = sum("friction", Reduction::SumIfComplete, "friction")}}};
    return record;
}

const RecordCatalogue& workRecord()
{
    static const RecordCatalogue record{
        .subject = "test work",
        .channels = {{.name = "before", .readout = owner("work_before", "owned")},
                     {.name = "loss", .readout = owner("work_loss", "owned")}}};
    return record;
}

EnergyBalanceStepSources sources()
{
    return EnergyBalanceStepSources{
        .group_source = &groupSource(),
        .endpoint_record = &endpointRecord(),
        .endpoint_work_record = &workRecord(),
        .texts = {.empty_group = "empty", .inconsistent_record = kInconsistentText,
                  .inadmissible_value = kInadmissibleText}};
}

/// The values of one hand-built record.
struct Values {
    std::optional<Real> surface{1.0};
    Real wall{0.5};
    std::optional<Real> owned{};
    std::optional<Real> owned_rate{};
    std::optional<Real> rate_a{};
    std::optional<Real> rate_b{};
    std::optional<Real> exterior{};
    std::optional<Real> work_before{};
    std::optional<Real> work_loss{};
    std::optional<std::pair<Real, Real>> stage{};
};

RecordValue entry(std::optional<Real> value)
{
    return value.has_value() ? RecordValue(*value) : RecordValue{};
}

/// A record of interface @p marker at step 4 (time 1, step 0.25) with @p v.
FunctionalGroupRecord record(int marker, const Values& v)
{
    FunctionalGroupRecord r;
    r.stamp = {.step = 4u, .time = 1.0, .dt = 0.25};
    r.pre_maintenance_state_revision = 11u;
    r.state_revision = 11u;
    r.declaration.interface.interface_marker = marker;
    r.declaration.catalogue = recordCatalogue();
    r.declaration.stage_catalogue = stageCatalogue();
    r.geometry_revision.snapshot_revision_key = 100u + static_cast<std::uint64_t>(marker);
    r.geometry_revision.mesh_topology_revision = 7u;
    r.cut_topology_revision = 200u + static_cast<std::uint64_t>(marker);
    r.values = {entry(v.surface), entry(v.wall), entry(v.owned), entry(v.owned_rate), entry(v.rate_a),
                entry(v.rate_b), entry(v.exterior), entry(v.work_before), entry(v.work_loss)};
    if (v.stage.has_value()) {
        AcceptedInterfaceStage stage;
        stage.values = {RecordValue(v.stage->first), RecordValue(v.stage->second)};
        r.stages.push_back(std::move(stage));
    }
    return r;
}

/// A group of three records: the owner (2) with its rate, work and both rates; a record with a stage (3); a plain
/// record (5) without the rates.
std::vector<FunctionalGroupRecord> group()
{
    return {record(2, {.surface = 1.5, .wall = 0.25, .owned = 3.0, .owned_rate = 0.75, .rate_a = 0.5, .rate_b = 0.125,
                       .exterior = 0.0625, .work_before = 2.5, .work_loss = 0.03125}),
            record(3, {.surface = 2.0, .wall = -0.5, .owned_rate = 9.0, .rate_a = 1.0, .rate_b = 2.0,
                       .exterior = 0.5, .stage = std::pair<Real, Real>{0.25, 0.5}}),
            record(5, {.surface = 0.5, .wall = 1.0})};
}

struct Read {
    systems::EnergyBalanceEndpoint endpoint{};
    Row energy{};
    Row work{};
};

Read readGroup(const std::vector<FunctionalGroupRecord>& records)
{
    Read read;
    read.endpoint = acceptedGroupBalanceEndpoint(records, sources(), read.energy, read.work);
    return read;
}

/// The exception's type and text, or "read".
std::string refusal(const std::vector<FunctionalGroupRecord>& records)
{
    try {
        (void)readGroup(records);
    } catch (const std::invalid_argument& error) {
        return std::string("invalid_argument ") + error.what();
    } catch (const std::overflow_error& error) {
        return std::string("overflow_error ") + error.what();
    }
    return "read";
}

TEST(EnergyBalanceStepParticipant, TheEndpointReadsEachFormFromTheRecords)
{
    auto records = group();
    records[0].extension_map_revision.reset();
    records[1].geometry_pruning_occurred = true;
    const auto read = readGroup(records);
    // The owner by presence, its optional rate and its work from its row only (form 1, 2).
    EXPECT_EQ(read.energy[0], std::optional<Real>(3.0));
    EXPECT_EQ(read.energy[4], std::optional<Real>(0.75)) << "the rate of a record that is not the owner is not read";
    EXPECT_EQ(read.work, (Row{2.5, 0.03125}));
    // The values every record holds, from +0.0 in record order.
    EXPECT_TRUE(sameBits(*read.energy[1], ((0.0 + 1.5) + 2.0) + 0.5));
    EXPECT_TRUE(sameBits(*read.energy[2], ((0.0 + 0.25) + -0.5) + 1.0));
    // A derived two-member value (form 5), complete only when every record has it (form 3).
    EXPECT_FALSE(read.energy[3].has_value()) << "record 5 has no rates";
    EXPECT_FALSE(read.energy[5].has_value()) << "record 5 has no exterior power";
    // The stage dissipations over the records with a stage (form 4).
    EXPECT_EQ(read.energy[6], std::optional<Real>(0.25));
    EXPECT_EQ(read.energy[7], std::optional<Real>(0.5));
    // The provenance and the revision sets (forms 7, 8).
    EXPECT_EQ(read.endpoint.accepted_step, 4u);
    EXPECT_TRUE(sameBits(read.endpoint.accepted_time, 1.0));
    EXPECT_TRUE(sameBits(read.endpoint.dt, 0.25));
    EXPECT_EQ(read.endpoint.state_revision, 11u);
    EXPECT_TRUE(read.endpoint.pruning_occurred);
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> snapshots{{2u, 102u}, {3u, 103u}, {5u, 105u}};
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> meshes{{2u, 7u}, {3u, 7u}, {5u, 7u}};
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> cuts{{2u, 202u}, {3u, 203u}, {5u, 205u}};
    EXPECT_EQ(read.endpoint.snapshot_set_revision, revisionSetDigest(snapshots));
    EXPECT_EQ(read.endpoint.mesh_topology_set_revision, revisionSetDigest(meshes));
    EXPECT_EQ(read.endpoint.cut_topology_set_revision, revisionSetDigest(cuts));

    // Every record with the rates and the exterior power: both complete; no record with a stage: +0.0.
    records = group();
    records[2] = record(5, {.surface = 0.5, .wall = 1.0, .rate_a = 0.25, .rate_b = 0.5, .exterior = 1.0});
    records[1].stages.clear();
    const auto complete = readGroup(records);
    ASSERT_TRUE(complete.energy[3].has_value());
    EXPECT_TRUE(sameBits(*complete.energy[3], ((0.0 + (0.5 + 0.125)) + (1.0 + 2.0)) + (0.25 + 0.5)));
    ASSERT_TRUE(complete.energy[5].has_value());
    EXPECT_TRUE(sameBits(*complete.energy[5], ((0.0 + 0.0625) + 0.5) + 1.0));
    ASSERT_TRUE(complete.energy[6].has_value());
    EXPECT_TRUE(sameBits(*complete.energy[6], +0.0));
    EXPECT_TRUE(sameBits(*complete.energy[7], +0.0));
    // An owner without its work pair leaves the work row absent.
    records[0] = record(2, {.surface = 1.5, .wall = 0.25, .owned = 3.0});
    EXPECT_EQ(readGroup(records).work, (Row{std::nullopt, std::nullopt}));
}

TEST(EnergyBalanceStepParticipant, EachFormRefusesWithItsTextAndType)
{
    EXPECT_EQ(refusal({}), "invalid_argument empty");
    // Form 7: provenance, each condition alone.
    const std::vector<std::function<void(FunctionalGroupRecord&)>> provenance{
        [](FunctionalGroupRecord& r) { r.stamp.step = 5u; },
        [](FunctionalGroupRecord& r) { r.stamp.time = 1.5; },
        [](FunctionalGroupRecord& r) { r.stamp.dt = 0.5; },
        [](FunctionalGroupRecord& r) { r.pre_maintenance_state_revision = 12u; },
        [](FunctionalGroupRecord& r) { r.state_revision = 12u; },
        [](FunctionalGroupRecord& r) { r.extension_map_revision = 3u; },
        [](FunctionalGroupRecord& r) { r.geometry_revision.snapshot_revision_key = 0u; },
        [](FunctionalGroupRecord& r) { r.cut_topology_revision = 0u; },
        [](FunctionalGroupRecord& r) { r.values[0] = RecordValue{}; },
        [](FunctionalGroupRecord& r) { r.values[1] = RecordValue(std::numeric_limits<Real>::infinity()); },
    };
    for (std::size_t i = 0; i < provenance.size(); ++i) {
        auto records = group();
        provenance[i](records[2]);
        EXPECT_EQ(refusal(records), "invalid_argument inconsistent") << i;
    }
    // Form 1: a second owner, at its row; no owner.
    auto records = group();
    records[2] = record(5, {.surface = 0.5, .wall = 1.0, .owned = 1.0});
    EXPECT_EQ(refusal(records), "invalid_argument one owner");
    records = group();
    records[0] = record(2, {.surface = 1.5, .wall = 0.25, .owned_rate = 0.75});
    EXPECT_EQ(refusal(records), "invalid_argument one owner");
    // Form 6: a sum that is not finite (complete or not), and a value against its flags.
    records = group();
    records[1] = record(3, {.surface = 2.0, .wall = std::numeric_limits<Real>::max(), .rate_a = 1.0, .rate_b = 2.0});
    records[2] = record(5, {.surface = 0.5, .wall = std::numeric_limits<Real>::max()});
    EXPECT_EQ(refusal(records), "invalid_argument inadmissible");
    records = group();
    records[1] = record(3, {.surface = 2.0, .wall = 0.5, .rate_a = std::numeric_limits<Real>::max(),
                            .rate_b = std::numeric_limits<Real>::max()});
    EXPECT_EQ(refusal(records), "invalid_argument inadmissible") << "an incomplete sum that is not finite";
    records = group();
    records[0] = record(2, {.surface = 1.5, .wall = 0.25, .owned = -1.0});
    EXPECT_EQ(refusal(records), "invalid_argument inadmissible");
    records = group();
    records[0] = record(2, {.surface = 1.5, .wall = 0.25, .owned = 3.0, .owned_rate = -0.5});
    EXPECT_EQ(refusal(records), "invalid_argument inadmissible");
    records = group();
    records[1].stages.front().values[0] = RecordValue(-0.25);
    EXPECT_EQ(refusal(records), "invalid_argument inadmissible");
}

TEST(EnergyBalanceStepParticipant, TwoDefectsGiveTheDocumentedFirst)
{
    const auto big = std::numeric_limits<Real>::max();
    // A provenance defect with a second owner, and with a sum that is not finite: the provenance.
    auto records = group();
    records[1] = record(3, {.surface = 2.0, .wall = 0.5, .owned = 1.0});
    records[2].stamp.step = 5u;
    EXPECT_EQ(refusal(records), "invalid_argument inconsistent");
    records = group();
    records[1] = record(3, {.surface = 2.0, .wall = big});
    records[2] = record(5, {.surface = 0.5, .wall = big});
    records[2].cut_topology_revision = 0u;
    EXPECT_EQ(refusal(records), "invalid_argument inconsistent");
    // A second owner with a sum that is not finite: the owner, at its row.
    records = group();
    records[1] = record(3, {.surface = 2.0, .wall = big, .owned = 1.0});
    records[2] = record(5, {.surface = 0.5, .wall = big});
    EXPECT_EQ(refusal(records), "invalid_argument one owner");
    // No owner with a sum that is not finite: the sum (the readouts run before the owner check).
    records = group();
    records[0] = record(2, {.surface = 1.5, .wall = 0.25});
    records[1] = record(3, {.surface = 2.0, .wall = big});
    records[2] = record(5, {.surface = 0.5, .wall = big});
    EXPECT_EQ(refusal(records), "invalid_argument inadmissible");
}

} // namespace
