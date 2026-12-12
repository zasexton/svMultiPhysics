/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TESTS_SYSTEMS_ACCEPTED_STAGE_RECORDS_TEST_SUPPORT_H
#define SVMP_FE_TESTS_SYSTEMS_ACCEPTED_STAGE_RECORDS_TEST_SUPPORT_H

/**
 * @file AcceptedStageRecordsTestSupport.h
 * @brief Shared pieces of the accepted-stage record tests, serial and MPI.
 */

#include "Core/FEException.h"
#include "Systems/AcceptedStageRecords.h"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace svmp::FE::systems::accepted_group_test {

// ---- The exception a call throws ----

/// The exception @p work throws, as (kind, message): "invalid_argument" for
/// an InvalidArgumentException (its message()), "runtime" for a
/// std::runtime_error, "other" for anything else, "none" when nothing is
/// thrown.
template <class Work>
std::pair<std::string, std::string> thrownBy(Work&& work)
{
    try {
        std::forward<Work>(work)();
    } catch (const InvalidArgumentException& error) {
        return {"invalid_argument", error.message()};
    } catch (const std::runtime_error& error) {
        return {"runtime", error.what()};
    } catch (...) {
        return {"other", ""};
    }
    return {"none", ""};
}

/// What thrownBy reports for an InvalidArgumentException with @p text.
inline std::pair<std::string, std::string> invalidArgument(const char* text)
{
    return {"invalid_argument", text};
}

/// What thrownBy reports for a std::runtime_error with @p text.
inline std::pair<std::string, std::string> runtimeError(const char* text)
{
    return {"runtime", text};
}

// ---- The agreed word preflight ----

/// Every text of an agreed word preflight, each one distinct.
inline constexpr AgreedRecordWordsTexts kPreflightTexts{
    .phase = "test/preflight",
    .remote_failure = "test: another rank rejected the words",
    .opaque_words = "test: opaque words",
    .word_count = "test: word count",
    .consensus = {.count_minimum_phase = "test/count_min",
                  .count_maximum_phase = "test/count_max",
                  .minimum_phase = "test/min",
                  .maximum_phase = "test/max",
                  .count_differs = "test: word counts differ",
                  .words_differ = "test: words differ"}};

// ---- A record store and its staging ----

// Each declaration has a key; each record carries its key, the stamp it was
// staged for, one value and one rank-local provenance word that its
// canonical words exclude.

struct GroupDeclaration {
    int key{0};
    /// The declaration holds a value without cross-rank identity.
    bool opaque{false};
};

struct GroupRecord {
    int key{0};
    AcceptedGroupStamp stamp{};
    double value{0.0};
    /// Rank-local provenance: not a canonical word.
    std::uint64_t local_provenance{0};
};

using GroupStore = AcceptedStageRecordStore<GroupDeclaration, GroupRecord>;

inline constexpr const char* kStagePhase = "test/stage";
inline constexpr const char* kStageRemote = "test: another rank failed staging";
inline constexpr const char* kStageOverflow = "test: history would overflow";

/// The two declarations of the tests, keys 1 and 2.
inline void declareTwo(AcceptedStageRecords<GroupStore>& records)
{
    records.declare(GroupDeclaration{.key = 1});
    records.declare(GroupDeclaration{.key = 2});
}

/// The stamp of step @p step: time 0.5 step, step length 0.5.
inline AcceptedGroupStamp stampOfStep(std::uint64_t step)
{
    return {.step = step, .time = 0.5 * static_cast<double>(step), .dt = 0.5};
}

/// A group for the two declarations, staged for @p stamp.
inline std::vector<GroupRecord> groupFor(const AcceptedGroupStamp& stamp,
                                         double value = 1.0,
                                         std::uint64_t local_provenance = 0u)
{
    return {GroupRecord{.key = 1, .stamp = stamp, .value = value,
                        .local_provenance = local_provenance},
            GroupRecord{.key = 2, .stamp = stamp, .value = -value,
                        .local_provenance = local_provenance}};
}

// ---- The family of the commit ----

inline constexpr const char* kAdmissible = "test: accepted stamp is not admissible";
inline constexpr const char* kInconsistent = "test: pending record is inconsistent";

/// The family of GroupStore.  Words: a declaration appends its key, a record
/// its key and the bits of its value.  The test switches its checks rank by
/// rank, so that each one can fail on one rank only.
struct GroupFamily {
    /// A zero step length is admissible (a positive one always is).
    bool admits_zero_step_length{false};
    /// requireConsistent throws kInconsistent.
    bool refuses_consistency{false};
    /// recordWords appends one more word.
    bool appends_extra_word{false};
    /// recordWords appends the value's bits with the lowest bit flipped.
    bool flips_value_word{false};

    bool declarationWords(record_support::MeshBoundaryConsensusTokens& words,
                          const GroupDeclaration& declaration) const
    {
        record_support::appendMeshBoundaryIntegral(words, declaration.key);
        return declaration.opaque;
    }
    bool recordWords(record_support::MeshBoundaryConsensusTokens& words,
                     const GroupRecord& record) const
    {
        record_support::appendMeshBoundaryIntegral(words, record.key);
        const auto value_word = std::bit_cast<std::uint64_t>(record.value);
        record_support::appendMeshBoundaryToken(
            words, flips_value_word ? value_word ^ 1u : value_word);
        if (appends_extra_word) {
            record_support::appendMeshBoundaryToken(words, 0u);
        }
        return false;
    }
    void requireAdmissible(const AcceptedGroupStamp& stamp) const
    {
        FE_THROW_IF(
            !std::isfinite(stamp.time) || !std::isfinite(stamp.dt) ||
                stamp.dt < 0.0 ||
                (stamp.dt == 0.0 && !admits_zero_step_length),
            InvalidArgumentException,
            kAdmissible);
    }
    AcceptedGroupStamp stampOf(const GroupRecord& record) const
    {
        return record.stamp;
    }
    void requireConsistent(const GroupRecord& pending,
                           const GroupDeclaration& declaration,
                           const GroupRecord& first) const
    {
        FE_THROW_IF(
            refuses_consistency || pending.key != declaration.key ||
                pending.stamp != first.stamp,
            InvalidArgumentException,
            kInconsistent);
    }
    bool sameLocalProvenance(const GroupRecord& pending,
                             const GroupRecord& accepted) const
    {
        return pending.local_provenance == accepted.local_provenance;
    }
};

/// Every text of the commit, each one distinct.
inline constexpr AcceptedGroupTexts kGroupTexts{
    .busy = "test: busy",
    .incomplete_group = "test: incomplete group",
    .stamp_mismatch = "test: stamp mismatch",
    .incomplete_history = "test: incomplete history",
    .step_order = "test: step order",
    .time_order = "test: time order",
    .replay_differs = "test: replay differs",
    .unreserved = "test: unreserved",
    .preflight = kPreflightTexts,
    .publish_phase = "test/publish",
    .publish_remote = "test: another rank failed publication"};

// ---- The provenance of an accepted stage ----

/// A record of an accepted stage: its provenance and a payload of its own,
/// which the endpoint binding leaves alone.
struct ProvenanceStage : AcceptedStageProvenance {
    int payload{0};
};

/// Every text of an endpoint binding, each one distinct.
inline constexpr EndpointBindingTexts kEndpointBindingTexts{
    .endpoint_revision = "test: endpoint revision",
    .coverage = "test: stage count",
    .storage_phase = "test/bound_revision_storage",
    .stage_revision = "test: stage revision"};
/// The texts of an endpoint check.
inline constexpr const char* kStateRevisionDisagreement = "test: state revisions differ";
inline constexpr const char* kEndpointChanged = "test: endpoint changed";

/// One stage per level of @p levels, reconstructed from the previous
/// revision 3 and the endpoint revision 5 on the snapshot 7 at @p state, its
/// payload its index.
inline std::vector<ProvenanceStage> provenanceStages(
    std::span<const OperatorStageMeasurementMetadata> levels,
    std::span<const Real> state)
{
    std::vector<ProvenanceStage> stages;
    for (std::size_t index = 0u; index < levels.size(); ++index) {
        ProvenanceStage stage;
        stage.stage_level = levels[index];
        stage.previous_state_revision = 3u;
        stage.endpoint_state_revision = 5u;
        stage.geometry_revision.snapshot_revision_key = 7u;
        stage.stage_state_revision =
            acceptedStageRevision(3u, 5u, 7u, stage.stage_level, state);
        stage.payload = static_cast<int>(index);
        stages.push_back(stage);
    }
    return stages;
}

} // namespace svmp::FE::systems::accepted_group_test

#endif // SVMP_FE_TESTS_SYSTEMS_ACCEPTED_STAGE_RECORDS_TEST_SUPPORT_H
