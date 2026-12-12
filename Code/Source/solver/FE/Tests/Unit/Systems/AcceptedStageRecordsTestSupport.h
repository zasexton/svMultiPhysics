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
#include <cstdint>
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

} // namespace svmp::FE::systems::accepted_group_test

#endif // SVMP_FE_TESTS_SYSTEMS_ACCEPTED_STAGE_RECORDS_TEST_SUPPORT_H
