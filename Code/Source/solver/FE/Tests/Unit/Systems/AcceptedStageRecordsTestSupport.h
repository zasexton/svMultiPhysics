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

} // namespace svmp::FE::systems::accepted_group_test

#endif // SVMP_FE_TESTS_SYSTEMS_ACCEPTED_STAGE_RECORDS_TEST_SUPPORT_H
