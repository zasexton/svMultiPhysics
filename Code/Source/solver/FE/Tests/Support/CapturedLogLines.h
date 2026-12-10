/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TESTS_SUPPORT_CAPTURED_LOG_LINES_H
#define SVMP_FE_TESTS_SUPPORT_CAPTURED_LOG_LINES_H

/**
 * @file CapturedLogLines.h
 * @brief Captured standard output as the lines a byte golden compares.
 *
 * The FE logger prints "[hh:mm:ss.mmm] [R<rank>] [<LEVEL>] <line>"
 * (Logger::format_message).  The time stamp is the host clock, and the rank
 * prefix appears only once MPI is initialized, so neither belongs in a
 * golden: both are removed, and the level and the line are kept.  A line
 * written to the console stream directly (rank_log::oopCout) has neither
 * prefix and is kept as it is, in the order it was written.
 *
 *   testing::internal::CaptureStdout();
 *   ...                                   // code that logs
 *   const auto lines =
 *       test::capturedLogLines(testing::internal::GetCapturedStdout());
 *
 * capturedLogLinesAfterPrecisionChange runs the code after a change of the
 * console precision and appends the console line that follows it.
 *
 * The goldens assume the CTest environment: FE_LOG_LEVEL at INFO or lower and
 * FE_LOG_CONSOLE not disabled, so that the INFO records reach standard
 * output, and SVMP_OOP_SOLVER_TRACE unset, which otherwise makes every rank
 * print what only rank 0 prints (rank_log::oopShouldLog).
 */

#include "FE/Core/RankLog.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp::FE::test {

/// The lines of @p output, each without the logger's time stamp and rank prefix.
inline std::vector<std::string> capturedLogLines(std::string_view output)
{
    const auto digits = [](std::string_view text, std::size_t begin, std::size_t count) {
        if (text.size() < begin + count) {
            return false;
        }
        for (std::size_t i = begin; i < begin + count; ++i) {
            if (text[i] < '0' || text[i] > '9') {
                return false;
            }
        }
        return true;
    };
    std::vector<std::string> lines;
    std::size_t begin = 0;
    while (begin < output.size()) {
        auto end = output.find('\n', begin);
        if (end == std::string_view::npos) {
            end = output.size();
        }
        auto line = output.substr(begin, end - begin);
        // "[hh:mm:ss.mmm] "
        if (line.size() >= 15 && line[0] == '[' && digits(line, 1, 2) && line[3] == ':' && digits(line, 4, 2) &&
            line[6] == ':' && digits(line, 7, 2) && line[9] == '.' && digits(line, 10, 3) && line[13] == ']' &&
            line[14] == ' ') {
            line.remove_prefix(15);
        }
        // "[R<rank>] "
        if (line.size() >= 5 && line[0] == '[' && line[1] == 'R' && digits(line, 2, 1)) {
            std::size_t close = 2;
            while (digits(line, close, 1)) {
                ++close;
            }
            if (line.size() > close + 1 && line[close] == ']' && line[close + 1] == ' ') {
                line.remove_prefix(close + 2);
            }
        }
        lines.emplace_back(line);
        begin = end + 1;
    }
    return lines;
}

/// The console line capturedLogLinesAfterPrecisionChange appends on the
/// printing rank: 0.1 at 17 significant digits.
inline constexpr const char* kConsoleLineAfterPrecisionChange = "0.10000000000000001";

/**
 * @brief The lines @p emit prints after the console stream is set to 17
 *        digits, then one console line: 0.1 as that stream prints it.
 *
 * A console line printed after a record keeps the precision set before the
 * record: a record never changes the console stream's state.  Code that sets
 * the precision for the console lines that follow it relies on this, so a
 * golden of the record also pins the next console line
 * (kConsoleLineAfterPrecisionChange on the printing rank).  The stream's
 * precision is restored afterwards.
 */
template <class Emit>
std::vector<std::string> capturedLogLinesAfterPrecisionChange(Emit&& emit)
{
    auto& console = rank_log::oopCout();
    const auto saved = std::cout.precision();
    console << std::setprecision(17);
    ::testing::internal::CaptureStdout();
    std::forward<Emit>(emit)();
    console << 0.1 << '\n';
    auto lines = capturedLogLines(::testing::internal::GetCapturedStdout());
    std::cout.precision(saved);
    return lines;
}

} // namespace svmp::FE::test

#endif // SVMP_FE_TESTS_SUPPORT_CAPTURED_LOG_LINES_H
