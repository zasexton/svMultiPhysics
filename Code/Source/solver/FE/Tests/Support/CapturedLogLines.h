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
 * console precision and appends the console line that follows it, so a
 * golden also shows the precision the code leaves on the console stream.
 * withoutDiagnostics drops the records of host measurements, and
 * lineFieldValue reads one key=value field of a captured line.
 * expectSameLines compares lines with their golden and, on a difference,
 * names the first differing line and prints the actual lines as the string
 * literals of a golden.
 *
 * The goldens assume the CTest environment: FE_LOG_LEVEL at INFO or lower and
 * FE_LOG_CONSOLE not disabled, so that the INFO records reach standard
 * output, and SVMP_OOP_SOLVER_TRACE unset, which otherwise makes every rank
 * print what only rank 0 prints (rank_log::oopShouldLog); a golden of a rank
 * scope skips where it is set (rank_log::oopTraceEnabled).
 */

#include "FE/Core/RankLog.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <initializer_list>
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

/**
 * @brief @p lines without the record lines whose diagnostic is one of
 *        @p diagnostics.
 *
 * For records of host measurements, which a byte golden cannot hold: for
 * example the process memory that an assembly reports in builds with
 * assembly timing (diagnostic=process_memory).  A record line names its
 * diagnostic as " diagnostic=<word>", followed by a space or the end of the
 * line; other lines are kept, in order.
 */
inline std::vector<std::string> withoutDiagnostics(std::vector<std::string> lines,
                                                   std::initializer_list<std::string_view> diagnostics)
{
    std::erase_if(lines, [&](const std::string& line) {
        for (const auto diagnostic : diagnostics) {
            const std::string key = " diagnostic=" + std::string(diagnostic);
            const auto at = line.find(key);
            if (at != std::string::npos && (at + key.size() == line.size() || line[at + key.size()] == ' ')) {
                return true;
            }
        }
        return false;
    });
    return lines;
}

/**
 * @brief The text of the field @p key of a captured line ("" when the line
 *        has no such field).
 *
 * A record and a manifest print each field as " <key>=<value>" with a value
 * free of spaces, so the value runs from after the '=' to the next space or
 * the end of the line.  A key is matched whole: " step=" does not match
 * " prospective_step=".
 */
inline std::string lineFieldValue(std::string_view line, std::string_view key)
{
    const std::string needle = " " + std::string(key) + "=";
    const auto at = line.find(needle);
    if (at == std::string_view::npos) {
        return {};
    }
    const auto begin = at + needle.size();
    const auto end = line.find(' ', begin);
    return std::string(line.substr(begin, end == std::string_view::npos ? std::string_view::npos : end - begin));
}

/// The console line capturedLogLinesAfterPrecisionChange appends on the
/// printing rank: 0.1 at 17 significant digits.
inline constexpr const char* kConsoleLineAfterPrecisionChange = "0.10000000000000001";

/// The stream's default precision (std::ios_base: 6 significant digits).
inline constexpr int kDefaultConsolePrecision = 6;

/// The console line capturedLogLinesAfterPrecisionChange appends on the
/// printing rank when the stream is at its default precision: 0.1 at 6
/// significant digits.
inline constexpr const char* kConsoleLineAtDefaultPrecision = "0.1";

/**
 * @brief The lines @p emit prints after the console stream is set to
 *        @p precision digits (17 unless given), then one console line: 0.1
 *        as that stream prints it after @p emit.
 *
 * A console line printed after a record keeps the precision set before the
 * record: a record never changes the console stream's state.  Code that sets
 * the precision for the console lines that follow it relies on this, so a
 * golden of the record also pins the next console line
 * (kConsoleLineAfterPrecisionChange on the printing rank).  Started at
 * kDefaultConsolePrecision, the appended line instead shows whether @p emit
 * set the precision: kConsoleLineAfterPrecisionChange if it set 17 digits,
 * kConsoleLineAtDefaultPrecision if it left the stream alone.  The stream's
 * precision is restored afterwards.  If @p emit throws, the capture ends,
 * the captured output is written back to standard output (it shows where
 * the code stopped) and the exception propagates.
 */
template <class Emit>
std::vector<std::string> capturedLogLinesAfterPrecisionChange(Emit&& emit, int precision = 17)
{
    auto& console = rank_log::oopCout();
    const auto saved = std::cout.precision();
    console << std::setprecision(precision);
    ::testing::internal::CaptureStdout();
    try {
        std::forward<Emit>(emit)();
    } catch (...) {
        const auto output = ::testing::internal::GetCapturedStdout();
        std::cout.precision(saved);
        std::cout << output << std::flush;
        throw;
    }
    console << 0.1 << '\n';
    auto lines = capturedLogLines(::testing::internal::GetCapturedStdout());
    std::cout.precision(saved);
    return lines;
}

/**
 * @brief What @p emit prints to standard output, captured.  If @p emit
 *        throws, the capture ends, the captured output is written back to
 *        standard output and the exception propagates.
 */
template <class Emit>
std::string capturedOutput(Emit&& emit)
{
    ::testing::internal::CaptureStdout();
    try {
        std::forward<Emit>(emit)();
    } catch (...) {
        std::cout << ::testing::internal::GetCapturedStdout() << std::flush;
        throw;
    }
    return ::testing::internal::GetCapturedStdout();
}

/**
 * @brief Expects @p actual to equal @p expected line for line.
 *
 * On a difference it reports @p what, both line counts, the first differing
 * line of each, and every line of @p actual as a quoted string literal, one per
 * line, so that the whole actual text is shown (gtest prints at most 32
 * elements of a container) and can be read as a golden.
 */
inline void expectSameLines(const std::vector<std::string>& actual, const std::vector<std::string>& expected,
                            const std::string& what)
{
    if (actual == expected) {
        return;
    }
    std::size_t first = 0;
    while (first < actual.size() && first < expected.size() && actual[first] == expected[first]) {
        ++first;
    }
    std::string listing;
    for (const auto& line : actual) {
        listing += "    \"";
        for (const char c : line) {
            if (c == '"' || c == '\\') {
                listing += '\\';
            }
            listing += c;
        }
        listing += "\",\n";
    }
    ADD_FAILURE() << what << ": " << actual.size() << " lines, expected " << expected.size()
                  << "; first difference at line " << first << ":\n  actual:   "
                  << (first < actual.size() ? actual[first] : std::string("<none>"))
                  << "\n  expected: " << (first < expected.size() ? expected[first] : std::string("<none>"))
                  << "\nactual lines:\n"
                  << listing;
}

} // namespace svmp::FE::test

#endif // SVMP_FE_TESTS_SUPPORT_CAPTURED_LOG_LINES_H
