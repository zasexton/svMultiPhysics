/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

// Logger level configuration tests.
//
// FE_LOG_LEVEL is read when the logger singleton is first used, so the
// environment-driven case runs in its own process: CTest registers
// FE_Core_Logger_Environment_Tests, which runs LoggerEnvironment.* with
// FE_LOG_LEVEL=WARNING.  In the plain FE_Core_Tests run (variable unset) that
// suite skips and LoggerDefaults checks that the default level is unchanged.
//
// The test only uses header-inline Logger API plus parse_log_level(), mirroring
// a solver binary that links the static FE library.

#include <gtest/gtest.h>

#include "Core/Logger.h"
#include "Core/LogRecord.h"
#include "Core/RankLog.h"
#include "Tests/Support/CapturedLogLines.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace svmp {
namespace FE {
namespace test {

namespace {

constexpr const char* kProbeTag = "svmp-logger-level-probe";

std::atomic<int> g_info_probes{0};
std::atomic<int> g_warning_probes{0};

void installProbeCounterOnce()
{
    static std::once_flag once;
    std::call_once(once, []() {
        Logger::instance().add_handler([](const LogMessage& msg) {
            if (msg.message.find(kProbeTag) == std::string::npos) {
                return;
            }
            if (msg.level == LogLevel::INFO) {
                g_info_probes.fetch_add(1);
            } else if (msg.level == LogLevel::WARNING) {
                g_warning_probes.fetch_add(1);
            }
        });
    });
}

[[nodiscard]] const char* envLogLevel()
{
    return std::getenv("FE_LOG_LEVEL");
}

} // namespace

TEST(LoggerLevelParsing, AcceptsDocumentedNamesCaseInsensitively)
{
    EXPECT_EQ(parse_log_level("DEBUG"), LogLevel::DEBUG);
    EXPECT_EQ(parse_log_level("info"), LogLevel::INFO);
    EXPECT_EQ(parse_log_level("WARNING"), LogLevel::WARNING);
    EXPECT_EQ(parse_log_level("warn"), LogLevel::WARNING);
    EXPECT_EQ(parse_log_level("Error"), LogLevel::ERROR);
    EXPECT_EQ(parse_log_level("CRITICAL"), LogLevel::CRITICAL);
    EXPECT_EQ(parse_log_level("crit"), LogLevel::CRITICAL);
    EXPECT_EQ(parse_log_level("off"), LogLevel::OFF);

    EXPECT_FALSE(parse_log_level("").has_value());
    EXPECT_FALSE(parse_log_level("verbose").has_value());
    EXPECT_FALSE(parse_log_level("WARNINGS").has_value());
}

TEST(LoggerDefaults, DefaultLevelIsInfoWithoutEnvironment)
{
    if (envLogLevel() != nullptr) {
        GTEST_SKIP() << "FE_LOG_LEVEL is set in this environment";
    }

    auto& logger = Logger::instance();
    installProbeCounterOnce();
    EXPECT_EQ(logger.get_level(), LogLevel::INFO);

    const int info_before = g_info_probes.load();
    testing::internal::CaptureStdout();
    FE_LOG_INFO(std::string(kProbeTag) + " default-info");
    const std::string out = testing::internal::GetCapturedStdout();
    EXPECT_EQ(g_info_probes.load(), info_before + 1);
    EXPECT_NE(out.find(std::string(kProbeTag) + " default-info"), std::string::npos) << out;
}

TEST(LoggerEnvironment, WarningLevelFromEnvironmentSuppressesInfo)
{
    const char* env = envLogLevel();
    if (env == nullptr || parse_log_level(env) != LogLevel::WARNING) {
        GTEST_SKIP() << "runs as FE_Core_Logger_Environment_Tests with FE_LOG_LEVEL=WARNING";
    }

    auto& logger = Logger::instance();
    installProbeCounterOnce();
    ASSERT_EQ(logger.get_level(), LogLevel::WARNING);

    const int info_before = g_info_probes.load();
    const int warning_before = g_warning_probes.load();

    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    FE_LOG_INFO(std::string(kProbeTag) + " suppressed-info");
    FE_LOG_WARNING(std::string(kProbeTag) + " emitted-warning");
    const std::string err = testing::internal::GetCapturedStderr();
    const std::string out = testing::internal::GetCapturedStdout();

    EXPECT_EQ(g_info_probes.load(), info_before);
    EXPECT_EQ(g_warning_probes.load(), warning_before + 1);
    EXPECT_EQ(out.find("suppressed-info"), std::string::npos) << out;
    EXPECT_EQ(err.find("suppressed-info"), std::string::npos) << err;
    EXPECT_NE(err.find("emitted-warning"), std::string::npos) << err;

    // An explicit set_level() made after start-up still takes precedence.
    logger.set_level(LogLevel::INFO);
    testing::internal::CaptureStdout();
    FE_LOG_INFO(std::string(kProbeTag) + " explicit-info");
    const std::string explicit_out = testing::internal::GetCapturedStdout();
    logger.set_level(LogLevel::WARNING);
    EXPECT_EQ(g_info_probes.load(), info_before + 1);
    EXPECT_NE(explicit_out.find("explicit-info"), std::string::npos) << explicit_out;
}

TEST(LogRecord, PrintsItsOwnerMessageAndFieldsInOrder)
{
    LogRecord record("Owner", "installed a term");
    record.integer("marker", 7)
        .quoted("level_set_field", "level_set")
        .text("form", "a_b")
        .fixed("mobility", 0.25)
        .general("calibration", 0.01)
        .general("cap", 2.5)
        .integer("count", std::size_t{3});
    EXPECT_EQ(record.str(),
              "Owner: installed a term marker=7 level_set_field='level_set' form=a_b mobility=0.250000 "
              "calibration=0.01 cap=2.5 count=3");
    EXPECT_EQ(record.level(), LogLevel::INFO);
    ASSERT_EQ(record.fields().size(), 7u);
    EXPECT_EQ(record.fields()[1].key, "level_set_field");
    EXPECT_TRUE(record.fields()[1].quoted);

    // Without a message the fields follow the owner; without fields the message is the line.
    EXPECT_EQ(LogRecord("Owner").text("diagnostic", "d").text("status", "declared").str(),
              "Owner: diagnostic=d status=declared");
    EXPECT_EQ(LogRecord("Owner", "free text", LogLevel::WARNING).str(), "Owner: free text");
}

TEST(LogRecord, IsLoggedAtItsLevel)
{
    testing::internal::CaptureStderr();
    logRecord(LogRecord("svmp-log-record-probe", "line", LogLevel::WARNING).integer("n", 1));
    logRecords(std::vector<LogRecord>{LogRecord("svmp-log-record-probe", "", LogLevel::WARNING).text("a", "b"),
                                      LogRecord("svmp-log-record-probe", "last", LogLevel::WARNING)});
    const std::string err = testing::internal::GetCapturedStderr();
    const auto first = err.find("[WARN] svmp-log-record-probe: line n=1\n");
    const auto second = err.find("[WARN] svmp-log-record-probe: a=b\n");
    const auto third = err.find("[WARN] svmp-log-record-probe: last\n");
    EXPECT_NE(first, std::string::npos) << err;
    EXPECT_NE(second, std::string::npos) << err;
    EXPECT_NE(third, std::string::npos) << err;
    EXPECT_LT(first, second);
    EXPECT_LT(second, third);
}

TEST(LogRecord, WritesRealsInTheShortestRoundTripText)
{
    EXPECT_EQ(LogRecord::shortestReal(0.26), "0.26");
    EXPECT_EQ(LogRecord::shortestReal(1.0e-05), "1e-05");
    EXPECT_EQ(LogRecord::shortestReal(2.0), "2");
    EXPECT_EQ(LogRecord::shortestReal(0.1 + 0.2), "0.30000000000000004");
    EXPECT_EQ(LogRecord::shortestReal(1.0e16), "1e+16");
    EXPECT_EQ(LogRecord::shortestReal(std::numeric_limits<Real>::quiet_NaN()), "nan");
    EXPECT_EQ(LogRecord::shortestReal(-std::numeric_limits<Real>::infinity()), "-inf");
    // The text reads back to the same double.
    for (const Real value : {0.50707106781186551, 5.50265214346803738e-04, 129.81019335983763, -3.2e-300}) {
        EXPECT_EQ(std::stod(LogRecord::shortestReal(value)), value);
    }
    EXPECT_EQ(LogRecord("Owner").real("x", 0.26).optionalReal("y", std::nullopt).boolean("z", true).str(),
              "Owner: x=0.26 y=none z=true");
    // value() writes by type.
    EXPECT_EQ(LogRecord("Owner")
                  .value("b", false)
                  .value("n", std::uint64_t{7})
                  .value("x", 0.5)
                  .value("w", std::string("word"))
                  .str(),
              "Owner: b=false n=7 x=0.5 w=word");
}

// A tuple of reals is "(" + the shortest texts joined by "," + ")": for
// three components, the characters of the inline concatenation it replaces,
// with each special value in each position.
TEST(LogRecord, WritesATupleOfShortestRealsAsTheInlineConcatenation)
{
    const std::vector<Real> specials{-0.0,
                                     std::numeric_limits<Real>::quiet_NaN(),
                                     std::numeric_limits<Real>::infinity(),
                                     -std::numeric_limits<Real>::infinity(),
                                     0.1,
                                     1.0e300};
    const auto inline_text = [](const std::array<Real, 3>& x) {
        return "(" + LogRecord::shortestReal(x[0]) + "," + LogRecord::shortestReal(x[1]) + "," +
               LogRecord::shortestReal(x[2]) + ")";
    };
    for (std::size_t position = 0; position < 3u; ++position) {
        for (const Real special : specials) {
            std::array<Real, 3> x{0.26, -9.81, 2.0};
            x[position] = special;
            EXPECT_EQ(LogRecord::shortestRealTuple(std::span<const Real>(x.data(), 3)), inline_text(x));
        }
    }
    EXPECT_EQ(LogRecord::shortestRealTuple(std::vector<Real>{-0.0, 0.1, 1.0e300}), "(-0,0.1,1e+300)");
    EXPECT_EQ(LogRecord::shortestRealTuple(std::vector<Real>{0.5}), "(0.5)");
    EXPECT_EQ(LogRecord::shortestRealTuple(std::span<const Real>{}), "()");
}

// A list of reals is the shortest texts joined by ",": the characters of the
// loop FESystem's trace lines joined them with, for one to four values with
// each special value in each position, and empty for no values; a tuple is
// that list in parentheses.
TEST(LogRecord, JoinsAListOfShortestRealsAsTheLoopItReplaces)
{
    const auto loop_text = [](std::span<const Real> x) {
        std::string out;
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (i > 0) {
                out += ',';
            }
            out += LogRecord::shortestReal(static_cast<Real>(x[i]));
        }
        return out;
    };
    const std::array<Real, 6> specials{-0.0,
                                       std::numeric_limits<Real>::quiet_NaN(),
                                       std::numeric_limits<Real>::infinity(),
                                       -std::numeric_limits<Real>::infinity(),
                                       0.1,
                                       1.0e300};
    for (std::size_t size = 1; size <= 4u; ++size) {
        for (std::size_t position = 0; position < size; ++position) {
            for (const Real special : specials) {
                std::vector<Real> x{0.26, -9.81, 2.0, 5.5e-04};
                x.resize(size);
                x[position] = special;
                EXPECT_EQ(LogRecord::shortestRealList(x), loop_text(x));
                EXPECT_EQ(LogRecord::shortestRealTuple(x), "(" + loop_text(x) + ")");
            }
        }
    }
    EXPECT_EQ(LogRecord::shortestRealList(std::span<const Real>{}), "");
    EXPECT_EQ(LogRecord::shortestRealList(std::vector<Real>{0.5}), "0.5");
    EXPECT_EQ(LogRecord::shortestRealList(std::vector<Real>{-0.0, 0.1, 1.0e300}), "-0,0.1,1e+300");
}

TEST(LogRecord, PutsTheDiagnosticFirstAndPrintsChildLines)
{
    LogRecord record("Owner", "accepted record");
    record.integer("accepted_step", 3).integer("interface_marker", 7).real("area", 0.5).diagnostic("record_history");
    for (const int wall : {1, 4}) {
        record.child("record_wall_history", {"accepted_step", "interface_marker"})
            .integer("wall_marker", wall)
            .real("wetted_area", 0.25 * wall);
    }
    EXPECT_EQ(record.str(), "Owner: accepted record diagnostic=record_history accepted_step=3 interface_marker=7 area=0.5");
    const std::vector<std::string> expected{
        "Owner: accepted record diagnostic=record_history accepted_step=3 interface_marker=7 area=0.5",
        "Owner: accepted record diagnostic=record_wall_history accepted_step=3 interface_marker=7 wall_marker=1 "
        "wetted_area=0.25",
        "Owner: accepted record diagnostic=record_wall_history accepted_step=3 interface_marker=7 wall_marker=4 "
        "wetted_area=1",
    };
    EXPECT_EQ(record.lines(), expected);
    // A second diagnostic replaces the first.
    EXPECT_EQ(LogRecord("Owner").diagnostic("a").text("k", "v").diagnostic("b").str(), "Owner: diagnostic=b k=v");

    // Printed in order at the record's level (WARNING: stderr); a root-only record prints on rank 0.
    LogRecord warning("svmp-log-record-child-probe", "", LogLevel::WARNING);
    warning.integer("step", 2).diagnostic("probe");
    warning.child("probe_point", {"step"}).integer("point", 0);
    testing::internal::CaptureStderr();
    logRecord(warning.rootOnly());
    const std::string err = testing::internal::GetCapturedStderr();
    const auto parent = err.find("[WARN] svmp-log-record-child-probe: diagnostic=probe step=2\n");
    const auto child = err.find("[WARN] svmp-log-record-child-probe: diagnostic=probe_point step=2 point=0\n");
    EXPECT_NE(parent, std::string::npos) << err;
    EXPECT_NE(child, std::string::npos) << err;
    EXPECT_LT(parent, child);
}

// A child copies the identifying keys from a runtime list exactly as from a
// braced list: in the listed order (not the parent's), the first field of a
// repeated key, a key the parent lacks skipped; a root-only parent's child is
// root-only.
TEST(LogRecord, ChildCopiesIdentifyingKeysFromARuntimeList)
{
    const auto parent = [] {
        LogRecord record("Owner", "keyed");
        record.integer("step", 3).text("kind", "first").integer("marker", 7).text("kind", "second");
        return record;
    };
    LogRecord braced = parent();
    braced.child("row", {"marker", "missing", "kind", "step"}).integer("value", 1);
    LogRecord runtime = parent();
    const std::vector<std::string> owned{"marker", "missing", "kind", "step"};
    const std::vector<std::string_view> keys(owned.begin(), owned.end());
    runtime.child("row", std::span<const std::string_view>(keys)).integer("value", 1);
    const std::vector<std::string> expected{
        "Owner: keyed step=3 kind=first marker=7 kind=second",
        "Owner: keyed diagnostic=row marker=7 kind=first step=3 value=1",
    };
    EXPECT_EQ(braced.lines(), expected);
    EXPECT_EQ(runtime.lines(), expected);

    // An empty list copies no field; the flag of a root-only parent is copied.
    LogRecord root_only("Owner");
    root_only.integer("step", 1).rootOnly();
    auto& line = root_only.child("row", std::span<const std::string_view>{}).integer("value", 2);
    EXPECT_TRUE(line.isRootOnly());
    EXPECT_EQ(root_only.lines(), (std::vector<std::string>{"Owner: step=1", "Owner: diagnostic=row value=2"}));
}

// The lines a byte golden compares (Tests/Support/CapturedLogLines.h): the
// logger's time stamp and rank prefix go, the level and the record line stay,
// and a console line written between two records keeps its place and bytes.
TEST(LogRecord, CapturedLinesKeepTheLevelAndTheLineOnly)
{
    LogRecord record("svmp-log-record-capture-probe", "captured");
    record.integer("step", 4).diagnostic("probe");
    record.child("probe_point", {"step"}).real("x", 0.1);
    testing::internal::CaptureStdout();
    logRecord(record);
    rank_log::oopCout() << "console line\n";
    logRecord(LogRecord("svmp-log-record-capture-probe").text("k", "v"));
    const auto lines = capturedLogLines(testing::internal::GetCapturedStdout());
    if (!rank_log::oopShouldLog()) {
        GTEST_SKIP() << "This rank does not print the console line.";
    }
    const std::vector<std::string> expected{
        "[INFO] svmp-log-record-capture-probe: captured diagnostic=probe step=4",
        "[INFO] svmp-log-record-capture-probe: captured diagnostic=probe_point step=4 x=0.1",
        "console line",
        "[INFO] svmp-log-record-capture-probe: k=v",
    };
    EXPECT_EQ(lines, expected);

    // A record does not change the console stream: after a change of its
    // precision, the next console line prints with that precision.
    const auto after_precision_change = capturedLogLinesAfterPrecisionChange(
        [] { logRecord(LogRecord("svmp-log-record-capture-probe").real("x", 0.1)); });
    EXPECT_EQ(after_precision_change,
              (std::vector<std::string>{"[INFO] svmp-log-record-capture-probe: x=0.1", "0.10000000000000001"}));

    // Each prefix is removed only where it has the logger's shape.
    EXPECT_EQ(capturedLogLines("[12:00:00.000] [R13] [WARN] a: b\n[R2] [INFO] c\n[1:00] d\n[R] e\n\nf"),
              (std::vector<std::string>{"[WARN] a: b", "[INFO] c", "[1:00] d", "[R] e", "", "f"}));
    EXPECT_TRUE(capturedLogLines("").empty());
}

// A golden can drop the records of host measurements by their diagnostic:
// the records of a named diagnostic go, every other line stays in order.
TEST(LogRecord, CapturedLinesDropTheRecordsOfNamedDiagnostics)
{
    EXPECT_EQ(withoutDiagnostics({"[INFO] a: b diagnostic=probe_memory kb=1", "[INFO] a: b diagnostic=probe_memory",
                                  "[INFO] a: b diagnostic=probe_memory_rate kb=1", "0.1"},
                                 {"probe_memory"}),
              (std::vector<std::string>{"[INFO] a: b diagnostic=probe_memory_rate kb=1", "0.1"}));
    EXPECT_EQ(withoutDiagnostics({"[INFO] a: b diagnostic=probe_kept"}, {"probe_memory", "probe_rate"}),
              (std::vector<std::string>{"[INFO] a: b diagnostic=probe_kept"}));
}

// Started at the stream's default precision, the console line after the
// captured code shows the precision that code leaves on the console stream:
// 17 digits where it sets them, 6 where it leaves the stream alone.  The
// stream's precision is restored afterwards.
TEST(LogRecord, CapturedLinesShowThePrecisionTheCodeLeaves)
{
    if (!rank_log::oopShouldLog()) {
        GTEST_SKIP() << "This rank does not print the console line.";
    }
    const auto saved = std::cout.precision();
    const auto record = [] { logRecord(LogRecord("svmp-log-record-capture-probe").real("x", 0.1)); };
    EXPECT_EQ(capturedLogLinesAfterPrecisionChange(record, kDefaultConsolePrecision),
              (std::vector<std::string>{"[INFO] svmp-log-record-capture-probe: x=0.1",
                                        kConsoleLineAtDefaultPrecision}));
    EXPECT_EQ(capturedLogLinesAfterPrecisionChange(
                  [&] {
                      rank_log::oopCout() << std::setprecision(17);
                      record();
                  },
                  kDefaultConsolePrecision),
              (std::vector<std::string>{"[INFO] svmp-log-record-capture-probe: x=0.1",
                                        kConsoleLineAfterPrecisionChange}));
    EXPECT_EQ(std::cout.precision(), saved);

    // Code that throws ends the capture and keeps the stream's precision:
    // the exception propagates, and the next capture works.
    EXPECT_THROW((void)capturedLogLinesAfterPrecisionChange(
                     [&] {
                         record();
                         throw std::runtime_error("svmp-log-record-capture-probe");
                     },
                     kDefaultConsolePrecision),
                 std::runtime_error);
    EXPECT_EQ(std::cout.precision(), saved);
    EXPECT_EQ(capturedLogLinesAfterPrecisionChange(record),
              (std::vector<std::string>{"[INFO] svmp-log-record-capture-probe: x=0.1",
                                        kConsoleLineAfterPrecisionChange}));
}

} // namespace test
} // namespace FE
} // namespace svmp
