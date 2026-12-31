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
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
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

// The one reader of the process's memory sizes: where /proc/self/status
// exists it states every size and the largest sizes bound the current ones
// (one read gives one consistent snapshot); elsewhere every size is -1.
TEST(ProcessMemoryUsage, ReadsTheSizesOfThisProcessInOneSnapshot)
{
    const auto usage = readProcessMemoryUsage();
    if (!std::ifstream("/proc/self/status").good()) {
        EXPECT_EQ(usage.vm_kb, -1);
        EXPECT_EQ(usage.rss_kb, -1);
        EXPECT_EQ(usage.peak_vm_kb, -1);
        EXPECT_EQ(usage.peak_rss_kb, -1);
        return;
    }
    EXPECT_GT(usage.vm_kb, 0);
    EXPECT_GT(usage.rss_kb, 0);
    EXPECT_LE(usage.rss_kb, usage.vm_kb);
    EXPECT_GE(usage.peak_vm_kb, usage.vm_kb);
    EXPECT_GE(usage.peak_rss_kb, usage.rss_kb);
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

// A golden can hold the values of named keys within a tolerance, the run
// comparison's unless it states another, for values that are round-off of an
// exact result; every other word of a line, and a value that does not read
// as a finite number, stays compared in bytes.
TEST(LogRecord, CapturedLinesHoldNamedValuesWithinATolerance)
{
    const ToleratedLineValues norms{{"norm"}};
    EXPECT_TRUE(sameLine("[INFO] a: b norm=0 n=2", "[INFO] a: b norm=0 n=2"));
    EXPECT_FALSE(sameLine("[INFO] a: b norm=2e-16 n=2", "[INFO] a: b norm=0 n=2"));
    EXPECT_TRUE(sameLine("[INFO] a: b norm=2.1502126439189753e-16 n=2", "[INFO] a: b norm=0 n=2", norms));
    EXPECT_TRUE(sameLine("a: norm=-1.00000000001 n=2", "a: norm=-1 n=2", norms));
    EXPECT_FALSE(sameLine("a: norm=1.000000001 n=2", "a: norm=1 n=2", norms));
    EXPECT_FALSE(sameLine("a: norm=1e-13 n=2", "a: norm=0 n=2", norms));

    // Every other word in bytes: another key, a key that only begins like a
    // named one, an extra word, the spacing.
    EXPECT_FALSE(sameLine("a: norm=0 n=3", "a: norm=0 n=2", norms));
    EXPECT_FALSE(sameLine("a: normal=1e-16", "a: normal=0", norms));
    EXPECT_FALSE(sameLine("a: norm=0 n=2 x", "a: norm=0 n=2", norms));
    EXPECT_FALSE(sameLine("a: norm=0  n=2", "a: norm=0 n=2", norms));

    // A value that does not read as a finite number is compared in bytes.
    EXPECT_TRUE(sameLine("a: norm=nan", "a: norm=nan", norms));
    EXPECT_FALSE(sameLine("a: norm=nan", "a: norm=0", norms));
    EXPECT_FALSE(sameLine("a: norm=0x", "a: norm=0", norms));
    EXPECT_FALSE(sameLine("a: norm=", "a: norm=0", norms));

    // A stated tolerance.
    EXPECT_TRUE(sameLine("a: norm=1.001", "a: norm=1", ToleratedLineValues{{"norm"}, 1e-2, 0.0}));
    EXPECT_FALSE(sameLine("a: norm=1e-16", "a: norm=0", ToleratedLineValues{{"norm"}, 1e-2, 0.0}));

    // expectSameLines holds them so line for line and returns whether it did.
    EXPECT_TRUE(expectSameLines({"a: norm=1e-16 n=1", "b"}, {"a: norm=0 n=1", "b"}, "probe", norms));
    EXPECT_TRUE(expectSameLines({"a: n=1"}, {"a: n=1"}, "probe"));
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

// A record emitter's precision helper leaves the console stream at the
// record precision, 17 digits, for the console lines that follow it.
TEST(LogRecord, RecordConsolePrecisionLeavesTheConsoleAtSeventeenDigits)
{
    if (!rank_log::oopShouldLog()) {
        GTEST_SKIP() << "This rank does not print the console line.";
    }
    EXPECT_EQ(rank_log::kRecordConsolePrecision, 17);
    const auto saved = std::cout.precision();
    EXPECT_EQ(capturedLogLinesAfterPrecisionChange(
                  [] {
                      rank_log::setRecordConsolePrecision();
                      logRecord(LogRecord("svmp-log-record-capture-probe").real("x", 0.1));
                  },
                  kDefaultConsolePrecision),
              (std::vector<std::string>{"[INFO] svmp-log-record-capture-probe: x=0.1",
                                        kConsoleLineAfterPrecisionChange}));
    EXPECT_EQ(std::cout.precision(), saved);
}

// ---------------------------------------------------------------------------
// Record layouts: renderRecord(layout, values) prints the lines of the
// hand-built LogRecord chain the layout describes, byte for byte.
// ---------------------------------------------------------------------------

namespace {

using EntryList = std::vector<RecordEntry>;

RecordLayout layoutOf(EntryList entries, std::string diagnostic = "probe")
{
    return RecordLayout{.owner = "Owner",
                        .message = "laid out",
                        .level = LogLevel::INFO,
                        .diagnostic = std::move(diagnostic),
                        .entries = std::move(entries)};
}

} // namespace

// Each format calls its LogRecord method: the special reals, the extreme
// integers of both signs, a 16-bit integer at its maximum, a boolean as an
// integer, and a double-quoted text with escapes.
TEST(RecordLayout, FieldsPrintEachFormatAsTheirLogRecordMethod)
{
    RecordValues values;
    values.set("flag", true)
        .set("negative_extreme", std::numeric_limits<std::int64_t>::min())
        .set("unsigned_extreme", std::numeric_limits<std::uint64_t>::max())
        .set("narrow", std::numeric_limits<std::uint16_t>::max())
        .set("count", std::size_t{12})
        .set("int", -3)
        .set("negative_zero", -0.0)
        .set("not_a_number", std::numeric_limits<Real>::quiet_NaN())
        .set("infinite", std::numeric_limits<Real>::infinity())
        .set("minus_infinite", -std::numeric_limits<Real>::infinity())
        .set("x", 0.1 + 0.2)
        .set("word", std::string_view("a_b"))
        .set("owner", "Owner.with \"quote\" and \\");
    const auto layout = layoutOf({
        recordField("flag"),
        recordField("negative_extreme"),
        recordField("unsigned_extreme"),
        recordField("narrow"),
        recordField("count"),
        recordField("int"),
        recordField("negative_zero"),
        recordField("not_a_number"),
        recordField("infinite"),
        recordField("minus_infinite"),
        recordField("x"),
        recordField("word"),
        recordField("flag_word", RecordFormat::Boolean, "flag"),
        recordField("flag_integer", RecordFormat::Integer, "flag"),
        recordField("count_integer", RecordFormat::Integer, "count"),
        recordField("x_real", RecordFormat::ShortestReal, "x"),
        recordField("x_fixed", RecordFormat::Fixed, "x"),
        recordField("x_general", RecordFormat::General, "x"),
        recordField("word_text", RecordFormat::Text, "word"),
        recordField("word_quoted", RecordFormat::Quoted, "word"),
        recordField("owner", RecordFormat::DoubleQuoted),
    });
    LogRecord expected("Owner", "laid out");
    std::ostringstream owner;
    owner << std::quoted("Owner.with \"quote\" and \\");
    expected.diagnostic("probe")
        .value("flag", true)
        .value("negative_extreme", std::numeric_limits<std::int64_t>::min())
        .value("unsigned_extreme", std::numeric_limits<std::uint64_t>::max())
        .value("narrow", std::numeric_limits<std::uint16_t>::max())
        .value("count", std::size_t{12})
        .value("int", -3)
        .value("negative_zero", -0.0)
        .value("not_a_number", std::numeric_limits<Real>::quiet_NaN())
        .value("infinite", std::numeric_limits<Real>::infinity())
        .value("minus_infinite", -std::numeric_limits<Real>::infinity())
        .value("x", 0.1 + 0.2)
        .value("word", std::string("a_b"))
        .boolean("flag_word", true)
        .integer("flag_integer", 1)
        .integer("count_integer", std::size_t{12})
        .real("x_real", 0.1 + 0.2)
        .fixed("x_fixed", 0.1 + 0.2)
        .general("x_general", 0.1 + 0.2)
        .text("word_text", "a_b")
        .quoted("word_quoted", "a_b")
        .text("owner", owner.str());
    const auto rendered = renderRecord(layout, values);
    EXPECT_EQ(rendered.lines(), expected.lines());
    EXPECT_EQ(rendered.str(),
              "Owner: laid out diagnostic=probe flag=true negative_extreme=-9223372036854775808 "
              "unsigned_extreme=18446744073709551615 narrow=65535 count=12 int=-3 negative_zero=-0 "
              "not_a_number=nan infinite=inf minus_infinite=-inf x=0.30000000000000004 word=a_b flag_word=true "
              "flag_integer=1 count_integer=12 x_real=0.30000000000000004 x_fixed=0.300000 x_general=0.3 "
              "word_text=a_b word_quoted='a_b' owner=\"Owner.with \\\"quote\\\" and \\\\\"");
    EXPECT_EQ(rendered.level(), LogLevel::INFO);
    EXPECT_FALSE(rendered.isRootOnly());

    // The message, the level, the diagnostic and the root-only flag come from the layout and the caller.
    const RecordLayout bare{.owner = "Owner", .level = LogLevel::WARNING, .entries = {recordLiteral("k", "v")}};
    const auto warning = renderRecord(bare, RecordValues{}, true);
    EXPECT_EQ(warning.str(), "Owner: k=v");
    EXPECT_EQ(warning.level(), LogLevel::WARNING);
    EXPECT_TRUE(warning.isRootOnly());
}

// Each absent form prints today's text when the value is absent and the value
// when it is present; a presence prints true/false; a literal prints its text.
TEST(RecordLayout, AbsentValuesPrintTheirDeclaredForm)
{
    const auto layout = layoutOf({
        recordPresence("revision_available", "revision"),
        recordFieldOr("revision", std::uint64_t{0}),
        recordFieldOr("index", std::int64_t{-1}),
        recordFieldOr("energy", Real{0.0}),
        recordFieldOrText("measure", "none"),
        recordFieldOrText("effective_dt", "not_applicable", RecordFormat::ShortestReal),
        recordLiteral("sign", "after_minus_before"),
        recordLiteral("complete", "false"),
    });
    RecordValues absent;
    absent.set("revision", std::optional<std::uint64_t>{})
        .set("index", std::optional<int>{})
        .setAbsent("energy")
        .set("measure", std::optional<Real>{})
        .setAbsent("effective_dt");
    const std::optional<std::uint64_t> no_revision;
    const std::optional<int> no_index;
    const std::optional<Real> no_energy;
    const std::optional<Real> no_measure;
    LogRecord expected_absent("Owner", "laid out");
    expected_absent.diagnostic("probe")
        .boolean("revision_available", no_revision.has_value())
        .value("revision", no_revision.value_or(0u))
        .value("index", no_index.value_or(-1))
        .value("energy", no_energy.value_or(0.0))
        .optionalReal("measure", no_measure)
        .text("effective_dt", "not_applicable")
        .text("sign", "after_minus_before")
        .boolean("complete", false);
    EXPECT_EQ(renderRecord(layout, absent).lines(), expected_absent.lines());
    EXPECT_EQ(renderRecord(layout, absent).str(),
              "Owner: laid out diagnostic=probe revision_available=false revision=0 index=-1 energy=0 measure=none "
              "effective_dt=not_applicable sign=after_minus_before complete=false");

    RecordValues present;
    present.set("revision", std::optional<std::uint64_t>{7u})
        .set("index", std::optional<int>{4})
        .set("energy", 2.5)
        .set("measure", std::optional<Real>{-0.0})
        .set("effective_dt", 1.0e-05);
    LogRecord expected_present("Owner", "laid out");
    expected_present.diagnostic("probe")
        .boolean("revision_available", true)
        .value("revision", std::uint64_t{7})
        .value("index", 4)
        .value("energy", 2.5)
        .optionalReal("measure", std::optional<Real>{-0.0})
        .real("effective_dt", 1.0e-05)
        .text("sign", "after_minus_before")
        .boolean("complete", false);
    EXPECT_EQ(renderRecord(layout, present).lines(), expected_present.lines());
}

// A group prints in place when its condition holds; a label maps the source's
// text and falls back to its default; a count is the number of rows of a
// child group, before or after the rows are printed.
TEST(RecordLayout, GroupsLabelsAndCountsFollowTheirSources)
{
    const auto layout = layoutOf({
        recordCount("row_count", "rows"),
        recordLabel("classification", {{"transport", "transport_change"}}, "maintenance_change", "stage"),
        recordLabel("publication", {{"true", "accepted_rows"}, {"7", "seventh"}}, "zero_rows", "accepted"),
        recordLabel("ordinal", {{"true", "accepted_rows"}, {"7", "seventh"}}, "other", "step"),
        recordGroup(RecordCondition{}, {recordLiteral("always", "printed")}),
        recordGroup(recordPresent("power"), {recordField("power"), recordField("power_rate")}),
        recordGroup(recordAllPresent({"before", "after"}), {recordField("before"), recordField("after")}),
        recordField("tail"),
    });
    RecordValues values;
    values.set("stage", "transport").set("accepted", true).set("step", std::uint64_t{7}).set("tail", 1);
    values.setAbsent("power").set("power_rate", 3.0).set("before", 1.0).setAbsent("after");
    values.addRow("rows");
    values.addRow("rows");
    EXPECT_EQ(renderRecord(layout, values).str(),
              "Owner: laid out diagnostic=probe row_count=2 classification=transport_change "
              "publication=accepted_rows ordinal=seventh always=printed tail=1");

    values.set("stage", "limiting").set("accepted", false).set("step", std::uint64_t{8});
    values.set("power", 0.5).set("after", 2.0);
    LogRecord expected("Owner", "laid out");
    expected.diagnostic("probe")
        .value("row_count", std::size_t{2})
        .text("classification", "maintenance_change")
        .text("publication", "zero_rows")
        .text("ordinal", "other")
        .text("always", "printed")
        .value("power", 0.5)
        .value("power_rate", 3.0)
        .value("before", 1.0)
        .value("after", 2.0)
        .value("tail", 1);
    EXPECT_EQ(renderRecord(layout, values).lines(), expected.lines());
    EXPECT_EQ(renderRecord(layoutOf({recordCount("none", "unknown")}), RecordValues{}).str(),
              "Owner: laid out diagnostic=probe none=0");

    // A label looks up the text LogRecord::value() prints: a real's shortest text, a signed integer.
    RecordValues scalars;
    scalars.set("ratio", 0.5).set("offset", -3);
    EXPECT_EQ(renderRecord(layoutOf({recordLabel("half", {{"0.5", "matched"}}, "other", "ratio"),
                                     recordLabel("shift", {{"-3", "back"}}, "other", "offset")}),
                           scalars)
                  .str(),
              "Owner: laid out diagnostic=probe half=matched shift=back");
}

// Children are created at their place in the entry list: each copies the
// listed identifying keys of the fields printed before it (a key the parent
// lacks is skipped) and prints its row's values; a parent field after the
// children prints on the parent line only; a root-only parent's children
// carry the flag.
TEST(RecordLayout, ChildrenInheritIdentifyingKeysAtTheirPlace)
{
    const auto layout = layoutOf({
        recordField("step"),
        recordField("marker"),
        recordChildren("faces", "probe_face", {"marker", "missing", "step"},
                       {recordField("face"), recordFieldOrText("measure", "none")}),
        recordField("total"),
    });
    RecordValues values;
    values.set("step", std::uint64_t{3}).set("marker", 7).set("total", 0.5);
    values.addRow("faces").set("face", 1).set("measure", std::optional<Real>{});
    values.addRow("faces").set("face", 4).set("measure", 0.25);
    LogRecord expected("Owner", "laid out");
    expected.diagnostic("probe").rootOnly().value("step", std::uint64_t{3}).value("marker", 7);
    expected.child("probe_face", {"marker", "missing", "step"}).value("face", 1).optionalReal("measure", std::nullopt);
    expected.child("probe_face", {"marker", "missing", "step"}).value("face", 4).optionalReal("measure", 0.25);
    expected.value("total", 0.5);
    const auto rendered = renderRecord(layout, values, true);
    EXPECT_EQ(rendered.lines(), expected.lines());
    EXPECT_EQ(rendered.lines(),
              (std::vector<std::string>{
                  "Owner: laid out diagnostic=probe step=3 marker=7 total=0.5",
                  "Owner: laid out diagnostic=probe_face marker=7 step=3 face=1 measure=none",
                  "Owner: laid out diagnostic=probe_face marker=7 step=3 face=4 measure=0.25",
              }));
    ASSERT_EQ(rendered.children().size(), 2u);
    EXPECT_TRUE(rendered.children()[0].isRootOnly());
    EXPECT_TRUE(rendered.children()[1].isRootOnly());

    // No rows, no child lines; a row reads its own values only.
    RecordValues no_rows;
    no_rows.set("step", std::uint64_t{3}).set("marker", 7).set("total", 0.5);
    EXPECT_EQ(renderRecord(layout, no_rows).lines(),
              (std::vector<std::string>{"Owner: laid out diagnostic=probe step=3 marker=7 total=0.5"}));
    RecordValues parent_only = no_rows;
    parent_only.set("face", 9).set("measure", 1.0);
    parent_only.addRow("faces");
    EXPECT_THROW((void)renderRecord(layout, parent_only), std::logic_error);
}

// A row filter (BitsSet over each row's own integer) selects the rows a
// Count counts and a Children entry prints, in row order; mask 0 selects
// every row, as the default Always does, and an absent value meets no mask.
TEST(RecordLayout, RowFiltersSelectCountedAndPrintedRows)
{
    const auto layout = layoutOf({
        recordField("step"),
        recordCount("all", "rows", recordBitsSet("bits", 0u)),
        recordCount("first", "rows", recordBitsSet("bits", 1u)),
        recordCount("both", "rows", recordBitsSet("bits", 3u)),
        recordChildren("rows", "probe_all", {"step"}, {recordField("marker")}),
        recordChildren("rows", "probe_first", {"step"}, {recordField("marker")}, recordBitsSet("bits", 1u)),
        recordGroup(recordBitsSet("flags", 2u), {recordLiteral("second", "set")}),
    });
    RecordValues values;
    values.set("step", std::uint64_t{5}).set("flags", std::uint64_t{6});
    values.addRow("rows").set("marker", 1).set("bits", std::uint64_t{0});
    values.addRow("rows").set("marker", 2).set("bits", std::uint64_t{3});
    values.addRow("rows").set("marker", 3).set("bits", std::uint64_t{1});
    values.addRow("rows").set("marker", 4).setAbsent("bits");
    values.addRow("rows").set("marker", 5).set("bits", std::int64_t{2});

    LogRecord expected("Owner", "laid out");
    expected.diagnostic("probe").rootOnly(false).value("step", std::uint64_t{5});
    expected.integer("all", std::size_t{5}).integer("first", std::size_t{2}).integer("both", std::size_t{1});
    for (const int marker : {1, 2, 3, 4, 5}) {
        expected.child("probe_all", {"step"}).value("marker", marker);
    }
    for (const int marker : {2, 3}) {
        expected.child("probe_first", {"step"}).value("marker", marker);
    }
    expected.text("second", "set");
    const auto rendered = renderRecord(layout, values);
    EXPECT_EQ(rendered.lines(), expected.lines());
    EXPECT_EQ(rendered.lines().front(),
              "Owner: laid out diagnostic=probe step=5 all=5 first=2 both=1 second=set");

    // The default condition keeps every row, as before.
    EXPECT_EQ(renderRecord(layoutOf({recordCount("n", "rows")}), values).str(),
              renderRecord(layoutOf({recordCount("n", "rows", recordBitsSet("bits", 0u))}), values).str());

    // A filter over a value that holds no integer, or over two sources, is a defect.
    RecordValues texts;
    texts.addRow("rows").set("bits", std::string("x"));
    EXPECT_THROW((void)renderRecord(layoutOf({recordCount("n", "rows", recordBitsSet("bits", 1u))}), texts),
                 std::logic_error);
    RecordCondition two{.kind = RecordCondition::Kind::BitsSet, .sources = {"a", "b"}, .mask = 1u};
    EXPECT_THROW((void)renderRecord(layoutOf({recordGroup(two, {recordLiteral("k", "v")})}), values),
                 std::logic_error);
}

// Children inside a conditional group, as a hand-built chain writes them
// under an if: when the group holds, their lines follow the earlier
// children and the group's parent fields print before a parent field after
// the group; each row prints a presence, a Present and an AllPresent group in
// either branch, an absent text, and Components with a conditional inner
// group, component by component; when the group fails, its children print
// no line and read no value, whatever rows the group holds, and the parent
// field after it still prints.  Every child line, conditional or not,
// carries the parent's root-only flag.
TEST(RecordLayout, ConditionalChildrenPrintAsTheHandBuiltChain)
{
    const auto layout = layoutOf({
        recordField("step"),
        recordField("marker"),
        recordChildren("faces", "probe_face", {"step", "marker"},
                       {recordField("face"), recordFieldOrText("angle", "none")}),
        recordGroup(
            recordPresent("stage_time"),
            {recordField("stage_time"),
             recordNamedReals("stage_parameter", "stage_parameters"),
             recordChildren(
                 "stage_faces", "probe_stage_face", {"step", "marker"},
                 {recordField("face"),
                  recordPresence("history_available", "history_step"),
                  recordGroup(recordPresent("history_step"),
                              {recordField("history_step"), recordField("history_interval")}),
                  recordGroup(recordAllPresent({"mean_before", "mean_after"}),
                              {recordField("mean_before"), recordField("mean_after")}),
                  recordFieldOrText("mean_rate", "none"),
                  recordComponents(3, {recordField("position"), recordField("normal"),
                                       recordGroup(recordPresent("history_step"),
                                                   {recordField("history_position"),
                                                    recordField("history_direction")})})})}),
        recordField("total"),
    });
    const std::array<Real, 3> first_position{0.1, 0.2, 0.3};
    const std::array<Real, 3> first_normal{0.0, -1.0, 0.0};
    const std::array<Real, 3> history_position{0.05, 0.15, 0.25};
    const std::array<Real, 3> history_direction{1.0, 0.0, -0.0};
    const std::array<Real, 3> second_position{0.4, 0.5, 0.6};
    const std::array<Real, 3> second_normal{1.0, 0.0, 0.0};

    // The producer: the stage rows are entered in both cases; without a stage
    // its time is absent and its parameters are not entered.
    const auto produce = [&](bool with_stage) {
        RecordValues table;
        table.set("step", std::uint64_t{5}).set("marker", 2).set("total", 1.5);
        table.addRow("faces").set("face", 1).set("angle", 0.75);
        table.addRow("faces").set("face", 3).setAbsent("angle");
        if (with_stage) {
            table.set("stage_time", 0.25)
                .set("stage_parameters", std::vector<std::pair<std::string, Real>>{{"first", 0.5}, {"second", -0.0}});
        } else {
            table.setAbsent("stage_time");
        }
        table.addRow("stage_faces")
            .set("face", 1)
            .set("history_step", std::uint64_t{4})
            .set("history_interval", 0.125)
            .set("mean_before", 2.0)
            .set("mean_after", -1.0)
            .set("mean_rate", 3.0e-05)
            .set("position", first_position)
            .set("normal", first_normal)
            .set("history_position", history_position)
            .set("history_direction", history_direction);
        table.addRow("stage_faces")
            .set("face", 3)
            .setAbsent("history_step")
            .set("mean_before", 2.5)
            .setAbsent("mean_after")
            .setAbsent("mean_rate")
            .set("position", second_position)
            .set("normal", second_normal);
        return table;
    };

    // The chain the layout describes, written as a hand-built record writes it.
    const auto hand_built = [&](bool with_stage, bool root_only) {
        LogRecord line("Owner", "laid out");
        line.diagnostic("probe").rootOnly(root_only).value("step", std::uint64_t{5}).value("marker", 2);
        line.child("probe_face", {"step", "marker"}).value("face", 1).optionalReal("angle", 0.75);
        line.child("probe_face", {"step", "marker"}).value("face", 3).optionalReal("angle", std::nullopt);
        if (with_stage) {
            line.value("stage_time", 0.25).value("stage_parameter_first", 0.5).value("stage_parameter_second", -0.0);
            auto& first = line.child("probe_stage_face", {"step", "marker"});
            first.value("face", 1).boolean("history_available", true);
            first.value("history_step", std::uint64_t{4}).value("history_interval", 0.125);
            first.value("mean_before", 2.0).value("mean_after", -1.0);
            first.optionalReal("mean_rate", 3.0e-05);
            for (std::size_t c = 0; c < 3u; ++c) {
                const std::string suffix = "_" + std::to_string(c);
                first.value("position" + suffix, first_position[c]).value("normal" + suffix, first_normal[c]);
                first.value("history_position" + suffix, history_position[c])
                    .value("history_direction" + suffix, history_direction[c]);
            }
            auto& second = line.child("probe_stage_face", {"step", "marker"});
            second.value("face", 3).boolean("history_available", false);
            second.optionalReal("mean_rate", std::nullopt);
            for (std::size_t c = 0; c < 3u; ++c) {
                const std::string suffix = "_" + std::to_string(c);
                second.value("position" + suffix, second_position[c]).value("normal" + suffix, second_normal[c]);
            }
        }
        line.value("total", 1.5);
        return line;
    };

    for (const bool with_stage : {true, false}) {
        for (const bool root_only : {false, true}) {
            const auto rendered = renderRecord(layout, produce(with_stage), root_only);
            EXPECT_EQ(rendered.lines(), hand_built(with_stage, root_only).lines())
                << "with_stage=" << with_stage << " root_only=" << root_only;
            EXPECT_EQ(rendered.isRootOnly(), root_only);
            ASSERT_EQ(rendered.children().size(), with_stage ? 4u : 2u);
            for (const auto& child_line : rendered.children()) {
                EXPECT_EQ(child_line.isRootOnly(), root_only) << child_line.str();
            }
        }
    }
    EXPECT_EQ(renderRecord(layout, produce(true)).lines(),
              (std::vector<std::string>{
                  "Owner: laid out diagnostic=probe step=5 marker=2 stage_time=0.25 stage_parameter_first=0.5 "
                  "stage_parameter_second=-0 total=1.5",
                  "Owner: laid out diagnostic=probe_face step=5 marker=2 face=1 angle=0.75",
                  "Owner: laid out diagnostic=probe_face step=5 marker=2 face=3 angle=none",
                  "Owner: laid out diagnostic=probe_stage_face step=5 marker=2 face=1 history_available=true "
                  "history_step=4 history_interval=0.125 mean_before=2 mean_after=-1 mean_rate=3e-05 position_0=0.1 "
                  "normal_0=0 history_position_0=0.05 history_direction_0=1 position_1=0.2 normal_1=-1 "
                  "history_position_1=0.15 history_direction_1=0 position_2=0.3 normal_2=0 history_position_2=0.25 "
                  "history_direction_2=-0",
                  "Owner: laid out diagnostic=probe_stage_face step=5 marker=2 face=3 history_available=false "
                  "mean_rate=none position_0=0.4 normal_0=1 position_1=0.5 normal_1=0 position_2=0.6 normal_2=0",
              }));
    EXPECT_EQ(renderRecord(layout, produce(false)).lines(),
              (std::vector<std::string>{
                  "Owner: laid out diagnostic=probe step=5 marker=2 total=1.5",
                  "Owner: laid out diagnostic=probe_face step=5 marker=2 face=1 angle=0.75",
                  "Owner: laid out diagnostic=probe_face step=5 marker=2 face=3 angle=none",
              }));
}

// Instances repeat their entries per name, from fixed names or from a name
// list, with "{}" in keys, sources and conditions replaced; Components repeat
// theirs per component with "_<c>" appended to each key, reading component c
// of a real array, a conditional group included; Components inside Instances
// give the per-name vectors.
TEST(RecordLayout, InstancesAndComponentsExpandInPlace)
{
    const auto layout = layoutOf({
        recordListInstances("stored", {recordField("{}_energy_before", RecordFormat::ByType, "stored.{}.before")}),
        recordInstances({"start", "end"},
                        {recordPresence("{}_available", "{}.revision"),
                         recordGroup(recordPresent("{}.revision"), {recordField("{}_revision", RecordFormat::ByType,
                                                                                "{}.revision")})}),
        recordInstances({"negative", "positive"},
                        {recordField("{}_volume", RecordFormat::ByType, "{}.volume"),
                         recordComponents(3, {recordField("{}_moment", RecordFormat::ByType, "{}.moment")})}),
        recordComponents(2, {recordField("position"),
                             recordGroup(recordPresent("previous"), {recordField("previous")})}),
    });
    RecordValues values;
    values.setNames("stored", {"kinetic", "surface"})
        .set("stored.kinetic.before", 1.5)
        .set("stored.surface.before", 0.25)
        .set("start.revision", std::uint64_t{4})
        .setAbsent("end.revision")
        .set("negative.volume", 0.5)
        .set("negative.moment", std::array<Real, 3>{1.0, -0.0, 2.0})
        .set("positive.volume", 0.75)
        .set("positive.moment", std::vector<Real>{3.0, 4.0, std::numeric_limits<Real>::infinity()})
        .set("position", std::vector<Real>{0.1, 0.2})
        .setAbsent("previous");
    LogRecord expected("Owner", "laid out");
    expected.diagnostic("probe")
        .value("kinetic_energy_before", 1.5)
        .value("surface_energy_before", 0.25)
        .boolean("start_available", true)
        .value("start_revision", std::uint64_t{4})
        .boolean("end_available", false)
        .value("negative_volume", 0.5)
        .value("negative_moment_0", 1.0)
        .value("negative_moment_1", -0.0)
        .value("negative_moment_2", 2.0)
        .value("positive_volume", 0.75)
        .value("positive_moment_0", 3.0)
        .value("positive_moment_1", 4.0)
        .value("positive_moment_2", std::numeric_limits<Real>::infinity())
        .value("position_0", 0.1)
        .value("position_1", 0.2);
    EXPECT_EQ(renderRecord(layout, values).lines(), expected.lines());

    // A present conditional array interleaves with the others, component by component.
    values.set("previous", std::vector<Real>{5.0, 6.0});
    const auto with_previous = renderRecord(layout, values).str();
    EXPECT_NE(with_previous.find("position_0=0.1 previous_0=5 position_1=0.2 previous_1=6"), std::string::npos)
        << with_previous;

    // An empty name list prints nothing; "{}" is replaced once, and a text without it is kept.
    values.setNames("stored", {});
    EXPECT_EQ(renderRecord(layout, values).str().find("energy_before"), std::string::npos);
    EXPECT_EQ(RecordValues::instanceText("{}_{}", "a"), "a_{}");
    EXPECT_EQ(RecordValues::instanceText("plain", "a"), "plain");
    EXPECT_EQ(RecordValues::instanceText("x.{}", ""), "x.");
}

// A tuple prints "(x0,x1,...)" of shortest reals; named reals print
// key_<name>=value per entry in list order, or key=none for an empty list.
TEST(RecordLayout, TuplesAndNamedRealsPrintAsTheirRecordCalls)
{
    const auto layout = layoutOf({
        recordTuple("point"),
        recordTuple("special", "specials"),
        recordNamedReals("stage_parameter", "parameters"),
        recordNamedReals("empty_parameter", "none_given"),
    });
    const std::array<Real, 3> point{0.0, -9.81, 0.0};
    const std::array<Real, 3> specials{-0.0, std::numeric_limits<Real>::quiet_NaN(),
                                       std::numeric_limits<Real>::infinity()};
    const std::vector<std::pair<std::string, Real>> parameters{{"first", 0.5}, {"second", 1.0e-05}};
    RecordValues values;
    values.set("point", point)
        .set("specials", specials)
        .set("parameters", parameters)
        .set("none_given", std::vector<std::pair<std::string, Real>>{});
    LogRecord expected("Owner", "laid out");
    expected.diagnostic("probe")
        .text("point", "(" + LogRecord::shortestReal(point[0]) + "," + LogRecord::shortestReal(point[1]) + "," +
                           LogRecord::shortestReal(point[2]) + ")")
        .text("special", "(" + LogRecord::shortestReal(specials[0]) + "," + LogRecord::shortestReal(specials[1]) +
                             "," + LogRecord::shortestReal(specials[2]) + ")");
    for (const auto& [name, parameter] : parameters) {
        expected.value("stage_parameter_" + name, parameter);
    }
    expected.text("empty_parameter", "none");
    EXPECT_EQ(renderRecord(layout, values).lines(), expected.lines());
    EXPECT_EQ(renderRecord(layout, values).str(),
              "Owner: laid out diagnostic=probe point=(0,-9.81,0) special=(-0,nan,inf) stage_parameter_first=0.5 "
              "stage_parameter_second=1e-05 empty_parameter=none");
}

// A defect of the layout or of its producer throws std::logic_error: a
// missing source, an absent value without an absent form, a value its format
// does not print, a missing component, a scalar read as components, a
// condition without its sources, nested Instances or Components, an absent
// or non-scalar label source, a tuple or named reals of another type, and
// instances over a name list the values do not hold (an entered list may be
// empty).
TEST(RecordLayout, DefectsOfTheLayoutOrTheProducerThrow)
{
    RecordValues values;
    values.set("x", 1.0).set("word", "a").setAbsent("absent").set("pair", std::vector<Real>{1.0, 2.0});
    const auto throws = [&](RecordEntry entry) {
        EXPECT_THROW((void)renderRecord(layoutOf({std::move(entry)}), values), std::logic_error);
    };
    throws(recordField("missing"));
    throws(recordField("absent"));
    throws(recordPresence("p", "missing"));
    throws(recordField("x", RecordFormat::Integer));
    throws(recordField("x", RecordFormat::Text));
    throws(recordField("word", RecordFormat::ShortestReal));
    throws(recordField("word", RecordFormat::Boolean));
    throws(recordField("pair"));
    throws(recordComponents(3, {recordField("pair")}));
    throws(recordComponents(1, {recordField("x")}));
    throws(recordGroup(RecordCondition{.kind = RecordCondition::Kind::Present, .sources = {"x", "word"}}, {}));
    throws(recordGroup(RecordCondition{.kind = RecordCondition::Kind::AllPresent}, {}));
    throws(recordGroup(recordPresent("missing"), {}));
    throws(recordInstances({"a"}, {recordInstances({"b"}, {})}));
    throws(recordComponents(1, {recordComponents(1, {})}));
    throws(recordLabel("l", {}, "fallback", "absent"));
    throws(recordTuple("x"));
    throws(recordNamedReals("pair"));
    throws(recordFieldOr("absent", RecordValue{}));
    throws(recordLabel("l", {}, "fallback", "pair"));
    throws(recordListInstances("unknown_list", {recordLiteral("k", "v")}));
    // A real array prints its components inside Components.
    EXPECT_NO_THROW((void)renderRecord(layoutOf({recordField("x"), recordComponents(2, {recordField("pair")})}),
                                       values));
    // An entered empty name list repeats nothing.
    RecordValues empty_list = values;
    empty_list.setNames("unknown_list", {});
    EXPECT_EQ(renderRecord(layoutOf({recordListInstances("unknown_list", {recordLiteral("k", "v")})}), empty_list)
                  .str(),
              "Owner: laid out diagnostic=probe");
}

// The table: set and setAbsent replace a value already entered; real() reads
// a real by name, std::nullopt for the absent value, and throws for a missing
// source or another type; each value type enters as its record type;
// findNames() tells a missing name list from an entered empty one.
TEST(RecordValues, SetReplacesAndRealReadsByName)
{
    RecordValues values;
    values.set("work", 1.0).set("work", 2.5);
    EXPECT_EQ(values.real("work"), std::optional<Real>{2.5});
    values.setAbsent("work");
    EXPECT_FALSE(values.real("work").has_value());
    values.set("work", std::optional<double>{-0.0});
    ASSERT_TRUE(values.real("work").has_value());
    EXPECT_TRUE(std::signbit(*values.real("work")));
    EXPECT_THROW((void)values.real("missing"), std::logic_error);
    values.set("count", 3);
    EXPECT_THROW((void)values.real("count"), std::logic_error);
    EXPECT_EQ(values.find("missing"), nullptr);
    EXPECT_TRUE(values.rows("unknown").empty());
    EXPECT_TRUE(values.names("unknown").empty());
    EXPECT_EQ(values.findNames("unknown"), nullptr);

    values.set("b", false)
        .set("small", std::int16_t{-2})
        .set("byte", std::uint8_t{200})
        .set("f", 0.5f)
        .set("text", std::string("t"))
        .set("literal", "l")
        .set("array", std::array<Real, 2>{1.0, 2.0})
        .set("named", std::vector<std::pair<std::string, Real>>{{"n", 1.0}});
    EXPECT_TRUE(std::holds_alternative<bool>(*values.find("b")));
    EXPECT_EQ(std::get<std::int64_t>(*values.find("small")), -2);
    EXPECT_EQ(std::get<std::uint64_t>(*values.find("byte")), 200u);
    EXPECT_EQ(std::get<Real>(*values.find("f")), 0.5);
    EXPECT_EQ(std::get<std::string>(*values.find("text")), "t");
    EXPECT_EQ(std::get<std::string>(*values.find("literal")), "l");
    EXPECT_EQ(std::get<std::vector<Real>>(*values.find("array")), (std::vector<Real>{1.0, 2.0}));
    EXPECT_EQ((std::get<std::vector<std::pair<std::string, Real>>>(*values.find("named")).size()), 1u);

    // Rows keep their order per group; names replace a list.
    values.addRow("g").set("i", 1);
    values.addRow("h").set("i", 2);
    values.addRow("g").set("i", 3);
    ASSERT_EQ(values.rows("g").size(), 2u);
    EXPECT_EQ(std::get<std::int64_t>(*values.rows("g")[1].find("i")), 3);
    EXPECT_EQ(values.rows("h").size(), 1u);
    values.setNames("list", {"a", "b"}).setNames("list", {"c"});
    ASSERT_EQ(values.names("list").size(), 1u);
    EXPECT_EQ(values.names("list")[0], "c");
    ASSERT_NE(values.findNames("list"), nullptr);
    EXPECT_EQ(*values.findNames("list"), (std::vector<std::string>{"c"}));
    values.setNames("empty", {});
    ASSERT_NE(values.findNames("empty"), nullptr);
    EXPECT_TRUE(values.findNames("empty")->empty());
    EXPECT_TRUE(values.names("empty").empty());
}

} // namespace test
} // namespace FE
} // namespace svmp
