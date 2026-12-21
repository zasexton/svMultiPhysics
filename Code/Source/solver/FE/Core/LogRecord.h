/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_CORE_LOG_RECORD_H
#define SVMP_FE_CORE_LOG_RECORD_H

/**
 * @file LogRecord.h
 * @brief A log line as data: an owner, a message and ordered key=value fields
 *
 * A record prints as
 *
 *   <owner>: <message> <key>=<value> <key>='<value>' ...
 *
 * or, without a message, "<owner>: <key>=<value> ...": the lines the run
 * scripts parse by key.  A formulation or an FE service declares its records
 * (the owner, the message, the keys in order and how each value is written)
 * and FE prints them (logRecord, FormulationBuilder::log), instead of
 * concatenating the text at each log point.  How a value is written is part
 * of the record: text as given, quoted text, an integer (std::to_string), a
 * fixed real (std::to_string: six decimals) or a general real (an output
 * stream's default: six significant digits).
 *
 * The record conventions of the services (agent-status/refactor/
 * logrecord-cleanup-proposal.md, approved 2026-10-24): one diagnostic word,
 * the first field (diagnostic()); unique snake_case keys, a repeated group
 * of fields printed as child lines (child()); reals in the shortest text that
 * reads back to the same double (real(): std::to_chars); booleans true/false,
 * an absent value none; a record of values reduced over the communicator
 * printed by rank 0 only (rootOnly(): as the Application's console stream),
 * every other record on every rank; WARNING and ERROR records on stderr (the
 * FE logger's streams).
 *
 * A record can also be declared as data, a RecordLayout: the owner, the
 * message, the diagnostic word and the entries in print order, each naming
 * its value by a source name and saying how it prints.  renderRecord() prints
 * a layout from a table of named values (RecordValues) through the LogRecord
 * calls above, one call per printed field, so a layout prints the bytes of
 * the chain of calls it describes.
 */

#include "Core/Logger.h"
#include "Core/RankLog.h"
#include "Core/Types.h"

#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iomanip>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace svmp {
namespace FE {

/// One field of a record: " key=value", or " key='value'" when quoted.
struct LogField {
    std::string key{};
    std::string value{};
    bool quoted{false};
};

class LogRecord {
public:
    explicit LogRecord(std::string owner, std::string message = {}, LogLevel level = LogLevel::INFO)
        : owner_(std::move(owner)), message_(std::move(message)), level_(level)
    {
    }

    /// key=value, the value as given.
    LogRecord& text(std::string key, std::string_view value)
    {
        fields_.push_back(LogField{.key = std::move(key), .value = std::string(value)});
        return *this;
    }

    /// key='value'.
    LogRecord& quoted(std::string key, std::string_view value)
    {
        fields_.push_back(LogField{.key = std::move(key), .value = std::string(value), .quoted = true});
        return *this;
    }

    /// key=std::to_string(value).
    template <std::integral T>
    LogRecord& integer(std::string key, T value)
    {
        return text(std::move(key), std::to_string(value));
    }

    /// key=std::to_string(value): six decimals.
    LogRecord& fixed(std::string key, Real value) { return text(std::move(key), std::to_string(value)); }

    /// key=value as an output stream writes it by default: six significant digits.
    LogRecord& general(std::string key, Real value)
    {
        std::ostringstream out;
        out << value;
        return text(std::move(key), out.str());
    }

    /// key=value in the shortest text that reads back to the same double
    /// (std::to_chars): 0.26, 1e-05, 2; nan, inf, -inf.
    LogRecord& real(std::string key, Real value) { return text(std::move(key), shortestReal(value)); }

    /// key=value (real()) or key=none.
    LogRecord& optionalReal(std::string key, const std::optional<Real>& value)
    {
        return value.has_value() ? real(std::move(key), *value) : text(std::move(key), "none");
    }

    /// key=true or key=false.
    LogRecord& boolean(std::string key, bool value) { return text(std::move(key), value ? "true" : "false"); }

    /// key=value by the value's type: boolean(), integer(), real(), or text.
    template <class T>
    LogRecord& value(std::string key, const T& value)
    {
        if constexpr (std::is_same_v<T, bool>) {
            return boolean(std::move(key), value);
        } else if constexpr (std::is_integral_v<T>) {
            return integer(std::move(key), value);
        } else if constexpr (std::is_floating_point_v<T>) {
            return real(std::move(key), static_cast<Real>(value));
        } else {
            return text(std::move(key), std::string_view(value));
        }
    }

    /// diagnostic=word as the first field (one per record: a second call replaces the word).
    LogRecord& diagnostic(std::string_view word)
    {
        if (!fields_.empty() && fields_.front().key == "diagnostic") {
            fields_.front().value = std::string(word);
        } else {
            fields_.insert(fields_.begin(), LogField{.key = "diagnostic", .value = std::string(word)});
        }
        return *this;
    }

    /// Printed by rank 0 only: a record of values reduced over the
    /// communicator (rank_log::oopShouldLog(), as the Application's console stream).
    LogRecord& rootOnly(bool root_only = true) noexcept
    {
        root_only_ = root_only;
        return *this;
    }

    /**
     * @brief A child line, printed after this record: the same owner, message
     *        and level, diagnostic=@p word, then this record's fields named
     *        by @p identifying_keys (in that order; the first field of each
     *        key, a key this record lacks is skipped); the caller adds the
     *        child's own fields.  The reference is valid until the next child.
     */
    LogRecord& child(std::string_view word, std::span<const std::string_view> identifying_keys)
    {
        LogRecord line(owner_, message_, level_);
        line.diagnostic(word);
        line.rootOnly(root_only_);
        for (const auto key : identifying_keys) {
            for (const auto& field : fields_) {
                if (field.key == key) {
                    line.fields_.push_back(field);
                    break;
                }
            }
        }
        children_.push_back(std::move(line));
        return children_.back();
    }

    /// The same child line from a braced list of keys.
    LogRecord& child(std::string_view word, std::initializer_list<std::string_view> identifying_keys)
    {
        return child(word, std::span<const std::string_view>(identifying_keys.begin(), identifying_keys.size()));
    }

    /// The shortest text that reads back to @p value (std::to_chars; "nan", "inf", "-inf").
    [[nodiscard]] static std::string shortestReal(Real value)
    {
        if (std::isnan(value)) {
            return "nan";
        }
        if (std::isinf(value)) {
            return value > 0 ? "inf" : "-inf";
        }
        char buffer[64];
        const auto result = std::to_chars(buffer, buffer + sizeof(buffer), static_cast<double>(value));
        return std::string(buffer, result.ptr);
    }

    /// The shortestReal() texts of @p values joined by ",": 0,-9.81,0 (empty for no values).
    [[nodiscard]] static std::string shortestRealList(std::span<const Real> values)
    {
        std::string text;
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i != 0) {
                text += ",";
            }
            text += shortestReal(values[i]);
        }
        return text;
    }

    /// "(", shortestRealList() of @p values, then ")": (0,-9.81,0).
    [[nodiscard]] static std::string shortestRealTuple(std::span<const Real> values)
    {
        return "(" + shortestRealList(values) + ")";
    }

    [[nodiscard]] const std::string& owner() const noexcept { return owner_; }
    [[nodiscard]] const std::string& message() const noexcept { return message_; }
    [[nodiscard]] LogLevel level() const noexcept { return level_; }
    [[nodiscard]] const std::vector<LogField>& fields() const noexcept { return fields_; }
    [[nodiscard]] const std::vector<LogRecord>& children() const noexcept { return children_; }
    [[nodiscard]] bool isRootOnly() const noexcept { return root_only_; }

    /// The line.
    [[nodiscard]] std::string str() const
    {
        std::string line = owner_ + ":";
        if (!message_.empty()) {
            line += " " + message_;
        }
        for (const auto& field : fields_) {
            line += " " + field.key + "=";
            line += field.quoted ? "'" + field.value + "'" : field.value;
        }
        return line;
    }

    /// The line and then the child lines, in order.
    [[nodiscard]] std::vector<std::string> lines() const
    {
        std::vector<std::string> out{str()};
        for (const auto& line : children_) {
            auto nested = line.lines();
            out.insert(out.end(), nested.begin(), nested.end());
        }
        return out;
    }

private:
    std::string owner_{};
    std::string message_{};
    LogLevel level_{LogLevel::INFO};
    std::vector<LogField> fields_{};
    std::vector<LogRecord> children_{};
    bool root_only_{false};
};

/// Prints @p record and its child lines at its level (rank 0 only for a
/// rootOnly() record).
inline void logRecord(const LogRecord& record)
{
    if (record.isRootOnly() && !rank_log::oopShouldLog()) {
        return;
    }
    for (const auto& line : record.lines()) {
        FE_LOG(record.level(), line);
    }
}

/// Prints @p records in order.
inline void logRecords(std::span<const LogRecord> records)
{
    for (const auto& record : records) {
        logRecord(record);
    }
}

// ---------------------------------------------------------------------------
// Record layouts: a record declared as data and printed from named values
// ---------------------------------------------------------------------------

/// One value of a record: absent (std::monostate), a boolean, a signed or an
/// unsigned 64-bit integer, a real, a text, a real array, or a list of named
/// reals.
using RecordValue = std::variant<std::monostate, bool, std::int64_t, std::uint64_t, Real, std::string,
                                 std::vector<Real>, std::vector<std::pair<std::string, Real>>>;

namespace record_layout_detail {
template <class>
inline constexpr bool kUnsupportedValueType = false;

template <class T>
concept RealRange = std::ranges::range<const T&> &&
                    std::is_same_v<std::remove_cv_t<std::ranges::range_value_t<const T&>>, Real>;

template <class T>
concept NamedRealRange =
    std::ranges::range<const T&> &&
    std::is_same_v<std::remove_cv_t<std::ranges::range_value_t<const T&>>, std::pair<std::string, Real>>;
} // namespace record_layout_detail

/**
 * @brief The values of one record line by source name, its child rows by
 *        group name, and its name lists.
 *
 * A producer enters every value and name list a layout reads; renderRecord()
 * throws for a source or a name list the table does not hold (an entered
 * list may be empty).  A child group without rows and an unknown group are
 * the same: no rows.
 */
class RecordValues {
public:
    /**
     * @brief Enters @p value under @p source, replacing a value already there:
     *        a RecordValue as it is, bool as a boolean, a signed or unsigned integer as a 64-bit
     *        integer of the same signedness, a floating value as a Real, a
     *        string-like value as a text, a range of Real as a real array, a
     *        range of (name, Real) pairs as named reals.
     */
    template <class T>
    RecordValues& set(std::string_view source, const T& value)
    {
        values_.insert_or_assign(std::string(source), valueOf(value));
        return *this;
    }

    /// The contained value, or the absent value when @p value is empty.
    template <class T>
    RecordValues& set(std::string_view source, const std::optional<T>& value)
    {
        return value.has_value() ? set(source, *value) : setAbsent(source);
    }

    /// Enters the absent value under @p source, replacing a value already there.
    RecordValues& setAbsent(std::string_view source)
    {
        values_.insert_or_assign(std::string(source), RecordValue{});
        return *this;
    }

    /// A new, empty row of the child group @p group, after its rows; the
    /// reference is valid until the next row is added to this table.
    RecordValues& addRow(std::string_view group)
    {
        for (auto& [name, group_rows] : rows_) {
            if (name == group) {
                return group_rows.emplace_back();
            }
        }
        rows_.emplace_back(std::string(group), std::vector<RecordValues>{});
        return rows_.back().second.emplace_back();
    }

    /// Enters the name list @p list (the names of an Instances entry), replacing one already there.
    RecordValues& setNames(std::string_view list, std::vector<std::string> names)
    {
        names_.insert_or_assign(std::string(list), std::move(names));
        return *this;
    }

    /// The value of @p source; nullptr when the table holds no such source.
    [[nodiscard]] const RecordValue* find(std::string_view source) const noexcept
    {
        const auto it = values_.find(source);
        return it == values_.end() ? nullptr : &it->second;
    }

    /// The rows of the child group @p group, in the order they were added.
    [[nodiscard]] std::span<const RecordValues> rows(std::string_view group) const noexcept
    {
        for (const auto& [name, group_rows] : rows_) {
            if (name == group) {
                return group_rows;
            }
        }
        return {};
    }

    /// The name list @p list; nullptr when the table holds no such list (an
    /// entered list may be empty).
    [[nodiscard]] const std::vector<std::string>* findNames(std::string_view list) const noexcept
    {
        const auto it = names_.find(list);
        return it == names_.end() ? nullptr : &it->second;
    }

    /// The name list @p list; empty when the table holds no such list.
    [[nodiscard]] std::span<const std::string> names(std::string_view list) const noexcept
    {
        const auto* found = findNames(list);
        return found == nullptr ? std::span<const std::string>{} : std::span<const std::string>(*found);
    }

    /// The real held by @p source, or std::nullopt when it holds the absent
    /// value.  Throws std::logic_error when the table holds no such source
    /// or the source holds another type.
    [[nodiscard]] std::optional<Real> real(std::string_view source) const
    {
        const RecordValue* value = find(source);
        if (value == nullptr) {
            throw std::logic_error("RecordValues: no value named '" + std::string(source) + "'");
        }
        if (std::holds_alternative<std::monostate>(*value)) {
            return std::nullopt;
        }
        if (const auto* x = std::get_if<Real>(value)) {
            return *x;
        }
        throw std::logic_error("RecordValues: the value named '" + std::string(source) + "' is not a real");
    }

    /// @p pattern with its first "{}" replaced by @p instance (an entry of an
    /// Instances layout); @p pattern unchanged when it holds no "{}".
    [[nodiscard]] static std::string instanceText(std::string_view pattern, std::string_view instance)
    {
        std::string text(pattern);
        const auto at = text.find("{}");
        if (at != std::string::npos) {
            text.replace(at, 2u, instance);
        }
        return text;
    }

private:
    template <class T>
    [[nodiscard]] static RecordValue valueOf(const T& value)
    {
        if constexpr (std::is_same_v<T, RecordValue>) {
            return value;
        } else if constexpr (std::is_same_v<T, bool>) {
            return RecordValue(std::in_place_type<bool>, value);
        } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
            return RecordValue(std::in_place_type<std::int64_t>, static_cast<std::int64_t>(value));
        } else if constexpr (std::is_integral_v<T>) {
            return RecordValue(std::in_place_type<std::uint64_t>, static_cast<std::uint64_t>(value));
        } else if constexpr (std::is_floating_point_v<T>) {
            return RecordValue(std::in_place_type<Real>, static_cast<Real>(value));
        } else if constexpr (std::is_convertible_v<const T&, std::string_view>) {
            return RecordValue(std::in_place_type<std::string>, std::string_view(value));
        } else if constexpr (record_layout_detail::RealRange<T>) {
            return RecordValue(std::in_place_type<std::vector<Real>>, std::ranges::begin(value),
                               std::ranges::end(value));
        } else if constexpr (record_layout_detail::NamedRealRange<T>) {
            return RecordValue(std::in_place_type<std::vector<std::pair<std::string, Real>>>,
                               std::ranges::begin(value), std::ranges::end(value));
        } else {
            static_assert(record_layout_detail::kUnsupportedValueType<T>, "RecordValues: unsupported value type");
            return RecordValue{};
        }
    }

    std::map<std::string, RecordValue, std::less<>> values_{};
    std::vector<std::pair<std::string, std::vector<RecordValues>>> rows_{};
    std::map<std::string, std::vector<std::string>, std::less<>> names_{};
};

/// How a Field prints its value: each format is one LogRecord method.
enum class RecordFormat : std::uint8_t {
    ByType,       ///< value(): boolean(), integer(), real() or text() by the value's type
    Boolean,      ///< boolean(): true or false
    Integer,      ///< integer(); a boolean prints 1 or 0
    ShortestReal, ///< real(): the shortest round-trip text
    Fixed,        ///< fixed(): six decimals
    General,      ///< general(): six significant digits
    Text,         ///< text(): as given
    Quoted,       ///< quoted(): '...'
    DoubleQuoted, ///< text() of std::quoted: "..." with \" and \\ escaped
};

/// When a Group prints its entries, and which rows a Count counts and a
/// Children entry prints.
struct RecordCondition {
    enum class Kind : std::uint8_t {
        Always,     ///< always
        Present,    ///< the one source holds a value (not the absent value)
        AllPresent, ///< every source holds a value
        BitsSet,    ///< the integer of the one source has every bit of `mask` (mask 0: always)
    };
    Kind kind{Kind::Always};
    std::vector<std::string> sources{};
    std::uint32_t mask{0};
};

/**
 * @brief One entry of a record layout.
 *
 * key: the printed key; inside Instances its first "{}" takes the instance
 * name, inside Components "_<c>" is appended.  source: the value's source
 * name (empty: the key before the "_<c>" suffix); inside Instances its first
 * "{}" takes the instance name.  For Count and Children the source is a
 * child group, for Instances without fixed names a name list.
 */
struct RecordEntry {
    enum class Kind : std::uint8_t {
        Field,      ///< key=value in `format`; an absent value prints absent_value or `text`
        Literal,    ///< key=`text`
        Presence,   ///< key=true when the source holds a value, else key=false
        Label,      ///< key=the label of the source's ByType text, else key=`text`
        Count,      ///< key=the number of rows of the child group `source` for which `condition` holds
        Group,      ///< `entries` when `condition` holds
        Children,   ///< per row of the child group `source` for which `condition` holds: a child line
                    ///< (word `text`, keys `identifying`) printing `entries` from the row's values
        Instances,  ///< `entries` once per name (`names`, else the name list `source`)
        Components, ///< `entries` once per component c < `count`, reading component c of real arrays
        Tuple,      ///< key=(x0,x1,...) of a real array (LogRecord::shortestRealTuple)
        NamedReals, ///< key_<name>=real per named real, or key=none for an empty list
    };
    Kind kind{Kind::Field};
    std::string key{};
    std::string source{};
    RecordFormat format{RecordFormat::ByType};
    std::string text{};                                        ///< Literal; absent text; Label default; child word
    std::optional<RecordValue> absent_value{};                 ///< Field: printed in `format` when absent
    std::vector<std::pair<std::string, std::string>> labels{}; ///< Label: (ByType text, printed text)
    RecordCondition condition{};                               ///< Group; the rows of Count and Children
    std::vector<std::string> identifying{};                    ///< Children: keys copied from the parent line
    std::vector<std::string> names{};                          ///< Instances: fixed names
    std::size_t count{0};                                      ///< Components
    std::vector<RecordEntry> entries{};                        ///< Group, Children, Instances, Components
};

/// A record as data: the owner, the message, the level, the diagnostic word
/// (none when empty) and the entries in print order.
struct RecordLayout {
    std::string owner{};
    std::string message{};
    LogLevel level{LogLevel::INFO};
    std::string diagnostic{};
    std::vector<RecordEntry> entries{};
};

// Entry constructors, so that a layout table is data only.  `format` and
// `source` are trailing and optional (ByType; the key).

/// key=value of the source in @p format.
[[nodiscard]] inline RecordEntry recordField(std::string key, RecordFormat format = RecordFormat::ByType,
                                             std::string source = {})
{
    return RecordEntry{.kind = RecordEntry::Kind::Field, .key = std::move(key), .source = std::move(source),
                       .format = format};
}

/// key=value of the source in @p format, or @p absent_value in @p format when the source holds the absent value.
[[nodiscard]] inline RecordEntry recordFieldOr(std::string key, RecordValue absent_value,
                                               RecordFormat format = RecordFormat::ByType, std::string source = {})
{
    auto entry = recordField(std::move(key), format, std::move(source));
    entry.absent_value = std::move(absent_value);
    return entry;
}

/// key=value of the source in @p format, or key=@p absent_text when the source holds the absent value.
[[nodiscard]] inline RecordEntry recordFieldOrText(std::string key, std::string absent_text,
                                                   RecordFormat format = RecordFormat::ByType,
                                                   std::string source = {})
{
    auto entry = recordField(std::move(key), format, std::move(source));
    entry.text = std::move(absent_text);
    return entry;
}

/// key=@p text.
[[nodiscard]] inline RecordEntry recordLiteral(std::string key, std::string text)
{
    return RecordEntry{.kind = RecordEntry::Kind::Literal, .key = std::move(key), .text = std::move(text)};
}

/// key=true when @p source holds a value, else key=false.
[[nodiscard]] inline RecordEntry recordPresence(std::string key, std::string source)
{
    return RecordEntry{.kind = RecordEntry::Kind::Presence, .key = std::move(key), .source = std::move(source)};
}

/// key=the label of the source's ByType text (true, 17, a text) in @p labels, else key=@p fallback.
[[nodiscard]] inline RecordEntry recordLabel(std::string key, std::vector<std::pair<std::string, std::string>> labels,
                                             std::string fallback, std::string source = {})
{
    return RecordEntry{.kind = RecordEntry::Kind::Label, .key = std::move(key), .source = std::move(source),
                       .text = std::move(fallback), .labels = std::move(labels)};
}

/// key=the number of rows of the child group @p group for which @p rows holds (each row's own values).
[[nodiscard]] inline RecordEntry recordCount(std::string key, std::string group, RecordCondition rows = {})
{
    return RecordEntry{.kind = RecordEntry::Kind::Count, .key = std::move(key), .source = std::move(group),
                       .condition = std::move(rows)};
}

/// @p entries, printed in place when @p condition holds.
[[nodiscard]] inline RecordEntry recordGroup(RecordCondition condition, std::vector<RecordEntry> entries)
{
    return RecordEntry{.kind = RecordEntry::Kind::Group, .condition = std::move(condition),
                       .entries = std::move(entries)};
}

/// The condition "@p source holds a value".
[[nodiscard]] inline RecordCondition recordPresent(std::string source)
{
    return RecordCondition{.kind = RecordCondition::Kind::Present, .sources = {std::move(source)}};
}

/// The condition "every one of @p sources holds a value".
[[nodiscard]] inline RecordCondition recordAllPresent(std::vector<std::string> sources)
{
    return RecordCondition{.kind = RecordCondition::Kind::AllPresent, .sources = std::move(sources)};
}

/// The condition "the integer held by @p source has every bit of @p mask set" (mask 0: always).
[[nodiscard]] inline RecordCondition recordBitsSet(std::string source, std::uint32_t mask)
{
    return RecordCondition{.kind = RecordCondition::Kind::BitsSet, .sources = {std::move(source)}, .mask = mask};
}

/// Per row of the child group @p group for which @p rows holds (the row's own values): a child line with
/// diagnostic=@p word and the parent's fields named by @p identifying (LogRecord::child), then @p entries printed
/// from the row's values.
[[nodiscard]] inline RecordEntry recordChildren(std::string group, std::string word,
                                                std::vector<std::string> identifying,
                                                std::vector<RecordEntry> entries, RecordCondition rows = {})
{
    return RecordEntry{.kind = RecordEntry::Kind::Children, .source = std::move(group), .text = std::move(word),
                       .condition = std::move(rows), .identifying = std::move(identifying),
                       .entries = std::move(entries)};
}

/// @p entries once per name of @p names, in order.
[[nodiscard]] inline RecordEntry recordInstances(std::vector<std::string> names, std::vector<RecordEntry> entries)
{
    return RecordEntry{.kind = RecordEntry::Kind::Instances, .names = std::move(names),
                       .entries = std::move(entries)};
}

/// @p entries once per name of the values' name list @p list, in order.
[[nodiscard]] inline RecordEntry recordListInstances(std::string list, std::vector<RecordEntry> entries)
{
    return RecordEntry{.kind = RecordEntry::Kind::Instances, .source = std::move(list),
                       .entries = std::move(entries)};
}

/// @p entries once per component c = 0, ..., @p count - 1: keys end in "_<c>" and Fields print component c.
[[nodiscard]] inline RecordEntry recordComponents(std::size_t count, std::vector<RecordEntry> entries)
{
    return RecordEntry{.kind = RecordEntry::Kind::Components, .count = count, .entries = std::move(entries)};
}

/// key=(x0,x1,...) of the source's real array.
[[nodiscard]] inline RecordEntry recordTuple(std::string key, std::string source = {})
{
    return RecordEntry{.kind = RecordEntry::Kind::Tuple, .key = std::move(key), .source = std::move(source)};
}

/// key_<name>=real for each named real of the source, or key=none for an empty list.
[[nodiscard]] inline RecordEntry recordNamedReals(std::string key, std::string source = {})
{
    return RecordEntry{.kind = RecordEntry::Kind::NamedReals, .key = std::move(key), .source = std::move(source)};
}

namespace record_layout_detail {

/// Where an entry prints: the values it reads, the line it prints on, and the
/// enclosing instance name and component, if any.
struct RenderScope {
    const RecordValues* values{nullptr};
    LogRecord* line{nullptr};
    std::optional<std::string_view> instance{};
    std::optional<std::size_t> component{};
};

class RecordRenderer {
public:
    explicit RecordRenderer(const RecordLayout& layout) : layout_(layout) {}

    void render(std::span<const RecordEntry> entries, const RenderScope& scope) const
    {
        for (const auto& entry : entries) {
            renderEntry(entry, scope);
        }
    }

private:
    [[noreturn]] void defect(const std::string& what) const
    {
        throw std::logic_error("renderRecord: '" + layout_.owner + ": " + layout_.message + "' " + what);
    }

    [[noreturn]] void formatDefect(const std::string& source) const
    {
        defect("prints the source '" + source + "' in a format its value does not have");
    }

    [[nodiscard]] static std::string instanced(const std::string& text, const RenderScope& scope)
    {
        return scope.instance.has_value() ? RecordValues::instanceText(text, *scope.instance) : text;
    }

    [[nodiscard]] static std::string keyOf(const RecordEntry& entry, const RenderScope& scope)
    {
        auto key = instanced(entry.key, scope);
        if (scope.component.has_value()) {
            key += "_" + std::to_string(*scope.component);
        }
        return key;
    }

    [[nodiscard]] static std::string sourceOf(const RecordEntry& entry, const RenderScope& scope)
    {
        return instanced(entry.source.empty() ? entry.key : entry.source, scope);
    }

    [[nodiscard]] const RecordValue& valueOf(const std::string& source, const RenderScope& scope) const
    {
        const RecordValue* value = scope.values->find(source);
        if (value == nullptr) {
            defect("reads the missing source '" + source + "'");
        }
        return *value;
    }

    [[nodiscard]] static bool present(const RecordValue& value) noexcept
    {
        return !std::holds_alternative<std::monostate>(value);
    }

    [[nodiscard]] bool holds(const RecordCondition& condition, const RenderScope& scope) const
    {
        switch (condition.kind) {
            case RecordCondition::Kind::Always:
                return true;
            case RecordCondition::Kind::Present:
                if (condition.sources.size() != 1u) {
                    defect("declares a Present condition without exactly one source");
                }
                return present(valueOf(instanced(condition.sources.front(), scope), scope));
            case RecordCondition::Kind::AllPresent:
                if (condition.sources.empty()) {
                    defect("declares an AllPresent condition without a source");
                }
                for (const auto& source : condition.sources) {
                    if (!present(valueOf(instanced(source, scope), scope))) {
                        return false;
                    }
                }
                return true;
            case RecordCondition::Kind::BitsSet: {
                if (condition.sources.size() != 1u) {
                    defect("declares a BitsSet condition without exactly one source");
                }
                if (condition.mask == 0u) {
                    return true;
                }
                const auto source = instanced(condition.sources.front(), scope);
                const RecordValue& value = valueOf(source, scope);
                std::uint64_t bits = 0u;
                if (const auto* u = std::get_if<std::uint64_t>(&value)) {
                    bits = *u;
                } else if (const auto* i = std::get_if<std::int64_t>(&value)) {
                    bits = static_cast<std::uint64_t>(*i);
                } else if (present(value)) {
                    defect("tests the bits of the source '" + source + "', which holds no integer");
                }
                return (bits & condition.mask) == condition.mask;
            }
        }
        defect("declares an unknown condition");
    }

    /// LogRecord::value() of a scalar @p value (ByType); false, printing
    /// nothing, for the absent value, a real array or named reals.
    [[nodiscard]] static bool printByType(LogRecord& line, std::string key, const RecordValue& value)
    {
        return std::visit(
            [&line, &key]([[maybe_unused]] const auto& scalar) {
                using T = std::decay_t<decltype(scalar)>;
                if constexpr (std::is_same_v<T, bool> || std::is_same_v<T, std::int64_t> ||
                              std::is_same_v<T, std::uint64_t> || std::is_same_v<T, Real> ||
                              std::is_same_v<T, std::string>) {
                    line.value(std::move(key), scalar);
                    return true;
                } else {
                    return false;
                }
            },
            value);
    }

    /// The text printByType() prints for @p value, which a Label looks up.
    [[nodiscard]] std::string byTypeText(const RecordValue& value, const std::string& source) const
    {
        LogRecord scratch(layout_.owner);
        if (!printByType(scratch, {}, value)) {
            defect("labels the source '" + source + "', which holds no scalar");
        }
        return scratch.fields().front().value;
    }

    /// One LogRecord call printing @p value in @p format.
    void print(LogRecord& line, std::string key, const RecordValue& value, RecordFormat format,
               const std::string& source) const
    {
        const auto* b = std::get_if<bool>(&value);
        const auto* i = std::get_if<std::int64_t>(&value);
        const auto* u = std::get_if<std::uint64_t>(&value);
        const auto* x = std::get_if<Real>(&value);
        const auto* t = std::get_if<std::string>(&value);
        switch (format) {
            case RecordFormat::ByType:
                if (!printByType(line, std::move(key), value)) {
                    formatDefect(source);
                }
                return;
            case RecordFormat::Boolean:
                if (b == nullptr) {
                    formatDefect(source);
                }
                line.boolean(std::move(key), *b);
                return;
            case RecordFormat::Integer:
                if (b != nullptr) {
                    line.integer(std::move(key), *b ? 1 : 0);
                } else if (i != nullptr) {
                    line.integer(std::move(key), *i);
                } else if (u != nullptr) {
                    line.integer(std::move(key), *u);
                } else {
                    formatDefect(source);
                }
                return;
            case RecordFormat::ShortestReal:
            case RecordFormat::Fixed:
            case RecordFormat::General:
                if (x == nullptr) {
                    formatDefect(source);
                }
                if (format == RecordFormat::ShortestReal) {
                    line.real(std::move(key), *x);
                } else if (format == RecordFormat::Fixed) {
                    line.fixed(std::move(key), *x);
                } else {
                    line.general(std::move(key), *x);
                }
                return;
            case RecordFormat::Text:
            case RecordFormat::Quoted:
            case RecordFormat::DoubleQuoted:
                if (t == nullptr) {
                    formatDefect(source);
                }
                if (format == RecordFormat::Text) {
                    line.text(std::move(key), *t);
                } else if (format == RecordFormat::Quoted) {
                    line.quoted(std::move(key), *t);
                } else {
                    std::ostringstream stream;
                    stream << std::quoted(*t);
                    line.text(std::move(key), stream.str());
                }
                return;
        }
        formatDefect(source);
    }

    void renderField(const RecordEntry& entry, const RenderScope& scope) const
    {
        const auto source = sourceOf(entry, scope);
        const RecordValue& value = valueOf(source, scope);
        auto key = keyOf(entry, scope);
        if (!present(value)) {
            if (entry.absent_value.has_value()) {
                print(*scope.line, std::move(key), *entry.absent_value, entry.format, source);
            } else if (!entry.text.empty()) {
                scope.line->text(std::move(key), entry.text);
            } else {
                defect("reads the absent value of '" + source + "', which declares no absent form");
            }
            return;
        }
        if (!scope.component.has_value()) {
            print(*scope.line, std::move(key), value, entry.format, source);
            return;
        }
        const auto* components = std::get_if<std::vector<Real>>(&value);
        if (components == nullptr || *scope.component >= components->size()) {
            defect("reads component " + std::to_string(*scope.component) + " of '" + source +
                   "', which holds no such component");
        }
        print(*scope.line, std::move(key), RecordValue(std::in_place_type<Real>, (*components)[*scope.component]),
              entry.format, source);
    }

    void renderEntry(const RecordEntry& entry, const RenderScope& scope) const
    {
        switch (entry.kind) {
            case RecordEntry::Kind::Field:
                renderField(entry, scope);
                return;
            case RecordEntry::Kind::Literal:
                scope.line->text(keyOf(entry, scope), entry.text);
                return;
            case RecordEntry::Kind::Presence:
                scope.line->boolean(keyOf(entry, scope), present(valueOf(sourceOf(entry, scope), scope)));
                return;
            case RecordEntry::Kind::Label: {
                const auto source = sourceOf(entry, scope);
                const RecordValue& value = valueOf(source, scope);
                const auto text = byTypeText(value, source);
                const std::string* printed = &entry.text;
                for (const auto& [from, to] : entry.labels) {
                    if (from == text) {
                        printed = &to;
                        break;
                    }
                }
                scope.line->text(keyOf(entry, scope), *printed);
                return;
            }
            case RecordEntry::Kind::Count: {
                std::size_t count = 0u;
                for (const auto& row : scope.values->rows(instanced(entry.source, scope))) {
                    if (holds(entry.condition, RenderScope{&row, scope.line, scope.instance, scope.component})) {
                        ++count;
                    }
                }
                scope.line->integer(keyOf(entry, scope), count);
                return;
            }
            case RecordEntry::Kind::Group:
                if (holds(entry.condition, scope)) {
                    render(entry.entries, scope);
                }
                return;
            case RecordEntry::Kind::Children: {
                const std::vector<std::string_view> keys(entry.identifying.begin(), entry.identifying.end());
                for (const auto& row : scope.values->rows(instanced(entry.source, scope))) {
                    if (!holds(entry.condition, RenderScope{&row, scope.line, scope.instance, scope.component})) {
                        continue;
                    }
                    LogRecord& child = scope.line->child(entry.text, std::span<const std::string_view>(keys));
                    render(entry.entries, RenderScope{&row, &child, scope.instance, scope.component});
                }
                return;
            }
            case RecordEntry::Kind::Instances: {
                if (scope.instance.has_value()) {
                    defect("nests Instances");
                }
                std::span<const std::string> names(entry.names);
                if (entry.names.empty()) {
                    const auto* list = scope.values->findNames(entry.source);
                    if (list == nullptr) {
                        defect("repeats over the missing name list '" + entry.source + "'");
                    }
                    names = *list;
                }
                for (const auto& name : names) {
                    render(entry.entries, RenderScope{scope.values, scope.line, name, scope.component});
                }
                return;
            }
            case RecordEntry::Kind::Components:
                if (scope.component.has_value()) {
                    defect("nests Components");
                }
                for (std::size_t c = 0; c < entry.count; ++c) {
                    render(entry.entries, RenderScope{scope.values, scope.line, scope.instance, c});
                }
                return;
            case RecordEntry::Kind::Tuple: {
                const auto source = sourceOf(entry, scope);
                const auto* array = std::get_if<std::vector<Real>>(&valueOf(source, scope));
                if (array == nullptr) {
                    defect("prints the source '" + source + "' as a tuple without a real array");
                }
                scope.line->text(keyOf(entry, scope), LogRecord::shortestRealTuple(*array));
                return;
            }
            case RecordEntry::Kind::NamedReals: {
                const auto source = sourceOf(entry, scope);
                const auto* list = std::get_if<std::vector<std::pair<std::string, Real>>>(&valueOf(source, scope));
                if (list == nullptr) {
                    defect("prints the source '" + source + "' as named reals without a list of them");
                }
                const auto key = keyOf(entry, scope);
                if (list->empty()) {
                    scope.line->text(key, "none");
                }
                for (const auto& [name, x] : *list) {
                    scope.line->real(key + "_" + name, x);
                }
                return;
            }
        }
        defect("declares an unknown entry kind");
    }

    const RecordLayout& layout_;
};

} // namespace record_layout_detail

/**
 * @brief The record of @p layout with @p values: the LogRecord calls the
 *        entries describe, in order.
 *
 * The record is LogRecord(owner, message, level), then diagnostic() when the
 * layout names one, then rootOnly(@p root_only) before any child line, so
 * every child line carries the flag; the caller decides it, and whether to
 * print, as at a hand-built record.  Throws std::logic_error for a defect of
 * the layout or of its producer: a source or a name list the values do not
 * hold, an absent Field value without an absent form, a value of a type its
 * format does not print, a missing component, nested Instances or
 * Components.
 */
[[nodiscard]] inline LogRecord renderRecord(const RecordLayout& layout, const RecordValues& values,
                                            bool root_only = false)
{
    LogRecord record(layout.owner, layout.message, layout.level);
    if (!layout.diagnostic.empty()) {
        record.diagnostic(layout.diagnostic);
    }
    record.rootOnly(root_only);
    record_layout_detail::RecordRenderer(layout).render(layout.entries, record_layout_detail::RenderScope{
                                                                            .values = &values, .line = &record});
    return record;
}

} // namespace FE
} // namespace svmp

#endif // SVMP_FE_CORE_LOG_RECORD_H
