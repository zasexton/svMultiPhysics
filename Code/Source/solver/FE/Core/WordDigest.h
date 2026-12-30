/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_CORE_WORD_DIGEST_H
#define SVMP_FE_CORE_WORD_DIGEST_H

/**
 * @file WordDigest.h
 * @brief Ordered 64-bit word streams: their canonical entries and their
 *        digest
 *
 * A canonical word stream is a sequence of 64-bit words that ranks compare
 * word by word, or that a persisted format writes.  Its order is the call
 * order of the entries below: the encoder of a record declares it, and it is
 * never taken from a log layout of the same record.  The words are
 *
 *  - a real by its IEEE bits, and a text by its length, then one word per
 *    byte;
 *  - an integral or enumeration value zero-extended (its own-width bit
 *    pattern) or sign-extended (the value modulo 2^64), each record keeping
 *    the extension its words have;
 *  - an optional value after a presence word, of variable width (the word 1
 *    and the value's words, or the word 0 alone) or of fixed width (the word
 *    1 or 0, then the value's word or a stated absent value);
 *  - a sequence as its element count, then each element's words in order.
 *
 * The entries are pure; agreement over ranks is a collective of the caller.
 *
 * An identity that is never printed is a digest of an ordered word stream; an
 * identity that is printed or persisted keeps its digest variant.  Every
 * single-word variant is the FNV xor-then-multiply step over 64-bit words,
 * configured by
 *
 *  - the starting basis (the standard FNV-1a offset basis, or the short basis
 *    in use since the cut-context keys);
 *  - the mix: a whole word per step, or its eight bytes least significant
 *    first;
 *  - the finaliser: none, or a 64-bit avalanche;
 *  - whether a real equal to zero is written as +0 before its bits are taken.
 *
 * A pair digest (WordPairDigest) carries one such variant as its first word,
 * plus a second word over the same stream.  The second word's step is not an
 * FNV step: it rotates the splitmix64 finaliser of each word into its
 * accumulator, then multiplies by and adds two fixed odd constants.  The two
 * words are compared together, as a 128-bit key, or printed together, as the
 * semantic fingerprint of a closed constraint set.  A pair's configuration is
 * its first word's; its second step never changes.
 *
 * The named configurations below are the ones in use; a persisted format names
 * its configuration and never changes it.  A digest folds a stream to one
 * word; its text form (each byte, then the word 0xff) differs from
 * appendCanonicalString on purpose, and each keeps its words.
 */

#include "Core/Types.h"

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <iterator>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {

// ---- Canonical word streams ----

/// A canonical word stream: 64-bit words compared word by word across ranks
/// or written to a persisted format, in the call order of the entries below.
using CanonicalWords = std::vector<std::uint64_t>;

/// The word itself.
inline void appendCanonicalWord(CanonicalWords& words, std::uint64_t value)
{
    words.push_back(value);
}

/// The word 1 or 0.
inline void appendCanonicalBool(CanonicalWords& words, bool value)
{
    appendCanonicalWord(words, value ? 1u : 0u);
}

/// The IEEE bits of a real.
[[nodiscard]] constexpr std::uint64_t canonicalRealWord(Real value) noexcept
{
    static_assert(sizeof(Real) == sizeof(std::uint64_t), "a canonical real word is the 64 bits of a Real");
    return std::bit_cast<std::uint64_t>(value);
}

/// The word of canonicalRealWord(value).
inline void appendCanonicalReal(CanonicalWords& words, Real value)
{
    appendCanonicalWord(words, canonicalRealWord(value));
}

/// An integral or enumeration value's own-width bit pattern, zero-extended to
/// 64 bits (bool has no unsigned counterpart and is refused).
template <class T>
    requires((std::integral<T> && !std::same_as<T, bool>) || std::is_enum_v<T>)
void appendCanonicalZeroExtended(CanonicalWords& words, T value)
{
    if constexpr (std::is_enum_v<T>) {
        using Underlying = std::underlying_type_t<T>;
        appendCanonicalWord(words, static_cast<std::uint64_t>(static_cast<std::make_unsigned_t<Underlying>>(value)));
    } else {
        appendCanonicalWord(words, static_cast<std::uint64_t>(static_cast<std::make_unsigned_t<T>>(value)));
    }
}

/// An integral or enumeration value modulo 2^64: a signed value or underlying
/// type is sign-extended, an unsigned one is written as is.
template <class T>
    requires(std::integral<T> || std::is_enum_v<T>)
void appendCanonicalSignExtended(CanonicalWords& words, T value)
{
    if constexpr (std::is_enum_v<T>) {
        appendCanonicalWord(words, static_cast<std::uint64_t>(static_cast<std::underlying_type_t<T>>(value)));
    } else {
        appendCanonicalWord(words, static_cast<std::uint64_t>(value));
    }
}

/// The length, then one word per byte (as unsigned char).
inline void appendCanonicalString(CanonicalWords& words, std::string_view text)
{
    appendCanonicalWord(words, static_cast<std::uint64_t>(text.size()));
    for (const unsigned char byte : text) {
        appendCanonicalWord(words, static_cast<std::uint64_t>(byte));
    }
}

/// Variable width: the word 1, then append(words, *value); or the word 0
/// alone.  @p value is a std::optional or a pointer.  Returns whether the
/// value was present.
template <class Nullable, class Append>
    requires requires(const Nullable& value) {
        static_cast<bool>(value);
        *value;
    }
bool appendCanonicalOptional(CanonicalWords& words, const Nullable& value, Append&& append)
{
    const bool present = static_cast<bool>(value);
    appendCanonicalBool(words, present);
    if (present) {
        append(words, *value);
    }
    return present;
}

/// Fixed width: the word 1 or 0, then the word of value.value_or(absent) by
/// the rule of its type: a real by its bits, an integral or enumeration value
/// sign-extended (an unsigned one as is).  Every caller states its absent
/// value.
template <class T>
    requires(std::same_as<T, Real> || std::integral<T> || std::is_enum_v<T>)
void appendCanonicalFixedOptional(CanonicalWords& words, const std::optional<T>& value,
                                  std::type_identity_t<T> absent)
{
    appendCanonicalBool(words, value.has_value());
    if constexpr (std::same_as<T, Real>) {
        appendCanonicalReal(words, value.value_or(absent));
    } else {
        appendCanonicalSignExtended(words, value.value_or(absent));
    }
}

/// How a word stream writes a value that may be absent: Variable writes the
/// word 1 and the value's words, or the word 0 alone (appendCanonicalOptional);
/// Fixed writes the word 1 or 0 and then the value's words or those of the
/// stated absent value (appendCanonicalFixedOptional), so every value takes the
/// same number of words.
enum class OptionalWordForm : std::uint8_t { Variable, Fixed };

/// The element count, then append(words, element) for each element in the
/// range's order (a caller that needs a canonical order sorts first).
template <class Range, class Append>
void appendCanonicalSequence(CanonicalWords& words, const Range& range, Append&& append)
{
    appendCanonicalWord(words, static_cast<std::uint64_t>(std::size(range)));
    for (const auto& element : range) {
        append(words, element);
    }
}

// ---- Digests of word streams ----

/// The standard 64-bit FNV-1a offset basis.
inline constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ull;
/// The short basis in use since the cut-context keys (one decimal digit fewer than the standard basis).
inline constexpr std::uint64_t kShortOffsetBasis = 1469598103934665603ull;
/// The 64-bit FNV prime.
inline constexpr std::uint64_t kFnvPrime = 1099511628211ull;

/// One step mixes a whole word (h ^= w; h *= p), or the word's eight bytes, least significant first.
enum class WordMix : std::uint8_t { Word, Bytes8 };

/// The value is the accumulator, or the accumulator after a 64-bit avalanche.
enum class DigestFinalizer : std::uint8_t { None, Avalanche64 };

struct WordDigestConfig {
    std::uint64_t basis;
    WordMix mix;
    DigestFinalizer finalizer;
    bool normalize_negative_zero;  ///< a real equal to zero is appended as the bits of +0
};

inline constexpr WordDigestConfig kWordsStandardBasis{kFnvOffsetBasis, WordMix::Word, DigestFinalizer::None, false};
inline constexpr WordDigestConfig kWordsShortBasis{kShortOffsetBasis, WordMix::Word, DigestFinalizer::None, false};
inline constexpr WordDigestConfig kWordsShortBasisCanonicalZero{kShortOffsetBasis, WordMix::Word,
                                                                DigestFinalizer::None, true};
inline constexpr WordDigestConfig kBytesShortBasis{kShortOffsetBasis, WordMix::Bytes8, DigestFinalizer::None, false};
inline constexpr WordDigestConfig kBytesStandardAvalanche{kFnvOffsetBasis, WordMix::Bytes8,
                                                          DigestFinalizer::Avalanche64, false};

class WordDigest {
public:
    explicit constexpr WordDigest(const WordDigestConfig& config) noexcept : config_(config), state_(config.basis) {}

    /// A digest of @p config whose accumulator is @p state (an accumulator its caller holds).
    [[nodiscard]] static constexpr WordDigest resume(const WordDigestConfig& config, std::uint64_t state) noexcept
    {
        WordDigest digest(config);
        digest.state_ = state;
        return digest;
    }

    /// The one mixing step.
    [[nodiscard]] static constexpr std::uint64_t mix(std::uint64_t h, std::uint64_t word, WordMix how) noexcept
    {
        if (how == WordMix::Word) {
            h ^= word;
            h *= kFnvPrime;
            return h;
        }
        for (unsigned byte = 0; byte < 8u; ++byte) {
            h ^= word & 0xffu;
            h *= kFnvPrime;
            word >>= 8u;
        }
        return h;
    }

    constexpr void append(std::uint64_t word) noexcept { state_ = mix(state_, word, config_.mix); }

    /// The bits of @p value, after a value equal to zero is written as +0 when the configuration says so.
    template <std::floating_point T>
    void append(T value) noexcept
    {
        static_assert(std::is_same_v<T, Real>, "WordDigest appends the bits of a Real");
        if (config_.normalize_negative_zero && value == Real{0}) value = Real{0};
        append(canonicalRealWord(value));
    }

    /// Each byte of @p text as one word, then the word 0xff.
    constexpr void append(std::string_view text) noexcept
    {
        for (const char c : text) append(static_cast<std::uint64_t>(static_cast<unsigned char>(c)));
        append(std::uint64_t{0xffu});
    }

    /// The accumulator, without the finaliser.
    [[nodiscard]] constexpr std::uint64_t state() const noexcept { return state_; }

    /// The configuration this digest was built with.
    [[nodiscard]] constexpr const WordDigestConfig& config() const noexcept { return config_; }

    /// The accumulator after the configured finaliser.
    [[nodiscard]] constexpr std::uint64_t value() const noexcept
    {
        if (config_.finalizer == DigestFinalizer::None) return state_;
        auto h = state_;
        h ^= h >> 33u;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33u;
        h *= 0xc4ceb9fe1a85ec53ull;
        return h ^ (h >> 33u);
    }

    /// value(), with 0 written as 1 (so that 0 can mean "none").
    [[nodiscard]] constexpr std::uint64_t nonzeroValue() const noexcept
    {
        const auto h = value();
        return h == 0u ? 1u : h;
    }

private:
    WordDigestConfig config_;
    std::uint64_t state_;
};

/// The splitmix64 finaliser: a bijective 64-bit avalanche of one word (0 maps to 0).
[[nodiscard]] constexpr std::uint64_t splitMix64Finalizer(std::uint64_t word) noexcept
{
    word ^= word >> 30u;
    word *= 0xbf58476d1ce4e5b9ull;
    word ^= word >> 27u;
    word *= 0x94d049bb133111ebull;
    word ^= word >> 31u;
    return word;
}

/// Two independent 64-bit digests of one word stream: the first is a WordDigest
/// of the stated configuration, the second rotates the splitmix64 finaliser of
/// each word into its own accumulator.  Both words digest the same stream.
class WordPairDigest {
public:
    /// The second word's starting value.
    static constexpr std::uint64_t kSecondBasis = 0x9e3779b97f4a7c15ull;

    explicit constexpr WordPairDigest(const WordDigestConfig& config) noexcept : first_(config) {}

    /// The second word's step.
    [[nodiscard]] static constexpr std::uint64_t mixSecond(std::uint64_t h, std::uint64_t word) noexcept
    {
        return std::rotl(h ^ splitMix64Finalizer(word), 27) * 0x9e3779b185ebca87ull + 0x632be59bd9b4e019ull;
    }

    constexpr void append(std::uint64_t word) noexcept
    {
        first_.append(word);
        second_ = mixSecond(second_, word);
    }

    /// The bits of @p value, after the first configuration's zero rule, appended to both words.
    template <std::floating_point T>
    void append(T value) noexcept
    {
        static_assert(std::is_same_v<T, Real>, "WordPairDigest appends the bits of a Real");
        if (first_.config().normalize_negative_zero && value == Real{0}) value = Real{0};
        append(canonicalRealWord(value));
    }

    /// The first word's value() and the second word.
    [[nodiscard]] constexpr std::array<std::uint64_t, 2> value() const noexcept
    {
        return {{first_.value(), second_}};
    }

private:
    WordDigest first_;
    std::uint64_t second_{kSecondBasis};
};

/// The value() of a digest of @p config after each of @p words in order (a word stream's checksum).
[[nodiscard]] constexpr std::uint64_t wordStreamDigest(const WordDigestConfig& config,
                                                       std::span<const std::uint64_t> words) noexcept
{
    WordDigest digest(config);
    for (const auto word : words) digest.append(word);
    return digest.value();
}

/// The digest of (key, revision) pairs in record order (kBytesShortBasis): 0 for no pair, else nonzeroValue().
[[nodiscard]] inline std::uint64_t
revisionSetDigest(std::span<const std::pair<std::uint64_t, std::uint64_t>> pairs) noexcept
{
    if (pairs.empty()) return 0u;
    WordDigest digest(kBytesShortBasis);
    for (const auto& [key, revision] : pairs) {
        digest.append(key);
        digest.append(revision);
    }
    return digest.nonzeroValue();
}

} // namespace FE
} // namespace svmp

#endif // SVMP_FE_CORE_WORD_DIGEST_H
