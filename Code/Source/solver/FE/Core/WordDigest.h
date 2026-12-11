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
 * @brief One 64-bit FNV digest of an ordered word stream, configured, not copied
 *
 * An identity that is never printed is a digest of an ordered word stream; an
 * identity that is printed or persisted keeps its digest variant.  Every
 * variant is the FNV xor-then-multiply step over 64-bit words, configured by
 *
 *  - the starting basis (the standard FNV-1a offset basis, or the short basis
 *    in use since the cut-context keys);
 *  - the mix: a whole word per step, or its eight bytes least significant
 *    first;
 *  - the finaliser: none, or a 64-bit avalanche;
 *  - whether a real equal to zero is written as +0 before its bits are taken.
 *
 * The named configurations below are the ones in use; a persisted format names
 * its configuration and never changes it.
 */

#include "Core/Types.h"

#include <bit>
#include <concepts>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

namespace svmp {
namespace FE {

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
        append(std::bit_cast<std::uint64_t>(value));
    }

    /// Each byte of @p text as one word, then the word 0xff.
    constexpr void append(std::string_view text) noexcept
    {
        for (const char c : text) append(static_cast<std::uint64_t>(static_cast<unsigned char>(c)));
        append(std::uint64_t{0xffu});
    }

    /// The accumulator, without the finaliser.
    [[nodiscard]] constexpr std::uint64_t state() const noexcept { return state_; }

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
