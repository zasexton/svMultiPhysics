/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Core/WordDigest.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace svmp::FE;

// Each literal below was computed by the helper the configuration replaces, on the same input, before the switch.
const std::vector<std::uint64_t> kWords{0u, 1u, 0xffffffffffffffffull, 0x0123456789abcdefull, 42u};

std::uint64_t digestOf(const WordDigestConfig& config, const std::vector<std::uint64_t>& words)
{
    WordDigest digest(config);
    for (const auto word : words) digest.append(word);
    return digest.value();
}

TEST(WordDigest, EachConfigurationKeepsTheValueOfTheHelperItReplaces)
{
    // Bytes from the standard basis with the avalanche finaliser: the planar material digest (persisted).
    EXPECT_EQ(digestOf(kBytesStandardAvalanche, kWords), 0xae722130a946347cull);
    // Whole words from the short basis: the cut-context key mix and the constraint-semantics key.
    EXPECT_EQ(digestOf(kWordsShortBasis, kWords), 0x8850415841d185ccull);
    EXPECT_EQ(digestOf(kWordsShortBasisCanonicalZero, kWords), 0x8850415841d185ccull);

    // Bytes from the short basis: the algebraic state revision (size, then the raw bits of each value).
    const std::array<Real, 5> values{1.5, -0.0, 0.0, -2.25, std::numeric_limits<Real>::infinity()};
    WordDigest state(kBytesShortBasis);
    state.append(static_cast<std::uint64_t>(values.size()));
    for (const auto value : values) state.append(value);
    EXPECT_EQ(state.nonzeroValue(), 0x019f252dd15809e0ull);
}

TEST(WordDigest, CanonicalZeroWritesBothSignedZerosAsPlusZero)
{
    // Whole words from the short basis, -0 written as +0: the stage revision.
    const auto revision = [](Real state_time, Real parameter, Real first, Real second) {
        WordDigest digest(kWordsShortBasisCanonicalZero);
        for (const std::uint64_t word : {5u, 6u, 7u}) digest.append(word);
        digest.append(state_time);
        digest.append(Real{0.5});
        digest.append(std::uint64_t{1});
        digest.append(Real{0.25});
        digest.append(parameter);
        digest.append(std::uint64_t{3});
        for (const auto value : {first, second, Real{3}}) digest.append(value);
        return digest.nonzeroValue();
    };
    EXPECT_EQ(revision(-0.0, -0.0, -0.0, 0.0), 0xc8d59f1ba9fa844bull);
    EXPECT_EQ(revision(0.0, 0.0, 0.0, -0.0), 0xc8d59f1ba9fa844bull);

    // Without the canonical zero the sign of zero is part of the digest.
    WordDigest plus(kWordsShortBasis), minus(kWordsShortBasis);
    plus.append(Real{0.0});
    minus.append(Real{-0.0});
    EXPECT_NE(plus.value(), minus.value());
    EXPECT_EQ(minus.value(), WordDigest::mix(kShortOffsetBasis, std::bit_cast<std::uint64_t>(-0.0), WordMix::Word));
}

TEST(WordDigest, NonzeroValueWritesZeroAsOne)
{
    // h ^ basis = 0 after the first word, and 0 * prime = 0.
    WordDigest digest(kWordsShortBasis);
    digest.append(kShortOffsetBasis);
    EXPECT_EQ(digest.value(), 0u);
    EXPECT_EQ(digest.nonzeroValue(), 1u);
    WordDigest other(kWordsShortBasis);
    other.append(std::uint64_t{1});
    EXPECT_EQ(other.nonzeroValue(), other.value());
}

TEST(WordDigest, ResumeContinuesAnAccumulatorItsCallerHolds)
{
    for (const auto* config : {&kWordsShortBasis, &kBytesShortBasis, &kBytesStandardAvalanche}) {
        WordDigest whole(*config), first(*config);
        for (const auto word : kWords) whole.append(word);
        for (std::size_t i = 0; i < 2; ++i) first.append(kWords[i]);
        auto rest = WordDigest::resume(*config, first.state());
        for (std::size_t i = 2; i < kWords.size(); ++i) rest.append(kWords[i]);
        EXPECT_EQ(rest.state(), whole.state());
        EXPECT_EQ(rest.value(), whole.value());
    }
    // The finaliser applies to value() only.
    WordDigest avalanche(kBytesStandardAvalanche);
    EXPECT_EQ(avalanche.state(), kFnvOffsetBasis);
    EXPECT_NE(avalanche.value(), kFnvOffsetBasis);
}

TEST(WordDigest, TextIsEachByteAsAWordThenTheWord0xff)
{
    // The cut-context string mix: a byte at or above 128 is mixed unsigned.
    WordDigest text(kWordsShortBasis);
    text.append(std::string_view("level\xe9"));
    EXPECT_EQ(text.value(), 0x9896ad24a81a8623ull);

    WordDigest words(kWordsShortBasis);
    for (const std::uint64_t word : {0x6cu, 0x65u, 0x76u, 0x65u, 0x6cu, 0xe9u, 0xffu}) words.append(word);
    EXPECT_EQ(text.value(), words.value());
}

TEST(WordDigest, RevisionSetDigestIsZeroWhenEmptyAndBytesFromTheShortBasisOtherwise)
{
    EXPECT_EQ(revisionSetDigest({}), 0u);
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 2> pairs{
        std::pair<std::uint64_t, std::uint64_t>{3u, 7u},
        std::pair<std::uint64_t, std::uint64_t>{9u, 0xfedcba9876543210ull}};
    EXPECT_EQ(revisionSetDigest(pairs), 0xafef7c54105cdd4eull);
    // The order of the pairs is part of the digest.
    const std::array<std::pair<std::uint64_t, std::uint64_t>, 2> reversed{pairs[1], pairs[0]};
    EXPECT_NE(revisionSetDigest(reversed), revisionSetDigest(pairs));
}

TEST(WordDigest, TheStepIsTheFnvStepOnWordsOrOnBytesLeastSignificantFirst)
{
    constexpr std::uint64_t word = 0x0807060504030201ull;
    EXPECT_EQ(WordDigest::mix(kShortOffsetBasis, word, WordMix::Word), (kShortOffsetBasis ^ word) * kFnvPrime);
    std::uint64_t bytes = kFnvOffsetBasis;
    for (std::uint64_t b = 1; b <= 8; ++b) bytes = (bytes ^ b) * kFnvPrime;
    EXPECT_EQ(WordDigest::mix(kFnvOffsetBasis, word, WordMix::Bytes8), bytes);
    static_assert(WordDigest::mix(0u, 0u, WordMix::Word) == 0u);
}

} // namespace
