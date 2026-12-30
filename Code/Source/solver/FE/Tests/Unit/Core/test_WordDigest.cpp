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
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace svmp::FE;

// Each literal below was computed by the helper the configuration replaces, on the same input, before the switch.
const std::vector<std::uint64_t> kWords{0u, 1u, 0xffffffffffffffffull, 0x0123456789abcdefull, 42u};

TEST(WordDigest, EachConfigurationKeepsTheValueOfTheHelperItReplaces)
{
    // Bytes from the standard basis with the avalanche finaliser: the planar material digest and the time-history
    // packet digest (persisted).
    EXPECT_EQ(wordStreamDigest(kBytesStandardAvalanche, kWords), 0xae722130a946347cull);
    // Whole words from the short basis: the cut-context key mix and the constraint-semantics key.
    EXPECT_EQ(wordStreamDigest(kWordsShortBasis, kWords), 0x8850415841d185ccull);
    EXPECT_EQ(wordStreamDigest(kWordsShortBasisCanonicalZero, kWords), 0x8850415841d185ccull);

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

TEST(WordDigest, WordStreamDigestIsTheValueAfterEachWordInOrder)
{
    for (const auto* config : {&kWordsShortBasis, &kBytesShortBasis, &kBytesStandardAvalanche}) {
        WordDigest digest(*config);
        EXPECT_EQ(wordStreamDigest(*config, {}), digest.value());
        for (const auto word : kWords) digest.append(word);
        EXPECT_EQ(wordStreamDigest(*config, kWords), digest.value());
    }
    // The order of the words is part of the digest.
    const std::vector<std::uint64_t> reversed(kWords.rbegin(), kWords.rend());
    EXPECT_NE(wordStreamDigest(kBytesStandardAvalanche, reversed), wordStreamDigest(kBytesStandardAvalanche, kWords));
    static_assert(wordStreamDigest(kWordsShortBasis, {}) == kShortOffsetBasis);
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

// The canonical-word entries.  Every expected vector is a literal: the words the replaced helpers wrote for the same
// arguments.

enum class SignedByte : std::int8_t { Minus = -1, Plus = 1 };
enum class UnsignedByte : std::uint8_t { Top = 255 };

template <class Append>
CanonicalWords wordsOf(Append&& append)
{
    CanonicalWords words;
    append(words);
    return words;
}

// The splitmix64 finaliser keeps the values of the two bodies it replaces
// (level_set::avalancheCutTopologyFingerprint and the driver's mesh-boundary
// state word, identical bodies), recorded at 144d59cb8; after the splitmix64
// increment it keeps the values of the aggregation's reuse avalanche.
TEST(WordDigest, SplitMix64FinalizerKeepsTheValuesOfTheBodiesItReplaces)
{
    EXPECT_EQ(splitMix64Finalizer(0u), 0u);
    EXPECT_NE(splitMix64Finalizer(1u), 1u);
    constexpr std::array<std::pair<std::uint64_t, std::uint64_t>, 5> finalized{{
        {0x0ull, 0x0ull},
        {0x1ull, 0x5692161d100b05e5ull},
        {0x61ull, 0xaeff7d4b5b72ec99ull},
        {0xdeadbeefcafebabeull, 0x7ad6664f09ffe52cull},
        {0xffffffffffffffffull, 0xb4d055fcf2cbbd7bull},
    }};
    for (const auto& [word, value] : finalized) EXPECT_EQ(splitMix64Finalizer(word), value) << word;
    constexpr std::array<std::pair<std::uint64_t, std::uint64_t>, 5> stepped{{
        {0x0ull, 0xe220a8397b1dcdafull},
        {0x1ull, 0x910a2dec89025cc1ull},
        {0x61ull, 0x4f5da978776a9db1ull},
        {0xdeadbeefcafebabeull, 0x0d7d93560d1929d2ull},
        {0xffffffffffffffffull, 0xe4d971771b652c20ull},
    }};
    for (const auto& [word, value] : stepped) {
        EXPECT_EQ(splitMix64Finalizer(word + 0x9e3779b97f4a7c15ull), value) << word;
    }
    static_assert(splitMix64Finalizer(0u) == 0u);
}

// The pair keeps the values of the two pair bodies it replaces (the
// aggregation's reuse digest on the standard basis, the semantic fingerprint's
// mixer on the short basis), recorded at 144d59cb8 on one word and real stream.
TEST(WordPairDigest, KeepsTheValuesOfTheTwoBodiesItReplaces)
{
    constexpr std::array<std::uint64_t, 5> words{{0u, 1u, 0x61u, 0xffffffffffffffffull, 0x123456789abcdef0ull}};
    constexpr std::array<Real, 4> reals{{1.5, -0.0, 0.0, -2.75e-300}};
    const auto digest_of = [&](const WordDigestConfig& config) {
        WordPairDigest pair(config);
        for (const auto word : words) pair.append(word);
        for (const auto real : reals) pair.append(real);
        return pair.value();
    };
    EXPECT_EQ(digest_of(kWordsStandardBasis),
              (std::array<std::uint64_t, 2>{{0x034dfae7ce882150ull, 0xfb581b6a5d7e9a27ull}}));
    EXPECT_EQ(digest_of(kWordsShortBasis),
              (std::array<std::uint64_t, 2>{{0xec682c2d12874ee2ull, 0xfb581b6a5d7e9a27ull}}));
}

TEST(WordPairDigest, FirstWordIsAWordDigestOfTheSameConfiguration)
{
    for (const auto& config : {kWordsStandardBasis, kWordsShortBasis, kBytesShortBasis, kBytesStandardAvalanche}) {
        WordPairDigest pair(config);
        WordDigest single(config);
        EXPECT_EQ(pair.value()[1], WordPairDigest::kSecondBasis);
        EXPECT_EQ(pair.value()[0], single.value());
        for (const auto word : std::array<std::uint64_t, 3>{{7u, 0u, 0x8000000000000000ull}}) {
            pair.append(word);
            single.append(word);
        }
        pair.append(Real{-3.5});
        single.append(Real{-3.5});
        EXPECT_EQ(pair.value()[0], single.value());
    }
}

TEST(WordPairDigest, ARealIsOneWordInBothAccumulatorsAfterTheFirstConfigurationsZeroRule)
{
    WordPairDigest by_value(kWordsShortBasis);
    WordPairDigest by_word(kWordsShortBasis);
    by_value.append(Real{1.25});
    by_word.append(canonicalRealWord(Real{1.25}));
    EXPECT_EQ(by_value.value(), by_word.value());

    WordPairDigest kept(kWordsShortBasis);
    WordPairDigest positive(kWordsShortBasis);
    kept.append(Real{-0.0});
    positive.append(Real{0.0});
    EXPECT_NE(kept.value(), positive.value());

    WordPairDigest written(kWordsShortBasisCanonicalZero);
    WordPairDigest plus(kWordsShortBasisCanonicalZero);
    written.append(Real{-0.0});
    plus.append(Real{0.0});
    EXPECT_EQ(written.value(), plus.value());
}

TEST(CanonicalWords, WordAndBoolAreTheWordItselfAndOneOrZero)
{
    EXPECT_EQ(wordsOf([](CanonicalWords& w) {
                  appendCanonicalWord(w, 0u);
                  appendCanonicalWord(w, 0xfedcba9876543210ull);
                  appendCanonicalBool(w, true);
                  appendCanonicalBool(w, false);
              }),
              (CanonicalWords{0u, 0xfedcba9876543210ull, 1u, 0u}));
}

TEST(CanonicalWords, RealsEnterByTheirBitsWithBothZerosAndNanKept)
{
    EXPECT_EQ(canonicalRealWord(Real{0.0}), 0x0000000000000000ull);
    EXPECT_EQ(canonicalRealWord(Real{-0.0}), 0x8000000000000000ull);
    EXPECT_EQ(canonicalRealWord(Real{1.5}), 0x3ff8000000000000ull);
    EXPECT_EQ(canonicalRealWord(std::numeric_limits<Real>::quiet_NaN()), 0x7ff8000000000000ull);
    EXPECT_EQ(canonicalRealWord(-std::numeric_limits<Real>::infinity()), 0xfff0000000000000ull);
    static_assert(canonicalRealWord(Real{2.0}) == 0x4000000000000000ull);
    EXPECT_EQ(wordsOf([](CanonicalWords& w) {
                  appendCanonicalReal(w, Real{-0.0});
                  appendCanonicalReal(w, Real{0.0});
                  appendCanonicalReal(w, std::numeric_limits<Real>::quiet_NaN());
              }),
              (CanonicalWords{0x8000000000000000ull, 0x0000000000000000ull, 0x7ff8000000000000ull}));

    // The digest takes the same bits (after its configured zero normalisation).
    WordDigest digest(kWordsShortBasis);
    digest.append(Real{-0.0});
    WordDigest word(kWordsShortBasis);
    word.append(std::uint64_t{0x8000000000000000ull});
    EXPECT_EQ(digest.value(), word.value());
}

TEST(CanonicalWords, IntegersAreZeroOrSignExtendedAsEachRecordHasThem)
{
    // Zero extension: the value's own-width bit pattern.
    EXPECT_EQ(wordsOf([](CanonicalWords& w) {
                  appendCanonicalZeroExtended(w, int{-1});
                  appendCanonicalZeroExtended(w, std::int8_t{-1});
                  appendCanonicalZeroExtended(w, SignedByte::Minus);
                  appendCanonicalZeroExtended(w, UnsignedByte::Top);
                  appendCanonicalZeroExtended(w, std::int64_t{-1});
                  appendCanonicalZeroExtended(w, std::size_t{7});
              }),
              (CanonicalWords{0x00000000ffffffffull, 0x00000000000000ffull, 0x00000000000000ffull, 0xffu,
                              0xffffffffffffffffull, 7u}));
    // Sign extension: the value modulo 2^64.
    EXPECT_EQ(wordsOf([](CanonicalWords& w) {
                  appendCanonicalSignExtended(w, int{-1});
                  appendCanonicalSignExtended(w, std::int8_t{-1});
                  appendCanonicalSignExtended(w, SignedByte::Minus);
                  appendCanonicalSignExtended(w, UnsignedByte::Top);
                  appendCanonicalSignExtended(w, std::int64_t{-1});
                  appendCanonicalSignExtended(w, std::size_t{7});
                  appendCanonicalSignExtended(w, true);
                  appendCanonicalSignExtended(w, SignedByte::Plus);
              }),
              (CanonicalWords{0xffffffffffffffffull, 0xffffffffffffffffull, 0xffffffffffffffffull, 0xffu,
                              0xffffffffffffffffull, 7u, 1u, 1u}));
}

TEST(CanonicalWords, TextIsItsLengthThenOneWordPerUnsignedByte)
{
    EXPECT_EQ(wordsOf([](CanonicalWords& w) {
                  appendCanonicalString(w, std::string_view("a\xe9"));
                  appendCanonicalString(w, std::string_view{});
              }),
              (CanonicalWords{2u, 0x61u, 0xe9u, 0u}));
}

TEST(CanonicalWords, VariableWidthOptionalWritesThePresenceWordThenTheValueOnlyWhenPresent)
{
    const auto real = [](CanonicalWords& w, Real v) { appendCanonicalReal(w, v); };
    const std::optional<Real> present = 1.5;
    const std::optional<Real> absent;
    const int value = -1;
    const int* pointer = &value;
    const int* null_pointer = nullptr;
    std::vector<bool> returned;
    EXPECT_EQ(wordsOf([&](CanonicalWords& w) {
                  returned.push_back(appendCanonicalOptional(w, present, real));
                  returned.push_back(appendCanonicalOptional(w, absent, real));
                  returned.push_back(appendCanonicalOptional(w, pointer, [](CanonicalWords& out, int v) {
                      appendCanonicalSignExtended(out, v);
                  }));
                  returned.push_back(appendCanonicalOptional(w, null_pointer, [](CanonicalWords& out, int v) {
                      appendCanonicalSignExtended(out, v);
                  }));
              }),
              (CanonicalWords{1u, 0x3ff8000000000000ull, 0u, 1u, 0xffffffffffffffffull, 0u}));
    EXPECT_EQ(returned, (std::vector<bool>{true, false, true, false}));
}

TEST(CanonicalWords, FixedWidthOptionalWritesThePresenceWordThenTheValueOrTheStatedAbsentValue)
{
    EXPECT_EQ(wordsOf([](CanonicalWords& w) {
                  appendCanonicalFixedOptional(w, std::optional<int>{3}, 0);
                  appendCanonicalFixedOptional(w, std::optional<int>{}, 0);
                  appendCanonicalFixedOptional(w, std::optional<int>{}, -1);
                  appendCanonicalFixedOptional(w, std::optional<int>{-2}, -1);
                  appendCanonicalFixedOptional(w, std::optional<Real>{-0.0}, 0.0);
                  appendCanonicalFixedOptional(w, std::optional<Real>{}, 0.0);
                  appendCanonicalFixedOptional(w, std::optional<std::uint64_t>{0xabcdu}, 0);
                  appendCanonicalFixedOptional(w, std::optional<std::uint64_t>{}, 0);
              }),
              (CanonicalWords{1u, 3u, 0u, 0u, 0u, 0xffffffffffffffffull, 1u, 0xfffffffffffffffeull, 1u,
                              0x8000000000000000ull, 0u, 0u, 1u, 0xabcdu, 0u, 0u}));
}

TEST(CanonicalWords, SequenceIsItsCountThenEachElementInOrder)
{
    const auto word = [](CanonicalWords& w, std::uint64_t v) { appendCanonicalWord(w, v); };
    EXPECT_EQ(wordsOf([&](CanonicalWords& w) { appendCanonicalSequence(w, std::vector<std::uint64_t>{}, word); }),
              (CanonicalWords{0u}));
    EXPECT_EQ(wordsOf([&](CanonicalWords& w) {
                  appendCanonicalSequence(w, std::array<std::uint64_t, 1>{9u}, appendCanonicalWord);
              }),
              (CanonicalWords{1u, 9u}));
    const std::vector<std::string_view> texts{"x", "", "yz"};
    EXPECT_EQ(wordsOf([&](CanonicalWords& w) { appendCanonicalSequence(w, texts, appendCanonicalString); }),
              (CanonicalWords{3u, 1u, 0x78u, 0u, 2u, 0x79u, 0x7au}));
}

} // namespace
