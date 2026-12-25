/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_SYSTEMS_ENERGYBALANCELEDGER_H
#define SVMP_FE_SYSTEMS_ENERGYBALANCELEDGER_H

/**
 * @file EnergyBalanceLedger.h
 * @brief Transactional ledger of a step energy balance with named channels
 *        and declared identities.
 *
 * A formulation declares its channels as data (EnergyBalanceCatalogue): the
 * stored energies, the dissipation rates, the external works and the
 * numerical works, each with a name, in the order in which they are summed.
 * A derived channel may declare its identity (ChannelIdentity), and the
 * ledger evaluates it from the staged stored energies and named inputs.  The
 * ledger checks every staged record, sums each kind in declaration order and
 * keeps the accepted and rejected history:
 *
 *   residual = (E_after - E_before) + dt * sum(rates) - sum(external work)
 *              - sum(numerical work),
 *
 * where dt * sum(rates) is the duration times the step-mean rates under the
 * attempt's energy law.
 *
 * It does not assemble any channel and does not establish a discrete energy
 * theorem.
 *
 * The channel model is generic; the energy ledger is one catalogue of it.
 * ChannelDeclaration is the one channel model.  EnergyBalanceCatalogue holds
 * the energy ledger's channels grouped by its four kinds; every other record
 * family uses the flat RecordCatalogue.  Add no other container of
 * ChannelDeclaration.
 *
 * A channel may be read from a channel of another record (ChannelReadout):
 * readChannels evaluates the readouts of a reader that name one source
 * record, and EnergyBalanceCandidateBuilder binds the ledger's channels to
 * their source records that way, beside the named requirements a balance
 * needs before it is staged.
 *
 * The same model also relates the named values of one record table
 * (RecordValues): deriveChannels computes the channels whose identity is a
 * derive, and firstChannelCheckFailure checks the flags of channels and the
 * rows of an identity vocabulary (linear combinations, moment bounds,
 * difference identities and presence conditions) and returns the text of the
 * first failure.  energyBalanceRecordValues names the values of one balance
 * attempt in such a table, so that a record layout prints them.
 *
 * A formulation also declares, as data, its residual-work channels
 * (ResidualWorkDeclaration; ResidualWorkPairing pairs each with the converged
 * state) and what one owner states about the external work of its boundary
 * (ExternalWorkCoverage).  An attempt rejected before a balance is staged
 * takes its metadata from its issued time level and the accepted endpoint it
 * starts from (unstagedAttemptMetadata, EnergyBalanceEndpoint).
 */

#include "Core/LogRecord.h"
#include "Core/ParameterValue.h"
#include "Core/WordDigest.h"
#include "Systems/OperatorStageMetadata.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace systems {

/// What a channel measures.  The ledger keeps one list of channels per kind.
enum class EnergyChannelKind : std::uint8_t {
    Stored,          ///< an energy at the step's endpoints
    DissipationRate, ///< a nonnegative rate at the physical endpoint (times dt)
    ExternalWork,    ///< step work added from outside the modeled system
    NumericalWork    ///< step work added by the discretization (negative = loss)
};

inline constexpr std::array<EnergyChannelKind, 4> kEnergyChannelKinds{
    EnergyChannelKind::Stored,
    EnergyChannelKind::DissipationRate,
    EnergyChannelKind::ExternalWork,
    EnergyChannelKind::NumericalWork};

/// "stored", "dissipation", "external" or "numerical".
[[nodiscard]] std::string_view energyChannelKindPrefix(EnergyChannelKind kind) noexcept;

/// Position of @p kind in kEnergyChannelKinds.
[[nodiscard]] constexpr std::size_t energyChannelKindIndex(EnergyChannelKind kind) noexcept
{
    return static_cast<std::size_t>(kind);
}

enum class EnergyChannelApplicability : std::uint8_t {
    Unspecified,
    Produced,
    NotApplicable
};

/// "produced", "not_applicable", "unspecified" (or "invalid").
[[nodiscard]] const char* energyChannelApplicabilityName(
    EnergyChannelApplicability applicability) noexcept;

/**
 * @brief Exactly one named production owner and applicability decision for
 *        one channel.
 *
 * A NotApplicable channel remains explicit and must carry an exact-zero
 * value; a Produced channel may also evaluate to zero.
 */
struct EnergyChannelSource {
    EnergyChannelApplicability applicability{EnergyChannelApplicability::Unspecified};
    std::string owner{};

    bool operator==(const EnergyChannelSource&) const = default;
};

/**
 * @brief The declared source of a channel (ChannelDeclaration::source):
 *        @p source, or, keyed by the named fact @p fact, @p source when the
 *        fact is on and @p source_otherwise when it is off.
 *
 * EnergyBalanceCandidateBuilder::endpointBalance reads the fact from its
 * table of named facts.
 */
struct DeclaredChannelSource {
    EnergyChannelSource source{};
    std::string fact{};  ///< empty: unconditional
    EnergyChannelSource source_otherwise{};

    bool operator==(const DeclaredChannelSource&) const = default;
};

/// Whether a channel's value may be absent: an absent value fails the flags
/// of an Always channel and holds those of an Optional or a SingleOwner one.
/// A SingleOwner value is held by at most one row of a record, the row an
/// OwnerValue readout reads.
enum class ChannelPresence : std::uint8_t { Always, Optional, SingleOwner };

/// The member of a declared functional's value (FunctionalFormValue) that a
/// channel holds: Sum the integral (value), Max the largest integrand value
/// over its quadrature points (maximum), Count the number of those points
/// (point_count), CountAbove and CountBelow the points of its sign census
/// (sign_counts), CountNeither the rest of its points (point_count less
/// both).  Max and the three census reads take a functional of one integral
/// only.
enum class FunctionalValueRead : std::uint8_t { Sum, Max, Count, CountAbove, CountBelow, CountNeither };

/**
 * @brief One factor of a term: the value of the table named @p name ("{}"
 *        takes the instance name).
 *
 * Value reads a real; Component reads component k of a real array, k being
 * the component the row is evaluated for; SquaredNorm reads a real array as
 * s = +0.0, then s = s + x_k * x_k for each component in ascending order;
 * Norm is the square root of that sum; Cosine is std::cos of a real; Dot
 * reads two real arrays of one length, this one and the one named
 * @p paired, as s = +0.0, then s = s + x_k * y_k for each component in
 * ascending order.  Only Dot names a paired value.
 */
struct ChannelFactor {
    std::string name{};
    enum class Read : std::uint8_t { Value, Component, SquaredNorm, Norm, Cosine, Dot } read{Read::Value};
    std::string paired{};

    bool operator==(const ChannelFactor&) const = default;
};

/**
 * @brief One term, evaluated left to right: ((scale * f1) * f2 * ...) / d1 /
 *        d2 ...
 *
 * With @p leading_factors = k only the first k factors precede the divisors:
 * (((scale * f1) ... * fk) / d1 / ...) * f(k+1) * ...  With @p absolute the
 * term is the magnitude of that value.
 */
struct ChannelTerm {
    Real scale{1.0};
    std::vector<ChannelFactor> factors{};
    std::vector<ChannelFactor> divisors{};
    std::optional<std::size_t> leading_factors{};
    bool absolute{false};

    bool operator==(const ChannelTerm&) const = default;
};

/**
 * @brief How a check row compares: Exact (==), Agree (finiteValuesAgree),
 *        MomentBound (momentBoundHolds), DifferenceIdentity
 *        (differenceIdentityHolds), the last three with @p factor, or
 *        Summation; None for a derive and for a presence condition.
 *
 * Summation compares two sums of nonnegative terms
 * (nonnegativeSummationsAgree), each with its term count: @p term_counts
 * names the two integer values that hold the observed and the expected
 * sum's counts.  The bound rules (RangePerMeasure, UnitVectorPerMeasure,
 * BoundedDifference) take Agree's factor f as the tolerance
 * t = (f * epsilon) * max(1, scale).
 *
 * @p scale selects the operands whose magnitudes scale an Agree comparison of
 * a LinearCombination check row's observed value o with its result r = sum of
 * its signed terms t_i: Rule compares o and r (finiteValuesAgree);
 * ObservedAndTerms and ObservedResultAndTerms hold when
 * finiteResidualWithin(o - r, operands, f) does, the operands being o and
 * each term t_i in order (each term's value before its sign), and r after o
 * for ObservedResultAndTerms.  The two are for a residual compared with its
 * expansion, whose round-off scales with the cancelling terms.
 */
struct ChannelTolerance {
    enum class Kind : std::uint8_t { None, Exact, Agree, MomentBound, DifferenceIdentity, Summation } kind{Kind::None};
    Real factor{0.0};
    std::vector<std::string> term_counts{};
    enum class Scale : std::uint8_t { Rule, ObservedAndTerms, ObservedResultAndTerms } scale{Scale::Rule};

    bool operator==(const ChannelTolerance&) const = default;
};

/**
 * @brief How a channel is evaluated, or what a check row requires.
 *
 * The energy ledger stages a Supplied channel as the caller gives it, and
 * evaluates a derived (non-stored) channel that names an @p input by a
 * LinearCombination over the attempt's staged values: "dt" (the attempt's
 * duration), "stored.<c>.before", "stored.<c>.physical_endpoint" and
 * "stored.<c>.after" (the staged stored energy c at each state) and the
 * input under its name; the value is sumInOrder(terms, signs).  A rate input
 * P enters a step work as the term {dt, P}: the duration times the step-mean
 * rate.
 *
 * deriveChannels and firstChannelCheckFailure evaluate the vocabulary rules
 * over the named values of one table, each term as ChannelTerm states:
 * - LinearCombination: s = sumInOrder(terms, signs).  With tolerance None it
 *   derives its channel's value s.  As a check row its one operand is the
 *   observed value, which holds when absent and otherwise must equal s
 *   (Exact) or agree with it (Agree).
 * - MomentBound: momentBoundHolds(term 0, term 1, factor).
 * - DifferenceIdentity: operands {observed, minuend, subtrahend}; holds when
 *   the observed value is absent, otherwise differenceIdentityHolds.
 * - PresentIff: operands {observed, condition, ...}; holds when "the
 *   observed value is present" equals "some condition is on", a condition
 *   being on when it is present and is not the boolean false (either
 *   operand of any value type).
 * - RangePerMeasure: operands {observed x, measure A}, terms {lower, upper}
 *   (each the bound per unit measure); fails when x < lower * A - t or
 *   x > upper * A + t, t = (f * epsilon) * max(1, A), a side whose bound is
 *   zero taking no tolerance (a rounded sum of terms of one sign keeps that
 *   sign).  NaN holds.
 * - UnitVectorPerMeasure: operands {vector v, measure A}; fails when the
 *   norm of v exceeds A + t, t as above.
 * - SignCensusLabel: operands {observed census, measure, above, below};
 *   the observed value, an integer, must be interfaces::signCensusOf of the
 *   measure and the two counts.
 * - BoundedDifference: terms {minuend, subtrahend, scale...}; fails when
 *   minuend - subtrahend < -((f * epsilon) * max(1, scale...)), the maximum
 *   taken left to right.  NaN holds.
 * - PresentIffPositive: holds when a equals "b is positive" (b present and
 *   true or a number above zero, an integer read as such); with operands
 *   {a, b} a is "a is present", with operands {b} and one term a is "the
 *   term is positive".
 * - SumOverInstances: operands {observed}, input the name list of the
 *   instances; the expected value is +0.0 plus, per instance in list order,
 *   the signed sum of the terms with "{}" taking the instance.
 * - IntegerSum: operands {observed, addend...}, read as unsigned 64-bit
 *   integers (a boolean is 0 or 1); holds when the observed value is absent,
 *   otherwise when every addend is present and the observed value equals
 *   their sum (zero without addends).
 * - RootOfMaximum: a derive of one term x, std::sqrt(std::max(+0.0, x)).
 * A check row with components n > 0 is evaluated for k = 0..n-1; its
 * operands and Component factors read component k.  A LinearCombination
 * derive with components n > 0 is evaluated the same way for k = 0..n-1 and
 * derives the real array of its n results (its channel declares n
 * components).  Any other absent value fails a check row, and makes a
 * derived value absent.
 *
 * A row is selected by @p when and @p when_not: it is active when the value
 * named by @p when is on and the value named by @p when_not is not (an empty
 * name places no condition), a value being on when it is present and is the
 * boolean true or a number above zero.  An inactive check row holds; an
 * inactive derive is exactly +0.0 (each component of a derive with
 * components), its terms not evaluated.
 *
 * A derive is a LinearCombination, a SumOverInstances or a RootOfMaximum with
 * tolerance None.
 * A derive that @p replaces overwrites the table's value of its own name (a
 * value entered before it, which the checks read); any other derive may not
 * name a value the table holds.
 */
struct ChannelIdentity {
    enum class Rule : std::uint8_t {
        Supplied,
        LinearCombination,
        MomentBound,
        DifferenceIdentity,
        PresentIff,
        RangePerMeasure,
        UnitVectorPerMeasure,
        SignCensusLabel,
        BoundedDifference,
        PresentIffPositive,
        SumOverInstances,
        IntegerSum,
        RootOfMaximum
    };

    Rule rule{Rule::Supplied};
    /// The named values the rule reads, in evaluation order (for a check row,
    /// operands[0] is the observed value).
    std::vector<std::string> operands{};
    std::string input{};
    std::vector<ChannelTerm> terms{};
    /// +1 or -1 per term; empty adds every term.
    std::vector<int> signs{};
    ChannelTolerance tolerance{};
    /// A check row's component count: 0 for a row of scalars.
    std::size_t components{0};
    /// The check row's own failure text; empty: the text of the call.
    std::string failure{};
    /// The row's selection (see above); empty names select every row.
    std::string when{};
    std::string when_not{};
    /// A check row with components n > 0 that runs alone: all its components
    /// before the next row.
    bool separate_run{false};
    /// A derive that overwrites the table's value of its name.
    bool replaces{false};

    bool operator==(const ChannelIdentity&) const = default;
};

/**
 * @brief Where a channel's value is read: channel @p channel of the record
 *        whose catalogue has the subject @p record, reduced over its rows.
 *
 * - Single reads a record of exactly one row and copies that row's value (an
 *   absent value stays absent).
 * - SumOverRows reads a value every row holds: s = +0.0, then s = s + v for
 *   each row in record order (no rows: +0.0).
 * - OwnerValue copies the value of the one row that holds it (absent when no
 *   row holds it).
 * - SumIfComplete sums as SumOverRows over the rows that hold the value; the
 *   result is absent when some row lacks it (no rows: +0.0).
 * With @p rows_with a reduction other than Single reads only the rows that
 * hold the source channel of that name.  @p negate then turns a present value
 * v into -v (an exact sign flip: +0.0 becomes -0.0).  When the rows violate
 * the reduction (Single: the row count;
 * SumOverRows: a row without the value; OwnerValue: a second row with it),
 * readChannels throws std::invalid_argument with @p failure (empty: a text
 * naming the reader, the channel and the record).  When the accumulated sum of
 * a summing reduction is not finite, complete or not, it throws
 * std::overflow_error with @p non_finite.
 */
struct ChannelReadout {
    enum class Reduction : std::uint8_t {
        Single,        ///< the record has exactly one row: its value, copied
        SumOverRows,   ///< every row has it: the sum from +0.0, rows in order
        OwnerValue,    ///< the value of the one row that has it, copied
        SumIfComplete  ///< the same sum; absent when a row lacks it
    };

    std::string record{};
    std::string channel{};
    Reduction reduction{Reduction::Single};
    bool negate{false};
    std::string failure{};
    /// The summing reductions' text for a sum that is not finite; empty for
    /// the others.
    std::string non_finite{};
    /// The rows read: those that hold the source channel of this name
    /// (empty: every row; not for Single).  The other rows are skipped, so
    /// only kept rows count for completeness and with none a sum is +0.0 and
    /// complete; SumIfComplete keeping the rows that hold its own channel is
    /// the sum of the present values, always complete.  OwnerValue may read a
    /// channel that is not SingleOwner when this one is.  It tests presence,
    /// which selects rows of a source record; a row condition
    /// (ChannelIdentity::when) is on only for the boolean true or a number
    /// above zero and selects rows of one table.
    std::string rows_with{};

    bool operator==(const ChannelReadout&) const = default;
};

/**
 * @brief One named channel: the flags of its value and how it is evaluated.
 *
 * A present value has @p components components (a real or an integer for one
 * component, a real array of that length otherwise); each component must be
 * finite when @p finite, not negative when @p nonnegative and greater than
 * zero when @p positive.  With a @p readout the value is read from another
 * record (readChannels).  The energy ledger evaluates name, nonnegative and
 * identity only, and the candidate builder the readout and the declared
 * @p source; its catalogue refuses the other members.  A channel takes its
 * value from one place: a declared functional (@p functional_read), a
 * readout or a derive identity.
 */
struct ChannelDeclaration {
    std::string name{};
    /// The staged value must not be negative (dissipation rates always).
    bool nonnegative{false};
    ChannelIdentity identity{};
    std::size_t components{1};
    bool positive{false};
    bool finite{true};
    ChannelPresence presence{ChannelPresence::Always};
    std::optional<ChannelReadout> readout{};
    std::optional<DeclaredChannelSource> source{};
    /// The value is a rate that a record holds as its step mean under the
    /// energy law of the attempt it records (analysis::lawSampleSum,
    /// StepMean); a record of a state that no attempt produced holds the rate
    /// at that state.
    bool step_mean{false};
    /// When set, the channel's value is read from the declared functional
    /// named after it (catalogueEntryName); component k of a channel of
    /// several components from the functional whose name ends in .k.  The
    /// energy catalogue refuses it, and a channel that also takes a readout or
    /// a derive is refused.
    std::optional<FunctionalValueRead> functional_read{};

    bool operator==(const ChannelDeclaration&) const = default;
};

/// A selector and a value: in a declaration the value chosen for it; in
/// RecordCatalogue::selectors the number of values it takes.
struct SelectorChoice {
    std::string name{};
    std::uint32_t value{0};

    bool operator==(const SelectorChoice&) const = default;
};

/**
 * @brief The spec of one coefficient slot under a condition on a word.
 *
 * When every bit of @p when is set in the owner's word (a declaration's
 * switch word, a boundary's tag word), slot @p key follows @p spec; an empty
 * @p spec means the value must be absent.  A key's conditions are tried in
 * declared order and the first match decides; when none matches, the base
 * spec of the key does.  @p when = 0 always matches.
 */
struct ConditionalSpec {
    std::string key{};
    std::uint32_t when{0};
    std::optional<params::Spec> spec{};

    bool operator==(const ConditionalSpec&) const = default;
};

/// A declared field slot is needed when any bit of @p switches is set in the
/// declaration's switch word, or some boundary's tag word holds every bit of
/// @p boundary_tags (0: no boundary condition).
struct FieldSlotNeed {
    std::string slot{};
    std::uint32_t switches{0};
    std::uint32_t boundary_tags{0};

    bool operator==(const FieldSlotNeed&) const = default;
};

/**
 * @brief One call of a record's ordered checks (firstCatalogueCheckFailure).
 *
 * firstChannelCheckFailure over the channels named in @p flags (in that
 * order), the next @p rows rows of RecordCatalogue::checks and @p failure,
 * for each name of the table's name list @p instances (empty: the table's
 * own values).  A step whose rows all carry their own text may leave
 * @p failure empty.  A @p finite_only step checks only the finite flag of the
 * channels it flags: a present value's components are finite, and an absent
 * value holds (gatherCheckStepFlags gathers each such channel with that flag
 * alone).
 */
struct CheckStep {
    std::vector<std::string> flags{};
    std::size_t rows{0};
    std::string instances{};
    std::string failure{};
    bool finite_only{false};

    bool operator==(const CheckStep&) const = default;
};

/**
 * @brief A record family's channels in declared order, the order of its rows'
 *        entries; @p subject names the record in messages and in readouts.
 *
 * A channel whose name holds "{}" is an instance channel, read once per
 * instance (a row of per-boundary values, for example); the others are table
 * channels.  The members after @p channels describe, as data, the checks of a
 * record and the admissibility of the declarations a family records under:
 * - @p checks: stand-alone check rows, run in the order of @p check_steps;
 *   @p check_derives: the derives those rows read, evaluated before the
 *   steps and never part of a row;
 * - @p replay_exclusions: channels a replayed record need not repeat;
 * - @p coefficient_specs, @p coefficient_conditions: a declaration's
 *   coefficients in order, and their specs under its switch word;
 *   @p boundary_coefficient_specs, @p boundary_coefficient_conditions: a
 *   boundary's, under its tag word;
 * - @p admissible_boundary_tags: the tag words a boundary may hold;
 *   @p selectors: the selectors a declaration chooses, in order, each with
 *   the number of values it takes (0 meaning not chosen);
 *   @p admissible_selections: every admissible combination of them;
 * - @p switch_dependencies: (bit, the bit it requires);
 *   @p selector_dependencies: (switch bit, the selector it requires to be
 *   chosen, that is nonzero); @p single_owner_switches: at most one
 *   declaration may hold any of these bits;
 * - @p slot_needs: when a declared field slot is needed;
 * - @p switch_names: bit i of a declaration's switch word is entered as
 *   "declared.<name>"; @p tag_names: bit i of a boundary's tag word as
 *   "{}declared.<name>"; @p stage_boundary_tags: a boundary whose tag word
 *   holds any of these bits is evaluated at a stage;
 * - @p instance_group: the child group whose rows print the instance rows;
 * - @p optional_words: how appendCatalogueRowWords writes a channel whose
 *   value may be absent.
 */
struct RecordCatalogue {
    std::string subject{};
    std::vector<ChannelDeclaration> channels{};
    std::vector<ChannelIdentity> checks{};
    std::vector<std::string> replay_exclusions{};
    std::vector<params::Spec> coefficient_specs{};
    std::vector<ConditionalSpec> coefficient_conditions{};
    std::vector<params::Spec> boundary_coefficient_specs{};
    std::vector<ConditionalSpec> boundary_coefficient_conditions{};
    std::vector<std::uint32_t> admissible_boundary_tags{};
    std::vector<SelectorChoice> selectors{};  ///< value: the number of values the selector takes
    std::vector<std::vector<SelectorChoice>> admissible_selections{};
    std::vector<std::pair<std::uint32_t, std::uint32_t>> switch_dependencies{};
    std::vector<std::pair<std::uint32_t, std::string>> selector_dependencies{};
    std::uint32_t single_owner_switches{0};
    std::vector<FieldSlotNeed> slot_needs{};
    std::vector<CheckStep> check_steps{};
    std::vector<std::string> switch_names{};
    std::vector<std::string> tag_names{};
    std::uint32_t stage_boundary_tags{0};
    std::string instance_group{};
    std::vector<ChannelDeclaration> check_derives{};
    OptionalWordForm optional_words{OptionalWordForm::Variable};

    bool operator==(const RecordCatalogue&) const = default;
};

/// The position in @p specs of the spec of coefficient @p key, the first of
/// that key; std::nullopt when @p specs holds none.
[[nodiscard]] std::optional<std::size_t> coefficientSpecIndex(std::span<const params::Spec> specs,
                                                              std::string_view key) noexcept;

/**
 * @brief The effective spec of coefficient @p key for the word @p word:
 *        the first condition of the key that @p word meets, else the base
 *        spec (coefficientSpecIndex); std::nullopt when the value must be
 *        absent.
 *
 * Throws std::invalid_argument for a key @p specs does not hold (a catalogue
 * defect).
 */
[[nodiscard]] std::optional<params::Spec> effectiveSpec(std::span<const params::Spec> specs,
                                                        std::span<const ConditionalSpec> conditions,
                                                        std::string_view key,
                                                        std::uint32_t word);

/**
 * @brief The position of the first slot of @p values, in spec order, whose
 *        presence or value its effective spec under @p word refuses;
 *        std::nullopt when every slot holds.
 *
 * A slot whose effective spec says absent must be absent.  Otherwise an
 * absent value holds when the spec is not required or has a default, and a
 * present one when params::admits does.  Throws std::invalid_argument when
 * @p values does not hold one entry per spec.
 */
[[nodiscard]] std::optional<std::size_t> firstInadmissibleCoefficient(
    std::span<const params::Spec> specs,
    std::span<const ConditionalSpec> conditions,
    std::uint32_t word,
    std::span<const std::optional<params::Value>> values,
    int dimension);

/// Whether @p channel is an instance channel: its name holds "{}", which
/// each instance's name takes (RecordCatalogue; RecordValues::instanceText).
[[nodiscard]] bool isInstanceChannel(const ChannelDeclaration& channel) noexcept;

/**
 * @brief The entry count of one row of @p catalogue: an instance row
 *        (@p instance_row) holds the channels whose name holds "{}", a table
 *        row the others, each in declared order.
 */
[[nodiscard]] std::size_t catalogueRowSize(const RecordCatalogue& catalogue, bool instance_row = false) noexcept;

/// The positions in catalogue.channels of the channels of one row form of
/// @p catalogue, in the row's order: the table row, or an instance row
/// (catalogueRowSize counts it).
[[nodiscard]] std::vector<std::size_t> catalogueRowChannels(const RecordCatalogue& catalogue,
                                                            bool instance_row = false);

/// The position in catalogue.channels of the channel named @p name, the
/// first of that name; std::nullopt when @p catalogue declares none.
[[nodiscard]] std::optional<std::size_t> catalogueChannelPosition(const RecordCatalogue& catalogue,
                                                                 std::string_view name) noexcept;

/// "<prefix><name>", "{}" in the name taking @p instance when there is one
/// (RecordValues::instanceText), and ".<k>" appended for component k: the
/// name of a row entry (setRowValues, rowFromValues), of a value a channel
/// rule reads or derives, and of the declared functional of one component of
/// a channel.
[[nodiscard]] std::string catalogueEntryName(std::string_view name,
                                             std::string_view prefix = {},
                                             std::optional<std::string_view> instance = std::nullopt,
                                             std::optional<std::size_t> component = std::nullopt);

/**
 * @brief Enters each entry of the positional row @p row of @p catalogue into
 *        @p values under its name, the absent entry as the absent value.
 *
 * Without @p instance the row is a table row; with it an instance row, "{}"
 * in each name taking the instance (RecordValues::instanceText; the empty
 * instance removes it).  Entry j is named "<prefix><name of the row's
 * channel j>" (catalogueEntryName).  Throws std::logic_error when @p row does
 * not hold catalogueRowSize entries.
 */
void setRowValues(RecordValues& values,
                  const RecordCatalogue& catalogue,
                  std::span<const RecordValue> row,
                  std::string_view prefix = {},
                  std::optional<std::string_view> instance = std::nullopt);

/// The same for a row of reals: a present entry is entered as its Real, an
/// absent one as the absent value.
void setRowValues(RecordValues& values,
                  const RecordCatalogue& catalogue,
                  std::span<const std::optional<Real>> row,
                  std::string_view prefix = {},
                  std::optional<std::string_view> instance = std::nullopt);

/**
 * @brief The positional row of @p catalogue named as setRowValues names it,
 *        read from @p values.
 *
 * Throws std::logic_error for a name the table does not hold.  Entry is
 * RecordValue or std::optional<Real> (both explicitly instantiated); a row of
 * reals reads the absent value as std::nullopt and a Real as its value, and
 * throws std::logic_error for a value of another type.
 */
template <class Entry>
[[nodiscard]] std::vector<Entry> rowFromValues(const RecordCatalogue& catalogue,
                                               const RecordValues& values,
                                               std::string_view prefix = {},
                                               std::optional<std::string_view> instance = std::nullopt);

/**
 * @brief Whether two positional rows of @p catalogue record the same values:
 *        every entry whose channel @p catalogue.replay_exclusions does not
 *        name is equal (RecordValue ==: the same kind and equal values, so
 *        +0 equals -0 and NaN equals nothing).
 *
 * Throws std::logic_error when a row does not hold catalogueRowSize entries.
 */
[[nodiscard]] bool catalogueRowsEqualForReplay(const RecordCatalogue& catalogue,
                                               std::span<const RecordValue> a,
                                               std::span<const RecordValue> b,
                                               bool instance_row = false);

/**
 * @brief The declarations each step of @p catalogue.check_steps flags, in
 *        step order: each vector holds the channels named in the step's
 *        flags, in that order (for a finite_only step, each with only its
 *        finite flag and its component count: not nonnegative, not positive,
 *        presence Optional).
 *
 * Throws std::invalid_argument, before any record is read, for a catalogue
 * defect: no steps; a flag name the catalogue does not declare; steps whose
 * rows do not add up to the size of checks.
 */
[[nodiscard]] std::vector<std::vector<ChannelDeclaration>> gatherCheckStepFlags(const RecordCatalogue& catalogue);

/**
 * @brief The text of the first failure of @p catalogue's checks over
 *        @p values; std::nullopt when all hold.
 *
 * The steps run in order, step s being one firstChannelCheckFailure call
 * over @p step_flags[s], the step's next rows of checks and its failure, for
 * each name of its name list (none: the table's own values; a list without
 * names: the step checks nothing).  With @p step_count only the leading
 * @p step_count steps run (a table that holds the values of those steps
 * only, for example); std::nullopt runs every step.
 * @p step_flags is gatherCheckStepFlags(@p catalogue).  Throws
 * std::invalid_argument before any step runs for step flags of another shape
 * (a step count, or a step's flag count, that is not the catalogue's), for a
 * @p step_count beyond the catalogue's steps and for a name list of a step
 * that runs which the table does not hold.  The returned text views a
 * string of @p catalogue (a step's failure or a row's own text).
 */
[[nodiscard]] std::optional<std::string_view> firstCatalogueCheckFailure(
    const RecordCatalogue& catalogue,
    std::span<const std::vector<ChannelDeclaration>> step_flags,
    const RecordValues& values,
    std::optional<std::size_t> step_count = std::nullopt);

/**
 * @brief Writes into @p reader_row (one entry per channel of @p reader) the
 *        value of every channel of @p reader whose readout names
 *        @p source.subject, read from @p rows, the rows of that record in
 *        record order (one entry per channel of @p source); the other
 *        entries are left as they are.
 *
 * The declarations are checked first, before any row is read: it throws
 * std::invalid_argument, naming the reader, the channel and the record, when
 * no readout of @p reader names the record, a readout names a channel the
 * record does not declare (the first of that name is read), either channel
 * has more than one component, the reduction does not take the source
 * channel's presence (SumOverRows an Always channel, SumIfComplete an
 * Optional one, OwnerValue a SingleOwner one, or any one when its rows_with
 * channel is SingleOwner, Single any), a summing reduction has no non_finite
 * text or another reduction has one, or rows_with names a channel the record
 * does not declare or is set on a Single readout.  Then, in reader order, a
 * Single readout throws its failure text (std::invalid_argument) unless the
 * record has exactly one row.  Then the rows, in record order, and within a
 * row the readouts, in reader order, each skipping a row its rows_with
 * excludes: a SumOverRows readout throws its failure at the first row without
 * the value and an OwnerValue readout at the second row with it.  Then each summing
 * readout, in reader order, throws its non_finite text (std::overflow_error)
 * when its sum is not finite, complete or not.  Last, each value is written,
 * negated when the readout says so.  Throws std::logic_error when
 * @p reader_row or a row has the wrong size.
 */
void readChannels(const RecordCatalogue& reader,
                  const RecordCatalogue& source,
                  std::span<const std::vector<std::optional<Real>>> rows,
                  std::span<std::optional<Real>> reader_row);

/**
 * @brief Appends the canonical words of @p row, a positional row of
 *        @p catalogue (one entry per channel, in declared order).
 *
 * An Always channel writes the word of its value (appendCanonicalReal).  An
 * Optional or SingleOwner channel writes the word 1 or 0, then, by
 * @p catalogue.optional_words, the value's word when present (Variable) or
 * the word of the value or of +0.0 (Fixed).  Throws std::logic_error when
 * @p row does not hold one entry per channel or an Always entry is absent,
 * and std::invalid_argument for a channel of more than one component.
 */
void appendCatalogueRowWords(CanonicalWords& words,
                             const RecordCatalogue& catalogue,
                             std::span<const std::optional<Real>> row);

/**
 * @brief The same for a positional row of record values of @p catalogue: a
 *        table row, or an instance row with @p instance_row (catalogueRowSize
 *        entries, in declared order).
 *
 * The presence words are those of a row of reals, by the channel's presence
 * and @p catalogue.optional_words; an absent value of a Fixed row writes a
 * zero of its channel's components (+0.0, or a real array of zeros).  A value
 * writes its kind (its index in RecordValue), then its contents: a real, an
 * integer, a boolean or a text as itself, a real array as its length and its
 * reals, a list of named reals as its length and each name and real.  A real
 * array holds as many components as its channel declares, every other value
 * one.  Throws std::logic_error when @p row does not hold catalogueRowSize
 * entries, an Always entry is absent or a value holds another number of
 * components than its channel declares.
 */
void appendCatalogueRowWords(CanonicalWords& words,
                             const RecordCatalogue& catalogue,
                             std::span<const RecordValue> row,
                             bool instance_row = false);

/**
 * @brief The declared channels of one energy balance.
 *
 * @p subject names the balance in messages.  Names
 * are unique within a kind; only non-stored channels declare identities, each
 * a LinearCombination with one input whose terms read only "dt", its input
 * and the staged values of declared stored channels (ChannelIdentity).  A
 * channel that sets a member the ledger does not evaluate (components,
 * positive, finite, presence, or an identity's operands, tolerance,
 * components, failure, selection or separate run) is refused, as is any
 * other rule.  A readout is the candidate builder's
 * (EnergyBalanceCandidateBuilder): of a supplied channel it reads the value,
 * of a channel the ledger evaluates by an identity it reads that identity's
 * input.  An input binds by name equality: the readout of an identity
 * channel names the channel of the input's name, and a readout of any other
 * channel is refused.
 */
class EnergyBalanceCatalogue {
public:
    EnergyBalanceCatalogue() = default;
    EnergyBalanceCatalogue(std::string subject,
                           std::array<std::vector<ChannelDeclaration>, 4> channels);

    [[nodiscard]] const std::string& subject() const noexcept { return channels_.subject; }
    [[nodiscard]] std::span<const ChannelDeclaration> channels(
        EnergyChannelKind kind) const noexcept;
    /// Every channel as one record catalogue with the balance's subject: the
    /// kinds in kEnergyChannelKinds order, each in declaration order.
    [[nodiscard]] const RecordCatalogue& recordCatalogue() const noexcept { return channels_; }
    [[nodiscard]] std::size_t count(EnergyChannelKind kind) const noexcept;
    /// Position of channel @p name within @p kind, if declared.
    [[nodiscard]] std::optional<std::size_t> find(EnergyChannelKind kind,
                                                  std::string_view name) const noexcept;
    /// Position of channel @p name within @p kind; throws if not declared.
    [[nodiscard]] std::size_t position(EnergyChannelKind kind, std::string_view name) const;
    /// "<kind prefix>.<name>", for example "stored.kinetic".
    [[nodiscard]] std::string qualifiedName(EnergyChannelKind kind, std::size_t position) const;

    bool operator==(const EnergyBalanceCatalogue&) const = default;

private:
    RecordCatalogue channels_{};
    std::array<std::size_t, 4> counts_{};
};

/**
 * @brief Sum of @p values in their order: the first value, negated when its
 *        sign is -1, then each later value added, or subtracted when its
 *        sign is -1.
 *
 * With empty @p signs every value is added; with no values the sum is +0.0.
 * @p signs is empty or holds one entry per value, each +1 or -1.
 */
[[nodiscard]] double sumInOrder(std::span<const double> values,
                                std::span<const int> signs = {}) noexcept;

/**
 * @brief Enters in @p values, in declared order, the value of each channel of
 *        @p channels whose identity is a derive (a LinearCombination, a
 *        SumOverInstances or a RootOfMaximum with tolerance None), under the
 *        channel's name: the absent value when any value it reads is absent.
 *
 * A channel whose name holds "{}" is derived once per name of @p instances,
 * in order, "{}" in every name it reads or writes taking the instance; any
 * other channel once, its names unchanged (every channel, without
 * instances).  A derive may read a channel derived before it.  Throws
 * std::invalid_argument for a declaration defect, for a derived name the
 * table already holds unless the derive replaces it, and for a derive that
 * replaces a name the table does not hold; std::logic_error for a value the
 * table does not hold or holds in a form its read does not take.
 */
void deriveChannels(std::span<const ChannelDeclaration> channels,
                    RecordValues& values,
                    std::span<const std::string_view> instances = {});

/**
 * @brief The text of the first failure among the flags of @p channels and the
 *        rows of @p checks over @p values; std::nullopt when all hold.
 *
 * For each name of @p instances in order (once, with names unchanged, when
 * there are none) "{}" in every name takes the instance name; the flags of
 * the channels are checked in declared order, then the rows in declared
 * order, a maximal run of consecutive rows with the same components n > 0
 * being evaluated component by component (k outer, rows inner).  A failing
 * row with its own failure text gives that text; any other failure gives
 * @p failure.  Throws only for defects, as deriveChannels does; the caller
 * throws its own type with the returned text.
 */
[[nodiscard]] std::optional<std::string_view> firstChannelCheckFailure(
    std::span<const ChannelDeclaration> channels,
    std::span<const ChannelIdentity> checks,
    const RecordValues& values,
    std::string_view failure,
    std::span<const std::string_view> instances = {});

/**
 * @brief One declared residual-work channel: its name, its applicability and
 *        owner, and the operator whose assembled residual is the channel.
 *
 * A produced channel names an installed operator (an OperatorTag) holding
 * exactly that residual component; an inapplicable one names none.  Its step
 * work is -dt times the step mean, under the attempt's energy law, of the
 * residual paired with the state at the law's samples (for an
 * endpoint-difference law, R(x)[x] at the converged end state x)
 * (ResidualWorkPairing, evaluateResidualStepWork).
 */
struct ResidualWorkDeclaration {
    std::string channel{};
    EnergyChannelSource source{};
    std::string operator_tag{};

    bool operator==(const ResidualWorkDeclaration&) const = default;
};

/**
 * @brief The step mean, under the attempt's energy law, of one declared work
 *        channel's residual paired with the state at the law's samples (for
 *        an endpoint-difference law, R(x)[x] at the converged end state x).
 *
 * A produced channel names the operator whose residual was assembled; an
 * inapplicable one has no operator and an exact-zero pairing.
 */
struct ResidualWorkPairing {
    ResidualWorkDeclaration declaration{};
    double residual_state_pairing{0.0};

    /// Whether the declared channel is Produced.
    [[nodiscard]] bool produced() const noexcept
    {
        return declaration.source.applicability == EnergyChannelApplicability::Produced;
    }
};

/**
 * @brief The step works -dt times the step-mean pairing of @p pairings (the
 *        duration times the step-mean rate), one per name of @p channels and
 *        in that order (exact zero for an inapplicable row).
 *
 * Every declared channel appears exactly once, with a named owner and a
 * finite pairing.  @p subject names the works in messages.
 */
[[nodiscard]] std::vector<double> evaluateResidualStepWork(
    std::span<const ResidualWorkPairing> pairings,
    std::span<const std::string> channels,
    double dt,
    std::string_view subject);

/**
 * @brief What one owner declares about the external work a balance's
 *        boundary may add: an applicability per named channel and a truth
 *        value per named fact.
 *
 * One owner covers every row.  A reader asks by name and fails closed: a
 * channel that is not listed is Unspecified, and a fact that is not listed is
 * false.
 */
struct ExternalWorkCoverage {
    std::vector<std::pair<std::string, EnergyChannelApplicability>> channels{};
    std::vector<std::pair<std::string, bool>> facts{};
    std::string owner{};

    /// The applicability of the first channel named @p name; Unspecified when
    /// none is.
    [[nodiscard]] EnergyChannelApplicability applicability(std::string_view name) const noexcept;
    /// The value of the first fact named @p name; false when none is.
    [[nodiscard]] bool fact(std::string_view name) const noexcept;

    bool operator==(const ExternalWorkCoverage&) const = default;
};

enum class EnergyBalanceAttemptStatus : std::uint8_t { Trial, Accepted, Rejected };

enum class EnergyBalanceRejectionReason : std::uint8_t {
    None,
    NonlinearSolveFailure,
    StepControllerRejection,
    PreacceptRejection,
    TopologyChange,
    MaintenanceRollback,
    PublicationFailure
};

/// "nonlinear_solve_failure", ..., "none" (or "invalid").
[[nodiscard]] const char* energyBalanceRejectionReasonName(
    EnergyBalanceRejectionReason reason) noexcept;

struct EnergyBalanceAttemptMetadata {
    std::uint64_t transaction_id{0};
    std::uint64_t step{0};
    std::uint64_t attempt{0};
    double time_before{std::numeric_limits<double>::quiet_NaN()};
    double time_after{std::numeric_limits<double>::quiet_NaN()};
    double dt{std::numeric_limits<double>::quiet_NaN()};
    // What the integrator that issued the attempt's time level certifies
    // (all false when unknown).  Recorded; the staging reads the evaluation
    // samples, not the row.
    OperatorStageCapabilities stage_capabilities{};
    // The record name of the level at which the attempt's residual work was
    // evaluated (the issuing integrator's); empty when unknown.
    std::string level_record_name{};
    // The state time of the level at which the attempt's residual work was
    // evaluated (its own stage, the last evaluation sample).  May remain
    // unavailable only for an unstaged rejected attempt.
    double physical_evaluation_time{std::numeric_limits<double>::quiet_NaN()};
    // The stage fraction of that level: one at the accepted endpoint, the
    // fraction of a stage inside the attempt otherwise; the physical endpoint
    // revisions below stay the attempt's pre-maintenance end state either way.
    double physical_evaluation_stage_fraction{std::numeric_limits<double>::quiet_NaN()};
    // The evaluation samples of the energy law the integrator issued for the
    // attempt, at the level of its residual work: one per pairing term, with
    // its state time, its stage fraction and its weight as a step fraction
    // (w / k), the level's own stage last.  A balance is staged only on
    // samples of an issued law.  Empty for an unstaged rejected attempt.
    std::vector<OperatorStageSample> evaluation_samples{};
    std::uint64_t algebraic_state_revision_before{0};
    // May remain zero only for an unstaged rejected attempt.
    std::uint64_t physical_endpoint_algebraic_state_revision{0};
    // May remain zero only for an unstaged rejected attempt.
    std::uint64_t algebraic_state_revision_after{0};
    std::uint64_t snapshot_set_revision_before{0};
    // May remain zero only for an unstaged rejected attempt.
    std::uint64_t physical_endpoint_snapshot_set_revision{0};
    // May remain zero only for an unstaged rejected attempt.
    std::uint64_t snapshot_set_revision_after{0};
    // These are nonzero fingerprints of the complete declaration set. Raw
    // per-mesh topology epochs, including the valid initial epoch zero, are
    // folded into the fingerprint rather than stored here as sentinels.
    std::uint64_t mesh_topology_set_revision_before{0};
    // May remain zero only for an unstaged rejected attempt.
    std::uint64_t physical_endpoint_mesh_topology_set_revision{0};
    // May remain zero only for an unstaged rejected attempt.
    std::uint64_t mesh_topology_set_revision_after{0};
    std::uint64_t cut_topology_set_revision_before{0};
    // May remain zero only for an unstaged rejected attempt.
    std::uint64_t physical_endpoint_cut_topology_set_revision{0};
    // May remain zero only for an unstaged rejected attempt.
    std::uint64_t cut_topology_set_revision_after{0};
    // A staged balance requires all three extension revisions to be either
    // present and nonzero or absent.
    std::optional<std::uint64_t> extension_map_revision_before{};
    std::optional<std::uint64_t> physical_endpoint_extension_map_revision{};
    std::optional<std::uint64_t> extension_map_revision_after{};
};

/**
 * @brief One accepted endpoint of a balance history, as an attempt that
 *        starts or ends there records it.
 *
 * The accepted step, its time and length; the algebraic state revision at
 * the physical endpoint before maintenance and after it (the state the next
 * attempt starts from); the snapshot, mesh topology and cut topology set
 * revisions and the optional extension map revision after maintenance; and
 * whether a geometry was pruned there.
 */
struct EnergyBalanceEndpoint {
    std::uint64_t accepted_step{0u};
    double accepted_time{0.0};
    double dt{0.0};
    std::uint64_t pre_maintenance_endpoint_state_revision{0u};
    std::uint64_t state_revision{0u};
    std::uint64_t snapshot_set_revision{0u};
    std::uint64_t mesh_topology_set_revision{0u};
    std::uint64_t cut_topology_set_revision{0u};
    std::optional<std::uint64_t> extension_map_revision{};
    bool pruning_occurred{false};
};

/**
 * @brief The metadata of attempt @p attempt (counted from one) of
 *        transaction @p transaction, rejected before a balance is staged.
 *
 * Its step, interval and capability row are those of @p level, the time
 * level the integrator issued for the attempt; its "before" revisions are
 * those of @p before, the accepted endpoint it starts from.  Throws
 * std::invalid_argument, its text naming the subject of @p catalogue, when a
 * transaction, step or attempt number is zero, when the level's start time
 * and step are not finite with a positive step, when the level's step is not
 * the one after the endpoint's or its start time does not agree with the
 * endpoint's time (finiteValuesAgree, factor 64), when an endpoint revision
 * is zero, or when the level's end time is not one finite positive step
 * after its start.
 */
[[nodiscard]] EnergyBalanceAttemptMetadata unstagedAttemptMetadata(
    const EnergyBalanceCatalogue& catalogue,
    std::uint64_t transaction,
    std::uint64_t attempt,
    const OperatorStageMeasurementMetadata& level,
    const EnergyBalanceEndpoint& before);

/**
 * @brief The staged values of one balance, one per declared channel of each
 *        kind in declaration order.
 *
 * Stored channels have a value at the preceding post-maintenance accepted
 * endpoint (before), at the physical endpoint before maintenance and at the
 * resulting post-maintenance endpoint (after).  Rates are step means under
 * the attempt's energy law; works are step-integrated, positive when they add
 * to the modeled stored energy.  A declared identity channel is staged as NaN
 * and evaluated by the ledger.
 */
struct EnergyBalanceValues {
    std::vector<double> stored_before{};
    std::vector<double> stored_physical_endpoint{};
    std::vector<double> stored_after{};
    std::vector<double> dissipation_rate{};
    std::vector<double> external_work{};
    std::vector<double> numerical_work{};

    /// The rate or work values of @p kind (not Stored).
    [[nodiscard]] std::vector<double>& values(EnergyChannelKind kind);
    [[nodiscard]] const std::vector<double>& values(EnergyChannelKind kind) const;
};

/// One source per declared channel of each kind, indexed by
/// energyChannelKindIndex.
using EnergyBalanceSources = std::array<std::vector<EnergyChannelSource>, 4>;

/// A named input of the declared identities.
struct EnergyBalanceInput {
    std::string name{};
    double value{std::numeric_limits<double>::quiet_NaN()};
};

/// One complete balance ready to stage: the attempt's metadata
/// (EnergyBalanceLedger::beginAttempt), then its values, sources and inputs
/// (EnergyBalanceLedger::stageBalance).
struct EnergyBalanceCandidate {
    EnergyBalanceAttemptMetadata metadata{};
    EnergyBalanceValues values{};
    EnergyBalanceSources sources{};
    std::vector<EnergyBalanceInput> inputs{};
};

/// The state of an attempt that a source record describes
/// (EnergyBalanceCandidateBuilder::read).
enum class EnergyBalanceRecordState : std::uint8_t {
    Before,           ///< the preceding accepted endpoint: the stored values before
    PhysicalEndpoint, ///< the physical endpoint: its stored values, the rates, the works and the identities' inputs
    After             ///< the resulting accepted endpoint: the stored values after
};

/// The label of each fixed rule of a balance between two accepted endpoints
/// (EnergyBalanceCandidateBuilder::endpointBalance; data).
struct EndpointBalanceRequirementLabels {
    std::string transaction{};
    std::string attempt{};
    std::string preceding_history{};
    std::string consecutive_steps{};
    std::string positive_step{};
    std::string consecutive_times{};
    std::string nonzero_revisions{};
    std::string residual_stage{};
    std::string common_endpoint{};
    std::string fixed_topology{};
    std::string extension_map{};
    std::string pruning{};
    std::string numerical_maintenance{};
    std::string rootless_aggregation{};
    std::string aggregation_neutrality{};
    std::string coverage_owner{};
    std::string residual_count{};
    std::string residual_work_suffix{};   ///< label "<channel><suffix>": the channel's work is finite
    std::string residual_owner_prefix{};  ///< label "<prefix><channel>": the channel has a declaration
};

/// Channel @p channel of the record whose catalogue has the subject @p record
/// is present in the row read for the physical endpoint (label @p label).
struct RequiredRecordChannel {
    std::string record{};
    std::string channel{};
    std::string label{};
};

/// The requirements of a balance between two accepted endpoints (data): the
/// labels of its fixed rules, the record channels the physical endpoint must
/// hold, the coverage channels that must be inapplicable and the coverage
/// facts that must hold, each (name, label), and the fact of the source table
/// on which the aggregation-neutrality rule applies.
struct EndpointBalanceRequirements {
    EndpointBalanceRequirementLabels labels{};
    std::vector<RequiredRecordChannel> after_channels{};
    std::vector<std::pair<std::string, std::string>> inapplicable_coverage{};
    std::vector<std::pair<std::string, std::string>> coverage_facts{};
    std::string aggregation_fact{};
};

/// One read of the builder: the attempt state, the source record and its rows
/// (EnergyBalanceCandidateBuilder::read).
struct EndpointRecordRead {
    EnergyBalanceRecordState state{EnergyBalanceRecordState::Before};
    const RecordCatalogue* record{nullptr};
    std::span<const std::vector<std::optional<Real>>> rows{};
};

/// The facts of one attempt that the fixed rules of a balance between two
/// accepted endpoints read.
struct EndpointBalanceFacts {
    std::uint64_t transaction_id{0};
    std::uint64_t attempt{0};
    bool preceding_history_complete{false};
    std::uint64_t residual_work_state_revision{0};
    OperatorStageMeasurementMetadata residual_work_level{};
    /// The evaluation samples of the attempt's energy law at residual_work_level, as the participant that issued the
    /// residual work states them (timestepping::energyLawEvaluationSamples).
    std::vector<OperatorStageSample> evaluation_samples{};
    bool numerical_maintenance_absent{false};
    bool aggregation_neutral{false};
    bool aggregation_rootless{false};
};

/**
 * @brief Builds one balance of a catalogue from named requirements and the
 *        source records its channels' readouts name.
 *
 * A requirement is a condition with a label; the labels of those that do not
 * hold are reported sorted, each once.  read() reads one source record
 * (readChannels over EnergyBalanceCatalogue::recordCatalogue()) for one state
 * of the attempt: a stored channel takes the value at that state, and a record
 * read for the physical endpoint also gives every other supplied channel its
 * value and every channel the ledger evaluates by an identity that identity's
 * input (EnergyBalanceInput, named by the identity).  An absent value leaves
 * the channel unavailable (NaN) and the input missing.  set() gives a channel
 * its source and, for a supplied channel without a readout, its value; a
 * channel the ledger evaluates stays NaN.  The catalogue must outlive the
 * builder.
 */
class EnergyBalanceCandidateBuilder {
public:
    explicit EnergyBalanceCandidateBuilder(const EnergyBalanceCatalogue& catalogue);

    [[nodiscard]] const EnergyBalanceCatalogue& catalogue() const noexcept { return *catalogue_; }

    /// Records @p label as a missing requirement unless @p holds.
    EnergyBalanceCandidateBuilder& require(bool holds, std::string label);
    /// Whether every requirement holds.
    [[nodiscard]] bool complete() const noexcept { return missing_.empty(); }
    /// The labels of the requirements that do not hold, sorted, each once.
    [[nodiscard]] std::vector<std::string> missingRequirements() const;

    /// Reads the record @p source (@p rows, in record order) for @p state.
    EnergyBalanceCandidateBuilder& read(EnergyBalanceRecordState state,
                                        const RecordCatalogue& source,
                                        std::span<const std::vector<std::optional<Real>>> rows);
    /// Gives channel @p name of @p kind its source and, when it is supplied
    /// and has no readout, @p value (a stored channel's value at all three
    /// states).  Throws std::out_of_range for a channel the catalogue does
    /// not declare and std::invalid_argument for a value of a channel that
    /// has a readout or is evaluated by the ledger.
    EnergyBalanceCandidateBuilder& set(EnergyChannelKind kind,
                                       std::string_view name,
                                       EnergyChannelSource source,
                                       std::optional<double> value = std::nullopt);

    /// The balance built so far with @p metadata, its inputs in catalogue
    /// order; throws std::logic_error while a requirement is missing.
    [[nodiscard]] EnergyBalanceCandidate candidate(EnergyBalanceAttemptMetadata metadata) const;

    /**
     * @brief The balance from the accepted endpoint @p before to @p after, or
     *        std::nullopt with its missing requirements recorded.
     *
     * Every fact named by a declared source or by
     * @p requirements.aggregation_fact is looked up in @p source_facts first
     * (a name the table does not hold throws std::logic_error); a fact is on
     * when it is present and not the boolean false.  Then the requirements:
     * nonzero transaction and attempt numbers, a complete preceding history,
     * consecutive steps, a finite positive step, consecutive times (the
     * time before within 64 epsilons of the end less the step, scaled by the
     * largest of one and the four magnitudes), nonzero state revisions, a
     * nonzero residual-work state revision that is the endpoint's, which is
     * unchanged by maintenance, fixed mesh and cut topology, no extension
     * map, no pruning, no numerical maintenance, no rootless aggregation and
     * a neutral one when the aggregation fact is on; each channel of
     * @p requirements.after_channels present in the row of its record read
     * for the physical endpoint; the coverage present, its listed channels
     * inapplicable and its listed facts true; one residual-work declaration
     * per channel of @p residual_work_record, each channel's value in the
     * row read for the physical endpoint present and finite, and each
     * channel declared.  Unless every requirement of the builder holds, it
     * returns std::nullopt.  Then it reads @p reads in order and gives each
     * channel of the catalogue one source, by the first rule that applies: a
     * declared source (keyed by its fact when it names one); the declaration
     * of the residual-work channel its readout reads, Produced staying
     * Produced and any other applicability becoming NotApplicable; for a
     * channel @p requirements.inapplicable_coverage names, NotApplicable with
     * the owner "<coverage owner>.<channel>"; otherwise it throws
     * std::invalid_argument naming the channel.  A channel without a readout
     * is staged as exact zero.  The metadata are the attempt's: its step and
     * times from the endpoints, the capability row and stage fraction of
     * @p facts.residual_work_level, the physical evaluation at the time after,
     * and the revisions of both endpoints without extension maps.  A record
     * a requirement reads must be read for the physical endpoint, with one
     * row, and declare the channel; otherwise std::invalid_argument.
     */
    [[nodiscard]] std::optional<EnergyBalanceCandidate> endpointBalance(
        const EndpointBalanceRequirements& requirements,
        const EndpointBalanceFacts& facts,
        const EnergyBalanceEndpoint& before,
        const EnergyBalanceEndpoint& after,
        std::span<const EndpointRecordRead> reads,
        const RecordCatalogue& residual_work_record,
        std::span<const ResidualWorkDeclaration> residual_declarations,
        const std::optional<ExternalWorkCoverage>& coverage,
        const RecordValues& source_facts);

private:
    const EnergyBalanceCatalogue* catalogue_;
    std::vector<std::string> missing_{};
    EnergyBalanceValues values_{};
    EnergyBalanceSources sources_{};
    /// The input read for each channel of recordCatalogue(), at its position.
    std::vector<std::optional<double>> inputs_{};
};

struct EnergyBalanceAttempt {
    EnergyBalanceAttemptStatus status{EnergyBalanceAttemptStatus::Trial};
    EnergyBalanceRejectionReason rejection_reason{EnergyBalanceRejectionReason::None};
    EnergyBalanceAttemptMetadata metadata{};
    bool balance_staged{false};
    EnergyBalanceValues values{};
    EnergyBalanceSources sources{};
    double stored_energy_before{0.0};
    double stored_energy_physical_endpoint_before_maintenance{0.0};
    double stored_energy_after{0.0};
    double physical_stored_energy_change{0.0};
    double maintenance_stored_energy_change{0.0};
    double stored_energy_change{0.0};
    double integrated_physical_dissipation{0.0};
    double total_external_work{0.0};
    double total_numerical_work{0.0};
    double trial_balance_residual{0.0};
    double accepted_stored_energy_change{0.0};
    double accepted_physical_stored_energy_change{0.0};
    double accepted_maintenance_stored_energy_change{0.0};
    double accepted_integrated_physical_dissipation{0.0};
    double accepted_external_work{0.0};
    double accepted_numerical_work{0.0};
    double accepted_balance_residual{0.0};
};

/**
 * @brief The values of @p attempt by name, for a record layout
 *        (renderRecord).
 *
 * Every member of the attempt's metadata except its capability row, under
 * the member's name (an absent extension revision as the absent value);
 * rejection_reason, the name energyBalanceRejectionReasonName() gives;
 * balance_staged; and every total of the balance, under the member's name.
 * Per kind, the name list "<kind prefix>" holds the declared channel names
 * in order, and each channel <q> = "<kind prefix>.<name>" (qualifiedName)
 * has its values under "<q>.before", "<q>.physical_endpoint" and "<q>.after"
 * (stored), "<q>.rate" (dissipation) or "<q>.work" (external and numerical
 * works), its applicability (energyChannelApplicabilityName()) under
 * "<q>.applicability" and its owner under "<q>.owner".  Throws
 * std::invalid_argument when the attempt does not hold one value and one
 * source for each declared channel.
 */
[[nodiscard]] RecordValues energyBalanceRecordValues(const EnergyBalanceCatalogue& catalogue,
                                                     const EnergyBalanceAttempt& attempt);

/**
 * @brief Transactional ledger of a fixed-topology endpoint energy balance
 *        over the channels of a catalogue.
 *
 * Every channel must be supplied explicitly (or evaluated from its declared
 * identity), including exact zeros, with exactly one nonempty owner name and
 * a Produced or NotApplicable decision; NotApplicable channels require
 * exact-zero values.  Every attempt distinguishes the preceding
 * post-maintenance accepted endpoint, the physical pre-maintenance endpoint
 * and the resulting post-maintenance accepted endpoint.  Physical rates and
 * works are those of the attempt's energy law: a staged record must carry
 * the evaluation samples of that law, at the attempt's times, with the
 * physical evaluation fields of its last sample (anything else fails
 * closed).  Consecutive
 * accepted records form one exact provenance chain from the final state of
 * one attempt to the initial state of the next: time, algebraic state,
 * snapshot, topology, extension map and stored values must all agree.
 * After acceptance the next record starts the next step at attempt one;
 * after rejection only the next attempt on the identical accepted starting
 * endpoint is admissible (its duration may change under step control).
 * Channel ownership and applicability are immutable within one history.  An
 * attempt rejected before all channels are available is recorded with
 * balance_staged=false: its balance values remain NaN rather than physical
 * zeros, while every accepted contribution is exact zero.
 */
class EnergyBalanceLedger {
public:
    explicit EnergyBalanceLedger(EnergyBalanceCatalogue catalogue);

    [[nodiscard]] const EnergyBalanceCatalogue& catalogue() const noexcept { return catalogue_; }

    void beginAttempt(EnergyBalanceAttemptMetadata metadata);

    /// Stages the one complete balance of the active attempt; evaluates the
    /// declared identities from @p inputs.
    void stageBalance(EnergyBalanceValues values,
                      EnergyBalanceSources sources,
                      std::span<const EnergyBalanceInput> inputs = {});

    void commitAttempt();
    void rejectAttempt(EnergyBalanceRejectionReason reason);
    /// Records a rejection that occurs before a complete balance can be staged.
    void rejectUnstagedAttempt(EnergyBalanceRejectionReason reason);

    [[nodiscard]] bool attemptActive() const noexcept;
    [[nodiscard]] const EnergyBalanceAttemptMetadata* activeAttempt() const noexcept;
    [[nodiscard]] const EnergyBalanceAttempt* trialBalance() const noexcept;
    [[nodiscard]] const std::vector<EnergyBalanceAttempt>& acceptedAttempts() const noexcept;
    [[nodiscard]] const std::vector<EnergyBalanceAttempt>& rejectedAttempts() const noexcept;

private:
    EnergyBalanceCatalogue catalogue_;
    std::optional<EnergyBalanceAttemptMetadata> active_attempt_{};
    std::optional<EnergyBalanceAttempt> trial_balance_{};
    std::optional<EnergyBalanceAttemptStatus> last_published_status_{};
    std::optional<EnergyBalanceAttemptMetadata> last_published_metadata_{};
    std::uint64_t last_transaction_id_{0};
    std::vector<EnergyBalanceAttempt> accepted_attempts_{};
    std::vector<EnergyBalanceAttempt> rejected_attempts_{};
};

} // namespace systems
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_SYSTEMS_ENERGYBALANCELEDGER_H
