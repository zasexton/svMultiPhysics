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
 *              - sum(numerical work).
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

/// Whether a channel's value may be absent: an absent value fails the flags
/// of an Always channel and holds those of an Optional one.
enum class ChannelPresence : std::uint8_t { Always, Optional };

/**
 * @brief One factor of a term: the value of the table named @p name ("{}"
 *        takes the instance name).
 *
 * Value reads a real; Component reads component k of a real array, k being
 * the component the row is evaluated for; SquaredNorm reads a real array as
 * s = +0.0, then s = s + x_k * x_k for each component in ascending order.
 */
struct ChannelFactor {
    std::string name{};
    enum class Read : std::uint8_t { Value, Component, SquaredNorm } read{Read::Value};

    bool operator==(const ChannelFactor&) const = default;
};

/// One term, evaluated left to right: ((scale * f1) * f2 * ...) / d1 / d2 ...
struct ChannelTerm {
    Real scale{1.0};
    std::vector<ChannelFactor> factors{};
    std::vector<ChannelFactor> divisors{};

    bool operator==(const ChannelTerm&) const = default;
};

/// How a check row compares: Exact (==), Agree (finiteValuesAgree),
/// MomentBound (momentBoundHolds) or DifferenceIdentity
/// (differenceIdentityHolds), the last three with @p factor; None for a
/// derive and for a presence condition.
struct ChannelTolerance {
    enum class Kind : std::uint8_t { None, Exact, Agree, MomentBound, DifferenceIdentity } kind{Kind::None};
    Real factor{0.0};

    bool operator==(const ChannelTolerance&) const = default;
};

/**
 * @brief How a channel is evaluated, or what a check row requires.
 *
 * The energy ledger evaluates a derived (non-stored) channel by one of its
 * rules.  With dt the attempt's duration, E_c(x) the staged stored energy c
 * at endpoint x and P the named input:
 * - Supplied: the caller stages the value;
 * - StoredTransport: (sum_c E_c(physical endpoint) - sum_c E_c(before))
 *   - dt * P, over the stored channels listed in operands, in their order;
 * - DomainTransport: P - E_c(before) for the one stored channel in operands;
 * - StepWork: dt * P.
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
 *   being on when it is present and is not the boolean false.
 * A check row with components n > 0 is evaluated for k = 0..n-1; its
 * operands and Component factors read component k.  Any other absent value
 * fails a check row, and makes a derived value absent.
 */
struct ChannelIdentity {
    enum class Rule : std::uint8_t {
        Supplied,
        StoredTransport,
        DomainTransport,
        StepWork,
        LinearCombination,
        MomentBound,
        DifferenceIdentity,
        PresentIff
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

    bool operator==(const ChannelIdentity&) const = default;
};

/**
 * @brief Where a channel's value is read: channel @p channel of the record
 *        whose catalogue has the subject @p record.
 *
 * Single reads a record of exactly one row and copies that row's value (an
 * absent value stays absent); @p negate then turns a present value v into -v
 * (an exact sign flip: +0.0 becomes -0.0).  When the rows violate the
 * reduction, readChannels throws std::invalid_argument with @p failure (empty:
 * a text naming the reader, the channel and the record).
 */
struct ChannelReadout {
    enum class Reduction : std::uint8_t {
        Single ///< the record has exactly one row: its value, copied
    };

    std::string record{};
    std::string channel{};
    Reduction reduction{Reduction::Single};
    bool negate{false};
    std::string failure{};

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
 * identity only, and the candidate builder the readout; its catalogue refuses
 * the other members.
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

    bool operator==(const ChannelDeclaration&) const = default;
};

/// A record family's channels in declared order, the order of its rows'
/// entries; @p subject names the record in messages and in readouts.
struct RecordCatalogue {
    std::string subject{};
    std::vector<ChannelDeclaration> channels{};

    bool operator==(const RecordCatalogue&) const = default;
};

/**
 * @brief Writes into @p reader_row (one entry per channel of @p reader) the
 *        value of every channel of @p reader whose readout names
 *        @p source.subject, read from @p rows, the rows of that record in
 *        record order (one entry per channel of @p source); the other
 *        entries are left as they are.
 *
 * The declarations are checked first, before any row is read: it throws
 * std::invalid_argument, naming the reader, the channel and the record, when
 * no readout of @p reader names the record, or a readout names a channel the
 * record does not declare (the first of that name is read) or either channel
 * has more than one component.  Then, in reader order, a Single readout throws
 * its failure text (std::invalid_argument) unless the record has exactly one
 * row.  Last, each value is written, negated when the readout says so.
 * Throws std::logic_error when @p reader_row or a row has the wrong size.
 */
void readChannels(const RecordCatalogue& reader,
                  const RecordCatalogue& source,
                  std::span<const std::vector<std::optional<Real>>> rows,
                  std::span<std::optional<Real>> reader_row);

/**
 * @brief The declared channels of one energy balance.
 *
 * @p subject names the balance in messages.  Names
 * are unique within a kind; only non-stored channels declare identities, and
 * an identity names declared stored channels and one input.  A channel that
 * sets a member the ledger does not evaluate (components, positive, finite,
 * presence, or an identity's terms, signs, tolerance, components or failure)
 * is refused, as is a vocabulary rule.  A readout is the candidate builder's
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
 *        @p channels whose identity is a LinearCombination with tolerance
 *        None, under the channel's name: the absent value when any value it
 *        reads is absent.
 *
 * A derive may read a channel derived before it.  Throws
 * std::invalid_argument for a declaration defect or for a derived name the
 * table already holds, and std::logic_error for a value the table does not
 * hold or holds in a form its read does not take.
 */
void deriveChannels(std::span<const ChannelDeclaration> channels, RecordValues& values);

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
 * work is -dt R(x)[x], the residual paired with the converged state x
 * (ResidualWorkPairing, evaluateResidualStepWork).
 */
struct ResidualWorkDeclaration {
    std::string channel{};
    EnergyChannelSource source{};
    std::string operator_tag{};

    bool operator==(const ResidualWorkDeclaration&) const = default;
};

/**
 * @brief The pairing R(x)[x] of one declared work channel's residual with the
 *        converged state x.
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
 * @brief The step works -dt * R(x)[x] of @p pairings, one per name of
 *        @p channels and in that order (exact zero for an inapplicable row).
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
    // (all false when unknown); a balance is staged only on a row that
    // certifies endpoint work.
    OperatorStageCapabilities stage_capabilities{};
    // May remain unavailable only for an unstaged rejected attempt.
    double physical_evaluation_time{std::numeric_limits<double>::quiet_NaN()};
    // One is the accepted endpoint; other stages are not supported here.
    double physical_evaluation_stage_fraction{std::numeric_limits<double>::quiet_NaN()};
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
 * attempt starts from); and the snapshot, mesh topology and cut topology set
 * revisions and the optional extension map revision after maintenance.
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
 * resulting post-maintenance endpoint (after).  Rates are endpoint rates;
 * works are step-integrated, positive when they add to the modeled stored
 * energy.  A declared identity channel is staged as NaN and evaluated by the
 * ledger.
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
 * works are evaluated at the middle state; a staged record must carry a
 * capability row that certifies endpoint work and identify the middle state
 * as the accepted endpoint at time_after and stage fraction one (any other
 * row and non-endpoint data fail closed).  Consecutive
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
