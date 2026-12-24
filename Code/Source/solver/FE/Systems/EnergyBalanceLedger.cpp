/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/EnergyBalanceLedger.h"

#include "Core/LogRecord.h"
#include "Interfaces/SnapshotFieldEvaluator.h"
#include "Systems/SummationRounding.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace svmp {
namespace FE {
namespace systems {

// Sum each kind of channel in declaration order.

namespace {

static_assert(std::is_nothrow_move_constructible_v<EnergyBalanceAttempt>);
// After an attempt is published, the active metadata moves into the published
// record of the ledger; nothing is copied after that point.
static_assert(std::is_nothrow_move_assignable_v<std::optional<EnergyBalanceAttemptMetadata>>);

bool finite(double value) noexcept
{
    return std::isfinite(value);
}

/// The subject with its first letter in upper case, to start a sentence.
std::string sentence(const std::string& subject)
{
    std::string text = subject;
    if (!text.empty() && text.front() >= 'a' && text.front() <= 'z') {
        text.front() = static_cast<char>(text.front() - 'a' + 'A');
    }
    return text;
}

void requireFiniteChannel(const std::string& subject, double value, const std::string& channel)
{
    if (!finite(value)) {
        throw std::invalid_argument(sentence(subject) + " channel '" + channel +
                                    "' must be finite.");
    }
}

void requireChannelValue(const std::string& subject,
                         double value,
                         bool nonnegative,
                         const std::string& channel)
{
    requireFiniteChannel(subject, value, channel);
    if (nonnegative && value < 0.0) {
        throw std::invalid_argument(sentence(subject) + " channel '" + channel +
                                    "' must be nonnegative.");
    }
}

void validateChannelSource(const std::string& subject,
                           double value,
                           const EnergyChannelSource& source,
                           const std::string& channel)
{
    const bool named_owner = source.owner.find_first_not_of(" \t\r\n") != std::string::npos;
    const bool produced = source.applicability == EnergyChannelApplicability::Produced;
    const bool inapplicable = source.applicability == EnergyChannelApplicability::NotApplicable;
    if ((!produced && !inapplicable) || !named_owner) {
        throw std::invalid_argument(
            sentence(subject) + " channel '" + channel +
            "' requires one named owner and an explicit applicability decision.");
    }
    if (inapplicable && value != 0.0) {
        throw std::invalid_argument("Inapplicable " + subject + " channel '" + channel +
                                    "' must be exactly zero.");
    }
}

template <typename Value>
void reserveForOneMore(std::vector<Value>& values, const std::string& subject)
{
    if (values.size() < values.capacity()) {
        return;
    }
    const auto maximum = values.max_size();
    if (values.size() == maximum) {
        throw std::length_error(sentence(subject) + " history reached its maximum size.");
    }
    const auto doubled = values.capacity() > maximum / 2u
                             ? maximum
                             : std::max<std::size_t>(1u, values.capacity() * 2u);
    values.reserve(std::max(values.size() + 1u, doubled));
}

bool sameValues(const std::vector<double>& left, const std::vector<double>& right) noexcept
{
    if (left.size() != right.size()) {
        return false;
    }
    for (std::size_t i = 0; i < left.size(); ++i) {
        if (!(left[i] == right[i])) {
            return false;
        }
    }
    return true;
}

void validateAttemptEnvelope(const std::string& subject,
                             const EnergyBalanceAttemptMetadata& metadata)
{
    const bool extension_revisions_valid =
        (!metadata.extension_map_revision_before.has_value() ||
         *metadata.extension_map_revision_before != 0u) &&
        (!metadata.physical_endpoint_extension_map_revision.has_value() ||
         *metadata.physical_endpoint_extension_map_revision != 0u) &&
        (!metadata.extension_map_revision_after.has_value() ||
         *metadata.extension_map_revision_after != 0u);
    if (metadata.transaction_id == 0u || metadata.step == 0u || metadata.attempt == 0u ||
        !finite(metadata.time_before) || !finite(metadata.time_after) || !finite(metadata.dt) ||
        metadata.dt <= 0.0 || metadata.time_after <= metadata.time_before ||
        !differenceIdentityHolds(metadata.dt, metadata.time_after, metadata.time_before, 64.0) ||
        metadata.algebraic_state_revision_before == 0u ||
        metadata.snapshot_set_revision_before == 0u ||
        metadata.mesh_topology_set_revision_before == 0u ||
        metadata.cut_topology_set_revision_before == 0u || !extension_revisions_valid) {
        throw std::invalid_argument(
            sentence(subject) +
            "-attempt envelope is incomplete or is not one positive endpoint interval.");
    }
}

bool endpointMetadataComplete(const EnergyBalanceAttemptMetadata& metadata) noexcept
{
    const bool extension_coverage_complete =
        metadata.extension_map_revision_before.has_value() ==
            metadata.physical_endpoint_extension_map_revision.has_value() &&
        metadata.extension_map_revision_before.has_value() ==
            metadata.extension_map_revision_after.has_value();
    return extension_coverage_complete &&
           metadata.physical_endpoint_algebraic_state_revision != 0u &&
           metadata.algebraic_state_revision_after != 0u &&
           metadata.physical_endpoint_snapshot_set_revision != 0u &&
           metadata.snapshot_set_revision_after != 0u &&
           metadata.physical_endpoint_mesh_topology_set_revision != 0u &&
           metadata.mesh_topology_set_revision_after != 0u &&
           metadata.physical_endpoint_cut_topology_set_revision != 0u &&
           metadata.cut_topology_set_revision_after != 0u;
}

bool topologyChanged(const EnergyBalanceAttemptMetadata& metadata) noexcept
{
    return metadata.mesh_topology_set_revision_before !=
               metadata.physical_endpoint_mesh_topology_set_revision ||
           metadata.physical_endpoint_mesh_topology_set_revision !=
               metadata.mesh_topology_set_revision_after ||
           metadata.cut_topology_set_revision_before !=
               metadata.physical_endpoint_cut_topology_set_revision ||
           metadata.physical_endpoint_cut_topology_set_revision !=
               metadata.cut_topology_set_revision_after;
}

// Whether the evaluation samples of @p metadata are those of an energy law
// issued for its attempt, as data the level carried: at least one sample; each
// stage fraction finite in [0, 1] and each weight finite and positive; the
// weights summing to one within the summation bound of their count; each state
// time finite in [time_before, time_after], time_after at fraction one and
// time_before at fraction zero; and the evaluation time and stage fraction the
// last sample's.
bool evaluationSamplesHold(const EnergyBalanceAttemptMetadata& metadata) noexcept
{
    const auto& samples = metadata.evaluation_samples;
    if (samples.empty()) {
        return false;
    }
    std::vector<double> weights;
    weights.reserve(samples.size());
    double absolute = 0.0;
    for (const auto& sample : samples) {
        if (!finite(sample.stage_fraction) || sample.stage_fraction < 0.0 || sample.stage_fraction > 1.0 ||
            !finite(sample.weight) || !(sample.weight > 0.0) || !finite(sample.state_time) ||
            sample.state_time < metadata.time_before || sample.state_time > metadata.time_after ||
            (sample.stage_fraction == 1.0 && sample.state_time != metadata.time_after) ||
            (sample.stage_fraction == 0.0 && sample.state_time != metadata.time_before)) {
            return false;
        }
        weights.push_back(sample.weight);
        absolute += std::abs(sample.weight);
    }
    if (!summationsAgree(sumInOrder(weights), static_cast<std::uint64_t>(weights.size()), 1.0, 1u, absolute)) {
        return false;
    }
    const auto& last = samples.back();
    return metadata.physical_evaluation_time == last.state_time &&
           metadata.physical_evaluation_stage_fraction == last.stage_fraction;
}

// A balance is staged only for an attempt evaluated on the evaluation samples
// of the energy law issued for it, at the times the level states
// (evaluationSamplesHold): the samples are data the level carried, so no
// capability row and no stage arithmetic is read here.
void requireStageableBalance(const std::string& subject, const EnergyBalanceAttemptMetadata& metadata)
{
    if (!endpointMetadataComplete(metadata)) {
        throw std::invalid_argument(
            "A staged " + subject +
            " balance requires complete physical and post-maintenance endpoint provenance.");
    }
    if (topologyChanged(metadata)) {
        throw std::invalid_argument("A " + subject +
                                    " balance cannot be staged across a mesh or cut topology change.");
    }
    if (!evaluationSamplesHold(metadata)) {
        throw std::invalid_argument("A staged " + subject +
                                    " balance requires the evaluation samples of the attempt's energy law.");
    }
}

void validateRejectionReason(const std::string& subject,
                             const EnergyBalanceAttemptMetadata& metadata,
                             EnergyBalanceRejectionReason reason)
{
    const bool recognized_reason =
        reason == EnergyBalanceRejectionReason::NonlinearSolveFailure ||
        reason == EnergyBalanceRejectionReason::StepControllerRejection ||
        reason == EnergyBalanceRejectionReason::PreacceptRejection ||
        reason == EnergyBalanceRejectionReason::TopologyChange ||
        reason == EnergyBalanceRejectionReason::MaintenanceRollback ||
        reason == EnergyBalanceRejectionReason::PublicationFailure;
    if (!recognized_reason) {
        throw std::invalid_argument("A rejected " + subject +
                                    " attempt requires an explicit reason.");
    }
    const bool complete_endpoint = endpointMetadataComplete(metadata);
    const bool topology_changed = complete_endpoint && topologyChanged(metadata);
    if ((reason == EnergyBalanceRejectionReason::TopologyChange &&
         (!complete_endpoint || !topology_changed)) ||
        (reason != EnergyBalanceRejectionReason::TopologyChange && topology_changed)) {
        throw std::invalid_argument(
            "The topology-change rejection reason must agree with the recorded mesh and cut topology revisions.");
    }
}

/// The first declaration of @p channels named @p name, or nullptr.
const ChannelDeclaration* declarationNamed(std::span<const ChannelDeclaration> channels,
                                           std::string_view name) noexcept
{
    for (const auto& channel : channels) {
        if (channel.name == name) {
            return &channel;
        }
    }
    return nullptr;
}

/// A positional row of @p subject that does not hold one entry per channel.
[[noreturn]] void rowSizeDefect(const std::string& subject, std::size_t entries, std::size_t channels)
{
    throw std::logic_error("A row of " + subject + " holds " + std::to_string(entries) + " entries for " +
                           std::to_string(channels) + " channels.");
}

const EnergyBalanceInput* findInput(std::span<const EnergyBalanceInput> inputs,
                                    std::string_view name) noexcept
{
    for (const auto& input : inputs) {
        if (input.name == name) {
            return &input;
        }
    }
    return nullptr;
}

/// The staged values with unavailable (NaN) entries, one per channel.
EnergyBalanceValues unavailableValues(const EnergyBalanceCatalogue& catalogue)
{
    const double unavailable = std::numeric_limits<double>::quiet_NaN();
    EnergyBalanceValues values;
    const auto stored = catalogue.count(EnergyChannelKind::Stored);
    values.stored_before.assign(stored, unavailable);
    values.stored_physical_endpoint.assign(stored, unavailable);
    values.stored_after.assign(stored, unavailable);
    for (const auto kind : kEnergyChannelKinds) {
        if (kind != EnergyChannelKind::Stored) {
            values.values(kind).assign(catalogue.count(kind), unavailable);
        }
    }
    return values;
}

} // namespace

std::string_view energyChannelKindPrefix(EnergyChannelKind kind) noexcept
{
    switch (kind) {
        case EnergyChannelKind::Stored:
            return "stored";
        case EnergyChannelKind::DissipationRate:
            return "dissipation";
        case EnergyChannelKind::ExternalWork:
            return "external";
        case EnergyChannelKind::NumericalWork:
            return "numerical";
    }
    return "invalid";
}

const char* energyChannelApplicabilityName(EnergyChannelApplicability applicability) noexcept
{
    switch (applicability) {
        case EnergyChannelApplicability::Produced:
            return "produced";
        case EnergyChannelApplicability::NotApplicable:
            return "not_applicable";
        case EnergyChannelApplicability::Unspecified:
            return "unspecified";
    }
    return "invalid";
}

const char* energyBalanceRejectionReasonName(EnergyBalanceRejectionReason reason) noexcept
{
    switch (reason) {
        case EnergyBalanceRejectionReason::NonlinearSolveFailure:
            return "nonlinear_solve_failure";
        case EnergyBalanceRejectionReason::StepControllerRejection:
            return "step_controller_rejection";
        case EnergyBalanceRejectionReason::PreacceptRejection:
            return "preaccept_rejection";
        case EnergyBalanceRejectionReason::TopologyChange:
            return "topology_change";
        case EnergyBalanceRejectionReason::MaintenanceRollback:
            return "maintenance_rollback";
        case EnergyBalanceRejectionReason::PublicationFailure:
            return "publication_failure";
        case EnergyBalanceRejectionReason::None:
            return "none";
    }
    return "invalid";
}

double sumInOrder(std::span<const double> values, std::span<const int> signs) noexcept
{
    if (values.empty()) {
        return 0.0;
    }
    const auto subtracted = [signs](std::size_t i) noexcept {
        return i < signs.size() && signs[i] == -1;
    };
    double sum = subtracted(0u) ? -values.front() : values.front();
    for (std::size_t i = 1; i < values.size(); ++i) {
        if (subtracted(i)) {
            sum -= values[i];
        } else {
            sum += values[i];
        }
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Channel checks and derives over named values
// ---------------------------------------------------------------------------

namespace {

using IdentityRule = ChannelIdentity::Rule;
using FactorRead = ChannelFactor::Read;
using ToleranceKind = ChannelTolerance::Kind;
using ToleranceScale = ChannelTolerance::Scale;

[[noreturn]] void declarationDefect(const std::string& label, const std::string& what)
{
    throw std::invalid_argument("Channel '" + label + "' " + what + ".");
}

[[noreturn]] void valueDefect(const std::string& name, const std::string& what)
{
    throw std::logic_error("The channel value '" + name + "' " + what + ".");
}

/// A check row's name in defect messages: its first operand, else the first
/// factor of its first term.
std::string rowLabel(const ChannelIdentity& row)
{
    if (!row.operands.empty()) {
        return row.operands.front();
    }
    if (!row.terms.empty() && !row.terms.front().factors.empty()) {
        return row.terms.front().factors.front().name;
    }
    return "(unnamed check row)";
}

bool deriveIdentity(const ChannelIdentity& identity) noexcept
{
    return (identity.rule == IdentityRule::LinearCombination || identity.rule == IdentityRule::SumOverInstances ||
            identity.rule == IdentityRule::RootOfMaximum) &&
           identity.tolerance.kind == ToleranceKind::None;
}

bool plainIdentity(const ChannelIdentity& identity)
{
    return identity == ChannelIdentity{};
}

/// The terms, signs and tolerance factor that every rule of the vocabulary
/// requires; @p per_component when the row is evaluated per component.
void requireVocabularyShape(const ChannelIdentity& identity,
                            const std::string& label,
                            bool per_component)
{
    if (!identity.input.empty() && identity.rule != IdentityRule::SumOverInstances) {
        declarationDefect(label, "names an input, which only the energy ledger reads");
    }
    if (!identity.signs.empty() && identity.signs.size() != identity.terms.size()) {
        declarationDefect(label, "declares a sign count other than its term count");
    }
    for (const int sign : identity.signs) {
        if (sign != 1 && sign != -1) {
            declarationDefect(label, "declares a sign other than +1 or -1");
        }
    }
    for (const auto& term : identity.terms) {
        for (const auto* reads : {&term.factors, &term.divisors}) {
            for (const auto& read : *reads) {
                if (read.read == FactorRead::Component && !per_component) {
                    declarationDefect(label, "reads a component in a row without components");
                }
                if ((read.read == FactorRead::Dot) == read.paired.empty()) {
                    declarationDefect(label, "pairs a read other than a dot product, or a dot product with nothing");
                }
            }
        }
        if (term.leading_factors.has_value() && *term.leading_factors > term.factors.size()) {
            declarationDefect(label, "declares more leading factors than factors");
        }
    }
    const auto kind = identity.tolerance.kind;
    const Real factor = identity.tolerance.factor;
    const bool takes_factor = kind == ToleranceKind::Agree || kind == ToleranceKind::MomentBound ||
                              kind == ToleranceKind::DifferenceIdentity;
    if (takes_factor ? !(finite(factor) && factor >= 0.0) : factor != 0.0) {
        declarationDefect(label, "declares a tolerance factor its comparison does not take");
    }
    if (identity.tolerance.term_counts.size() != (kind == ToleranceKind::Summation ? 2u : 0u)) {
        declarationDefect(label, "declares term counts its comparison does not take");
    }
    // Only an Agree comparison of a combination with its observed value scales
    // with its terms.
    if (identity.tolerance.scale != ToleranceScale::Rule &&
        (identity.rule != IdentityRule::LinearCombination || kind != ToleranceKind::Agree)) {
        declarationDefect(label, "scales a tolerance with terms its comparison does not compare");
    }
}

/// Refuses a check row that is not one of the vocabulary's check rules with
/// its tolerance and operand count.
void requireCheckRow(const ChannelIdentity& row)
{
    const auto label = rowLabel(row);
    const auto kind = row.tolerance.kind;
    const auto operand_count = row.operands.size();
    bool operands_valid = false;
    bool reads_terms = false;
    switch (row.rule) {
        case IdentityRule::LinearCombination:
            if (kind == ToleranceKind::None) {
                declarationDefect(label, "declares a derive as a check row");
            }
            if (kind != ToleranceKind::Exact && kind != ToleranceKind::Agree && kind != ToleranceKind::Summation) {
                declarationDefect(label, "declares a tolerance its rule does not take");
            }
            operands_valid = operand_count == 1u;
            reads_terms = true;
            break;
        case IdentityRule::RangePerMeasure:
            if (kind != ToleranceKind::Agree) {
                declarationDefect(label, "declares a tolerance its rule does not take");
            }
            if (row.terms.size() != 2u || !row.signs.empty()) {
                declarationDefect(label, "declares a range other than two unsigned bound terms");
            }
            operands_valid = operand_count == 2u;
            reads_terms = true;
            break;
        case IdentityRule::UnitVectorPerMeasure:
            if (kind != ToleranceKind::Agree) {
                declarationDefect(label, "declares a tolerance its rule does not take");
            }
            operands_valid = operand_count == 2u;
            break;
        case IdentityRule::SignCensusLabel:
        case IdentityRule::IntegerSum:
            if (kind != ToleranceKind::None) {
                declarationDefect(label, "declares a tolerance its rule does not take");
            }
            operands_valid = row.rule == IdentityRule::SignCensusLabel ? operand_count == 4u : operand_count >= 1u;
            break;
        case IdentityRule::BoundedDifference:
            if (kind != ToleranceKind::Agree) {
                declarationDefect(label, "declares a tolerance its rule does not take");
            }
            if (row.terms.size() < 2u || !row.signs.empty()) {
                declarationDefect(label, "declares a bounded difference without its two unsigned terms");
            }
            operands_valid = operand_count == 0u;
            reads_terms = true;
            break;
        case IdentityRule::PresentIffPositive:
            if (kind != ToleranceKind::None) {
                declarationDefect(label, "declares a tolerance its rule does not take");
            }
            if (!row.signs.empty() || row.terms.size() > 1u) {
                declarationDefect(label, "declares terms its rule does not take");
            }
            // {a, b}: the presence of a; {b} with one term: the term's sign.
            operands_valid = operand_count == (row.terms.empty() ? 2u : 1u);
            reads_terms = !row.terms.empty();
            break;
        case IdentityRule::SumOverInstances:
            if (kind != ToleranceKind::Exact && kind != ToleranceKind::Agree && kind != ToleranceKind::Summation) {
                declarationDefect(label, "declares a tolerance its rule does not take");
            }
            if (row.input.empty()) {
                declarationDefect(label, "sums over instances without naming their list");
            }
            operands_valid = operand_count == 1u;
            reads_terms = true;
            break;
        case IdentityRule::MomentBound:
            if (kind != ToleranceKind::MomentBound) {
                declarationDefect(label, "declares a tolerance its rule does not take");
            }
            if (row.terms.size() != 2u || !row.signs.empty()) {
                declarationDefect(label, "declares a moment bound other than two unsigned terms");
            }
            operands_valid = operand_count == 0u;
            reads_terms = true;
            break;
        case IdentityRule::DifferenceIdentity:
            if (kind != ToleranceKind::DifferenceIdentity) {
                declarationDefect(label, "declares a tolerance its rule does not take");
            }
            operands_valid = operand_count == 3u;
            break;
        case IdentityRule::PresentIff:
            if (kind != ToleranceKind::None) {
                declarationDefect(label, "declares a tolerance its rule does not take");
            }
            if (row.components != 0u) {
                declarationDefect(label, "declares components for a presence condition");
            }
            operands_valid = operand_count >= 2u;
            break;
        case IdentityRule::Supplied:
        case IdentityRule::RootOfMaximum:
            declarationDefect(label, "declares a rule that is not a check");
    }
    if (!operands_valid) {
        declarationDefect(label, "declares an operand count its rule does not take");
    }
    if (reads_terms ? row.terms.empty() : (!row.terms.empty() || !row.signs.empty())) {
        declarationDefect(label, "declares terms its rule does not take");
    }
    // Only the three comparing rules are evaluated per component.
    const bool takes_components = row.rule == IdentityRule::LinearCombination ||
                                  row.rule == IdentityRule::MomentBound ||
                                  row.rule == IdentityRule::DifferenceIdentity;
    if (row.components != 0u && !takes_components) {
        declarationDefect(label, "declares components its rule does not take");
    }
    if (row.separate_run && row.components == 0u) {
        declarationDefect(label, "runs alone without components");
    }
    if (row.replaces) {
        declarationDefect(label, "replaces a value as a check row");
    }
    requireVocabularyShape(row, label, row.components > 0u);
}

/// Refuses a channel whose identity is neither supplied nor a derive, whose
/// value would have no component, or that takes its value from a declared
/// functional and from a readout or a derive.
void requireChannelDeclaration(const ChannelDeclaration& channel)
{
    if (channel.components == 0u) {
        declarationDefect(channel.name, "declares no component");
    }
    const auto& identity = channel.identity;
    if (channel.functional_read.has_value() && (channel.readout.has_value() || !plainIdentity(identity))) {
        declarationDefect(channel.name, "takes its value from a declared functional and from a readout or a derive");
    }
    if (plainIdentity(identity)) {
        return;
    }
    if (!deriveIdentity(identity)) {
        declarationDefect(channel.name, "declares an identity other than a derive");
    }
    // A combination with components derives each component of its channel.
    const bool per_component = identity.rule == IdentityRule::LinearCombination && identity.components != 0u;
    if (!identity.operands.empty() || identity.terms.empty() ||
        (identity.components != 0u && (!per_component || identity.components != channel.components)) ||
        !identity.failure.empty() || identity.separate_run) {
        declarationDefect(channel.name, "declares a derive other than terms of scalar reads");
    }
    if (identity.rule == IdentityRule::RootOfMaximum && (identity.terms.size() != 1u || !identity.signs.empty())) {
        declarationDefect(channel.name, "declares a root of a maximum other than of one unsigned term");
    }
    if ((identity.rule == IdentityRule::SumOverInstances) == identity.input.empty()) {
        declarationDefect(channel.name, "declares a sum over instances without its list, or a list without one");
    }
    requireVocabularyShape(identity, channel.name, per_component);
}

/// Where a rule reads: the table, the instance name that "{}" takes, and the
/// row's component count with the component being evaluated.
struct ReadScope {
    const RecordValues* values{nullptr};
    std::optional<std::string_view> instance{};
    std::size_t components{0};
    std::size_t component{0};
};

const RecordValue& lookup(const std::string& pattern, const ReadScope& scope, std::string& name)
{
    name = catalogueEntryName(pattern, {}, scope.instance);
    const RecordValue* value = scope.values->find(name);
    if (value == nullptr) {
        valueDefect(name, "is not in the table");
    }
    return *value;
}

/// The real array named @p pattern; nullptr for the absent value.
const std::vector<Real>* readArray(const std::string& pattern, const ReadScope& scope)
{
    std::string name;
    const RecordValue& value = lookup(pattern, scope, name);
    if (std::holds_alternative<std::monostate>(value)) {
        return nullptr;
    }
    const auto* array = std::get_if<std::vector<Real>>(&value);
    if (array == nullptr) {
        valueDefect(name, "is read in a dot product and holds no real array");
    }
    return array;
}

/// The real a read takes from the value named @p pattern; std::nullopt for
/// the absent value.  @p paired names a dot product's second array.
std::optional<Real> readReal(const std::string& pattern, FactorRead read, const ReadScope& scope,
                             const std::string& paired = {})
{
    if (read == FactorRead::Dot) {
        const auto* x = readArray(pattern, scope);
        const auto* y = readArray(paired, scope);
        if (x == nullptr || y == nullptr) {
            return std::nullopt;
        }
        if (x->size() != y->size()) {
            valueDefect(pattern, "is paired in a dot product with an array of another length");
        }
        Real sum{0.0};
        for (std::size_t k = 0; k < x->size(); ++k) {
            sum = sum + (*x)[k] * (*y)[k];
        }
        return sum;
    }
    std::string name;
    const RecordValue& value = lookup(pattern, scope, name);
    if (std::holds_alternative<std::monostate>(value)) {
        return std::nullopt;
    }
    if (read == FactorRead::Value || read == FactorRead::Cosine) {
        if (const auto* real = std::get_if<Real>(&value)) {
            return read == FactorRead::Cosine ? std::cos(*real) : *real;
        }
        valueDefect(name, "is read as a real and holds another type");
    }
    const auto* array = std::get_if<std::vector<Real>>(&value);
    if (array == nullptr) {
        valueDefect(name, "is read by component or as a squared norm and holds no real array");
    }
    if (read == FactorRead::Component) {
        if (array->size() < scope.components) {
            valueDefect(name, "holds " + std::to_string(array->size()) +
                                  " components where its row reads " +
                                  std::to_string(scope.components));
        }
        return (*array)[scope.component];
    }
    Real sum{0.0};
    for (const Real component : *array) {
        sum = sum + component * component;
    }
    return read == FactorRead::Norm ? std::sqrt(sum) : sum;
}

std::optional<Real> evaluateTerm(const ChannelTerm& term, const ReadScope& scope)
{
    bool absent = false;
    Real value = term.scale;
    const std::size_t leading = term.leading_factors.value_or(term.factors.size());
    const auto multiply = [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const auto x = readReal(term.factors[i].name, term.factors[i].read, scope, term.factors[i].paired);
            absent = absent || !x.has_value();
            value = x.has_value() ? value * *x : value;
        }
    };
    multiply(0u, leading);
    for (const auto& divisor : term.divisors) {
        const auto x = readReal(divisor.name, divisor.read, scope, divisor.paired);
        absent = absent || !x.has_value();
        value = x.has_value() ? value / *x : value;
    }
    multiply(leading, term.factors.size());
    if (absent) {
        return std::nullopt;
    }
    return term.absolute ? std::abs(value) : value;
}

/// Every term in order; std::nullopt when any is absent (each is still read).
std::optional<std::vector<double>> evaluateTerms(std::span<const ChannelTerm> terms,
                                                 const ReadScope& scope)
{
    bool absent = false;
    std::vector<double> values;
    values.reserve(terms.size());
    for (const auto& term : terms) {
        const auto value = evaluateTerm(term, scope);
        absent = absent || !value.has_value();
        values.push_back(value.value_or(0.0));
    }
    if (absent) {
        return std::nullopt;
    }
    return values;
}

/// {present, on}: on when present and not the boolean false, whatever the
/// value's type.
std::pair<bool, bool> conditionOf(const std::string& pattern, const ReadScope& scope)
{
    std::string name;
    const RecordValue& value = lookup(pattern, scope, name);
    if (std::holds_alternative<std::monostate>(value)) {
        return {false, false};
    }
    if (const auto* flag = std::get_if<bool>(&value)) {
        return {true, *flag};
    }
    return {true, true};
}

/// The unsigned integer named @p pattern (a boolean is 0 or 1, a signed
/// integer is converted); std::nullopt for the absent value.
std::optional<std::uint64_t> readCount(const std::string& pattern, const ReadScope& scope)
{
    std::string name;
    const RecordValue& value = lookup(pattern, scope, name);
    if (std::holds_alternative<std::monostate>(value)) {
        return std::nullopt;
    }
    if (const auto* flag = std::get_if<bool>(&value)) {
        return *flag ? 1u : 0u;
    }
    if (const auto* signed_integer = std::get_if<std::int64_t>(&value)) {
        return static_cast<std::uint64_t>(*signed_integer);
    }
    if (const auto* unsigned_integer = std::get_if<std::uint64_t>(&value)) {
        return *unsigned_integer;
    }
    valueDefect(name, "is read as an integer and holds another type");
}

/// Whether the value named @p pattern is present and the boolean true or a
/// number above zero.
bool positiveValue(const std::string& pattern, const ReadScope& scope)
{
    std::string name;
    const RecordValue& value = lookup(pattern, scope, name);
    if (std::holds_alternative<std::monostate>(value)) {
        return false;
    }
    if (const auto* flag = std::get_if<bool>(&value)) {
        return *flag;
    }
    if (const auto* signed_integer = std::get_if<std::int64_t>(&value)) {
        return *signed_integer > 0;
    }
    if (const auto* unsigned_integer = std::get_if<std::uint64_t>(&value)) {
        return *unsigned_integer > 0u;
    }
    if (const auto* real = std::get_if<Real>(&value)) {
        return *real > 0.0;
    }
    valueDefect(name, "is read as a condition and holds no boolean or number");
}

/// Whether @p identity is selected: its when value on, its when_not value not.
bool rowActive(const ChannelIdentity& identity, const ReadScope& scope)
{
    return (identity.when.empty() || positiveValue(identity.when, scope)) &&
           (identity.when_not.empty() || !positiveValue(identity.when_not, scope));
}

/// t = (factor * epsilon) * max(1, scale).
Real boundTolerance(Real factor, Real scale) noexcept
{
    return factor * std::numeric_limits<Real>::epsilon() * std::max(Real{1.0}, scale);
}

/// The expected value of a SumOverInstances row: +0.0, then per name of the
/// list in order the signed sum of the terms at that instance.
std::optional<Real> sumOverInstances(const ChannelIdentity& row, const ReadScope& scope)
{
    if (scope.instance.has_value()) {
        declarationDefect(rowLabel(row), "sums over instances inside an instance");
    }
    const auto* names = scope.values->findNames(row.input);
    if (names == nullptr) {
        valueDefect(row.input, "is not a name list of the table");
    }
    Real sum{0.0};
    bool absent = false;
    for (const auto& name : *names) {
        ReadScope instance_scope = scope;
        instance_scope.instance = name;
        const auto terms = evaluateTerms(row.terms, instance_scope);
        absent = absent || !terms.has_value();
        if (terms.has_value()) {
            sum = sum + sumInOrder(*terms, row.signs);
        }
    }
    if (absent) {
        return std::nullopt;
    }
    return sum;
}

/// Whether @p observed agrees with @p expected under the row's tolerance
/// (Exact, Agree or Summation).
bool comparisonHolds(const ChannelIdentity& row, Real observed, Real expected, const ReadScope& scope)
{
    switch (row.tolerance.kind) {
        case ToleranceKind::Exact:
            return observed == expected;
        case ToleranceKind::Agree:
            return finiteValuesAgree(observed, expected, row.tolerance.factor);
        case ToleranceKind::Summation: {
            const auto observed_terms = readCount(row.tolerance.term_counts[0], scope);
            const auto expected_terms = readCount(row.tolerance.term_counts[1], scope);
            return observed_terms.has_value() && expected_terms.has_value() &&
                   nonnegativeSummationsAgree(observed, *observed_terms, expected, *expected_terms);
        }
        case ToleranceKind::None:
        case ToleranceKind::MomentBound:
        case ToleranceKind::DifferenceIdentity:
            break;
    }
    throw std::logic_error("A channel check row reached a comparison its rule does not take.");
}

bool flagsHold(const ChannelDeclaration& channel, const ReadScope& scope)
{
    std::string name;
    const RecordValue& value = lookup(channel.name, scope, name);
    if (std::holds_alternative<std::monostate>(value)) {
        return channel.presence != ChannelPresence::Always;
    }
    Real single{0.0};
    std::span<const Real> components;
    if (const auto* real = std::get_if<Real>(&value)) {
        components = std::span<const Real>(real, 1u);
    } else if (const auto* signed_integer = std::get_if<std::int64_t>(&value)) {
        single = static_cast<Real>(*signed_integer);
        components = std::span<const Real>(&single, 1u);
    } else if (const auto* unsigned_integer = std::get_if<std::uint64_t>(&value)) {
        single = static_cast<Real>(*unsigned_integer);
        components = std::span<const Real>(&single, 1u);
    } else if (const auto* array = std::get_if<std::vector<Real>>(&value)) {
        components = *array;
    } else {
        valueDefect(name, "holds no real, integer or real array");
    }
    if (components.size() != channel.components) {
        valueDefect(name, "holds " + std::to_string(components.size()) +
                              " components where its channel declares " +
                              std::to_string(channel.components));
    }
    for (const Real component : components) {
        if ((channel.finite && !finite(component)) || (channel.nonnegative && component < 0.0) ||
            (channel.positive && !(component > 0.0))) {
            return false;
        }
    }
    return true;
}

bool rowHolds(const ChannelIdentity& row, const ReadScope& scope)
{
    if (!rowActive(row, scope)) {
        return true;
    }
    const FactorRead observed_read = scope.components > 0u ? FactorRead::Component : FactorRead::Value;
    const Real factor = row.tolerance.factor;
    switch (row.rule) {
        case IdentityRule::LinearCombination: {
            const auto observed = readReal(row.operands.front(), observed_read, scope);
            const auto terms = evaluateTerms(row.terms, scope);
            if (!observed.has_value()) {
                return true;
            }
            if (!terms.has_value()) {
                return false;
            }
            const Real result = sumInOrder(*terms, row.signs);
            if (row.tolerance.scale == ToleranceScale::Rule) {
                return comparisonHolds(row, *observed, result, scope);
            }
            // The residual against the expansion, scaled by its operands.
            std::vector<Real> operands{*observed};
            if (row.tolerance.scale == ToleranceScale::ObservedResultAndTerms) {
                operands.push_back(result);
            }
            operands.insert(operands.end(), terms->begin(), terms->end());
            return finiteResidualWithin(*observed - result, operands, factor);
        }
        case IdentityRule::SumOverInstances: {
            const auto observed = readReal(row.operands.front(), FactorRead::Value, scope);
            const auto expected = sumOverInstances(row, scope);
            if (!observed.has_value()) {
                return true;
            }
            return expected.has_value() && comparisonHolds(row, *observed, *expected, scope);
        }
        case IdentityRule::RangePerMeasure: {
            const auto observed = readReal(row.operands[0], FactorRead::Value, scope);
            const auto measure = readReal(row.operands[1], FactorRead::Value, scope);
            const auto bounds = evaluateTerms(row.terms, scope);
            if (!observed.has_value()) {
                return true;
            }
            if (!measure.has_value() || !bounds.has_value()) {
                return false;
            }
            const Real t = boundTolerance(factor, *measure);
            const Real lower = (*bounds)[0];
            const Real upper = (*bounds)[1];
            const bool below = lower == 0.0 ? *observed < lower * *measure : *observed < lower * *measure - t;
            const bool above = upper == 0.0 ? *observed > upper * *measure : *observed > upper * *measure + t;
            return !(below || above);
        }
        case IdentityRule::UnitVectorPerMeasure: {
            const auto norm = readReal(row.operands[0], FactorRead::Norm, scope);
            const auto measure = readReal(row.operands[1], FactorRead::Value, scope);
            if (!norm.has_value()) {
                return true;
            }
            return measure.has_value() && !(*norm > *measure + boundTolerance(factor, *measure));
        }
        case IdentityRule::SignCensusLabel: {
            const auto observed = readCount(row.operands[0], scope);
            const auto measure = readReal(row.operands[1], FactorRead::Value, scope);
            const auto above = readCount(row.operands[2], scope);
            const auto below = readCount(row.operands[3], scope);
            if (!observed.has_value()) {
                return true;
            }
            return measure.has_value() && above.has_value() && below.has_value() &&
                   *observed == static_cast<std::uint64_t>(interfaces::signCensusOf(*measure, *above, *below));
        }
        case IdentityRule::BoundedDifference: {
            const auto terms = evaluateTerms(row.terms, scope);
            if (!terms.has_value()) {
                return false;
            }
            Real scale{1.0};
            for (std::size_t i = 2; i < terms->size(); ++i) {
                if (scale < (*terms)[i]) {
                    scale = (*terms)[i];
                }
            }
            return !((*terms)[0] - (*terms)[1] < -(factor * std::numeric_limits<Real>::epsilon() * scale));
        }
        case IdentityRule::PresentIffPositive: {
            if (row.terms.empty()) {
                return conditionOf(row.operands[0], scope).first == positiveValue(row.operands[1], scope);
            }
            const auto term = evaluateTerm(row.terms.front(), scope);
            return (term.has_value() && *term > 0.0) == positiveValue(row.operands[0], scope);
        }
        case IdentityRule::IntegerSum: {
            const auto observed = readCount(row.operands[0], scope);
            std::uint64_t sum = 0u;
            bool absent = false;
            for (std::size_t i = 1; i < row.operands.size(); ++i) {
                const auto addend = readCount(row.operands[i], scope);
                absent = absent || !addend.has_value();
                sum += addend.value_or(0u);
            }
            if (!observed.has_value()) {
                return true;
            }
            return !absent && *observed == sum;
        }
        case IdentityRule::MomentBound: {
            const auto terms = evaluateTerms(row.terms, scope);
            return terms.has_value() && momentBoundHolds((*terms)[0], (*terms)[1], factor);
        }
        case IdentityRule::DifferenceIdentity: {
            const auto observed = readReal(row.operands[0], observed_read, scope);
            const auto minuend = readReal(row.operands[1], observed_read, scope);
            const auto subtrahend = readReal(row.operands[2], observed_read, scope);
            if (!observed.has_value()) {
                return true;
            }
            return minuend.has_value() && subtrahend.has_value() &&
                   differenceIdentityHolds(*observed, *minuend, *subtrahend, factor);
        }
        case IdentityRule::PresentIff: {
            const bool observed_present = conditionOf(row.operands.front(), scope).first;
            bool any_on = false;
            for (std::size_t i = 1; i < row.operands.size(); ++i) {
                any_on = conditionOf(row.operands[i], scope).second || any_on;
            }
            return observed_present == any_on;
        }
        case IdentityRule::Supplied:
        case IdentityRule::RootOfMaximum:
            break;
    }
    throw std::logic_error("A channel check row reached the checker with a rule that is not a check.");
}

} // namespace

void deriveChannels(std::span<const ChannelDeclaration> channels,
                    RecordValues& values,
                    std::span<const std::string_view> instances)
{
    for (const auto& channel : channels) {
        requireChannelDeclaration(channel);
    }
    const auto derive = [&](const ChannelDeclaration& channel, std::optional<std::string_view> instance) {
        const ReadScope scope{.values = &values, .instance = instance};
        const std::string name = catalogueEntryName(channel.name, {}, instance);
        if ((values.find(name) != nullptr) != channel.identity.replaces) {
            declarationDefect(name, channel.identity.replaces ? "replaces a value the table does not hold"
                                                              : "is derived, and the table already holds it");
        }
        if (!rowActive(channel.identity, scope)) {
            if (channel.identity.components == 0u) {
                values.set(name, Real{0.0});
            } else {
                values.set(name, std::vector<Real>(channel.identity.components, Real{0.0}));
            }
            return;
        }
        if (channel.identity.rule == IdentityRule::SumOverInstances) {
            const auto sum = sumOverInstances(channel.identity, scope);
            if (sum.has_value()) {
                values.set(name, *sum);
            } else {
                values.setAbsent(name);
            }
            return;
        }
        if (channel.identity.rule == IdentityRule::RootOfMaximum) {
            const auto term = evaluateTerm(channel.identity.terms.front(), scope);
            if (term.has_value()) {
                values.set(name, std::sqrt(std::max(Real{0.0}, *term)));
            } else {
                values.setAbsent(name);
            }
            return;
        }
        const std::size_t components = channel.identity.components;
        if (components == 0u) {
            const auto terms = evaluateTerms(channel.identity.terms, scope);
            if (terms.has_value()) {
                values.set(name, sumInOrder(*terms, channel.identity.signs));
            } else {
                values.setAbsent(name);
            }
            return;
        }
        // Each component k of the channel from the terms at component k.
        std::vector<Real> result(components);
        ReadScope component_scope = scope;
        component_scope.components = components;
        for (std::size_t k = 0; k < components; ++k) {
            component_scope.component = k;
            const auto terms = evaluateTerms(channel.identity.terms, component_scope);
            if (!terms.has_value()) {
                values.setAbsent(name);
                return;
            }
            result[k] = sumInOrder(*terms, channel.identity.signs);
        }
        values.set(name, std::move(result));
    };
    for (const auto& channel : channels) {
        if (!deriveIdentity(channel.identity)) {
            continue;
        }
        if (instances.empty() || !isInstanceChannel(channel)) {
            derive(channel, std::nullopt);
            continue;
        }
        for (const auto instance : instances) {
            derive(channel, instance);
        }
    }
}

std::optional<std::string_view> firstChannelCheckFailure(std::span<const ChannelDeclaration> channels,
                                                         std::span<const ChannelIdentity> checks,
                                                         const RecordValues& values,
                                                         std::string_view failure,
                                                         std::span<const std::string_view> instances)
{
    for (const auto& channel : channels) {
        requireChannelDeclaration(channel);
    }
    for (const auto& row : checks) {
        requireCheckRow(row);
    }
    const auto first_failure =
        [&](std::optional<std::string_view> instance) -> std::optional<std::string_view> {
        ReadScope scope{.values = &values, .instance = instance};
        for (const auto& channel : channels) {
            if (!flagsHold(channel, scope)) {
                return failure;
            }
        }
        // A maximal run of rows with the same component count n > 0 is
        // evaluated component by component; a row of scalars, and a row that
        // runs alone, is a run alone.
        for (std::size_t begin = 0; begin < checks.size();) {
            const std::size_t components = checks[begin].components;
            std::size_t end = begin + 1u;
            while (components > 0u && !checks[begin].separate_run && end < checks.size() &&
                   checks[end].components == components && !checks[end].separate_run) {
                ++end;
            }
            scope.components = components;
            for (std::size_t k = 0; k < std::max<std::size_t>(components, 1u); ++k) {
                scope.component = k;
                for (std::size_t r = begin; r < end; ++r) {
                    if (!rowHolds(checks[r], scope)) {
                        return checks[r].failure.empty() ? failure
                                                         : std::string_view(checks[r].failure);
                    }
                }
            }
            begin = end;
        }
        return std::nullopt;
    };
    if (instances.empty()) {
        return first_failure(std::nullopt);
    }
    for (const auto instance : instances) {
        if (const auto text = first_failure(instance)) {
            return text;
        }
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Readouts: the channels of a reader read from the rows of a source record
// ---------------------------------------------------------------------------

void readChannels(const RecordCatalogue& reader,
                  const RecordCatalogue& source,
                  std::span<const std::vector<std::optional<Real>>> rows,
                  std::span<std::optional<Real>> reader_row)
{
    struct Read {
        std::size_t reader_position;
        std::size_t source_position;
        const ChannelDeclaration* channel;
        std::optional<std::size_t> kept_position;
    };
    // The declarations, before any row is read.
    std::vector<Read> named_reads;
    for (std::size_t i = 0; i < reader.channels.size(); ++i) {
        const auto& channel = reader.channels[i];
        if (!channel.readout.has_value() || channel.readout->record != source.subject) {
            continue;
        }
        const auto& readout = *channel.readout;
        const ChannelDeclaration* named = declarationNamed(source.channels, readout.channel);
        const auto reads = [&] {
            return sentence(reader.subject) + " channel '" + channel.name + "' reads '" + readout.channel + "'";
        };
        if (named == nullptr) {
            throw std::invalid_argument(reads() + ", which '" + source.subject + "' does not declare.");
        }
        if (channel.components != 1u || named->components != 1u) {
            throw std::invalid_argument(reads() + " of '" + source.subject +
                                        "', and one of the two has more than one component.");
        }
        const ChannelDeclaration* kept = nullptr;
        if (!readout.rows_with.empty()) {
            kept = declarationNamed(source.channels, readout.rows_with);
            if (kept == nullptr) {
                throw std::invalid_argument(reads() + " in the rows that hold '" + readout.rows_with + "', which '" +
                                            source.subject + "' does not declare.");
            }
            if (readout.reduction == ChannelReadout::Reduction::Single) {
                throw std::invalid_argument(reads() + " of the one row of '" + source.subject +
                                            "' and names the rows it keeps.");
            }
        }
        const bool sums = readout.reduction == ChannelReadout::Reduction::SumOverRows ||
                          readout.reduction == ChannelReadout::Reduction::SumIfComplete;
        const bool presence_taken =
            readout.reduction == ChannelReadout::Reduction::Single ||
            (readout.reduction == ChannelReadout::Reduction::SumOverRows &&
             named->presence == ChannelPresence::Always) ||
            (readout.reduction == ChannelReadout::Reduction::SumIfComplete &&
             named->presence == ChannelPresence::Optional) ||
            (readout.reduction == ChannelReadout::Reduction::OwnerValue &&
             (named->presence == ChannelPresence::SingleOwner ||
              (kept != nullptr && kept->presence == ChannelPresence::SingleOwner)));
        if (!presence_taken) {
            throw std::invalid_argument(reads() + " of '" + source.subject +
                                        "' by a reduction its presence does not take.");
        }
        if (sums == readout.non_finite.empty()) {
            throw std::invalid_argument(reads() + " of '" + source.subject + "' " +
                                        (sums ? "by a sum without its non-finite text."
                                              : "with a non-finite text, which only a sum takes."));
        }
        named_reads.push_back(Read{i, static_cast<std::size_t>(named - source.channels.data()), &channel,
                                   kept == nullptr ? std::nullopt
                                                   : std::optional<std::size_t>(static_cast<std::size_t>(
                                                         kept - source.channels.data()))});
    }
    if (named_reads.empty()) {
        throw std::invalid_argument(sentence(reader.subject) + " reads no channel of '" + source.subject + "'.");
    }
    if (reader_row.size() != reader.channels.size()) {
        rowSizeDefect(reader.subject, reader_row.size(), reader.channels.size());
    }
    // The row counts each reduction takes, in reader order.
    for (const auto& read : named_reads) {
        const auto& readout = *read.channel->readout;
        switch (readout.reduction) {
            case ChannelReadout::Reduction::Single:
                if (rows.size() != 1u) {
                    throw std::invalid_argument(
                        !readout.failure.empty()
                            ? readout.failure
                            : sentence(reader.subject) + " channel '" + read.channel->name +
                                  "' reads one row of '" + source.subject + "', which has " +
                                  std::to_string(rows.size()) + ".");
                }
                break;
            case ChannelReadout::Reduction::SumOverRows:
            case ChannelReadout::Reduction::OwnerValue:
            case ChannelReadout::Reduction::SumIfComplete:
                break;
        }
    }
    for (const auto& row : rows) {
        if (row.size() != source.channels.size()) {
            rowSizeDefect(source.subject, row.size(), source.channels.size());
        }
    }
    // The rows in record order, and within a row the readouts in reader order.
    struct Reduced {
        Real sum{0.0};
        bool complete{true};
        std::optional<std::size_t> owner{};
    };
    std::vector<Reduced> reduced(named_reads.size());
    for (std::size_t r = 0; r < rows.size(); ++r) {
        for (std::size_t k = 0; k < named_reads.size(); ++k) {
            const auto& read = named_reads[k];
            const auto& readout = *read.channel->readout;
            if (read.kept_position.has_value() && !rows[r][*read.kept_position].has_value()) {
                continue;
            }
            const std::optional<Real>& value = rows[r][read.source_position];
            auto& state = reduced[k];
            switch (readout.reduction) {
                case ChannelReadout::Reduction::Single:
                    break;
                case ChannelReadout::Reduction::SumOverRows:
                    if (!value.has_value()) {
                        throw std::invalid_argument(
                            !readout.failure.empty()
                                ? readout.failure
                                : sentence(reader.subject) + " channel '" + read.channel->name + "' sums '" +
                                      readout.channel + "' over every row of '" + source.subject +
                                      "', and row " + std::to_string(r) + " has none.");
                    }
                    state.sum = state.sum + *value;
                    break;
                case ChannelReadout::Reduction::SumIfComplete:
                    if (!value.has_value()) {
                        state.complete = false;
                    } else {
                        state.sum = state.sum + *value;
                    }
                    break;
                case ChannelReadout::Reduction::OwnerValue:
                    if (value.has_value()) {
                        if (state.owner.has_value()) {
                            throw std::invalid_argument(
                                !readout.failure.empty()
                                    ? readout.failure
                                    : sentence(reader.subject) + " channel '" + read.channel->name + "' reads '" +
                                          readout.channel + "' of the one row of '" + source.subject +
                                          "' that holds it, and rows " + std::to_string(*state.owner) + " and " +
                                          std::to_string(r) + " hold it.");
                        }
                        state.owner = r;
                    }
                    break;
            }
        }
    }
    // The accumulated sums, complete or not.
    for (std::size_t k = 0; k < named_reads.size(); ++k) {
        const auto& readout = *named_reads[k].channel->readout;
        if ((readout.reduction == ChannelReadout::Reduction::SumOverRows ||
             readout.reduction == ChannelReadout::Reduction::SumIfComplete) &&
            !finite(reduced[k].sum)) {
            throw std::overflow_error(readout.non_finite);
        }
    }
    // The results.
    for (std::size_t k = 0; k < named_reads.size(); ++k) {
        const auto& read = named_reads[k];
        std::optional<Real> value;
        switch (read.channel->readout->reduction) {
            case ChannelReadout::Reduction::Single:
                value = rows.front()[read.source_position];
                break;
            case ChannelReadout::Reduction::SumOverRows:
                value = reduced[k].sum;
                break;
            case ChannelReadout::Reduction::SumIfComplete:
                if (reduced[k].complete) {
                    value = reduced[k].sum;
                }
                break;
            case ChannelReadout::Reduction::OwnerValue:
                if (reduced[k].owner.has_value()) {
                    value = rows[*reduced[k].owner][read.source_position];
                }
                break;
        }
        if (read.channel->readout->negate && value.has_value()) {
            value = -*value;
        }
        reader_row[read.reader_position] = value;
    }
}

namespace {

bool entryPresent(const std::optional<Real>& entry) noexcept
{
    return entry.has_value();
}

bool entryPresent(const RecordValue& entry) noexcept
{
    return !std::holds_alternative<std::monostate>(entry);
}

void appendEntryWords(CanonicalWords& words, const ChannelDeclaration& /*channel*/, const std::optional<Real>& entry)
{
    appendCanonicalReal(words, *entry);
}

/// A record value's words: its kind, then its contents; a real array holds
/// the channel's components and every other value one.
void appendEntryWords(CanonicalWords& words, const ChannelDeclaration& channel, const RecordValue& entry)
{
    const auto* array = std::get_if<std::vector<Real>>(&entry);
    const std::size_t components = array != nullptr ? array->size() : 1u;
    if (components != channel.components) {
        valueDefect(channel.name, "holds " + std::to_string(components) + " components where its channel declares " +
                                      std::to_string(channel.components));
    }
    appendCanonicalWord(words, static_cast<std::uint64_t>(entry.index()));
    std::visit(
        [&words](const auto& held) {
            using T = std::decay_t<decltype(held)>;
            if constexpr (std::is_same_v<T, Real>) {
                appendCanonicalReal(words, held);
            } else if constexpr (std::is_same_v<T, std::int64_t>) {
                appendCanonicalSignExtended(words, held);
            } else if constexpr (std::is_same_v<T, std::uint64_t>) {
                appendCanonicalWord(words, held);
            } else if constexpr (std::is_same_v<T, bool>) {
                appendCanonicalBool(words, held);
            } else if constexpr (std::is_same_v<T, std::string>) {
                appendCanonicalString(words, held);
            } else if constexpr (std::is_same_v<T, std::vector<Real>>) {
                appendCanonicalSequence(words, held, [](CanonicalWords& out, Real x) { appendCanonicalReal(out, x); });
            } else if constexpr (std::is_same_v<T, std::vector<std::pair<std::string, Real>>>) {
                appendCanonicalSequence(words, held, [](CanonicalWords& out, const std::pair<std::string, Real>& x) {
                    appendCanonicalString(out, x.first);
                    appendCanonicalReal(out, x.second);
                });
            }
        },
        entry);
}

/// The zero an absent entry of a Fixed row writes.
std::optional<Real> fixedZero(const ChannelDeclaration& /*channel*/, const std::optional<Real>& /*entry*/)
{
    return Real{0.0};
}

RecordValue fixedZero(const ChannelDeclaration& channel, const RecordValue& /*entry*/)
{
    return channel.components == 1u ? RecordValue(Real{0.0}) : RecordValue(std::vector<Real>(channel.components, 0.0));
}

/// The one body of both appendCatalogueRowWords entries: per channel of the
/// row, an Always entry's words; for any other channel a presence word, then
/// the entry's words when present, or the words of a zero (Fixed).
template <class Entry>
void appendRowWordsOf(CanonicalWords& words,
                      const RecordCatalogue& catalogue,
                      std::span<const ChannelDeclaration* const> channels,
                      std::span<const Entry> row)
{
    if (row.size() != channels.size()) {
        rowSizeDefect(catalogue.subject, row.size(), channels.size());
    }
    for (std::size_t j = 0; j < row.size(); ++j) {
        const auto& channel = *channels[j];
        const Entry& entry = row[j];
        const bool present = entryPresent(entry);
        if (channel.presence == ChannelPresence::Always) {
            if (!present) {
                valueDefect(channel.name, "is absent, and its channel is always present");
            }
            appendEntryWords(words, channel, entry);
            continue;
        }
        appendCanonicalBool(words, present);
        if (present) {
            appendEntryWords(words, channel, entry);
        } else if (catalogue.optional_words == OptionalWordForm::Fixed) {
            appendEntryWords(words, channel, fixedZero(channel, entry));
        }
    }
}

} // namespace

void appendCatalogueRowWords(CanonicalWords& words,
                             const RecordCatalogue& catalogue,
                             std::span<const std::optional<Real>> row)
{
    if (row.size() != catalogue.channels.size()) {
        rowSizeDefect(catalogue.subject, row.size(), catalogue.channels.size());
    }
    std::vector<const ChannelDeclaration*> channels;
    channels.reserve(catalogue.channels.size());
    for (const auto& channel : catalogue.channels) {
        if (channel.components != 1u) {
            declarationDefect(channel.name, "is written as one word and declares more than one component");
        }
        channels.push_back(&channel);
    }
    appendRowWordsOf(words, catalogue, std::span<const ChannelDeclaration* const>(channels), row);
}

// ---------------------------------------------------------------------------
// Catalogue rows, coefficient admissibility and ordered checks
// ---------------------------------------------------------------------------

bool isInstanceChannel(const ChannelDeclaration& channel) noexcept
{
    return channel.name.find("{}") != std::string::npos;
}

namespace {

/// The channels of one row form of @p catalogue, in declared order: the
/// instance channels for an instance row, the others for a table row.
std::vector<const ChannelDeclaration*> rowChannels(const RecordCatalogue& catalogue, bool instance_row)
{
    std::vector<const ChannelDeclaration*> selected;
    selected.reserve(catalogue.channels.size());
    for (const auto& channel : catalogue.channels) {
        if (isInstanceChannel(channel) == instance_row) {
            selected.push_back(&channel);
        }
    }
    return selected;
}

} // namespace

std::optional<std::size_t> coefficientSpecIndex(std::span<const params::Spec> specs, std::string_view key) noexcept
{
    for (std::size_t i = 0; i < specs.size(); ++i) {
        if (specs[i].key == key) {
            return i;
        }
    }
    return std::nullopt;
}

std::optional<params::Spec> effectiveSpec(std::span<const params::Spec> specs,
                                          std::span<const ConditionalSpec> conditions,
                                          std::string_view key,
                                          std::uint32_t word)
{
    const auto base = coefficientSpecIndex(specs, key);
    if (!base.has_value()) {
        throw std::invalid_argument("The record catalogue declares no coefficient '" + std::string(key) + "'.");
    }
    for (const auto& condition : conditions) {
        if (condition.key == key && (word & condition.when) == condition.when) {
            return condition.spec;
        }
    }
    return specs[*base];
}

std::optional<std::size_t> firstInadmissibleCoefficient(std::span<const params::Spec> specs,
                                                        std::span<const ConditionalSpec> conditions,
                                                        std::uint32_t word,
                                                        std::span<const std::optional<params::Value>> values,
                                                        int dimension)
{
    if (values.size() != specs.size()) {
        throw std::invalid_argument("A declaration holds " + std::to_string(values.size()) +
                                    " coefficient values for " + std::to_string(specs.size()) + " specs.");
    }
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const auto spec = effectiveSpec(specs, conditions, specs[i].key, word);
        const auto& value = values[i];
        if (!spec.has_value()) {
            if (value.has_value()) {
                return i;
            }
            continue;
        }
        if (!value.has_value()) {
            if (spec->required && !spec->default_value.has_value()) {
                return i;
            }
            continue;
        }
        std::string error;
        if (!params::admits(*spec, *value, dimension, error)) {
            return i;
        }
    }
    return std::nullopt;
}

std::size_t catalogueRowSize(const RecordCatalogue& catalogue, bool instance_row) noexcept
{
    return static_cast<std::size_t>(std::count_if(
        catalogue.channels.begin(), catalogue.channels.end(),
        [&](const ChannelDeclaration& channel) { return isInstanceChannel(channel) == instance_row; }));
}

std::vector<std::size_t> catalogueRowChannels(const RecordCatalogue& catalogue, bool instance_row)
{
    std::vector<std::size_t> positions;
    for (const ChannelDeclaration* channel : rowChannels(catalogue, instance_row)) {
        positions.push_back(static_cast<std::size_t>(channel - catalogue.channels.data()));
    }
    return positions;
}

std::optional<std::size_t> catalogueChannelPosition(const RecordCatalogue& catalogue, std::string_view name) noexcept
{
    const ChannelDeclaration* named = declarationNamed(catalogue.channels, name);
    if (named == nullptr) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(named - catalogue.channels.data());
}

std::string catalogueEntryName(std::string_view name,
                               std::string_view prefix,
                               std::optional<std::string_view> instance,
                               std::optional<std::size_t> component)
{
    std::string entry(prefix);
    entry += instance.has_value() ? RecordValues::instanceText(name, *instance) : std::string(name);
    if (component.has_value()) {
        entry += "." + std::to_string(*component);
    }
    return entry;
}

namespace {

/// The one body of both setRowValues entries: RecordValues::set enters a
/// RecordValue as it is and a std::optional<Real> as its Real or the absent
/// value.
template <class Entry>
void setRowValuesOf(RecordValues& values,
                    const RecordCatalogue& catalogue,
                    std::span<const Entry> row,
                    std::string_view prefix,
                    std::optional<std::string_view> instance)
{
    const auto channels = rowChannels(catalogue, instance.has_value());
    if (row.size() != channels.size()) {
        rowSizeDefect(catalogue.subject, row.size(), channels.size());
    }
    for (std::size_t j = 0; j < channels.size(); ++j) {
        values.set(catalogueEntryName(channels[j]->name, prefix, instance), row[j]);
    }
}

} // namespace

void setRowValues(RecordValues& values,
                  const RecordCatalogue& catalogue,
                  std::span<const RecordValue> row,
                  std::string_view prefix,
                  std::optional<std::string_view> instance)
{
    setRowValuesOf(values, catalogue, row, prefix, instance);
}

void setRowValues(RecordValues& values,
                  const RecordCatalogue& catalogue,
                  std::span<const std::optional<Real>> row,
                  std::string_view prefix,
                  std::optional<std::string_view> instance)
{
    setRowValuesOf(values, catalogue, row, prefix, instance);
}

template <class Entry>
std::vector<Entry> rowFromValues(const RecordCatalogue& catalogue,
                                 const RecordValues& values,
                                 std::string_view prefix,
                                 std::optional<std::string_view> instance)
{
    const auto channels = rowChannels(catalogue, instance.has_value());
    std::vector<Entry> row;
    row.reserve(channels.size());
    for (const auto* channel : channels) {
        const auto name = catalogueEntryName(channel->name, prefix, instance);
        const RecordValue* value = values.find(name);
        if (value == nullptr) {
            valueDefect(name, "is not in the table");
        }
        if constexpr (std::is_same_v<Entry, RecordValue>) {
            row.push_back(*value);
        } else {
            if (std::holds_alternative<std::monostate>(*value)) {
                row.push_back(std::nullopt);
            } else if (const auto* real = std::get_if<Real>(value)) {
                row.push_back(*real);
            } else {
                valueDefect(name, "is read as a real and holds another type");
            }
        }
    }
    return row;
}

template std::vector<RecordValue> rowFromValues<RecordValue>(const RecordCatalogue&,
                                                             const RecordValues&,
                                                             std::string_view,
                                                             std::optional<std::string_view>);
template std::vector<std::optional<Real>> rowFromValues<std::optional<Real>>(const RecordCatalogue&,
                                                                             const RecordValues&,
                                                                             std::string_view,
                                                                             std::optional<std::string_view>);

bool catalogueRowsEqualForReplay(const RecordCatalogue& catalogue,
                                 std::span<const RecordValue> a,
                                 std::span<const RecordValue> b,
                                 bool instance_row)
{
    const auto channels = rowChannels(catalogue, instance_row);
    for (const auto row : {a, b}) {
        if (row.size() != channels.size()) {
            rowSizeDefect(catalogue.subject, row.size(), channels.size());
        }
    }
    for (std::size_t j = 0; j < channels.size(); ++j) {
        const bool excluded = std::find(catalogue.replay_exclusions.begin(), catalogue.replay_exclusions.end(),
                                        channels[j]->name) != catalogue.replay_exclusions.end();
        if (!excluded && !(a[j] == b[j])) {
            return false;
        }
    }
    return true;
}

void appendCatalogueRowWords(CanonicalWords& words,
                             const RecordCatalogue& catalogue,
                             std::span<const RecordValue> row,
                             bool instance_row)
{
    const auto channels = rowChannels(catalogue, instance_row);
    appendRowWordsOf(words, catalogue, std::span<const ChannelDeclaration* const>(channels), row);
}

namespace {

/// The number of check rows the steps of @p catalogue read, refused when it
/// is not the number of its check rows.
void requireStepRows(const RecordCatalogue& catalogue)
{
    std::size_t rows = 0;
    for (const auto& step : catalogue.check_steps) {
        rows += step.rows;
    }
    if (rows != catalogue.checks.size()) {
        throw std::invalid_argument(sentence(catalogue.subject) + " check steps read " + std::to_string(rows) +
                                    " check rows of " + std::to_string(catalogue.checks.size()) + ".");
    }
}

} // namespace

std::vector<std::vector<ChannelDeclaration>> gatherCheckStepFlags(const RecordCatalogue& catalogue)
{
    if (catalogue.check_steps.empty()) {
        throw std::invalid_argument(sentence(catalogue.subject) + " declares no check steps.");
    }
    std::vector<std::vector<ChannelDeclaration>> step_flags;
    step_flags.reserve(catalogue.check_steps.size());
    for (const auto& step : catalogue.check_steps) {
        auto& flags = step_flags.emplace_back();
        flags.reserve(step.flags.size());
        for (const auto& name : step.flags) {
            const ChannelDeclaration* channel = declarationNamed(catalogue.channels, name);
            if (channel == nullptr) {
                throw std::invalid_argument(sentence(catalogue.subject) + " check step flags the undeclared channel '" +
                                            name + "'.");
            }
            if (!step.finite_only) {
                flags.push_back(*channel);
                continue;
            }
            // The finite flag alone: an absent value holds.
            flags.push_back(ChannelDeclaration{.name = channel->name,
                                               .components = channel->components,
                                               .finite = channel->finite,
                                               .presence = ChannelPresence::Optional});
        }
    }
    requireStepRows(catalogue);
    return step_flags;
}

std::optional<std::string_view> firstCatalogueCheckFailure(const RecordCatalogue& catalogue,
                                                           std::span<const std::vector<ChannelDeclaration>> step_flags,
                                                           const RecordValues& values,
                                                           std::optional<std::size_t> step_count)
{
    const auto& steps = catalogue.check_steps;
    if (step_flags.size() != steps.size()) {
        throw std::invalid_argument(sentence(catalogue.subject) + " check flags were gathered for " +
                                    std::to_string(step_flags.size()) + " steps of " + std::to_string(steps.size()) +
                                    ".");
    }
    const std::size_t run = step_count.value_or(steps.size());
    if (run > steps.size()) {
        throw std::invalid_argument(sentence(catalogue.subject) + " checks are run for " + std::to_string(run) +
                                    " steps of " + std::to_string(steps.size()) + ".");
    }
    for (std::size_t s = 0; s < steps.size(); ++s) {
        if (step_flags[s].size() != steps[s].flags.size()) {
            throw std::invalid_argument(sentence(catalogue.subject) + " check step " + std::to_string(s) +
                                        " was gathered with " + std::to_string(step_flags[s].size()) + " flags of " +
                                        std::to_string(steps[s].flags.size()) + ".");
        }
        if (s < run && !steps[s].instances.empty() && values.findNames(steps[s].instances) == nullptr) {
            throw std::invalid_argument(sentence(catalogue.subject) + " check step " + std::to_string(s) +
                                        " reads the name list '" + steps[s].instances +
                                        "', which the table does not hold.");
        }
    }
    requireStepRows(catalogue);
    const std::span<const ChannelIdentity> checks(catalogue.checks);
    std::size_t offset = 0;
    for (std::size_t s = 0; s < run; ++s) {
        const auto& step = steps[s];
        const auto rows = checks.subspan(offset, step.rows);
        offset += step.rows;
        std::vector<std::string_view> instances;
        if (!step.instances.empty()) {
            const auto names = values.names(step.instances);
            if (names.empty()) {
                continue;   // a step over a list without names checks nothing
            }
            instances.assign(names.begin(), names.end());
        }
        if (const auto failure = firstChannelCheckFailure(step_flags[s], rows, values, step.failure, instances)) {
            return failure;
        }
    }
    return std::nullopt;
}

// Evaluate the residual-work channels in declaration order.
std::vector<double> evaluateResidualStepWork(std::span<const ResidualWorkPairing> pairings,
                                             std::span<const std::string> channels,
                                             double dt,
                                             std::string_view subject)
{
    const std::string name(subject);
    if (!finite(dt) || !(dt > 0.0)) {
        throw std::invalid_argument(sentence(name) + " requires a finite positive duration.");
    }
    if (pairings.size() != channels.size()) {
        throw std::invalid_argument(sentence(name) + " requires exactly " +
                                    std::to_string(channels.size()) +
                                    " connected channel rows.");
    }
    std::vector<std::optional<double>> works(channels.size());
    for (const auto& pairing : pairings) {
        const auto& declaration = pairing.declaration;
        const bool produced = pairing.produced();
        if (declaration.source.owner.find_first_not_of(" \t\r\n") == std::string::npos) {
            throw std::invalid_argument(sentence(name) + " requires one named channel owner.");
        }
        if (!finite(pairing.residual_state_pairing)) {
            throw std::invalid_argument(sentence(name) +
                                        " requires a finite residual/state pairing.");
        }
        if (produced && declaration.operator_tag.empty()) {
            throw std::invalid_argument("A produced " + name +
                                        " channel requires an operator tag.");
        }
        if (!produced &&
            (!declaration.operator_tag.empty() || pairing.residual_state_pairing != 0.0)) {
            throw std::invalid_argument(
                "An inapplicable " + name +
                " channel requires an empty operator and exact-zero pairing.");
        }
        const double signed_work = produced ? -dt * pairing.residual_state_pairing : 0.0;
        if (!finite(signed_work)) {
            throw std::overflow_error(sentence(name) + " step work is not finite.");
        }
        const auto declared = std::find(channels.begin(), channels.end(), declaration.channel);
        if (declared == channels.end()) {
            throw std::invalid_argument(sentence(name) + " contains an unknown connected channel '" +
                                        declaration.channel + "'.");
        }
        auto& destination = works[static_cast<std::size_t>(declared - channels.begin())];
        if (destination.has_value()) {
            throw std::invalid_argument(sentence(name) + " contains a duplicate channel '" +
                                        declaration.channel + "'.");
        }
        destination = signed_work;
    }
    std::vector<double> values;
    values.reserve(works.size());
    for (const auto& work : works) {
        if (!work.has_value()) {
            throw std::invalid_argument(sentence(name) + " is missing a connected channel.");
        }
        values.push_back(*work);
    }
    return values;
}

EnergyBalanceAttemptMetadata unstagedAttemptMetadata(const EnergyBalanceCatalogue& catalogue,
                                                     std::uint64_t transaction,
                                                     std::uint64_t attempt,
                                                     const OperatorStageMeasurementMetadata& level,
                                                     const EnergyBalanceEndpoint& before)
{
    const std::uint64_t step = level.prospective_accepted_step;
    const double time_before = level.step_start_time;
    const double dt = level.dt;
    const double time_after = level.step_end_time;
    // The time agreement is reached only with both times finite.
    if (transaction == 0u || step == 0u || attempt == 0u || !finite(time_before) || !finite(dt) ||
        dt <= 0.0 || before.accepted_step == std::numeric_limits<std::uint64_t>::max() ||
        step != before.accepted_step + 1u || !finite(before.accepted_time) ||
        !finiteValuesAgree(before.accepted_time, time_before, 64.0) || before.state_revision == 0u ||
        before.snapshot_set_revision == 0u || before.mesh_topology_set_revision == 0u ||
        before.cut_topology_set_revision == 0u ||
        (before.extension_map_revision.has_value() && *before.extension_map_revision == 0u)) {
        throw std::invalid_argument("An unstaged " + catalogue.subject() +
                                    " attempt requires one complete matching accepted starting endpoint.");
    }
    if (!finite(time_after) || time_after <= time_before ||
        (time_after != time_before + dt && time_after - time_before != dt)) {
        throw std::invalid_argument("An unstaged " + catalogue.subject() +
                                    " attempt requires one finite positive time interval.");
    }
    return EnergyBalanceAttemptMetadata{
        .transaction_id = transaction,
        .step = step,
        .attempt = attempt,
        .time_before = time_before,
        .time_after = time_after,
        .dt = dt,
        .stage_capabilities = level.capabilities,
        .level_record_name = level.scheme_name,
        .algebraic_state_revision_before = before.state_revision,
        .snapshot_set_revision_before = before.snapshot_set_revision,
        .mesh_topology_set_revision_before = before.mesh_topology_set_revision,
        .cut_topology_set_revision_before = before.cut_topology_set_revision,
        .extension_map_revision_before = before.extension_map_revision,
    };
}

EnergyChannelApplicability ExternalWorkCoverage::applicability(std::string_view name) const noexcept
{
    for (const auto& [listed, value] : channels) {
        if (listed == name) {
            return value;
        }
    }
    return EnergyChannelApplicability::Unspecified;
}

bool ExternalWorkCoverage::fact(std::string_view name) const noexcept
{
    for (const auto& [listed, value] : facts) {
        if (listed == name) {
            return value;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// EnergyBalanceCatalogue
// ---------------------------------------------------------------------------

EnergyBalanceCatalogue::EnergyBalanceCatalogue(
    std::string subject,
    std::array<std::vector<ChannelDeclaration>, 4> channels)
{
    const std::string& balance = channels_.subject = std::move(subject);
    if (balance.find_first_not_of(" \t\r\n") == std::string::npos) {
        throw std::invalid_argument("An energy balance catalogue requires a subject.");
    }
    for (const auto kind : kEnergyChannelKinds) {
        const auto& declared = channels[energyChannelKindIndex(kind)];
        for (std::size_t i = 0; i < declared.size(); ++i) {
            const auto& channel = declared[i];
            const auto qualified = std::string(energyChannelKindPrefix(kind)) + "." + channel.name;
            if (channel.name.empty() ||
                channel.name.find_first_of(" \t\r\n") != std::string::npos) {
                throw std::invalid_argument(sentence(balance) +
                                            " channels require nonempty names without spaces.");
            }
            for (std::size_t j = 0; j < i; ++j) {
                if (declared[j].name == channel.name) {
                    throw std::invalid_argument(sentence(balance) + " channel '" + qualified +
                                                "' is declared twice.");
                }
            }
            const auto& identity = channel.identity;
            using Rule = ChannelIdentity::Rule;
            const bool combination = identity.rule == Rule::LinearCombination;
            if (channel.components != 1u || channel.positive || !channel.finite ||
                channel.presence != ChannelPresence::Always ||
                (!combination && (!identity.terms.empty() || !identity.signs.empty())) ||
                identity.tolerance != ChannelTolerance{} || identity.components != 0u ||
                !identity.failure.empty() || !identity.when.empty() || !identity.when_not.empty() ||
                identity.separate_run || identity.replaces || channel.step_mean ||
                channel.functional_read.has_value()) {
                throw std::invalid_argument(sentence(balance) + " channel '" + qualified +
                                            "' declares a member the ledger does not evaluate.");
            }
            if (identity.rule == Rule::Supplied) {
                if (!identity.operands.empty() || !identity.input.empty()) {
                    throw std::invalid_argument(sentence(balance) + " channel '" + qualified +
                                                "' is supplied and declares no identity terms.");
                }
                continue;
            }
            if (kind == EnergyChannelKind::Stored || !combination || identity.input.empty() ||
                identity.input == "dt" || identity.input.starts_with("stored.") ||
                !identity.operands.empty() || identity.terms.empty()) {
                throw std::invalid_argument(sentence(balance) + " channel '" + qualified +
                                            "' declares an incomplete identity.");
            }
            // The signs, the reads and the leading factors, as every derive takes them.
            auto shape = identity;
            shape.input.clear();
            requireVocabularyShape(shape, qualified, false);
        }
    }
    // An identity reads "dt", its input and the staged values of declared
    // stored channels (checked once all are known).
    const auto& stored = channels[energyChannelKindIndex(EnergyChannelKind::Stored)];
    const auto staged = [&stored](const std::string& name) {
        for (const auto* state : {".before", ".physical_endpoint", ".after"}) {
            if (name.ends_with(state)) {
                const auto channel = name.substr(0, name.size() - std::string_view(state).size());
                return channel.starts_with("stored.") && declarationNamed(stored, channel.substr(7)) != nullptr;
            }
        }
        return false;
    };
    for (const auto kind : kEnergyChannelKinds) {
        for (const auto& channel : channels[energyChannelKindIndex(kind)]) {
            for (const auto& term : channel.identity.terms) {
                for (const auto* reads : {&term.factors, &term.divisors}) {
                    for (const auto& read : *reads) {
                        if (read.name != "dt" && read.name != channel.identity.input && !staged(read.name)) {
                            throw std::invalid_argument(
                                sentence(balance) + " channel '" + std::string(energyChannelKindPrefix(kind)) +
                                "." + channel.name + "' reads '" + read.name +
                                "', which is neither its input nor a value the ledger stages.");
                        }
                    }
                }
            }
        }
    }
    // An identity's input binds by name: its readout reads the channel of the
    // input's name.
    for (const auto kind : kEnergyChannelKinds) {
        for (const auto& channel : channels[energyChannelKindIndex(kind)]) {
            const auto& identity = channel.identity;
            if (identity.rule != ChannelIdentity::Rule::Supplied && channel.readout.has_value() &&
                channel.readout->channel != identity.input) {
                throw std::invalid_argument(
                    sentence(balance) + " channel '" + std::string(energyChannelKindPrefix(kind)) + "." +
                    channel.name + "' names the input '" + identity.input + "' but reads the channel '" +
                    channel.readout->channel + "'.");
            }
        }
    }
    // One record catalogue, kind by kind.
    for (const auto kind : kEnergyChannelKinds) {
        auto& declared = channels[energyChannelKindIndex(kind)];
        counts_[energyChannelKindIndex(kind)] = declared.size();
        std::move(declared.begin(), declared.end(), std::back_inserter(channels_.channels));
    }
}

std::span<const ChannelDeclaration> EnergyBalanceCatalogue::channels(
    EnergyChannelKind kind) const noexcept
{
    std::size_t offset = 0;
    for (std::size_t k = 0; k < energyChannelKindIndex(kind); ++k) {
        offset += counts_[k];
    }
    return std::span<const ChannelDeclaration>(channels_.channels)
        .subspan(offset, counts_[energyChannelKindIndex(kind)]);
}

std::size_t EnergyBalanceCatalogue::count(EnergyChannelKind kind) const noexcept
{
    return counts_[energyChannelKindIndex(kind)];
}

std::optional<std::size_t> EnergyBalanceCatalogue::find(EnergyChannelKind kind,
                                                        std::string_view name) const noexcept
{
    const auto declared = channels(kind);
    const ChannelDeclaration* named = declarationNamed(declared, name);
    if (named == nullptr) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(named - declared.data());
}

std::size_t EnergyBalanceCatalogue::position(EnergyChannelKind kind, std::string_view name) const
{
    const auto found = find(kind, name);
    if (!found.has_value()) {
        throw std::out_of_range(sentence(subject()) + " channel '" +
                                std::string(energyChannelKindPrefix(kind)) + "." +
                                std::string(name) + "' is not declared.");
    }
    return *found;
}

std::string EnergyBalanceCatalogue::qualifiedName(EnergyChannelKind kind,
                                                  std::size_t position) const
{
    const auto declared = channels(kind);
    if (position >= declared.size()) {
        throw std::out_of_range(sentence(subject()) + " declares no " +
                                std::string(energyChannelKindPrefix(kind)) + " channel at position " +
                                std::to_string(position) + ".");
    }
    return std::string(energyChannelKindPrefix(kind)) + "." + declared[position].name;
}

// ---------------------------------------------------------------------------
// EnergyBalanceValues
// ---------------------------------------------------------------------------

namespace {

template <typename Values>
auto& valuesOfKind(Values& values, EnergyChannelKind kind)
{
    switch (kind) {
        case EnergyChannelKind::DissipationRate:
            return values.dissipation_rate;
        case EnergyChannelKind::ExternalWork:
            return values.external_work;
        case EnergyChannelKind::NumericalWork:
            return values.numerical_work;
        case EnergyChannelKind::Stored:
            break;
    }
    throw std::invalid_argument(
        "Stored energy channels have values at three endpoints, not one.");
}

// Whether @p values and @p sources hold one value and one source for each
// channel of @p kind that @p catalogue declares; a stored channel holds one
// value at each of its three endpoints.
bool holdsOneValueAndSourcePerChannel(const EnergyBalanceCatalogue& catalogue,
                                      const EnergyBalanceValues& values,
                                      const EnergyBalanceSources& sources,
                                      EnergyChannelKind kind)
{
    const auto count = catalogue.count(kind);
    if (sources[energyChannelKindIndex(kind)].size() != count) {
        return false;
    }
    if (kind == EnergyChannelKind::Stored) {
        return values.stored_before.size() == count &&
               values.stored_physical_endpoint.size() == count &&
               values.stored_after.size() == count;
    }
    return values.values(kind).size() == count;
}

} // namespace

std::vector<double>& EnergyBalanceValues::values(EnergyChannelKind kind)
{
    return valuesOfKind(*this, kind);
}

const std::vector<double>& EnergyBalanceValues::values(EnergyChannelKind kind) const
{
    return valuesOfKind(*this, kind);
}

// ---------------------------------------------------------------------------
// EnergyBalanceCandidateBuilder
// ---------------------------------------------------------------------------

EnergyBalanceCandidateBuilder::EnergyBalanceCandidateBuilder(const EnergyBalanceCatalogue& catalogue)
    : catalogue_(&catalogue),
      values_(unavailableValues(catalogue)),
      inputs_(catalogue.recordCatalogue().channels.size())
{
    for (const auto kind : kEnergyChannelKinds) {
        sources_[energyChannelKindIndex(kind)].resize(catalogue.count(kind));
    }
}

EnergyBalanceCandidateBuilder& EnergyBalanceCandidateBuilder::require(bool holds, std::string label)
{
    if (!holds) {
        missing_.push_back(std::move(label));
    }
    return *this;
}

std::vector<std::string> EnergyBalanceCandidateBuilder::missingRequirements() const
{
    auto labels = missing_;
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    return labels;
}

EnergyBalanceCandidateBuilder& EnergyBalanceCandidateBuilder::read(
    EnergyBalanceRecordState state,
    const RecordCatalogue& source,
    std::span<const std::vector<std::optional<Real>>> rows)
{
    const auto& reader = catalogue_->recordCatalogue();
    std::vector<std::optional<Real>> row(reader.channels.size());
    readChannels(reader, source, rows, row);
    const double unavailable = std::numeric_limits<double>::quiet_NaN();
    std::size_t position = 0;
    for (const auto kind : kEnergyChannelKinds) {
        for (std::size_t i = 0; i < catalogue_->count(kind); ++i, ++position) {
            const auto& channel = reader.channels[position];
            if (!channel.readout.has_value() || channel.readout->record != source.subject) {
                continue;
            }
            const auto& value = row[position];
            if (kind == EnergyChannelKind::Stored) {
                auto& stored = state == EnergyBalanceRecordState::Before ? values_.stored_before
                               : state == EnergyBalanceRecordState::PhysicalEndpoint
                                   ? values_.stored_physical_endpoint
                                   : values_.stored_after;
                stored[i] = value.value_or(unavailable);
            } else if (state == EnergyBalanceRecordState::PhysicalEndpoint) {
                if (channel.identity.rule == ChannelIdentity::Rule::Supplied) {
                    values_.values(kind)[i] = value.value_or(unavailable);
                } else {
                    inputs_[position] = value;
                }
            }
        }
    }
    return *this;
}

EnergyBalanceCandidateBuilder& EnergyBalanceCandidateBuilder::set(EnergyChannelKind kind,
                                                                  std::string_view name,
                                                                  EnergyChannelSource source,
                                                                  std::optional<double> value)
{
    const auto position = catalogue_->position(kind, name);
    if (value.has_value()) {
        const auto& channel = catalogue_->channels(kind)[position];
        if (channel.readout.has_value() || channel.identity.rule != ChannelIdentity::Rule::Supplied) {
            throw std::invalid_argument(sentence(catalogue_->subject()) + " channel '" +
                                        catalogue_->qualifiedName(kind, position) +
                                        "' takes its value from its readout or its identity.");
        }
        if (kind == EnergyChannelKind::Stored) {
            values_.stored_before[position] = *value;
            values_.stored_physical_endpoint[position] = *value;
            values_.stored_after[position] = *value;
        } else {
            values_.values(kind)[position] = *value;
        }
    }
    sources_[energyChannelKindIndex(kind)][position] = std::move(source);
    return *this;
}

EnergyBalanceCandidate EnergyBalanceCandidateBuilder::candidate(EnergyBalanceAttemptMetadata metadata) const
{
    if (!complete()) {
        throw std::logic_error("A " + catalogue_->subject() + " candidate misses a requirement.");
    }
    EnergyBalanceCandidate built{
        .metadata = std::move(metadata),
        .values = values_,
        .sources = sources_,
        .inputs = {},
    };
    const auto& channels = catalogue_->recordCatalogue().channels;
    for (std::size_t position = 0; position < channels.size(); ++position) {
        if (inputs_[position].has_value()) {
            built.inputs.push_back(EnergyBalanceInput{
                .name = channels[position].identity.input,
                .value = *inputs_[position],
            });
        }
    }
    return built;
}

namespace {

/// The metadata of a balance from @p before to @p after: the step and times
/// of the endpoints, the capability row, record name, state time and stage
/// fraction of the issued level and the attempt's evaluation samples (the
/// physical evaluation), and both endpoints' revisions without extension maps.
EnergyBalanceAttemptMetadata endpointBalanceMetadata(const EndpointBalanceFacts& facts,
                                                     const EnergyBalanceEndpoint& before,
                                                     const EnergyBalanceEndpoint& after)
{
    return EnergyBalanceAttemptMetadata{
        .transaction_id = facts.transaction_id,
        .step = after.accepted_step,
        .attempt = facts.attempt,
        .time_before = before.accepted_time,
        .time_after = after.accepted_time,
        .dt = after.dt,
        .stage_capabilities = facts.residual_work_level.capabilities,
        .level_record_name = facts.residual_work_level.scheme_name,
        .physical_evaluation_time = facts.residual_work_level.state_time,
        .physical_evaluation_stage_fraction = facts.residual_work_level.stage_fraction,
        .evaluation_samples = facts.evaluation_samples,
        .algebraic_state_revision_before = before.state_revision,
        .physical_endpoint_algebraic_state_revision = after.state_revision,
        .algebraic_state_revision_after = after.state_revision,
        .snapshot_set_revision_before = before.snapshot_set_revision,
        .physical_endpoint_snapshot_set_revision = after.snapshot_set_revision,
        .snapshot_set_revision_after = after.snapshot_set_revision,
        .mesh_topology_set_revision_before = before.mesh_topology_set_revision,
        .physical_endpoint_mesh_topology_set_revision = after.mesh_topology_set_revision,
        .mesh_topology_set_revision_after = after.mesh_topology_set_revision,
        .cut_topology_set_revision_before = before.cut_topology_set_revision,
        .physical_endpoint_cut_topology_set_revision = after.cut_topology_set_revision,
        .cut_topology_set_revision_after = after.cut_topology_set_revision,
        .extension_map_revision_before = std::nullopt,
        .physical_endpoint_extension_map_revision = std::nullopt,
        .extension_map_revision_after = std::nullopt,
    };
}

} // namespace

std::optional<EnergyBalanceCandidate> EnergyBalanceCandidateBuilder::endpointBalance(
    const EndpointBalanceRequirements& requirements,
    const EndpointBalanceFacts& facts,
    const EnergyBalanceEndpoint& before,
    const EnergyBalanceEndpoint& after,
    std::span<const EndpointRecordRead> reads,
    const RecordCatalogue& residual_work_record,
    std::span<const ResidualWorkDeclaration> residual_declarations,
    const std::optional<ExternalWorkCoverage>& coverage,
    const RecordValues& source_facts)
{
    const auto& subject = catalogue_->subject();
    const auto& labels = requirements.labels;
    // The facts, before any rule.
    const ReadScope fact_scope{.values = &source_facts};
    const auto fact_on = [&](const std::string& name) { return conditionOf(name, fact_scope).second; };
    for (const auto kind : kEnergyChannelKinds) {
        for (const auto& channel : catalogue_->channels(kind)) {
            if (channel.source.has_value() && !channel.source->fact.empty()) {
                (void)fact_on(channel.source->fact);
            }
        }
    }
    const bool aggregation_present = fact_on(requirements.aggregation_fact);

    // The row of record @p record read for the physical endpoint, and the
    // position of its channel @p channel.
    const auto physical_entry = [&](std::string_view record,
                                    std::string_view channel) -> const std::optional<Real>& {
        for (const auto& read : reads) {
            if (read.state != EnergyBalanceRecordState::PhysicalEndpoint || read.record == nullptr ||
                read.record->subject != record) {
                continue;
            }
            const ChannelDeclaration* named = declarationNamed(read.record->channels, channel);
            if (named == nullptr || read.rows.size() != 1u) {
                throw std::invalid_argument(sentence(subject) + " requires channel '" + std::string(channel) +
                                            "' of one row of '" + std::string(record) +
                                            "' read for the physical endpoint.");
            }
            const auto& row = read.rows.front();
            if (row.size() != read.record->channels.size()) {
                rowSizeDefect(read.record->subject, row.size(), read.record->channels.size());
            }
            return row[static_cast<std::size_t>(named - read.record->channels.data())];
        }
        throw std::invalid_argument(sentence(subject) + " reads no row of '" + std::string(record) +
                                    "' for the physical endpoint.");
    };

    // The fixed rules over the two endpoints and the attempt.
    const double expected_time_before = after.accepted_time - after.dt;
    const double time_scale = std::max({1.0,
                                        std::abs(expected_time_before),
                                        std::abs(before.accepted_time),
                                        std::abs(after.accepted_time),
                                        std::abs(after.dt)});
    require(facts.transaction_id != 0u, labels.transaction)
        .require(facts.attempt != 0u, labels.attempt)
        .require(facts.preceding_history_complete, labels.preceding_history)
        .require(after.accepted_step == before.accepted_step + 1u, labels.consecutive_steps)
        .require(std::isfinite(after.dt) && after.dt > 0.0, labels.positive_step)
        .require(std::abs(before.accepted_time - expected_time_before) <=
                     64.0 * std::numeric_limits<double>::epsilon() * time_scale,
                 labels.consecutive_times)
        .require(before.state_revision != 0u && after.state_revision != 0u, labels.nonzero_revisions)
        .require(facts.residual_work_state_revision != 0u, labels.residual_stage)
        .require(after.pre_maintenance_endpoint_state_revision == after.state_revision &&
                     facts.residual_work_state_revision == after.state_revision,
                 labels.common_endpoint)
        .require(before.mesh_topology_set_revision == after.mesh_topology_set_revision &&
                     before.cut_topology_set_revision == after.cut_topology_set_revision,
                 labels.fixed_topology)
        .require(!before.extension_map_revision.has_value() && !after.extension_map_revision.has_value(),
                 labels.extension_map)
        .require(!before.pruning_occurred && !after.pruning_occurred, labels.pruning)
        .require(facts.numerical_maintenance_absent, labels.numerical_maintenance)
        .require(!facts.aggregation_rootless, labels.rootless_aggregation)
        .require(!aggregation_present || facts.aggregation_neutral, labels.aggregation_neutrality);
    // The record channels the physical endpoint holds.
    for (const auto& required : requirements.after_channels) {
        require(physical_entry(required.record, required.channel).has_value(), required.label);
    }
    // The coverage.
    require(coverage.has_value(), labels.coverage_owner);
    if (coverage.has_value()) {
        for (const auto& [name, label] : requirements.inapplicable_coverage) {
            require(coverage->applicability(name) == EnergyChannelApplicability::NotApplicable, label);
        }
        for (const auto& [name, label] : requirements.coverage_facts) {
            require(coverage->fact(name), label);
        }
    }
    // The residual work: one declaration per channel, each channel's work
    // present and finite, and each channel declared.
    require(residual_declarations.size() == residual_work_record.channels.size(), labels.residual_count);
    for (const auto& channel : residual_work_record.channels) {
        const auto& work = physical_entry(residual_work_record.subject, channel.name);
        require(work.has_value() && std::isfinite(*work), channel.name + labels.residual_work_suffix);
    }
    const auto declaration_of = [&](std::string_view channel) {
        return std::find_if(residual_declarations.begin(), residual_declarations.end(),
                            [&](const ResidualWorkDeclaration& declaration) { return declaration.channel == channel; });
    };
    for (const auto& channel : residual_work_record.channels) {
        require(declaration_of(channel.name) != residual_declarations.end(),
                labels.residual_owner_prefix + channel.name);
    }
    if (!complete()) {
        return std::nullopt;
    }

    // The reads, in the given order.
    for (const auto& read : reads) {
        if (read.record == nullptr) {
            throw std::invalid_argument(sentence(subject) + " reads a record it is not given.");
        }
        this->read(read.state, *read.record, read.rows);
    }
    // The sources, and exact zero for each channel without a readout.
    for (const auto kind : kEnergyChannelKinds) {
        const auto declared = catalogue_->channels(kind);
        for (std::size_t i = 0; i < declared.size(); ++i) {
            const auto& channel = declared[i];
            EnergyChannelSource source;
            if (channel.source.has_value()) {
                source = channel.source->fact.empty() || fact_on(channel.source->fact) ? channel.source->source
                                                                                       : channel.source->source_otherwise;
            } else if (channel.readout.has_value() && channel.readout->record == residual_work_record.subject) {
                const auto declaration = declaration_of(channel.readout->channel);
                if (declaration == residual_declarations.end()) {
                    throw std::invalid_argument(sentence(subject) + " channel '" +
                                                catalogue_->qualifiedName(kind, i) +
                                                "' reads a residual-work channel without a declaration.");
                }
                source = EnergyChannelSource{
                    .applicability = declaration->source.applicability == EnergyChannelApplicability::Produced
                                         ? EnergyChannelApplicability::Produced
                                         : EnergyChannelApplicability::NotApplicable,
                    .owner = declaration->source.owner,
                };
            } else if (coverage.has_value() &&
                       std::any_of(requirements.inapplicable_coverage.begin(),
                                   requirements.inapplicable_coverage.end(),
                                   [&](const auto& listed) { return listed.first == channel.name; })) {
                source = EnergyChannelSource{.applicability = EnergyChannelApplicability::NotApplicable,
                                             .owner = coverage->owner + "." + channel.name};
            } else {
                throw std::invalid_argument(sentence(subject) + " channel '" + catalogue_->qualifiedName(kind, i) +
                                            "' has no source.");
            }
            set(kind, channel.name, std::move(source),
                channel.readout.has_value() ? std::nullopt : std::optional<double>(0.0));
        }
    }
    return candidate(endpointBalanceMetadata(facts, before, after));
}

// ---------------------------------------------------------------------------
// The values of one attempt by name
// ---------------------------------------------------------------------------

RecordValues energyBalanceRecordValues(const EnergyBalanceCatalogue& catalogue,
                                       const EnergyBalanceAttempt& attempt)
{
    const auto& metadata = attempt.metadata;
    RecordValues values;
    values.set("transaction_id", metadata.transaction_id)
        .set("step", metadata.step)
        .set("attempt", metadata.attempt)
        .set("time_before", metadata.time_before)
        .set("time_after", metadata.time_after)
        .set("dt", metadata.dt)
        .set("level_record_name", metadata.level_record_name)
        .set("physical_evaluation_time", metadata.physical_evaluation_time)
        .set("physical_evaluation_stage_fraction", metadata.physical_evaluation_stage_fraction)
        .set("algebraic_state_revision_before", metadata.algebraic_state_revision_before)
        .set("physical_endpoint_algebraic_state_revision", metadata.physical_endpoint_algebraic_state_revision)
        .set("algebraic_state_revision_after", metadata.algebraic_state_revision_after)
        .set("snapshot_set_revision_before", metadata.snapshot_set_revision_before)
        .set("physical_endpoint_snapshot_set_revision", metadata.physical_endpoint_snapshot_set_revision)
        .set("snapshot_set_revision_after", metadata.snapshot_set_revision_after)
        .set("mesh_topology_set_revision_before", metadata.mesh_topology_set_revision_before)
        .set("physical_endpoint_mesh_topology_set_revision", metadata.physical_endpoint_mesh_topology_set_revision)
        .set("mesh_topology_set_revision_after", metadata.mesh_topology_set_revision_after)
        .set("cut_topology_set_revision_before", metadata.cut_topology_set_revision_before)
        .set("physical_endpoint_cut_topology_set_revision", metadata.physical_endpoint_cut_topology_set_revision)
        .set("cut_topology_set_revision_after", metadata.cut_topology_set_revision_after)
        .set("extension_map_revision_before", metadata.extension_map_revision_before)
        .set("physical_endpoint_extension_map_revision", metadata.physical_endpoint_extension_map_revision)
        .set("extension_map_revision_after", metadata.extension_map_revision_after)
        .set("rejection_reason", energyBalanceRejectionReasonName(attempt.rejection_reason))
        .set("balance_staged", attempt.balance_staged)
        .set("stored_energy_before", attempt.stored_energy_before)
        .set("stored_energy_physical_endpoint_before_maintenance",
             attempt.stored_energy_physical_endpoint_before_maintenance)
        .set("stored_energy_after", attempt.stored_energy_after)
        .set("physical_stored_energy_change", attempt.physical_stored_energy_change)
        .set("maintenance_stored_energy_change", attempt.maintenance_stored_energy_change)
        .set("stored_energy_change", attempt.stored_energy_change)
        .set("integrated_physical_dissipation", attempt.integrated_physical_dissipation)
        .set("total_external_work", attempt.total_external_work)
        .set("total_numerical_work", attempt.total_numerical_work)
        .set("trial_balance_residual", attempt.trial_balance_residual)
        .set("accepted_stored_energy_change", attempt.accepted_stored_energy_change)
        .set("accepted_physical_stored_energy_change", attempt.accepted_physical_stored_energy_change)
        .set("accepted_maintenance_stored_energy_change", attempt.accepted_maintenance_stored_energy_change)
        .set("accepted_integrated_physical_dissipation", attempt.accepted_integrated_physical_dissipation)
        .set("accepted_external_work", attempt.accepted_external_work)
        .set("accepted_numerical_work", attempt.accepted_numerical_work)
        .set("accepted_balance_residual", attempt.accepted_balance_residual);

    const auto& balance = attempt.values;
    for (const auto kind : kEnergyChannelKinds) {
        const auto channels = catalogue.channels(kind);
        const auto count = channels.size();
        const auto& sources = attempt.sources[energyChannelKindIndex(kind)];
        const bool stored = kind == EnergyChannelKind::Stored;
        if (!holdsOneValueAndSourcePerChannel(catalogue, balance, attempt.sources, kind)) {
            throw std::invalid_argument(sentence(catalogue.subject()) +
                                        " record values require one value and one source for each declared "
                                        "channel of kind '" +
                                        std::string(energyChannelKindPrefix(kind)) + "'.");
        }
        std::vector<std::string> names;
        names.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto qualified = catalogue.qualifiedName(kind, i);
            if (stored) {
                values.set(qualified + ".before", balance.stored_before[i])
                    .set(qualified + ".physical_endpoint", balance.stored_physical_endpoint[i])
                    .set(qualified + ".after", balance.stored_after[i]);
            } else {
                values.set(qualified + (kind == EnergyChannelKind::DissipationRate ? ".rate" : ".work"),
                           balance.values(kind)[i]);
            }
            values.set(qualified + ".applicability", energyChannelApplicabilityName(sources[i].applicability))
                .set(qualified + ".owner", sources[i].owner);
            names.push_back(channels[i].name);
        }
        values.setNames(energyChannelKindPrefix(kind), std::move(names));
    }
    return values;
}

// ---------------------------------------------------------------------------
// EnergyBalanceLedger
// ---------------------------------------------------------------------------

EnergyBalanceLedger::EnergyBalanceLedger(EnergyBalanceCatalogue catalogue)
    : catalogue_(std::move(catalogue))
{
    if (catalogue_.subject().empty()) {
        throw std::invalid_argument("An energy balance ledger requires a declared catalogue.");
    }
}

void EnergyBalanceLedger::beginAttempt(EnergyBalanceAttemptMetadata metadata)
{
    const auto& subject = catalogue_.subject();
    if (active_attempt_.has_value()) {
        throw std::logic_error("A " + subject + " attempt is already active.");
    }
    if (trial_balance_.has_value()) {
        throw std::logic_error("A " + subject + " trial balance remains unpublished.");
    }
    validateAttemptEnvelope(subject, metadata);
    if (metadata.transaction_id <= last_transaction_id_) {
        throw std::invalid_argument(sentence(subject) +
                                    " transaction identifiers must increase.");
    }
    if (last_published_status_.has_value() != last_published_metadata_.has_value()) {
        throw std::logic_error(sentence(subject) +
                               " published-attempt sequencing state is incomplete.");
    }
    if (!last_published_metadata_.has_value()) {
        if (metadata.attempt != 1u) {
            throw std::invalid_argument("The first published " + subject +
                                        " attempt for a step must use attempt one.");
        }
    } else {
        const auto& previous = *last_published_metadata_;
        if (*last_published_status_ == EnergyBalanceAttemptStatus::Accepted) {
            if (previous.step == std::numeric_limits<std::uint64_t>::max() ||
                metadata.step != previous.step + 1u || metadata.attempt != 1u) {
                throw std::invalid_argument(
                    "A " + subject +
                    " attempt after acceptance must start the next step at attempt one.");
            }
        } else if (*last_published_status_ == EnergyBalanceAttemptStatus::Rejected) {
            const bool retry_valid =
                previous.attempt != std::numeric_limits<std::uint64_t>::max() &&
                metadata.step == previous.step && metadata.attempt == previous.attempt + 1u &&
                metadata.time_before == previous.time_before &&
                metadata.algebraic_state_revision_before ==
                    previous.algebraic_state_revision_before &&
                metadata.snapshot_set_revision_before == previous.snapshot_set_revision_before &&
                metadata.mesh_topology_set_revision_before ==
                    previous.mesh_topology_set_revision_before &&
                metadata.cut_topology_set_revision_before ==
                    previous.cut_topology_set_revision_before &&
                metadata.extension_map_revision_before == previous.extension_map_revision_before;
            if (!retry_valid) {
                throw std::invalid_argument(
                    "A rejected " + subject +
                    " attempt must be followed by the next attempt on the same accepted starting endpoint.");
            }
        } else {
            throw std::logic_error("A trial " + subject +
                                   " attempt cannot be a published sequencing predecessor.");
        }
    }
    if (!accepted_attempts_.empty()) {
        const auto& previous = accepted_attempts_.back().metadata;
        const bool endpoint_chain_valid =
            previous.step != std::numeric_limits<std::uint64_t>::max() &&
            metadata.step == previous.step + 1u && metadata.time_before == previous.time_after &&
            metadata.algebraic_state_revision_before == previous.algebraic_state_revision_after &&
            metadata.snapshot_set_revision_before == previous.snapshot_set_revision_after &&
            metadata.mesh_topology_set_revision_before ==
                previous.mesh_topology_set_revision_after &&
            metadata.cut_topology_set_revision_before ==
                previous.cut_topology_set_revision_after &&
            metadata.extension_map_revision_before == previous.extension_map_revision_after;
        if (!endpoint_chain_valid) {
            throw std::invalid_argument(
                "A " + subject +
                " attempt must continue the latest accepted step, time, algebraic state, geometry, topology, and extension endpoint.");
        }
    }

    last_transaction_id_ = metadata.transaction_id;
    active_attempt_ = std::move(metadata);
}

void EnergyBalanceLedger::stageBalance(EnergyBalanceValues values,
                                       EnergyBalanceSources sources,
                                       std::span<const EnergyBalanceInput> inputs)
{
    const auto& subject = catalogue_.subject();
    if (!active_attempt_.has_value()) {
        throw std::logic_error("A " + subject + " balance requires an active attempt.");
    }
    if (trial_balance_.has_value()) {
        throw std::logic_error("A " + subject + " attempt accepts exactly one complete balance.");
    }
    requireStageableBalance(subject, *active_attempt_);

    const auto stored_count = catalogue_.count(EnergyChannelKind::Stored);
    const bool sizes_match =
        std::all_of(kEnergyChannelKinds.begin(), kEnergyChannelKinds.end(), [&](EnergyChannelKind kind) {
            return holdsOneValueAndSourcePerChannel(catalogue_, values, sources, kind);
        });
    if (!sizes_match) {
        throw std::invalid_argument("A " + subject +
                                    " balance requires one value and one source per declared channel.");
    }

    const auto stored_channels = catalogue_.channels(EnergyChannelKind::Stored);
    for (const auto* endpoint :
         {&values.stored_before, &values.stored_physical_endpoint, &values.stored_after}) {
        for (std::size_t i = 0; i < stored_count; ++i) {
            requireChannelValue(subject,
                                (*endpoint)[i],
                                stored_channels[i].nonnegative,
                                catalogue_.qualifiedName(EnergyChannelKind::Stored, i));
        }
    }

    // Declared identities, from the validated stored energies and the inputs:
    // the attempt's duration and the staged stored values by name, each
    // identity's input under its own.
    RecordValues staged;
    staged.set("dt", active_attempt_->dt);
    for (std::size_t i = 0; i < stored_count; ++i) {
        const auto stored = catalogue_.qualifiedName(EnergyChannelKind::Stored, i);
        staged.set(stored + ".before", values.stored_before[i])
            .set(stored + ".physical_endpoint", values.stored_physical_endpoint[i])
            .set(stored + ".after", values.stored_after[i]);
    }
    for (const auto kind : kEnergyChannelKinds) {
        if (kind == EnergyChannelKind::Stored) {
            continue;
        }
        const auto declared = catalogue_.channels(kind);
        auto& slots = values.values(kind);
        for (std::size_t i = 0; i < declared.size(); ++i) {
            const auto& identity = declared[i].identity;
            using Rule = ChannelIdentity::Rule;
            if (identity.rule == Rule::Supplied) {
                continue;
            }
            const auto qualified = catalogue_.qualifiedName(kind, i);
            if (!std::isnan(slots[i])) {
                throw std::invalid_argument(
                    sentence(subject) + " channel '" + qualified +
                    "' is a declared identity; the ledger evaluates it.");
            }
            const auto* input = findInput(inputs, identity.input);
            if (input == nullptr) {
                throw std::invalid_argument(sentence(subject) + " channel '" + qualified +
                                            "' requires the input '" + identity.input + "'.");
            }
            // One signed sum of the terms in order; every value it reads is
            // staged and present.
            staged.set(identity.input, input->value);
            const auto terms = evaluateTerms(identity.terms, ReadScope{.values = &staged});
            slots[i] = sumInOrder(terms.value(), identity.signs);
        }
    }

    for (const auto kind : kEnergyChannelKinds) {
        if (kind == EnergyChannelKind::Stored) {
            continue;
        }
        const auto declared = catalogue_.channels(kind);
        const auto& slots = values.values(kind);
        for (std::size_t i = 0; i < declared.size(); ++i) {
            requireChannelValue(subject,
                                slots[i],
                                kind == EnergyChannelKind::DissipationRate ||
                                    declared[i].nonnegative,
                                catalogue_.qualifiedName(kind, i));
        }
    }
    for (const auto kind : kEnergyChannelKinds) {
        const auto& kind_sources = sources[energyChannelKindIndex(kind)];
        for (std::size_t i = 0; i < kind_sources.size(); ++i) {
            const auto qualified = catalogue_.qualifiedName(kind, i);
            if (kind == EnergyChannelKind::Stored) {
                validateChannelSource(subject, values.stored_before[i], kind_sources[i], qualified);
                validateChannelSource(
                    subject, values.stored_physical_endpoint[i], kind_sources[i], qualified);
                validateChannelSource(subject, values.stored_after[i], kind_sources[i], qualified);
            } else {
                validateChannelSource(subject, values.values(kind)[i], kind_sources[i], qualified);
            }
        }
    }

    const EnergyBalanceAttempt* latest_staged_attempt = nullptr;
    if (!accepted_attempts_.empty()) {
        latest_staged_attempt = &accepted_attempts_.back();
    }
    const auto latest_staged_rejection =
        std::find_if(rejected_attempts_.rbegin(), rejected_attempts_.rend(), [](const auto& attempt) {
            return attempt.balance_staged;
        });
    if (latest_staged_rejection != rejected_attempts_.rend() &&
        (latest_staged_attempt == nullptr ||
         latest_staged_rejection->metadata.transaction_id >
             latest_staged_attempt->metadata.transaction_id)) {
        latest_staged_attempt = &*latest_staged_rejection;
    }
    if (latest_staged_attempt != nullptr && latest_staged_attempt->sources != sources) {
        throw std::invalid_argument(
            sentence(subject) +
            " channel ownership and applicability cannot change within one ledger history.");
    }
    if (last_published_status_ == EnergyBalanceAttemptStatus::Rejected &&
        latest_staged_rejection != rejected_attempts_.rend() &&
        latest_staged_rejection->metadata.step == active_attempt_->step &&
        !sameValues(values.stored_before, latest_staged_rejection->values.stored_before)) {
        throw std::invalid_argument(
            "A retried " + subject +
            " attempt must preserve the latest staged rejected starting energy.");
    }
    if (!accepted_attempts_.empty() &&
        !sameValues(values.stored_before, accepted_attempts_.back().values.stored_after)) {
        throw std::invalid_argument(
            sentence(subject) +
            " stored values before an attempt must match the latest accepted endpoint.");
    }

    const double energy_before = sumInOrder(values.stored_before);
    const double physical_endpoint_energy = sumInOrder(values.stored_physical_endpoint);
    const double energy_after = sumInOrder(values.stored_after);
    const double physical_energy_change = physical_endpoint_energy - energy_before;
    const double maintenance_energy_change = energy_after - physical_endpoint_energy;
    const double energy_change = energy_after - energy_before;
    const double integrated_dissipation =
        active_attempt_->dt * sumInOrder(values.dissipation_rate);
    const double total_external_work = sumInOrder(values.external_work);
    const double total_numerical_work = sumInOrder(values.numerical_work);
    const double residual =
        energy_change + integrated_dissipation - total_external_work - total_numerical_work;
    const std::array<double, 10> totals{energy_before,
                                        physical_endpoint_energy,
                                        energy_after,
                                        physical_energy_change,
                                        maintenance_energy_change,
                                        energy_change,
                                        integrated_dissipation,
                                        total_external_work,
                                        total_numerical_work,
                                        residual};
    if (!std::all_of(totals.begin(), totals.end(), finite)) {
        throw std::invalid_argument("The assembled " + subject + " balance is not finite.");
    }

    trial_balance_ = EnergyBalanceAttempt{
        .status = EnergyBalanceAttemptStatus::Trial,
        .rejection_reason = EnergyBalanceRejectionReason::None,
        .metadata = *active_attempt_,
        .balance_staged = true,
        .values = std::move(values),
        .sources = std::move(sources),
        .stored_energy_before = energy_before,
        .stored_energy_physical_endpoint_before_maintenance = physical_endpoint_energy,
        .stored_energy_after = energy_after,
        .physical_stored_energy_change = physical_energy_change,
        .maintenance_stored_energy_change = maintenance_energy_change,
        .stored_energy_change = energy_change,
        .integrated_physical_dissipation = integrated_dissipation,
        .total_external_work = total_external_work,
        .total_numerical_work = total_numerical_work,
        .trial_balance_residual = residual,
        .accepted_stored_energy_change = 0.0,
        .accepted_physical_stored_energy_change = 0.0,
        .accepted_maintenance_stored_energy_change = 0.0,
        .accepted_integrated_physical_dissipation = 0.0,
        .accepted_external_work = 0.0,
        .accepted_numerical_work = 0.0,
        .accepted_balance_residual = 0.0,
    };
}

void EnergyBalanceLedger::commitAttempt()
{
    const auto& subject = catalogue_.subject();
    if (!active_attempt_.has_value() || !trial_balance_.has_value()) {
        throw std::logic_error("A complete staged " + subject +
                               " balance is required before commit.");
    }
    if (topologyChanged(*active_attempt_)) {
        throw std::logic_error("A fixed-topology " + subject +
                               " balance cannot be accepted across a topology change.");
    }
    reserveForOneMore(accepted_attempts_, subject);

    trial_balance_->status = EnergyBalanceAttemptStatus::Accepted;
    trial_balance_->accepted_stored_energy_change = trial_balance_->stored_energy_change;
    trial_balance_->accepted_physical_stored_energy_change =
        trial_balance_->physical_stored_energy_change;
    trial_balance_->accepted_maintenance_stored_energy_change =
        trial_balance_->maintenance_stored_energy_change;
    trial_balance_->accepted_integrated_physical_dissipation =
        trial_balance_->integrated_physical_dissipation;
    trial_balance_->accepted_external_work = trial_balance_->total_external_work;
    trial_balance_->accepted_numerical_work = trial_balance_->total_numerical_work;
    trial_balance_->accepted_balance_residual = trial_balance_->trial_balance_residual;
    accepted_attempts_.push_back(std::move(*trial_balance_));
    last_published_status_ = EnergyBalanceAttemptStatus::Accepted;
    last_published_metadata_ = std::move(active_attempt_);
    trial_balance_.reset();
    active_attempt_.reset();
}

void EnergyBalanceLedger::rejectAttempt(EnergyBalanceRejectionReason reason)
{
    const auto& subject = catalogue_.subject();
    if (!active_attempt_.has_value() || !trial_balance_.has_value()) {
        throw std::logic_error("A complete staged " + subject +
                               " balance is required before rejection.");
    }
    validateRejectionReason(subject, *active_attempt_, reason);
    reserveForOneMore(rejected_attempts_, subject);

    trial_balance_->status = EnergyBalanceAttemptStatus::Rejected;
    trial_balance_->rejection_reason = reason;
    trial_balance_->accepted_stored_energy_change = 0.0;
    trial_balance_->accepted_physical_stored_energy_change = 0.0;
    trial_balance_->accepted_maintenance_stored_energy_change = 0.0;
    trial_balance_->accepted_integrated_physical_dissipation = 0.0;
    trial_balance_->accepted_external_work = 0.0;
    trial_balance_->accepted_numerical_work = 0.0;
    trial_balance_->accepted_balance_residual = 0.0;
    rejected_attempts_.push_back(std::move(*trial_balance_));
    last_published_status_ = EnergyBalanceAttemptStatus::Rejected;
    last_published_metadata_ = std::move(active_attempt_);
    trial_balance_.reset();
    active_attempt_.reset();
}

void EnergyBalanceLedger::rejectUnstagedAttempt(EnergyBalanceRejectionReason reason)
{
    const auto& subject = catalogue_.subject();
    if (!active_attempt_.has_value()) {
        throw std::logic_error("An unstaged " + subject + " rejection requires an active attempt.");
    }
    if (trial_balance_.has_value()) {
        throw std::logic_error("A staged " + subject +
                               " balance must use the staged rejection path.");
    }
    validateRejectionReason(subject, *active_attempt_, reason);
    reserveForOneMore(rejected_attempts_, subject);

    const double unavailable = std::numeric_limits<double>::quiet_NaN();
    EnergyBalanceSources unspecified;
    for (const auto kind : kEnergyChannelKinds) {
        unspecified[energyChannelKindIndex(kind)].resize(catalogue_.count(kind));
    }
    rejected_attempts_.push_back(EnergyBalanceAttempt{
        .status = EnergyBalanceAttemptStatus::Rejected,
        .rejection_reason = reason,
        .metadata = *active_attempt_,
        .balance_staged = false,
        .values = unavailableValues(catalogue_),
        .sources = std::move(unspecified),
        .stored_energy_before = unavailable,
        .stored_energy_physical_endpoint_before_maintenance = unavailable,
        .stored_energy_after = unavailable,
        .physical_stored_energy_change = unavailable,
        .maintenance_stored_energy_change = unavailable,
        .stored_energy_change = unavailable,
        .integrated_physical_dissipation = unavailable,
        .total_external_work = unavailable,
        .total_numerical_work = unavailable,
        .trial_balance_residual = unavailable,
        .accepted_stored_energy_change = 0.0,
        .accepted_physical_stored_energy_change = 0.0,
        .accepted_maintenance_stored_energy_change = 0.0,
        .accepted_integrated_physical_dissipation = 0.0,
        .accepted_external_work = 0.0,
        .accepted_numerical_work = 0.0,
        .accepted_balance_residual = 0.0,
    });
    last_published_status_ = EnergyBalanceAttemptStatus::Rejected;
    last_published_metadata_ = std::move(active_attempt_);
    active_attempt_.reset();
}

bool EnergyBalanceLedger::attemptActive() const noexcept
{
    return active_attempt_.has_value();
}

const EnergyBalanceAttemptMetadata* EnergyBalanceLedger::activeAttempt() const noexcept
{
    return active_attempt_.has_value() ? &*active_attempt_ : nullptr;
}

const EnergyBalanceAttempt* EnergyBalanceLedger::trialBalance() const noexcept
{
    return trial_balance_.has_value() ? &*trial_balance_ : nullptr;
}

const std::vector<EnergyBalanceAttempt>& EnergyBalanceLedger::acceptedAttempts() const noexcept
{
    return accepted_attempts_;
}

const std::vector<EnergyBalanceAttempt>& EnergyBalanceLedger::rejectedAttempts() const noexcept
{
    return rejected_attempts_;
}

} // namespace systems
} // namespace FE
} // namespace svmp
