/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/Maintenance/MaintenanceSubstageLedger.h"

#include "Core/RankLog.h"
#include "LevelSet/LevelSetMaintenanceSchedule.h"
#include "Systems/SummationRounding.h"
#include "Systems/SystemCollectives.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace svmp {
namespace FE {
namespace level_set {

namespace {

using systems::EnergyBalanceAttemptStatus;
using Status = systems::EnergyBalanceAttemptStatus;
using Stage = LevelSetMaintenanceScheduleStage;
using StepFlags = std::vector<std::vector<systems::ChannelDeclaration>>;

/// The position of channel @p name in @p catalogue
/// (systems::catalogueChannelPosition); a schema defect when it is not
/// declared.
std::size_t channelPosition(const systems::RecordCatalogue& catalogue, const std::string& name)
{
    if (const auto position = systems::catalogueChannelPosition(catalogue, name)) {
        return *position;
    }
    throw std::invalid_argument("The maintenance ledger schema's catalogue '" + catalogue.subject +
                                "' declares no channel '" + name + "'.");
}

/// The account identity's terms: the positions of its owner operands and of
/// its per-interface operands in the interface row, each in term order.
struct AccountTerms {
    std::size_t account{0};
    std::vector<std::size_t> owner{};
    std::vector<std::size_t> per_interface{};
};

AccountTerms accountTerms(const MaintenanceLedgerSchema& schema)
{
    const auto& catalogue = schema.interface_channels;
    AccountTerms terms{.account = channelPosition(catalogue, schema.account_channel)};
    const systems::ChannelIdentity* identity = nullptr;
    for (const auto& row : catalogue.checks) {
        if (row.rule == systems::ChannelIdentity::Rule::LinearCombination && !row.operands.empty() &&
            row.operands.front() == schema.account_channel) {
            identity = &row;
            break;
        }
    }
    if (identity == nullptr || !identity->signs.empty() || !identity->when.empty() || !identity->when_not.empty()) {
        throw std::invalid_argument("The maintenance ledger schema declares no unconditional sum that observes "
                                    "its account channel '" + schema.account_channel + "'.");
    }
    for (const auto& term : identity->terms) {
        if (term.scale != 1.0 || term.factors.size() != 1u || !term.divisors.empty() || term.absolute ||
            term.factors.front().read != systems::ChannelFactor::Read::Value) {
            throw std::invalid_argument("The maintenance ledger schema's account sum declares a term other than "
                                        "one channel value.");
        }
        const auto position = channelPosition(catalogue, term.factors.front().name);
        switch (catalogue.channels[position].presence) {
            case systems::ChannelPresence::SingleOwner:
                terms.owner.push_back(position);
                break;
            case systems::ChannelPresence::Always:
                terms.per_interface.push_back(position);
                break;
            case systems::ChannelPresence::Optional:
                throw std::invalid_argument("The maintenance ledger schema's account sum reads an optional "
                                            "channel.");
        }
    }
    return terms;
}

enum class RevisionKind : std::uint8_t { Snapshot, MeshTopology, CutTopology };

std::uint64_t revisionSet(std::span<const InterfaceChannelValues> values, RevisionKind kind)
{
    std::vector<std::pair<std::uint64_t, std::uint64_t>> pairs;
    pairs.reserve(values.size());
    for (const auto& value : values) {
        std::uint64_t revision = 0u;
        switch (kind) {
            case RevisionKind::Snapshot:
                revision = value.snapshot_revision;
                break;
            case RevisionKind::MeshTopology:
                revision = value.mesh_topology_revision;
                break;
            case RevisionKind::CutTopology:
                revision = value.cut_topology_revision;
                break;
        }
        pairs.emplace_back(static_cast<std::uint64_t>(value.interface_marker), revision);
    }
    return revisionSetDigest(pairs);
}

/// The admissibility of a value list: the provenance of each value, its
/// channels by the schema's ordered checks (one firstCatalogueCheckFailure
/// call per value, in list order), then at most one owner of the account.
void validateInterfaceValues(const MaintenanceLedgerSchema& schema,
                             const StepFlags& step_flags,
                             std::span<const InterfaceChannelValues> values)
{
    const auto account = channelPosition(schema.interface_channels, schema.account_channel);
    int previous_marker = -1;
    std::size_t account_owner_count = 0u;
    for (const auto& value : values) {
        if (value.interface_marker < 0 || value.interface_marker <= previous_marker ||
            value.snapshot_revision == 0u || value.cut_topology_revision == 0u) {
            throw std::invalid_argument(schema.texts.values_invalid);
        }
        RecordValues named;
        systems::setRowValues(named, schema.interface_channels, value.values);
        if (const auto failure = systems::firstCatalogueCheckFailure(schema.interface_channels, step_flags, named)) {
            throw std::invalid_argument(std::string(*failure));
        }
        if (value.values[account].has_value()) {
            ++account_owner_count;
        }
        previous_marker = value.interface_marker;
    }
    if (account_owner_count > 1u) {
        throw std::invalid_argument(schema.texts.several_account_owners);
    }
}

std::optional<Real> accountTotal(const MaintenanceLedgerSchema& schema,
                                 const AccountTerms& terms,
                                 std::span<const InterfaceChannelValues> values)
{
    const InterfaceChannelValues* owner = nullptr;
    Real per_interface = 0.0;
    std::vector<Real> operands;
    for (const auto& value : values) {
        operands.clear();
        for (const auto position : terms.per_interface) {
            operands.push_back(*value.values[position]);
        }
        per_interface = per_interface + systems::sumInOrder(operands);
        if (!value.values[terms.account].has_value()) {
            continue;
        }
        if (owner != nullptr) {
            throw std::invalid_argument(schema.texts.account_owners_multiple);
        }
        owner = &value;
    }
    if (owner == nullptr) {
        return std::nullopt;
    }
    operands.clear();
    for (const auto position : terms.owner) {
        operands.push_back(*owner->values[position]);
    }
    const Real total = systems::sumInOrder(operands) + per_interface;
    if (!std::isfinite(total)) {
        throw std::invalid_argument(schema.texts.account_total_not_finite);
    }
    return total;
}

std::size_t substageIndex(MaintenanceSubstage substage) noexcept
{
    switch (substage) {
        case MaintenanceSubstage::Transport:
            return 0u;
        case MaintenanceSubstage::Limiting:
            return 1u;
        case MaintenanceSubstage::Reinitialization:
            return 2u;
        case MaintenanceSubstage::GeometryReconciliation:
            return 3u;
        case MaintenanceSubstage::GlobalCorrection:
            return 4u;
    }
    return 5u;
}

MaintenanceLedgerAttempt makeAttempt(const MaintenanceLedgerTransaction& transaction,
                                     Status status,
                                     const std::vector<MaintenanceSubstageRow>& rows) noexcept
{
    struct ModeledEnergyAccumulator {
        std::size_t row_count{0u};
        bool complete{true};
        Real change{0.0};
    };
    std::array<ModeledEnergyAccumulator, 5> substage_accumulators{};
    Real numerical_work = 0.0;
    std::optional<Real> modeled_energy_numerical_work = rows.empty() ? std::nullopt : std::optional<Real>{0.0};
    for (const auto& row : rows) {
        numerical_work += row.numerical_work;
        const auto index = substageIndex(row.substage);
        if (index < substage_accumulators.size()) {
            auto& accumulator = substage_accumulators[index];
            ++accumulator.row_count;
            if (!row.modeled_energy_numerical_work.has_value()) {
                accumulator.complete = false;
            } else {
                accumulator.change += *row.modeled_energy_numerical_work;
            }
        }
        if (!row.modeled_energy_numerical_work.has_value()) {
            modeled_energy_numerical_work.reset();
        } else if (modeled_energy_numerical_work.has_value()) {
            *modeled_energy_numerical_work += *row.modeled_energy_numerical_work;
        }
    }
    const auto publish_substage = [status](const ModeledEnergyAccumulator& accumulator) {
        SubstageAccountChange result;
        result.row_count = accumulator.row_count;
        if (accumulator.row_count == 0u || !accumulator.complete) {
            return result;
        }
        result.modeled_energy_change = accumulator.change;
        result.accepted_modeled_energy_change = status == Status::Accepted ? accumulator.change : 0.0;
        return result;
    };
    ModeledEnergyAccumulator numerical_maintenance;
    for (std::size_t index = 1u; index < substage_accumulators.size(); ++index) {
        const auto& accumulator = substage_accumulators[index];
        numerical_maintenance.row_count += accumulator.row_count;
        numerical_maintenance.complete = numerical_maintenance.complete && accumulator.complete;
        numerical_maintenance.change += accumulator.change;
    }
    const SubstageAccountBreakdown breakdown{
        .transport = publish_substage(substage_accumulators[0]),
        .limiting = publish_substage(substage_accumulators[1]),
        .reinitialization = publish_substage(substage_accumulators[2]),
        .geometry_reconciliation = publish_substage(substage_accumulators[3]),
        .global_correction = publish_substage(substage_accumulators[4]),
        .numerical_maintenance_total = publish_substage(numerical_maintenance),
    };
    return MaintenanceLedgerAttempt{
        .transaction_id = transaction.transaction_id,
        .status = status,
        .step = transaction.step,
        .attempt = transaction.attempt,
        .time = transaction.time,
        .dt = transaction.dt,
        .declared_stage = transaction.declared_stage,
        .extension_map_revision = transaction.extension_map_revision,
        .row_count = rows.size(),
        .numerical_work = numerical_work,
        .accepted_numerical_work = status == Status::Accepted ? numerical_work : 0.0,
        .modeled_energy_numerical_work = modeled_energy_numerical_work,
        .accepted_modeled_energy_numerical_work =
            modeled_energy_numerical_work.has_value()
                ? std::optional<Real>{status == Status::Accepted ? *modeled_energy_numerical_work : 0.0}
                : std::nullopt,
        .modeled_energy_breakdown = breakdown,
    };
}

const char* statusName(Status status) noexcept
{
    switch (status) {
        case Status::Trial:
            return "trial";
        case Status::Accepted:
            return "accepted";
        case Status::Rejected:
            return "rejected";
    }
    return "unknown";
}

const char* substageName(MaintenanceSubstage substage) noexcept
{
    switch (substage) {
        case MaintenanceSubstage::Transport:
            return "transport";
        case MaintenanceSubstage::Limiting:
            return "limiting";
        case MaintenanceSubstage::Reinitialization:
            return "reinitialization";
        case MaintenanceSubstage::GeometryReconciliation:
            return "geometry_reconciliation";
        case MaintenanceSubstage::GlobalCorrection:
            return "global_correction";
    }
    return "unknown";
}

const char* stageName(Stage stage) noexcept
{
    switch (stage) {
        case Stage::ProspectiveAcceptedEndpoint:
            return "prospective_accepted_endpoint";
        case Stage::AcceptedEndpointPostStep:
            return "accepted_endpoint_post_step";
        case Stage::SteadyInitialization:
        case Stage::TransientInitialization:
            break;
    }
    return "unknown";
}

bool endpointStage(Stage stage) noexcept
{
    return stage == Stage::ProspectiveAcceptedEndpoint || stage == Stage::AcceptedEndpointPostStep;
}

// The values of the records by member name, which the schema's layouts print.

/// The values of one interface as <side>.<member> (side "before" or "after"):
/// its provenance, then its channels by the interface catalogue's names.
void setInterfaceValues(RecordValues& values,
                        const MaintenanceLedgerSchema& schema,
                        std::string_view side,
                        const InterfaceChannelValues& value)
{
    const std::string prefix = std::string(side) + ".";
    values.set(prefix + "interface_marker", value.interface_marker)
        .set(prefix + "snapshot_revision", value.snapshot_revision)
        .set(prefix + "mesh_topology_revision", value.mesh_topology_revision)
        .set(prefix + "cut_topology_revision", value.cut_topology_revision);
    systems::setRowValues(values, schema.interface_channels, value.values, prefix);
}

/// A row's values, with its status, substage and declared-stage names, and
/// one row of the group "interfaces" per interface (its values before and
/// after the substage).
RecordValues rowRecordValues(const MaintenanceLedgerSchema& schema, const MaintenanceSubstageRow& row)
{
    RecordValues values;
    values.set("transaction_id", row.transaction_id)
        .set("status", statusName(row.status))
        .set("substage", substageName(row.substage))
        .set("step", row.step)
        .set("attempt", row.attempt)
        .set("time", row.time)
        .set("dt", row.dt)
        .set("declared_stage", stageName(row.declared_stage))
        .set("algebraic_state_revision_before", row.algebraic_state_revision_before)
        .set("algebraic_state_revision_after", row.algebraic_state_revision_after)
        .set("snapshot_set_revision_before", row.snapshot_set_revision_before)
        .set("snapshot_set_revision_after", row.snapshot_set_revision_after)
        .set("mesh_topology_set_revision_before", row.mesh_topology_set_revision_before)
        .set("mesh_topology_set_revision_after", row.mesh_topology_set_revision_after)
        .set("cut_topology_set_revision_before", row.cut_topology_set_revision_before)
        .set("cut_topology_set_revision_after", row.cut_topology_set_revision_after)
        .set("extension_map_revision_before", row.extension_map_revision_before)
        .set("extension_map_revision_after", row.extension_map_revision_after)
        .set("numerical_work", row.numerical_work)
        .set("accepted_numerical_work", row.accepted_numerical_work)
        .set("modeled_energy_numerical_work", row.modeled_energy_numerical_work)
        .set("accepted_modeled_energy_numerical_work", row.accepted_modeled_energy_numerical_work);
    for (std::size_t index = 0u; index < row.before.size(); ++index) {
        auto& interface_values = values.addRow("interfaces");
        setInterfaceValues(interface_values, schema, "before", row.before[index]);
        setInterfaceValues(interface_values, schema, "after", row.after[index]);
    }
    return values;
}

/// The substages of a breakdown as <member>.row_count,
/// <member>.modeled_energy_change and <member>.accepted_modeled_energy_change.
void setBreakdown(RecordValues& values, const SubstageAccountBreakdown& breakdown)
{
    const auto set_substage = [&values](std::string_view member, const SubstageAccountChange& substage) {
        const std::string prefix = std::string(member) + ".";
        values.set(prefix + "row_count", substage.row_count)
            .set(prefix + "modeled_energy_change", substage.modeled_energy_change)
            .set(prefix + "accepted_modeled_energy_change", substage.accepted_modeled_energy_change);
    };
    set_substage("transport", breakdown.transport);
    set_substage("limiting", breakdown.limiting);
    set_substage("reinitialization", breakdown.reinitialization);
    set_substage("geometry_reconciliation", breakdown.geometry_reconciliation);
    set_substage("global_correction", breakdown.global_correction);
    set_substage("numerical_maintenance_total", breakdown.numerical_maintenance_total);
}

/// An attempt's values, with its status and declared-stage names and its
/// breakdown.
RecordValues attemptRecordValues(const MaintenanceLedgerAttempt& attempt)
{
    RecordValues values;
    values.set("transaction_id", attempt.transaction_id)
        .set("status", statusName(attempt.status))
        .set("step", attempt.step)
        .set("attempt", attempt.attempt)
        .set("time", attempt.time)
        .set("dt", attempt.dt)
        .set("declared_stage", stageName(attempt.declared_stage))
        .set("extension_map_revision", attempt.extension_map_revision)
        .set("row_count", attempt.row_count)
        .set("numerical_work", attempt.numerical_work)
        .set("accepted_numerical_work", attempt.accepted_numerical_work)
        .set("modeled_energy_numerical_work", attempt.modeled_energy_numerical_work)
        .set("accepted_modeled_energy_numerical_work", attempt.accepted_modeled_energy_numerical_work);
    setBreakdown(values, attempt.modeled_energy_breakdown);
    return values;
}

/// An account endpoint as <member>.<name>.  An absent endpoint enters only
/// its algebraic state revision, as the absent value: the layout prints an
/// endpoint's values only when that revision is present.
void setAccountEndpoint(RecordValues& values,
                        const MaintenanceLedgerSchema& schema,
                        std::string_view member,
                        const std::optional<MaintenanceStepAccount::Endpoint>& endpoint)
{
    const std::string prefix = std::string(member) + ".";
    if (!endpoint.has_value()) {
        values.setAbsent(prefix + "algebraic_state_revision");
        return;
    }
    values.set(prefix + "algebraic_state_revision", endpoint->algebraic_state_revision)
        .set(prefix + "snapshot_set_revision", endpoint->snapshot_set_revision)
        .set(prefix + "mesh_topology_set_revision", endpoint->mesh_topology_set_revision)
        .set(prefix + "cut_topology_set_revision", endpoint->cut_topology_set_revision)
        .set(prefix + "extension_map_revision", endpoint->extension_map_revision);
    systems::setRowValues(values, schema.endpoint, endpoint->values, prefix);
}

void appendInterfaceSide(CanonicalWords& words,
                         const MaintenanceLedgerSchema& schema,
                         const std::vector<InterfaceChannelValues>& side)
{
    appendCanonicalSequence(words, side, [&schema](CanonicalWords& out, const InterfaceChannelValues& value) {
        appendInterfaceChannelWords(out, schema, value);
    });
}

} // namespace

std::optional<Real> interfaceAccountTotal(const MaintenanceLedgerSchema& schema,
                                          std::span<const InterfaceChannelValues> values)
{
    return accountTotal(schema, accountTerms(schema), values);
}

RecordValues maintenanceStepAccountValues(const MaintenanceLedgerSchema& schema, const MaintenanceStepAccount& account)
{
    RecordValues values;
    values.set("step", account.step)
        .set("attempt", account.attempt)
        .set("time", account.time)
        .set("dt", account.dt)
        .set("transaction_count", account.transaction_count)
        .set("row_count", account.row_count)
        .set("physical_transport_endpoint_residual", account.physical_transport_endpoint_residual)
        .set("numerical_maintenance_endpoint_residual", account.numerical_maintenance_endpoint_residual);
    setBreakdown(values, account.modeled_energy_breakdown);
    setAccountEndpoint(values, schema, "maintenance_start", account.maintenance_start);
    setAccountEndpoint(values, schema, "post_transport", account.post_transport);
    setAccountEndpoint(values, schema, "maintenance_end", account.maintenance_end);
    return values;
}

std::optional<MaintenanceStepAccount> accumulateMaintenanceStepAccount(
    const MaintenanceLedgerSchema& schema,
    std::span<const MaintenanceLedgerAttempt> attempts,
    std::span<const MaintenanceSubstageRow> rows)
{
    const auto& texts = schema.texts;
    if (attempts.empty()) {
        if (!rows.empty()) {
            throw std::invalid_argument("Accepted-step maintenance rows require an accepted attempt.");
        }
        return std::nullopt;
    }

    struct Accumulator {
        std::size_t row_count{0u};
        bool complete{true};
        Real change{0.0};
    };
    const auto checked_row_count_sum = [](std::size_t left, std::size_t right) {
        if (right > std::numeric_limits<std::size_t>::max() - left) {
            throw std::overflow_error("Accepted-step maintenance row count overflowed.");
        }
        return left + right;
    };
    const auto validate_substage = [&texts](const SubstageAccountChange& substage) {
        const bool diagnostic_available = substage.modeled_energy_change.has_value();
        const bool accepted_available = substage.accepted_modeled_energy_change.has_value();
        if (substage.row_count == 0u) {
            if (diagnostic_available || accepted_available) {
                throw std::invalid_argument(texts.empty_substage_publishes_account);
            }
            return;
        }
        if (diagnostic_available != accepted_available) {
            throw std::invalid_argument(texts.substage_account_availability_differs);
        }
        if (diagnostic_available &&
            (!std::isfinite(*substage.modeled_energy_change) ||
             !std::isfinite(*substage.accepted_modeled_energy_change) ||
             *substage.modeled_energy_change != *substage.accepted_modeled_energy_change)) {
            throw std::invalid_argument(texts.substage_account_values_differ);
        }
    };
    const auto merge_substage = [&](Accumulator& accumulator, const SubstageAccountChange& substage) {
        validate_substage(substage);
        accumulator.row_count = checked_row_count_sum(accumulator.row_count, substage.row_count);
        if (substage.row_count == 0u) {
            return;
        }
        if (!substage.accepted_modeled_energy_change.has_value()) {
            accumulator.complete = false;
            return;
        }
        accumulator.change += *substage.accepted_modeled_energy_change;
        if (!std::isfinite(accumulator.change)) {
            throw std::overflow_error(texts.substage_account_sum_not_finite);
        }
    };
    const auto publish_substage = [](const Accumulator& accumulator) {
        SubstageAccountChange result;
        result.row_count = accumulator.row_count;
        if (accumulator.row_count != 0u && accumulator.complete) {
            result.modeled_energy_change = accumulator.change;
            result.accepted_modeled_energy_change = accumulator.change;
        }
        return result;
    };
    const auto require_attempt_breakdown = [&](const MaintenanceLedgerAttempt& attempt) {
        const auto& breakdown = attempt.modeled_energy_breakdown;
        validate_substage(breakdown.transport);
        validate_substage(breakdown.limiting);
        validate_substage(breakdown.reinitialization);
        validate_substage(breakdown.geometry_reconciliation);
        validate_substage(breakdown.global_correction);
        validate_substage(breakdown.numerical_maintenance_total);

        std::size_t numerical_row_count = 0u;
        numerical_row_count = checked_row_count_sum(numerical_row_count, breakdown.limiting.row_count);
        numerical_row_count = checked_row_count_sum(numerical_row_count, breakdown.reinitialization.row_count);
        numerical_row_count = checked_row_count_sum(numerical_row_count, breakdown.geometry_reconciliation.row_count);
        numerical_row_count = checked_row_count_sum(numerical_row_count, breakdown.global_correction.row_count);
        if (numerical_row_count != breakdown.numerical_maintenance_total.row_count) {
            throw std::invalid_argument(
                "An accepted-step maintenance attempt has inconsistent numerical-maintenance row coverage.");
        }
        const std::array<const SubstageAccountChange*, 4> numerical_substages{{
            &breakdown.limiting,
            &breakdown.reinitialization,
            &breakdown.geometry_reconciliation,
            &breakdown.global_correction,
        }};
        bool numerical_complete = numerical_row_count != 0u;
        Real numerical_change = 0.0;
        for (const auto* substage : numerical_substages) {
            if (substage->row_count == 0u) {
                continue;
            }
            numerical_complete = numerical_complete && substage->modeled_energy_change.has_value();
            if (substage->modeled_energy_change.has_value()) {
                numerical_change += *substage->modeled_energy_change;
            }
        }
        const bool numerical_total_available =
            breakdown.numerical_maintenance_total.modeled_energy_change.has_value();
        if (numerical_complete != numerical_total_available ||
            (numerical_complete && numerical_change != *breakdown.numerical_maintenance_total.modeled_energy_change)) {
            throw std::invalid_argument(texts.numerical_maintenance_total_differs);
        }

        const auto covered_row_count = checked_row_count_sum(breakdown.transport.row_count, numerical_row_count);
        if (covered_row_count != attempt.row_count) {
            throw std::invalid_argument("An accepted-step maintenance attempt has inconsistent total row coverage.");
        }
        const bool all_rows_complete =
            attempt.row_count != 0u &&
            (breakdown.transport.row_count == 0u || breakdown.transport.modeled_energy_change.has_value()) &&
            (numerical_row_count == 0u || numerical_complete);
        const bool aggregate_available = attempt.modeled_energy_numerical_work.has_value();
        const bool accepted_aggregate_available = attempt.accepted_modeled_energy_numerical_work.has_value();
        if (aggregate_available != accepted_aggregate_available || aggregate_available != all_rows_complete) {
            throw std::invalid_argument(texts.aggregate_account_availability_differs);
        }
        if (aggregate_available) {
            if (!std::isfinite(*attempt.modeled_energy_numerical_work) ||
                !std::isfinite(*attempt.accepted_modeled_energy_numerical_work) ||
                *attempt.accepted_modeled_energy_numerical_work != *attempt.modeled_energy_numerical_work) {
                throw std::invalid_argument(texts.aggregate_account_values_differ);
            }
        }
    };

    const auto& first = attempts.front();
    if (first.status != Status::Accepted || first.transaction_id == 0u || first.step == 0u || first.attempt == 0u ||
        !std::isfinite(first.time) || !std::isfinite(first.dt) || first.dt < 0.0 ||
        (first.extension_map_revision.has_value() && *first.extension_map_revision == 0u)) {
        throw std::invalid_argument(
            "Accepted-step maintenance aggregation requires complete accepted-attempt metadata.");
    }
    MaintenanceStepAccount account{
        .step = first.step,
        .attempt = first.attempt,
        .time = first.time,
        .dt = first.dt,
        .transaction_count = attempts.size(),
    };
    Accumulator transport;
    Accumulator limiting;
    Accumulator reinitialization;
    Accumulator geometry_reconciliation;
    Accumulator global_correction;
    Accumulator numerical_maintenance_total;
    std::uint64_t previous_transaction_id{0u};
    for (const auto& attempt : attempts) {
        if (attempt.status != Status::Accepted || attempt.transaction_id == 0u ||
            attempt.transaction_id <= previous_transaction_id || attempt.step != account.step ||
            attempt.attempt != account.attempt || attempt.time != account.time || attempt.dt != account.dt ||
            (attempt.extension_map_revision.has_value() && *attempt.extension_map_revision == 0u) ||
            !std::isfinite(attempt.numerical_work) || !std::isfinite(attempt.accepted_numerical_work) ||
            attempt.numerical_work != attempt.accepted_numerical_work) {
            throw std::invalid_argument("Accepted-step maintenance attempts must form one metadata-consistent "
                                        "accepted transaction sequence.");
        }
        require_attempt_breakdown(attempt);
        previous_transaction_id = attempt.transaction_id;
        account.row_count = checked_row_count_sum(account.row_count, attempt.row_count);
        const auto& breakdown = attempt.modeled_energy_breakdown;
        merge_substage(transport, breakdown.transport);
        merge_substage(limiting, breakdown.limiting);
        merge_substage(reinitialization, breakdown.reinitialization);
        merge_substage(geometry_reconciliation, breakdown.geometry_reconciliation);
        merge_substage(global_correction, breakdown.global_correction);
        merge_substage(numerical_maintenance_total, breakdown.numerical_maintenance_total);
    }
    account.modeled_energy_breakdown = SubstageAccountBreakdown{
        .transport = publish_substage(transport),
        .limiting = publish_substage(limiting),
        .reinitialization = publish_substage(reinitialization),
        .geometry_reconciliation = publish_substage(geometry_reconciliation),
        .global_correction = publish_substage(global_correction),
        .numerical_maintenance_total = publish_substage(numerical_maintenance_total),
    };
    if (rows.size() != account.row_count) {
        throw std::invalid_argument(
            "Accepted-step maintenance row history does not match the published attempt coverage.");
    }
    if (rows.empty()) {
        bool poststep_stage_seen = false;
        const auto extension_map_revision = attempts.front().extension_map_revision;
        for (const auto& attempt : attempts) {
            const bool prospective = attempt.declared_stage == Stage::ProspectiveAcceptedEndpoint;
            const bool poststep = attempt.declared_stage == Stage::AcceptedEndpointPostStep;
            if ((!prospective && !poststep) || (prospective && poststep_stage_seen) ||
                attempt.extension_map_revision != extension_map_revision) {
                throw std::invalid_argument("Zero-row accepted-step maintenance transactions have invalid stage "
                                            "ordering or inconsistent extension provenance.");
            }
            poststep_stage_seen = poststep_stage_seen || poststep;
        }
        return account;
    }

    // The schema's pieces, read once: the step flags, the account terms and
    // the account channel's position in the endpoint row.
    const auto step_flags = systems::gatherCheckStepFlags(schema.interface_channels);
    const auto terms = accountTerms(schema);
    const auto endpoint_account = channelPosition(schema.endpoint, schema.account_channel);
    const auto make_endpoint = [&](const MaintenanceSubstageRow& row, bool use_after) {
        const auto& values = use_after ? row.after : row.before;
        validateInterfaceValues(schema, step_flags, values);
        MaintenanceStepAccount::Endpoint endpoint{
            .algebraic_state_revision =
                use_after ? row.algebraic_state_revision_after : row.algebraic_state_revision_before,
            .snapshot_set_revision = use_after ? row.snapshot_set_revision_after : row.snapshot_set_revision_before,
            .mesh_topology_set_revision =
                use_after ? row.mesh_topology_set_revision_after : row.mesh_topology_set_revision_before,
            .cut_topology_set_revision =
                use_after ? row.cut_topology_set_revision_after : row.cut_topology_set_revision_before,
            .extension_map_revision = use_after ? row.extension_map_revision_after : row.extension_map_revision_before,
            .values = std::vector<std::optional<Real>>(schema.endpoint.channels.size()),
        };
        std::vector<std::vector<std::optional<Real>>> interface_rows;
        interface_rows.reserve(values.size());
        for (const auto& value : values) {
            interface_rows.push_back(value.values);
        }
        systems::readChannels(schema.endpoint, schema.interface_channels, interface_rows, endpoint.values);
        endpoint.values[endpoint_account] = accountTotal(schema, terms, values);
        return endpoint;
    };
    const MaintenanceSubstageRow* previous_row = nullptr;
    bool nontransport_seen = false;
    bool poststep_stage_seen = false;
    bool expected_extension_initialized = false;
    std::optional<std::uint64_t> expected_extension_revision;
    std::size_t row_index = 0u;
    for (const auto& attempt : attempts) {
        const bool prospective = attempt.declared_stage == Stage::ProspectiveAcceptedEndpoint;
        const bool poststep = attempt.declared_stage == Stage::AcceptedEndpointPostStep;
        if ((!prospective && !poststep) || (prospective && poststep_stage_seen)) {
            throw std::invalid_argument("Accepted-step maintenance transaction stages are invalid or out of order.");
        }
        poststep_stage_seen = poststep_stage_seen || poststep;
        if (expected_extension_initialized && attempt.extension_map_revision != expected_extension_revision) {
            throw std::invalid_argument(
                "Accepted-step maintenance transactions do not form one extension-map revision chain.");
        }
        expected_extension_initialized = true;
        expected_extension_revision = attempt.extension_map_revision;

        std::array<Accumulator, 5> row_substages{};
        for (std::size_t transaction_row = 0u; transaction_row < attempt.row_count; ++transaction_row, ++row_index) {
            const auto& row = rows[row_index];
            const auto index = substageIndex(row.substage);
            if (index >= row_substages.size() || row.before.empty() || row.after.empty() ||
                row.status != Status::Accepted || row.transaction_id != attempt.transaction_id ||
                row.step != account.step || row.attempt != account.attempt || row.time != account.time ||
                row.dt != account.dt || row.declared_stage != attempt.declared_stage ||
                !std::isfinite(row.numerical_work) || !std::isfinite(row.accepted_numerical_work) ||
                row.numerical_work != row.accepted_numerical_work ||
                row.modeled_energy_numerical_work.has_value() !=
                    row.accepted_modeled_energy_numerical_work.has_value() ||
                (row.modeled_energy_numerical_work.has_value() &&
                 (!std::isfinite(*row.modeled_energy_numerical_work) ||
                  !std::isfinite(*row.accepted_modeled_energy_numerical_work) ||
                  *row.modeled_energy_numerical_work != *row.accepted_modeled_energy_numerical_work))) {
                throw std::invalid_argument("Accepted-step maintenance row metadata or accepted work is inconsistent "
                                            "with its transaction.");
            }
            if (transaction_row == 0u && row.extension_map_revision_before != attempt.extension_map_revision) {
                throw std::invalid_argument(
                    "An accepted-step maintenance transaction starts from the wrong extension-map revision.");
            }
            if (previous_row != nullptr &&
                (previous_row->algebraic_state_revision_after != row.algebraic_state_revision_before ||
                 previous_row->snapshot_set_revision_after != row.snapshot_set_revision_before ||
                 previous_row->mesh_topology_set_revision_after != row.mesh_topology_set_revision_before ||
                 previous_row->cut_topology_set_revision_after != row.cut_topology_set_revision_before ||
                 previous_row->extension_map_revision_after != row.extension_map_revision_before ||
                 previous_row->after != row.before)) {
                throw std::invalid_argument("Accepted-step maintenance rows do not form one exact algebraic, "
                                            "functional, geometry, topology, and extension chain.");
            }
            if (previous_row == nullptr) {
                account.maintenance_start = make_endpoint(row, false);
                account.post_transport = account.maintenance_start;
            }
            if (row.substage == MaintenanceSubstage::Transport) {
                if (nontransport_seen) {
                    throw std::invalid_argument(
                        "Accepted-step physical Transport rows must precede every numerical-maintenance row.");
                }
                account.post_transport = make_endpoint(row, true);
            } else {
                nontransport_seen = true;
            }
            auto& row_accumulator = row_substages[index];
            ++row_accumulator.row_count;
            if (!row.accepted_modeled_energy_numerical_work.has_value()) {
                row_accumulator.complete = false;
            } else {
                row_accumulator.change += *row.accepted_modeled_energy_numerical_work;
                if (!std::isfinite(row_accumulator.change)) {
                    throw std::overflow_error("Accepted-step maintenance row energy sum is not finite.");
                }
            }
            expected_extension_revision = row.extension_map_revision_after;
            previous_row = &row;
        }

        Accumulator row_numerical_maintenance;
        for (std::size_t index = 1u; index < row_substages.size(); ++index) {
            const auto& row_substage = row_substages[index];
            row_numerical_maintenance.row_count =
                checked_row_count_sum(row_numerical_maintenance.row_count, row_substage.row_count);
            row_numerical_maintenance.complete = row_numerical_maintenance.complete && row_substage.complete;
            row_numerical_maintenance.change += row_substage.change;
        }
        const SubstageAccountBreakdown row_breakdown{
            .transport = publish_substage(row_substages[0]),
            .limiting = publish_substage(row_substages[1]),
            .reinitialization = publish_substage(row_substages[2]),
            .geometry_reconciliation = publish_substage(row_substages[3]),
            .global_correction = publish_substage(row_substages[4]),
            .numerical_maintenance_total = publish_substage(row_numerical_maintenance),
        };
        if (row_breakdown != attempt.modeled_energy_breakdown) {
            throw std::invalid_argument(
                "Accepted-step maintenance rows do not reproduce their published attempt breakdown.");
        }
    }
    if (row_index != rows.size() || previous_row == nullptr) {
        throw std::logic_error("Accepted-step maintenance row traversal is incomplete.");
    }
    account.maintenance_end = make_endpoint(*previous_row, true);
    const auto endpoint_residual = [&](const MaintenanceStepAccount::Endpoint& before,
                                       const MaintenanceStepAccount::Endpoint& after,
                                       const SubstageAccountChange& work,
                                       bool physical_transport) -> std::optional<Real> {
        if (work.row_count == 0u || !work.accepted_modeled_energy_change.has_value()) {
            return std::nullopt;
        }
        const auto& before_total = before.values[endpoint_account];
        const auto& after_total = after.values[endpoint_account];
        if (!before_total.has_value() || !after_total.has_value()) {
            throw std::invalid_argument(texts.residual_without_endpoints);
        }
        const Real endpoint_change = *after_total - *before_total;
        const Real residual = endpoint_change - *work.accepted_modeled_energy_change;
        if (!systems::finiteValuesAgree(endpoint_change, *work.accepted_modeled_energy_change, 64.0)) {
            throw std::invalid_argument(physical_transport ? texts.transport_residual_too_large
                                                           : texts.numerical_maintenance_residual_too_large);
        }
        return residual;
    };
    account.physical_transport_endpoint_residual = endpoint_residual(
        *account.maintenance_start, *account.post_transport, account.modeled_energy_breakdown.transport, true);
    account.numerical_maintenance_endpoint_residual =
        endpoint_residual(*account.post_transport, *account.maintenance_end,
                          account.modeled_energy_breakdown.numerical_maintenance_total, false);
    return account;
}

MaintenanceSubstageLedger::MaintenanceSubstageLedger(std::shared_ptr<const MaintenanceLedgerSchema> schema)
    : schema_(std::move(schema))
{
    if (!schema_) {
        throw std::invalid_argument("A maintenance substage ledger requires a schema.");
    }
    interface_step_flags = systems::gatherCheckStepFlags(schema_->interface_channels);
    (void)accountTerms(*schema_);
    (void)channelPosition(schema_->interface_channels, schema_->potential_channel);
    (void)channelPosition(schema_->endpoint, schema_->account_channel);
}

void MaintenanceSubstageLedger::beginTransaction(MaintenanceLedgerTransaction transaction)
{
    if (active_transaction_.has_value()) {
        throw std::logic_error("A level-set maintenance work transaction is already active.");
    }
    if (!trial_rows_.empty()) {
        throw std::logic_error("A level-set maintenance work transaction has unpublished trial rows.");
    }
    if (transaction.transaction_id == 0u || transaction.attempt == 0u || !std::isfinite(transaction.time) ||
        !std::isfinite(transaction.dt) || transaction.dt < 0.0 ||
        (transaction.extension_map_revision.has_value() && *transaction.extension_map_revision == 0u) ||
        !endpointStage(transaction.declared_stage)) {
        throw std::invalid_argument("Level-set maintenance work transaction metadata is incomplete.");
    }
    if (transaction.transaction_id <= last_transaction_id_) {
        throw std::invalid_argument("Level-set maintenance work transaction identifiers must increase.");
    }
    // Reserve both possible publication destinations before making the
    // transaction active. Commit and rejection can then publish their outcome
    // without allocating after geometry has been committed or rolled back.
    accepted_attempts_.reserve(accepted_attempts_.size() + 1u);
    rejected_attempts_.reserve(rejected_attempts_.size() + 1u);
    last_transaction_id_ = transaction.transaction_id;
    active_transaction_ = std::move(transaction);
}

void MaintenanceSubstageLedger::stageRow(MaintenanceSubstage substage,
                                         std::uint64_t algebraic_state_revision_before,
                                         std::uint64_t algebraic_state_revision_after,
                                         std::vector<InterfaceChannelValues> before,
                                         std::vector<InterfaceChannelValues> after,
                                         std::optional<std::uint64_t> extension_map_revision_after)
{
    const auto& schema = *schema_;
    if (!active_transaction_.has_value()) {
        throw std::logic_error("Level-set maintenance work rows require an active transaction.");
    }
    if (substageIndex(substage) > 4u) {
        throw std::invalid_argument("Level-set maintenance work rows require a recognized substage.");
    }
    if (algebraic_state_revision_before == 0u || algebraic_state_revision_after == 0u) {
        throw std::invalid_argument("Level-set maintenance work rows require complete algebraic state revisions.");
    }
    if (extension_map_revision_after.has_value() && *extension_map_revision_after == 0u) {
        throw std::invalid_argument(
            "Level-set maintenance work rows require a nonzero extension-map revision when present.");
    }
    const auto by_marker = [](const auto& left, const auto& right) {
        return left.interface_marker < right.interface_marker;
    };
    std::sort(before.begin(), before.end(), by_marker);
    std::sort(after.begin(), after.end(), by_marker);
    validateInterfaceValues(schema, interface_step_flags, before);
    validateInterfaceValues(schema, interface_step_flags, after);
    if (before.size() != after.size()) {
        throw std::invalid_argument("Level-set maintenance work rows require matching functional coverage.");
    }

    const auto potential = channelPosition(schema.interface_channels, schema.potential_channel);
    Real numerical_work = 0.0;
    for (std::size_t index = 0u; index < before.size(); ++index) {
        if (before[index].interface_marker != after[index].interface_marker) {
            throw std::invalid_argument("Level-set maintenance work rows require matching functional markers.");
        }
        for (std::size_t channel = 0u; channel < schema.interface_channels.channels.size(); ++channel) {
            if (schema.interface_channels.channels[channel].presence != systems::ChannelPresence::Always &&
                before[index].values[channel].has_value() != after[index].values[channel].has_value()) {
                throw std::invalid_argument(schema.texts.row_ownership_changed);
            }
        }
        numerical_work += *after[index].values[potential] - *before[index].values[potential];
    }
    if (!std::isfinite(numerical_work)) {
        throw std::invalid_argument("Level-set maintenance numerical work is not finite.");
    }
    const auto terms = accountTerms(schema);
    const auto modeled_energy_before = accountTotal(schema, terms, before);
    const auto modeled_energy_after = accountTotal(schema, terms, after);
    if (modeled_energy_before.has_value() != modeled_energy_after.has_value()) {
        throw std::invalid_argument(schema.texts.row_account_owner_changed);
    }
    std::optional<Real> modeled_energy_numerical_work;
    if (modeled_energy_before.has_value()) {
        modeled_energy_numerical_work = *modeled_energy_after - *modeled_energy_before;
        if (!std::isfinite(*modeled_energy_numerical_work)) {
            throw std::invalid_argument(schema.texts.row_account_change_not_finite);
        }
    }

    const auto& transaction = *active_transaction_;
    const auto extension_map_revision_before =
        trial_rows_.empty() ? transaction.extension_map_revision : trial_rows_.back().extension_map_revision_after;
    if (!trial_rows_.empty()) {
        const auto& previous = trial_rows_.back();
        if (previous.algebraic_state_revision_after != algebraic_state_revision_before || previous.after != before) {
            throw std::invalid_argument("Level-set maintenance work rows must form one continuous algebraic and "
                                        "functional state chain.");
        }
    }
    const auto resolved_extension_map_revision_after =
        extension_map_revision_after.has_value() ? extension_map_revision_after : extension_map_revision_before;

    // Preflight both terminal row destinations while candidate geometry is
    // still rollback-capable. Neither commitTransaction nor rejectTransaction
    // then needs to allocate after the physical outcome is known.
    const auto terminal_row_count = accepted_rows_.size() + trial_rows_.size() + 1u;
    accepted_rows_.reserve(terminal_row_count);
    rejected_rows_.reserve(rejected_rows_.size() + trial_rows_.size() + 1u);
    trial_rows_.reserve(trial_rows_.size() + 1u);
    trial_rows_.push_back(MaintenanceSubstageRow{
        .transaction_id = transaction.transaction_id,
        .status = Status::Trial,
        .substage = substage,
        .step = transaction.step,
        .attempt = transaction.attempt,
        .time = transaction.time,
        .dt = transaction.dt,
        .algebraic_state_revision_before = algebraic_state_revision_before,
        .algebraic_state_revision_after = algebraic_state_revision_after,
        .snapshot_set_revision_before = revisionSet(before, RevisionKind::Snapshot),
        .snapshot_set_revision_after = revisionSet(after, RevisionKind::Snapshot),
        .mesh_topology_set_revision_before = revisionSet(before, RevisionKind::MeshTopology),
        .mesh_topology_set_revision_after = revisionSet(after, RevisionKind::MeshTopology),
        .cut_topology_set_revision_before = revisionSet(before, RevisionKind::CutTopology),
        .cut_topology_set_revision_after = revisionSet(after, RevisionKind::CutTopology),
        .extension_map_revision_before = extension_map_revision_before,
        .extension_map_revision_after = resolved_extension_map_revision_after,
        .declared_stage = transaction.declared_stage,
        .before = std::move(before),
        .after = std::move(after),
        .numerical_work = numerical_work,
        // Trial and rejected rows never contribute to the accepted-state
        // account. This channel is a maintenance term only, not a complete
        // time-discrete balance.
        .accepted_numerical_work = 0.0,
        .modeled_energy_numerical_work = modeled_energy_numerical_work,
        .accepted_modeled_energy_numerical_work =
            modeled_energy_numerical_work.has_value() ? std::optional<Real>{0.0} : std::nullopt,
    });
}

void MaintenanceSubstageLedger::commitTransaction()
{
    if (!active_transaction_.has_value()) {
        throw std::logic_error("No level-set maintenance work transaction is active.");
    }
    if (accepted_attempts_.capacity() < accepted_attempts_.size() + 1u ||
        accepted_rows_.capacity() < accepted_rows_.size() + trial_rows_.size()) {
        throw std::logic_error("Level-set maintenance work commit was not allocation-preflighted.");
    }
    const auto attempt = makeAttempt(*active_transaction_, Status::Accepted, trial_rows_);
    for (auto& row : trial_rows_) {
        row.status = Status::Accepted;
        row.accepted_numerical_work = row.numerical_work;
        row.accepted_modeled_energy_numerical_work = row.modeled_energy_numerical_work;
        accepted_rows_.push_back(std::move(row));
    }
    accepted_attempts_.push_back(attempt);
    trial_rows_.clear();
    active_transaction_.reset();
}

void MaintenanceSubstageLedger::rejectTransaction()
{
    if (!active_transaction_.has_value()) {
        throw std::logic_error("No level-set maintenance work transaction is active.");
    }
    if (rejected_attempts_.capacity() < rejected_attempts_.size() + 1u ||
        rejected_rows_.capacity() < rejected_rows_.size() + trial_rows_.size()) {
        throw std::logic_error("Level-set maintenance work rejection was not allocation-preflighted.");
    }
    const auto attempt = makeAttempt(*active_transaction_, Status::Rejected, trial_rows_);
    for (auto& row : trial_rows_) {
        row.status = Status::Rejected;
        row.accepted_numerical_work = 0.0;
        row.accepted_modeled_energy_numerical_work =
            row.modeled_energy_numerical_work.has_value() ? std::optional<Real>{0.0} : std::nullopt;
        rejected_rows_.push_back(std::move(row));
    }
    rejected_attempts_.push_back(attempt);
    trial_rows_.clear();
    active_transaction_.reset();
}

bool MaintenanceSubstageLedger::transactionActive() const noexcept
{
    return active_transaction_.has_value();
}

const MaintenanceLedgerTransaction* MaintenanceSubstageLedger::activeTransaction() const noexcept
{
    return active_transaction_.has_value() ? &*active_transaction_ : nullptr;
}

const std::vector<MaintenanceSubstageRow>& MaintenanceSubstageLedger::trialRows() const noexcept
{
    return trial_rows_;
}

const std::vector<MaintenanceSubstageRow>& MaintenanceSubstageLedger::acceptedRows() const noexcept
{
    return accepted_rows_;
}

const std::vector<MaintenanceSubstageRow>& MaintenanceSubstageLedger::rejectedRows() const noexcept
{
    return rejected_rows_;
}

const std::vector<MaintenanceLedgerAttempt>& MaintenanceSubstageLedger::acceptedAttempts() const noexcept
{
    return accepted_attempts_;
}

const std::vector<MaintenanceLedgerAttempt>& MaintenanceSubstageLedger::rejectedAttempts() const noexcept
{
    return rejected_attempts_;
}

MaintenanceLedgerMark MaintenanceSubstageLedger::mark() const noexcept
{
    return MaintenanceLedgerMark{
        .accepted_rows = accepted_rows_.size(),
        .rejected_rows = rejected_rows_.size(),
        .accepted_attempts = accepted_attempts_.size(),
        .rejected_attempts = rejected_attempts_.size(),
    };
}

LogRecord maintenanceSubstageRowRecord(const MaintenanceLedgerSchema& schema, const MaintenanceSubstageRow& row)
{
    return renderRecord(schema.row_layout, rowRecordValues(schema, row), true);
}

void logMaintenanceSubstageRows(const MaintenanceLedgerSchema& schema, std::span<const MaintenanceSubstageRow> rows)
{
    for (const auto& row : rows) {
        logRecord(maintenanceSubstageRowRecord(schema, row));
    }
}

void logMaintenanceLedgerAttempts(const MaintenanceLedgerSchema& schema,
                                  std::span<const MaintenanceLedgerAttempt> attempts)
{
    for (const auto& attempt : attempts) {
        logRecord(renderRecord(schema.attempt_layout, attemptRecordValues(attempt), true));
    }
}

void logMaintenanceStepAccount(const MaintenanceLedgerSchema& schema, const MaintenanceStepAccount& account)
{
    logRecord(renderRecord(schema.account_layout, maintenanceStepAccountValues(schema, account), true));
}

std::vector<std::string> residualWorkValueNames(const MaintenanceLedgerSchema& schema)
{
    std::vector<std::string> names;
    names.reserve(schema.residual_work_record.channels.size());
    for (const auto& channel : schema.residual_work_record.channels) {
        names.push_back(channel.name + schema.residual_work_suffix);
    }
    return names;
}

RecordValues maintenanceStepEndpointChannels(const MaintenanceLedgerSchema& schema,
                                             const MaintenanceStepAccount& account,
                                             std::span<const std::pair<std::string, std::optional<Real>>> preceding)
{
    auto values = maintenanceStepAccountValues(schema, account);
    for (const auto& [name, value] : preceding) {
        values.set(name, value);
    }
    auto work_names = residualWorkValueNames(schema);
    for (const auto& name : work_names) {
        values.setAbsent(name);
    }
    values.setNames(schema.residual_work_list, std::move(work_names));
    if (const auto failure = systems::firstChannelCheckFailure(schema.endpoint_inputs, {}, values,
                                                               schema.texts.endpoint_inputs_invalid)) {
        throw std::invalid_argument(std::string(*failure));
    }
    systems::deriveChannels(schema.endpoint_channels, values);
    if (const auto failure = systems::firstChannelCheckFailure(schema.endpoint_channels, {}, values,
                                                               schema.texts.endpoint_channels_invalid)) {
        throw std::overflow_error(std::string(*failure));
    }
    return values;
}

void logMaintenancePublishedSince(const MaintenanceSubstageLedger& ledger,
                                  const MaintenanceLedgerMark& mark,
                                  Status status)
{
    const bool accepted = status == Status::Accepted;
    if (!accepted && status != Status::Rejected) {
        throw std::invalid_argument(
            "Level-set maintenance work publication logs name an accepted or rejected history.");
    }
    const auto& attempts = accepted ? ledger.acceptedAttempts() : ledger.rejectedAttempts();
    const auto& rows = accepted ? ledger.acceptedRows() : ledger.rejectedRows();
    const auto attempt_begin = accepted ? mark.accepted_attempts : mark.rejected_attempts;
    const auto row_begin = accepted ? mark.accepted_rows : mark.rejected_rows;
    if (attempts.size() > attempt_begin) {
        logMaintenanceLedgerAttempts(ledger.schema(),
                                     std::span<const MaintenanceLedgerAttempt>(attempts).subspan(attempt_begin));
    }
    if (rows.size() > row_begin) {
        logMaintenanceSubstageRows(ledger.schema(), std::span<const MaintenanceSubstageRow>(rows).subspan(row_begin));
    }
}

void stageMaintenanceSubstageRow(MaintenanceSubstageLedger& ledger,
                                 const MaintenanceRowSource& source,
                                 std::vector<InterfaceChannelValues>& current,
                                 MaintenanceSubstage substage,
                                 std::span<const Real> before_candidate,
                                 std::span<const Real> after_candidate)
{
    if (!source.functional_values || !source.algebraic_state_revision || !source.extension_map_revision) {
        throw std::invalid_argument("Level-set maintenance work rows require functional, algebraic-revision and "
                                    "extension-revision sources.");
    }
    auto after_values = source.functional_values(after_candidate);
    const auto revision_before = source.algebraic_state_revision(before_candidate);
    const auto revision_after = source.algebraic_state_revision(after_candidate);
    const auto extension_map_revision_after = source.extension_map_revision();
    ledger.stageRow(substage, revision_before, revision_after, current, after_values, extension_map_revision_after);
    current = std::move(after_values);
}

// ---- Canonical words and the collective commit decision ----

void appendInterfaceChannelWords(CanonicalWords& words,
                                 const MaintenanceLedgerSchema& schema,
                                 const InterfaceChannelValues& value)
{
    appendCanonicalSignExtended(words, value.interface_marker);
    appendCanonicalWord(words, value.snapshot_revision);
    appendCanonicalWord(words, value.mesh_topology_revision);
    appendCanonicalWord(words, value.cut_topology_revision);
    systems::appendCatalogueRowWords(words, schema.interface_channels, value.values);
}

void appendMaintenanceTransactionWords(CanonicalWords& words, const MaintenanceLedgerTransaction& transaction)
{
    appendCanonicalWord(words, transaction.transaction_id);
    appendCanonicalWord(words, transaction.step);
    appendCanonicalWord(words, transaction.attempt);
    appendCanonicalReal(words, transaction.time);
    appendCanonicalReal(words, transaction.dt);
    appendCanonicalSignExtended(words, transaction.declared_stage);
    appendCanonicalFixedOptional(words, transaction.extension_map_revision, 0);
}

void appendMaintenanceSubstageRowWords(CanonicalWords& words,
                                       const MaintenanceLedgerSchema& schema,
                                       const MaintenanceSubstageRow& row)
{
    appendCanonicalWord(words, row.transaction_id);
    appendCanonicalSignExtended(words, row.status);
    appendCanonicalSignExtended(words, row.substage);
    appendCanonicalWord(words, row.step);
    appendCanonicalWord(words, row.attempt);
    appendCanonicalReal(words, row.time);
    appendCanonicalReal(words, row.dt);
    appendCanonicalWord(words, row.algebraic_state_revision_before);
    appendCanonicalWord(words, row.algebraic_state_revision_after);
    appendCanonicalWord(words, row.snapshot_set_revision_before);
    appendCanonicalWord(words, row.snapshot_set_revision_after);
    appendCanonicalWord(words, row.mesh_topology_set_revision_before);
    appendCanonicalWord(words, row.mesh_topology_set_revision_after);
    appendCanonicalWord(words, row.cut_topology_set_revision_before);
    appendCanonicalWord(words, row.cut_topology_set_revision_after);
    appendCanonicalFixedOptional(words, row.extension_map_revision_before, 0);
    appendCanonicalFixedOptional(words, row.extension_map_revision_after, 0);
    appendCanonicalSignExtended(words, row.declared_stage);
    appendInterfaceSide(words, schema, row.before);
    appendInterfaceSide(words, schema, row.after);
    appendCanonicalReal(words, row.numerical_work);
    appendCanonicalReal(words, row.accepted_numerical_work);
    appendCanonicalFixedOptional(words, row.modeled_energy_numerical_work, 0.0);
    appendCanonicalFixedOptional(words, row.accepted_modeled_energy_numerical_work, 0.0);
}

CanonicalWords activeMaintenanceTransactionWords(const MaintenanceSubstageLedger& ledger,
                                                 std::span<const std::uint64_t> commit_state_words)
{
    CanonicalWords words;
    words.reserve(32u + 80u * ledger.trialRows().size() + commit_state_words.size());
    appendCanonicalWord(words, 1u);
    appendCanonicalOptional(words, ledger.activeTransaction(), appendMaintenanceTransactionWords);
    appendCanonicalSequence(words, ledger.trialRows(),
                            [&ledger](CanonicalWords& out, const MaintenanceSubstageRow& row) {
                                appendMaintenanceSubstageRowWords(out, ledger.schema(), row);
                            });
    appendCanonicalSequence(words, commit_state_words, appendCanonicalWord);
    return words;
}

LevelSetMaintenanceTransactionDecision collectiveLevelSetMaintenanceTransactionDecision(
    const MaintenanceSubstageLedger& ledger,
    bool local_invariants_satisfied,
    const systems::CollectiveCommunicator& comm,
    std::span<const std::uint64_t> local_commit_state_words)
{
    const bool local_transaction_active = ledger.activeTransaction() != nullptr;
    if (!comm.isParallel()) {
        return local_transaction_active && local_invariants_satisfied ? LevelSetMaintenanceTransactionDecision::Commit
                                                                      : LevelSetMaintenanceTransactionDecision::Reject;
    }

    std::vector<std::uint64_t> words;
    std::string context;
    bool local_canonical_prepared = true;
    try {
        words = activeMaintenanceTransactionWords(ledger, local_commit_state_words);
        context = "transaction_decision commit_state_offset=" +
                  std::to_string(words.size() - local_commit_state_words.size()) +
                  " commit_state_words=" + std::to_string(local_commit_state_words.size());
    } catch (...) {
        local_canonical_prepared = false;
    }

    // Prepare every variable-size canonical payload before the first
    // collective.  Allocating it after ranks have entered the flag reduction
    // can strand peers in the subsequent word comparison if one rank throws.
    const bool local_ready = local_transaction_active && local_invariants_satisfied && local_canonical_prepared;
    if (systems::collectiveAnyTrue(!local_ready, comm)) {
        if (!local_ready) {
            try {
                // Every rejecting rank prints it (the logger names the rank); a
                // warning, so stderr as before.
                logRecord(LogRecord("LevelSetMaintenanceTransactionConsensus", "transaction rejected locally",
                                    LogLevel::WARNING)
                              .diagnostic("maintenance_consensus_local_rejection")
                              .boolean("transaction_active", local_transaction_active)
                              .boolean("invariants_satisfied", local_invariants_satisfied)
                              .boolean("canonical_prepared", local_canonical_prepared));
            } catch (...) {
            }
        }
        return LevelSetMaintenanceTransactionDecision::Reject;
    }
    const bool identical = collectiveLevelSetMaintenanceCanonicalWordsAgree(words, comm, context);
    return identical ? LevelSetMaintenanceTransactionDecision::Commit : LevelSetMaintenanceTransactionDecision::Reject;
}

} // namespace level_set
} // namespace FE
} // namespace svmp
