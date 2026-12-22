/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/EnergyBalanceStepParticipant.h"

#include "Core/LogRecord.h"
#include "Core/WordDigest.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace level_set {

namespace {

using Reduction = systems::ChannelReadout::Reduction;

const systems::RecordCatalogue& sourceCatalogue(const systems::RecordCatalogue* catalogue)
{
    if (catalogue == nullptr) {
        throw std::logic_error("An energy balance step source names no catalogue.");
    }
    return *catalogue;
}

/// Whether @p channel reads @p source by @p reduction without a row filter.
bool readsWithoutFilter(const systems::ChannelDeclaration& channel,
                        const systems::RecordCatalogue& source,
                        Reduction reduction)
{
    return channel.readout.has_value() && channel.readout->record == source.subject &&
           channel.readout->reduction == reduction && channel.readout->rows_with.empty();
}

} // namespace

systems::EnergyBalanceEndpoint acceptedGroupBalanceEndpoint(std::span<const FunctionalGroupRecord> records,
                                                            const EnergyBalanceStepSources& sources,
                                                            std::vector<std::optional<Real>>& endpoint_row,
                                                            std::vector<std::optional<Real>>& endpoint_work_row)
{
    const auto& texts = sources.texts;
    if (records.empty()) {
        throw std::invalid_argument(texts.empty_group);
    }
    const auto& source = sourceCatalogue(sources.group_source);
    const auto& endpoint_record = sourceCatalogue(sources.endpoint_record);
    const auto& endpoint_work_record = sourceCatalogue(sources.endpoint_work_record);
    const auto& first = records.front();
    systems::EnergyBalanceEndpoint endpoint{
        .accepted_step = first.stamp.step,
        .accepted_time = static_cast<double>(first.stamp.time),
        .dt = static_cast<double>(first.stamp.dt),
        .pre_maintenance_endpoint_state_revision = first.pre_maintenance_state_revision,
        .state_revision = first.state_revision,
        .extension_map_revision = first.extension_map_revision,
    };

    // One source row per record: its named values, the source's derive rows, the row by name.
    std::vector<std::vector<std::optional<Real>>> rows;
    rows.reserve(records.size());
    for (const auto& record : records) {
        if (!record.declaration.catalogue) {
            throw std::logic_error("An accepted group record carries no catalogue.");
        }
        auto named = functionalGroupRecordValues(record, record.declaration, *record.declaration.catalogue);
        systems::deriveChannels(source.channels, named);
        rows.push_back(systems::rowFromValues<std::optional<Real>>(source, named));
    }

    // The provenance of every record, before any channel is read.
    std::vector<std::size_t> summed;
    for (const auto& channel : endpoint_record.channels) {
        if (!readsWithoutFilter(channel, source, Reduction::SumOverRows)) {
            continue;
        }
        const auto named = std::find_if(source.channels.begin(), source.channels.end(),
                                        [&](const auto& declared) { return declared.name == channel.readout->channel; });
        if (named != source.channels.end()) {
            summed.push_back(static_cast<std::size_t>(named - source.channels.begin()));
        }
    }
    for (std::size_t r = 0; r < records.size(); ++r) {
        const auto& record = records[r];
        const bool summed_values_finite = std::all_of(summed.begin(), summed.end(), [&](std::size_t position) {
            return rows[r][position].has_value() && std::isfinite(*rows[r][position]);
        });
        if (record.stamp.step != endpoint.accepted_step ||
            static_cast<double>(record.stamp.time) != endpoint.accepted_time ||
            static_cast<double>(record.stamp.dt) != endpoint.dt ||
            record.pre_maintenance_state_revision != endpoint.pre_maintenance_endpoint_state_revision ||
            record.state_revision != endpoint.state_revision ||
            record.extension_map_revision != endpoint.extension_map_revision ||
            record.geometry_revision.snapshot_revision_key == 0u || record.cut_topology_revision == 0u ||
            !summed_values_finite) {
            throw std::invalid_argument(texts.inconsistent_record);
        }
    }

    // The endpoint rows by their readouts; a sum that is not finite is an inadmissible value.
    endpoint_row.assign(endpoint_record.channels.size(), std::nullopt);
    endpoint_work_row.assign(endpoint_work_record.channels.size(), std::nullopt);
    try {
        systems::readChannels(endpoint_record, source, rows, endpoint_row);
        systems::readChannels(endpoint_work_record, source, rows, endpoint_work_row);
    } catch (const std::overflow_error& error) {
        throw std::invalid_argument(error.what());
    }
    for (std::size_t j = 0; j < endpoint_record.channels.size(); ++j) {
        const auto& channel = endpoint_record.channels[j];
        if (readsWithoutFilter(channel, source, Reduction::OwnerValue) && !endpoint_row[j].has_value()) {
            throw std::invalid_argument(channel.readout->failure);
        }
    }
    RecordValues values;
    systems::setRowValues(values, endpoint_record, endpoint_row);
    if (const auto failure =
            systems::firstChannelCheckFailure(endpoint_record.channels, {}, values, texts.inadmissible_value)) {
        throw std::invalid_argument(std::string(*failure));
    }

    // The revision sets of the group, and its pruning.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> snapshot_set;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> mesh_topology_set;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> cut_topology_set;
    snapshot_set.reserve(records.size());
    mesh_topology_set.reserve(records.size());
    cut_topology_set.reserve(records.size());
    for (const auto& record : records) {
        const auto key = static_cast<std::uint64_t>(record.declaration.interface.interface_marker);
        snapshot_set.emplace_back(key, record.geometry_revision.snapshot_revision_key);
        mesh_topology_set.emplace_back(key, record.geometry_revision.mesh_topology_revision);
        cut_topology_set.emplace_back(key, record.cut_topology_revision);
        endpoint.pruning_occurred = endpoint.pruning_occurred || record.geometry_pruning_occurred;
    }
    endpoint.snapshot_set_revision = revisionSetDigest(snapshot_set);
    endpoint.mesh_topology_set_revision = revisionSetDigest(mesh_topology_set);
    endpoint.cut_topology_set_revision = revisionSetDigest(cut_topology_set);
    return endpoint;
}

} // namespace level_set
} // namespace FE
} // namespace svmp
