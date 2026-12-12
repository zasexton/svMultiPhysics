/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/AcceptedStageRecords.h"

#include "Core/WordDigest.h"

namespace svmp {
namespace FE {
namespace systems {

std::size_t latestAcceptedGroupBegin(
    std::size_t history_size,
    std::size_t declaration_count,
    const char* incomplete_history)
{
    const auto group_count =
        acceptedGroupCount(history_size, declaration_count);
    FE_THROW_IF(
        !group_count.has_value() || *group_count == 0u,
        InvalidArgumentException,
        incomplete_history);
    return history_size - declaration_count;
}

bool requireAcceptedGroupOrder(
    const AcceptedGroupStamp& latest,
    const AcceptedGroupStamp& accepted,
    const char* step_order,
    const char* time_order)
{
    FE_THROW_IF(
        accepted.step < latest.step, InvalidArgumentException, step_order);
    FE_THROW_IF(
        accepted.time < latest.time, InvalidArgumentException, time_order);
    return accepted.step == latest.step;
}

std::uint64_t acceptedStageRevision(
    std::uint64_t previous_state_revision,
    std::uint64_t endpoint_state_revision,
    std::uint64_t snapshot_revision,
    const OperatorStageMeasurementMetadata& stage_level,
    std::span<const Real> stage_state) noexcept
{
    WordDigest revision(kWordsShortBasisCanonicalZero);
    revision.append(previous_state_revision);
    revision.append(endpoint_state_revision);
    revision.append(snapshot_revision);
    revision.append(stage_level.state_time);
    revision.append(stage_level.stage_fraction);
    const auto& parameters = stage_level.integrator_parameters;
    revision.append(std::uint64_t{parameters.empty() ? 0u : 1u});
    for (const auto& parameter : parameters) {
        revision.append(parameter.second);
    }
    revision.append(static_cast<std::uint64_t>(stage_state.size()));
    for (const auto value : stage_state) {
        revision.append(value);
    }
    return revision.nonzeroValue();
}

void requireEndpointUnchanged(
    std::uint64_t bound_endpoint_revision,
    std::span<const Real> endpoint_state,
    const CollectiveCommunicator& comm,
    std::string_view revision_disagreement,
    const char* changed)
{
    // The state revision is a collective: every rank computes it before any
    // rank tests its bound revision.
    const auto endpoint_revision =
        collectiveStateRevision(endpoint_state, comm, revision_disagreement);
    if (bound_endpoint_revision == 0u ||
        endpoint_revision != bound_endpoint_revision) {
        throw std::runtime_error(changed);
    }
}

} // namespace systems
} // namespace FE
} // namespace svmp
