/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Systems/AcceptedStageRecords.h"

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

} // namespace systems
} // namespace FE
} // namespace svmp
