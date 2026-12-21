/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_CONSTANT_STEP_REQUIREMENT_H
#define SVMP_FE_TIMESTEPPING_CONSTANT_STEP_REQUIREMENT_H

/**
 * @file ConstantStepRequirement.h
 * @brief A formulation's declaration that its statements hold for constant steps
 *
 * A formulation may be stable (it obeys a discrete energy identity) only on a
 * sequence of steps of one length: the identities of BDF2 and of the
 * carried-rate generalized-alpha scheme telescope across steps of equal
 * length, and their weights change with the step ratio.  requireConstantSteps
 * records such a formulation on its system, before setup.  TimeLoop::run then
 * refuses, before its step loop, a run that changes the step by design: one
 * with a step controller (adaptive steps, retries with another step) or with
 * the variable-step, variable-order BDF scheme.  A run with a fixed step is
 * accepted, together with the one step change such a run can make: its last
 * step, which adjustStepToFinalInterval sets to end exactly at t_end, either
 * shortened or lengthened by at most the clock tolerance or by
 * last_step_absorb_fraction of the step (the constant-step statement then
 * holds up to that step).
 */

#include "Systems/FESystem.h"

#include <string>
#include <vector>

namespace svmp {
namespace FE {
namespace timestepping {

/// The formulations of a system that require constant steps (FESystem attachment).
struct ConstantStepRequirement {
    std::vector<std::string> owners{};   ///< who requires them, as named in the refusal
};

/// Record that @p owner (a formulation, named in the refusal) requires constant steps.
inline void requireConstantSteps(systems::FESystem& system, std::string owner)
{
    system.attachment<ConstantStepRequirement>().owners.push_back(std::move(owner));
}

/// The constant-step requirement of @p system, or null.
[[nodiscard]] inline const ConstantStepRequirement* findConstantStepRequirement(
    const systems::FESystem& system) noexcept
{
    const auto* requirement = system.findAttachment<ConstantStepRequirement>();
    return requirement != nullptr && !requirement->owners.empty() ? requirement : nullptr;
}

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_CONSTANT_STEP_REQUIREMENT_H
