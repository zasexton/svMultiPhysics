/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "TimeStepping/StepController.h"

#include "Core/FEException.h"
#include "Systems/EnergyBalanceLedger.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace svmp {
namespace FE {
namespace timestepping {

std::string stepRejectReasonName(StepRejectReason reason)
{
    switch (reason) {
        case StepRejectReason::NonlinearSolveFailed:
            return "NonlinearSolveFailed";
        case StepRejectReason::ErrorTooLarge:
            return "ErrorTooLarge";
        case StepRejectReason::CutTopologyChanged:
            return "CutTopologyChanged";
        case StepRejectReason::LinearSolveFailed:
            return "LinearSolveFailed";
    }
    return std::to_string(static_cast<int>(reason));
}

std::optional<systems::EnergyBalanceRejectionReason> energyBalanceRejectionReason(StepRejectReason reason) noexcept
{
    using Reason = systems::EnergyBalanceRejectionReason;
    switch (reason) {
        case StepRejectReason::NonlinearSolveFailed:
            return Reason::NonlinearSolveFailure;
        case StepRejectReason::ErrorTooLarge:
            return Reason::StepControllerRejection;
        case StepRejectReason::CutTopologyChanged:
            return Reason::PreacceptRejection;
        case StepRejectReason::LinearSolveFailed:
            break;
    }
    return std::nullopt;
}

SimpleStepController::SimpleStepController(SimpleStepControllerOptions options)
    : options_(std::move(options))
{
    FE_THROW_IF(options_.max_retries < 0, InvalidArgumentException,
                "SimpleStepController: max_retries must be >= 0");
    FE_THROW_IF(!(options_.decrease_factor > 0.0) || options_.decrease_factor >= 1.0, InvalidArgumentException,
                "SimpleStepController: decrease_factor must be in (0,1)");
    FE_THROW_IF(!(options_.increase_factor >= 1.0), InvalidArgumentException,
                "SimpleStepController: increase_factor must be >= 1");
    FE_THROW_IF(options_.target_newton_iterations <= 0, InvalidArgumentException,
                "SimpleStepController: target_newton_iterations must be > 0");
    FE_THROW_IF(options_.min_dt < 0.0 || !std::isfinite(options_.min_dt), InvalidArgumentException,
                "SimpleStepController: min_dt must be finite and >= 0");
    FE_THROW_IF(options_.max_dt < 0.0 || !std::isfinite(options_.max_dt), InvalidArgumentException,
                "SimpleStepController: max_dt must be finite and >= 0");
    FE_THROW_IF(options_.max_dt > 0.0 && options_.min_dt > 0.0 && options_.min_dt > options_.max_dt,
                InvalidArgumentException,
                "SimpleStepController: min_dt must be <= max_dt");
}

double SimpleStepController::clamp(double dt) const noexcept
{
    double out = dt;
    if (options_.min_dt > 0.0) {
        out = std::max(out, options_.min_dt);
    }
    if (options_.max_dt > 0.0) {
        out = std::min(out, options_.max_dt);
    }
    return out;
}

StepDecision SimpleStepController::onAccepted(const StepAttemptInfo& info)
{
    StepDecision d;
    d.accept = true;
    d.retry = false;

    double next = info.dt;
    const int iters = info.newton.iterations;
    if (iters > options_.target_newton_iterations) {
        next *= options_.decrease_factor;
        d.message = "accepted: decreasing dt due to nonlinear iterations";
    } else if (iters < std::max(1, options_.target_newton_iterations / 2)) {
        next *= options_.increase_factor;
        d.message = "accepted: increasing dt due to fast nonlinear convergence";
    } else {
        d.message = "accepted";
    }

    d.next_dt = clamp(next);
    return d;
}

StepDecision SimpleStepController::onRejected(const StepAttemptInfo& info, StepRejectReason reason)
{
    StepDecision d;
    d.accept = false;
    d.retry = true;

    double next = info.dt;
    next *= options_.decrease_factor;
    switch (reason) {
        case StepRejectReason::NonlinearSolveFailed:
            d.message = "rejected: nonlinear solve failed";
            break;
        case StepRejectReason::ErrorTooLarge:
            d.message = "rejected: error too large";
            break;
        case StepRejectReason::CutTopologyChanged:
            d.message = "rejected: cut topology changed";
            break;
        case StepRejectReason::LinearSolveFailed:
            d.message = "rejected: linear solve failed";
            break;
    }

    d.next_dt = clamp(next);
    if (!(d.next_dt > 0.0) || !std::isfinite(d.next_dt)) {
        d.retry = false;
        d.message = "rejected: invalid dt after update";
    }

    if (options_.min_dt > 0.0 && d.next_dt <= options_.min_dt + 0.0) {
        // Allow a larger failed step to retry once at min_dt, but do not
        // repeat identical min_dt attempts after the floor itself failed.
        if (info.dt <= options_.min_dt + 0.0 ||
            info.attempt_index >= options_.max_retries) {
            d.retry = false;
        }
    }
    return d;
}

namespace {
std::string exactNumber(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%a", value);
    return buffer;
}
} // namespace

void StepController::restoreCheckpointState(std::span<const double> state, int /*next_order*/)
{
    FE_THROW_IF(!state.empty(), InvalidArgumentException,
                "StepController: this step controller keeps no checkpoint state but the checkpoint carries " +
                    std::to_string(state.size()) + " values");
}

std::string SimpleStepController::checkpointSignature() const
{
    return "SimpleStepController(min_dt=" + exactNumber(options_.min_dt) + ",max_dt=" + exactNumber(options_.max_dt) +
           ",max_retries=" + std::to_string(options_.max_retries) +
           ",decrease_factor=" + exactNumber(options_.decrease_factor) +
           ",increase_factor=" + exactNumber(options_.increase_factor) +
           ",target_newton_iterations=" + std::to_string(options_.target_newton_iterations) + ")";
}

} // namespace timestepping
} // namespace FE
} // namespace svmp
