/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_STEP_INTEGRATION_H
#define SVMP_FE_TIMESTEPPING_STEP_INTEGRATION_H

/**
 * @file StepIntegration.h
 * @brief The integrator and stage-to-endpoint map of one TimeLoop step
 *
 * A verification tool outside FE/TimeStepping that assembles a residual as
 * the TimeLoop does for a step (e.g. analysis::checkRowConsistency) needs the
 * step's `systems::TimeIntegrator` and its `systems::StageEndpointMap`.  This
 * helper builds both from the TimeLoop options, as the TimeLoop builds them,
 * so the caller reads no scheme parameter (alpha_f, alpha_m, gamma) and does
 * not branch on the scheme kind.
 */

#include "Systems/StageEndpointMap.h"
#include "Systems/TimeIntegrator.h"
#include "TimeStepping/TimeLoop.h"

#include <memory>

namespace svmp {
namespace FE {
namespace timestepping {

struct StepIntegration {
    std::shared_ptr<const systems::TimeIntegrator> integrator{};
    systems::StageEndpointMap stage_map{};   ///< identity for an endpoint step
};

/**
 * @brief The integrator and stage map of step @p step_index of a TimeLoop run
 *
 * BackwardEuler: the backward-difference integrator (BDF1 for dt(u)), the
 * identity map.  BDF2 from step 1 on: the BDF2 integrator for (step,
 * previous_step), the identity map.  GeneralizedAlpha (first order): the
 * carried-rate integrator with the parameters the TimeLoop uses for
 * (previous_step, step) and their stage-to-endpoint map.  Refused: step 0 of
 * BDF2 (the TimeLoop's Crank-Nicolson start averages endpoint residuals; no
 * TimeIntegrator holds that step) and every other scheme.
 */
[[nodiscard]] StepIntegration stepIntegrationForStep(const TimeLoopOptions& options,
                                                     int step_index,
                                                     double step,
                                                     double previous_step);

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_STEP_INTEGRATION_H
