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

/**
 * @brief Whether (alpha_m, alpha_f, gamma) are parameters this time loop issues for a first-order
 *        generalized-alpha step of length @p dt, on constant or nonuniform steps
 *
 * All four values must be finite, dt positive and alpha_f in [1/2, 1].  At alpha_f = 1/2 the family holds one
 * point, alpha_m = gamma = 1/2.  Otherwise alpha_m and gamma must lie on the straight lines that
 * utils::generalizedAlphaFirstOrderForStep traces as the ratio of the previous to the current step runs from 0
 * to infinity (both limits included), at one common ratio; each comparison is systems::finiteValuesAgree with
 * factor 512.
 */
[[nodiscard]] bool generalizedAlphaFirstOrderFamilyContains(Real alpha_m, Real alpha_f, Real gamma,
                                                            Real dt) noexcept;

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_STEP_INTEGRATION_H
