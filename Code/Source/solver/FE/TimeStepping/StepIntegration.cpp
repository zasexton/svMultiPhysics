/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "TimeStepping/StepIntegration.h"

#include "Core/FEException.h"
#include "TimeStepping/GeneralizedAlpha.h"
#include "TimeStepping/TimeSteppingUtils.h"

#include <cmath>

namespace svmp {
namespace FE {
namespace timestepping {

StepIntegration stepIntegrationForStep(const TimeLoopOptions& options,
                                       int step_index,
                                       double step,
                                       double previous_step)
{
    FE_THROW_IF(!(step > 0.0) || !std::isfinite(step), InvalidArgumentException,
                "stepIntegrationForStep: the step must be finite and positive");
    const double previous = previous_step > 0.0 ? previous_step : step;
    StepIntegration out;
    switch (options.scheme) {
        case SchemeKind::BackwardEuler:
            out.integrator = std::make_shared<systems::BackwardDifferenceIntegrator>();
            return out;
        case SchemeKind::BDF2:
            FE_THROW_IF(step_index < 1, InvalidArgumentException,
                        "stepIntegrationForStep: step 0 of BDF2 is the TimeLoop's Crank-Nicolson start, which "
                        "averages endpoint residuals; no TimeIntegrator holds it");
            out.integrator = std::make_shared<systems::BDF2Integrator>();
            return out;
        case SchemeKind::GeneralizedAlpha: {
            // As TimeLoop: a continued carried rate keeps the clock of the last accepted step.
            const double rate_step = step_index > 0 ? previous : step;
            const auto p = utils::generalizedAlphaFirstOrderForStep(options.generalized_alpha_rho_inf, rate_step, step);
            out.integrator = std::make_shared<GeneralizedAlphaFirstOrderIntegrator>(
                GeneralizedAlphaFirstOrderIntegratorOptions{
                    .alpha_m = p.alpha_m, .alpha_f = p.alpha_f, .gamma = p.gamma, .history_rate_order = 0});
            out.stage_map = generalizedAlphaStageEndpointMap(p.alpha_f, p.gamma, step);
            return out;
        }
        default:
            break;
    }
    FE_NOT_IMPLEMENTED("stepIntegrationForStep: no step integration is recorded for this scheme");
}

} // namespace timestepping
} // namespace FE
} // namespace svmp
