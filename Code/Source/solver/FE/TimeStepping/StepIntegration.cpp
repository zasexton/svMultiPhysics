/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "TimeStepping/StepIntegration.h"

#include "Core/FEException.h"
#include "Systems/SummationRounding.h"
#include "TimeStepping/GeneralizedAlpha.h"
#include "TimeStepping/TimeSteppingUtils.h"

#include <cmath>
#include <limits>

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

bool generalizedAlphaFirstOrderFamilyContains(Real alpha_m, Real alpha_f, Real gamma, Real dt) noexcept
{
    const Real m = alpha_m;
    const Real f = alpha_f;
    if (!std::isfinite(m) || !std::isfinite(f) || !std::isfinite(gamma) ||
        !std::isfinite(dt) || dt <= 0.0 || f < 0.5 || f > 1.0) {
        return false;
    }
    if (f == 0.5) {
        return systems::finiteValuesAgree(m, 0.5, Real{512.0}) && systems::finiteValuesAgree(gamma, 0.5, Real{512.0});
    }

    // For lag = f - 1/2 and r = previous_dt/dt, s = 1/(1-lag+lag*r).
    // Both recorded coordinates must correspond to the same positive step ratio.
    const Real m_slope = 2.0 * f - 1.5;
    const Real gamma_slope = f - 1.0;
    const Real s = std::abs(m_slope) > std::abs(gamma_slope)
                       ? (m - 1.0) / m_slope
                       : (gamma - 1.0) / gamma_slope;
    const Real tolerance = 512.0 * std::numeric_limits<Real>::epsilon();
    return s >= -tolerance && s <= 1.0 / (1.5 - f) + tolerance &&
           systems::finiteValuesAgree(m, 1.0 + m_slope * s, Real{512.0}) &&
           systems::finiteValuesAgree(gamma, 1.0 + gamma_slope * s, Real{512.0});
}

} // namespace timestepping
} // namespace FE
} // namespace svmp
