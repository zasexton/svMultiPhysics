/* Copyright (c) Stanford University, The Regents of the
 * University of California, and others.
 *
 * All Rights Reserved.
 *
 * See License file.
 */

#ifndef SVMP_FE_SYSTEMS_STAGE_ENDPOINT_MAP_H
#define SVMP_FE_SYSTEMS_STAGE_ENDPOINT_MAP_H

#include "Core/Types.h"

#include <set>

namespace svmp {
namespace FE {
namespace systems {

/**
 * @brief The map of a one-step time integrator from the values it solves at a
 *        stage to the step end, with the update of a carried rate there.
 *
 * The integrator builds it for each step (FE/TimeStepping); the system applies
 * it to the time-dependent state it owns besides the field DOFs (bordered
 * global values, monolithic auxiliary states), so that state is updated with
 * the time loop's own numbers and the system needs no scheme parameters:
 *
 *   predictor:  x_stage = x_n + predictor_rate_scale * rate_n
 *   endpoint:   x_end   = stage_scale * x_stage + previous_scale * x_n
 *   rate:       rate_end = increment_scale * (x_end - x_n) - previous_rate_scale * rate_n
 *   stage time: t_stage = t_end - stage_lag * dt
 *
 * `transforms_stage` is false when the endpoint map is the identity (to
 * 1e-14); `updates_rate` is false when the integrator carries no rate update.
 */
struct StageEndpointMap {
    Real predictor_rate_scale{0.0};
    bool transforms_stage{false};
    Real stage_scale{1.0};
    Real previous_scale{0.0};
    Real stage_lag{0.0};
    bool updates_rate{false};
    Real increment_scale{0.0};
    Real previous_rate_scale{0.0};
};

/**
 * @brief Per-system declaration of the unknown fields without a time
 *        derivative whose stored values are endpoint data.
 *
 * When an integrator samples the operator at an interior stage, the converged
 * stage value of such a field is the linear interpolant of successive endpoint
 * values, and the integrator recovers the endpoint from it (FE/TimeStepping).
 * The initial and restarted values of these fields are endpoint data.  Their
 * time derivatives remain absent from the semidiscrete equations.  A system
 * holds it as an attachment (FESystem::attachment / findAttachment).
 */
struct EndpointAlgebraicFields {
    std::set<FieldId> algebraic_fields;
};

} // namespace systems
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_SYSTEMS_STAGE_ENDPOINT_MAP_H
