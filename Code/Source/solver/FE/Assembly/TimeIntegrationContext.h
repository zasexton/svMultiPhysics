/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_ASSEMBLY_TIME_INTEGRATION_CONTEXT_H
#define SVMP_FE_ASSEMBLY_TIME_INTEGRATION_CONTEXT_H

/**
 * @file TimeIntegrationContext.h
 * @brief Backend-provided data for interpreting symbolic time-derivative operators
 *
 * This header defines a small, backend-facing data structure that allows
 * FE/Forms to keep `dt(·,k)` purely symbolic while enabling Systems/TimeStepping
 * to lower it during assembly.
 *
 * Design boundary:
 * - FE/Forms: detects and represents dt() as a symbolic node; does not choose schemes.
 * - FE/Systems / time integration: selects schemes, computes coefficients, manages history.
 * - FE/Assembly: transports the chosen coefficients/history pointers into kernels.
 */

#include "Core/Types.h"

#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace svmp {
namespace FE {
namespace assembly {

/**
 * @brief Discrete coefficient stencil for a k-th time derivative
 *
 * The stencil is expressed as a linear combination of the current and
 * historical states:
 *
 *   d^k u / dt^k ≈ a0 * u^n + a1 * u^{n-1} + ... + am * u^{n-m}
 *
 * where `u^n` is the "current" state during assembly and `u^{n-1}`, ...,
 * `u^{n-m}` are historical states (if needed).
 *
 * The stencil may hold any number of history states (requiredHistoryStates);
 * the state view supplies the first two as `u_prev` and `u_prev2` and any
 * number through `u_history` (systems::SystemStateView).
 */
struct TimeDerivativeStencil {
    int order{0};

    // Coefficients for a linear combination of current and historical states:
    //   d^k u / dt^k ≈ sum_{j=0..m} a[j] * u^{n-j}
    // where:
    //   j=0 is the current state u^n,
    //   j=1 is u^{n-1}, etc.
    std::vector<Real> a{};

    [[nodiscard]] int requiredHistoryStates() const noexcept
    {
        if (order <= 0 || a.empty()) {
            return 0;
        }

        int required = 0;
        for (std::size_t i = 1; i < a.size(); ++i) {
            if (a[i] != 0.0) {
                required = static_cast<int>(i);
            }
        }
        return required;
    }

    [[nodiscard]] Real coeff(int history_index) const noexcept
    {
        if (history_index < 0) {
            return 0.0;
        }
        const auto idx = static_cast<std::size_t>(history_index);
        if (idx >= a.size()) {
            return 0.0;
        }
        return a[idx];
    }

    [[nodiscard]] friend bool operator==(const TimeDerivativeStencil&,
                                         const TimeDerivativeStencil&) = default;
};

/**
 * @brief Context object required to assemble forms containing symbolic `dt(·,k)`
 *
 * The presence of a non-null pointer to this object in the AssemblyContext
 * is the sole signal that assembly is occurring under a transient (time
 * integration) context.
 */
struct TimeIntegrationContext {
    std::string integrator_name{"<unset>"};

    std::optional<TimeDerivativeStencil> dt1{};
    std::optional<TimeDerivativeStencil> dt2{};

    // First-derivative stencil for a participant that carries its own rate
    // (an auxiliary state with a committed rate and no solution history):
    //   d x / dt = a[0] x + a[1] x_n + a[2] (dx/dt)_n.
    // Set by an integrator that is one-step in (x, dx/dt), whatever stencil it
    // gives the fields in dt1; empty otherwise.
    std::optional<TimeDerivativeStencil> dt1_carried_rate{};
    // Optional higher-order derivative stencils:
    // - index 0 corresponds to order 3, index 1 -> order 4, etc.
    std::vector<std::optional<TimeDerivativeStencil>> dt_extra{};

    // Optional per-term scaling, to weight dt-containing vs dt-free
    // contributions without re-compiling kernels.  Set from the weights of the
    // integrator's stage, or by an assembly of only the rate terms or only the
    // rate-free terms, which sets the other weight to 0 (for example the
    // initialization of rates and of overlapping fields, residual splits, a
    // rate-only matrix).
    Real time_derivative_term_weight{1.0};
    Real non_time_derivative_term_weight{1.0};

    // Optional per-derivative scaling (enables splitting dt(·) vs dt(·,2) terms).
    Real dt1_term_weight{1.0};
    Real dt2_term_weight{1.0};
    // Optional per-derivative scaling for dt(·,k), k>=3 (same indexing convention as dt_extra).
    std::vector<Real> dt_extra_term_weight{};

    [[nodiscard]] const TimeDerivativeStencil* stencil(int order) const noexcept
    {
        switch (order) {
            case 1: return dt1 ? &(*dt1) : nullptr;
            case 2: return dt2 ? &(*dt2) : nullptr;
            default:
                break;
        }
        if (order < 3) {
            return nullptr;
        }
        const auto idx = static_cast<std::size_t>(order - 3);
        if (idx >= dt_extra.size()) {
            return nullptr;
        }
        return dt_extra[idx] ? &(*dt_extra[idx]) : nullptr;
    }

    [[nodiscard]] Real derivativeTermWeight(int order) const noexcept
    {
        if (order == 1) return dt1_term_weight;
        if (order == 2) return dt2_term_weight;
        if (order < 3) return Real(1.0);
        const auto idx = static_cast<std::size_t>(order - 3);
        if (idx >= dt_extra_term_weight.size()) {
            return Real(1.0);
        }
        return dt_extra_term_weight[idx];
    }
};

/**
 * @brief The value of `deltat_eff()`: the step implied by the `dt(.)` stencil
 *
 * 1/|a0|, with a0 the coefficient of the current state in `dt1`, or the
 * physical step @p dt when there is no first-derivative stencil or a0 = 0.
 * Assembly kernels, the JIT, the derived-result evaluator and the point
 * evaluator all evaluate `deltat_eff()` with this rule.
 */
[[nodiscard]] inline Real effectiveTimeStep(const TimeIntegrationContext* ctx, Real dt) noexcept
{
    if (ctx != nullptr && ctx->dt1) {
        const Real a0 = ctx->dt1->coeff(0);
        if (a0 != 0.0) {
            return static_cast<Real>(1.0 / std::abs(static_cast<double>(a0)));
        }
    }
    return dt;
}

} // namespace assembly
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_ASSEMBLY_TIME_INTEGRATION_CONTEXT_H
