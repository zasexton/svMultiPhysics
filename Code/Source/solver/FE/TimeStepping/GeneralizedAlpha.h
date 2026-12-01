/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_GENERALIZED_ALPHA_H
#define SVMP_FE_TIMESTEPPING_GENERALIZED_ALPHA_H

#include "Systems/StageEndpointMap.h"
#include "Systems/TimeIntegrator.h"

#include <set>

namespace svmp {
namespace FE {
namespace timestepping {

/// Per-system declaration for algebraic unknowns whose converged first-order
/// generalized-alpha stage is the linear interpolant of successive endpoint
/// values. The initial and restarted values of these fields are endpoint data.
/// Their time derivatives remain absent from the semidiscrete equations.
struct GeneralizedAlphaEndpointFields {
    std::set<FieldId> algebraic_fields;
};

struct GeneralizedAlphaFirstOrderIntegratorOptions {
    double alpha_m{0.0};
    double alpha_f{0.0};
    double gamma{0.0};

    // Order used to reconstruct u_dot^n from history without storing rate vectors.
    // 1 -> (u^n - u^{n-1})/dt
    // 2 -> 2nd-order backward difference (variable step supported)
    // 0 -> do not reconstruct: assume uPrev2 stores u_dot^n (TimeLoop may inject this)
    int history_rate_order{2};
};

struct GeneralizedAlphaSecondOrderIntegratorOptions {
    double alpha_m{0.0};
    double alpha_f{0.0};
    double beta{0.0};
    double gamma{0.0};
};

/**
 * @brief Generalized-α time integrator for first-order systems (JWH-style) using only solution history.
 *
 * This targets systems written in the standard first-order form:
 *   M(u,t) * u̇ = R(u,t)
 *
 * Spatial terms are evaluated at the stage state u_{n+α_f} and u̇_{n+α_m} is
 * approximated by combining:
 * - the stage increment (u_{n+α_f} - u_n), and
 * - a reconstructed u̇_n from solution history.
 *
 * TimeLoop injects its carried algorithmic rate (history_rate_order=0) and
 * uses generalizedAlphaFirstOrderForStep to retain second-order accuracy for
 * smooth solutions on nonuniform steps. At a restart the algorithmic rate
 * and its previous accepted step length belong to the same spectral radius.
 * Direct callers supply the stage coefficients to this stencil explicitly.
 */
class GeneralizedAlphaFirstOrderIntegrator final : public systems::TimeIntegrator {
public:
    explicit GeneralizedAlphaFirstOrderIntegrator(GeneralizedAlphaFirstOrderIntegratorOptions options);

    [[nodiscard]] std::string name() const override { return "GeneralizedAlpha(1stOrder)"; }
    [[nodiscard]] int maxSupportedDerivativeOrder() const noexcept override { return 1; }
    [[nodiscard]] bool historySlotStoresRate(
        int one_based_slot) const noexcept override
    {
        return options_.history_rate_order == 0 && one_based_slot == 2;
    }

    [[nodiscard]] assembly::TimeIntegrationContext
    buildContext(int max_time_derivative_order, const systems::SystemStateView& state) const override;

private:
    GeneralizedAlphaFirstOrderIntegratorOptions options_{};
};

/**
 * @brief Generalized-α integrator metadata for 2nd-order structural dynamics using stage displacement.
 *
 * This integrator assumes the time loop solves for the stage displacement
 *   u_{n+α_f}
 * and encodes scheme-specific constant vectors into the first two history slots:
 * - u_prev  holds the constant term for dt(u,2) -> a_{n+α_m}
 * - u_prev2 holds the constant term for dt(u)   -> v_{n+α_f}
 *
 * The resulting lowering is affine in the stage unknown:
 *   dt(u)   = (γ/(βΔt)) * u_stage + const_v
 *   dt(u,2) = (α_m/(α_f β Δt^2)) * u_stage + const_a
 */
class GeneralizedAlphaSecondOrderIntegrator final : public systems::TimeIntegrator {
public:
    explicit GeneralizedAlphaSecondOrderIntegrator(GeneralizedAlphaSecondOrderIntegratorOptions options);

    [[nodiscard]] std::string name() const override { return "GeneralizedAlpha(2ndOrder)"; }
    [[nodiscard]] int maxSupportedDerivativeOrder() const noexcept override { return 2; }
    [[nodiscard]] bool historySlotIsSolution(int one_based_slot) const noexcept override
    {
        return one_based_slot > 2;   // slots 1 and 2 hold the scheme constants
    }

    [[nodiscard]] assembly::TimeIntegrationContext
    buildContext(int max_time_derivative_order, const systems::SystemStateView& state) const override;

private:
    GeneralizedAlphaSecondOrderIntegratorOptions options_{};
};

/**
 * @brief The stage-to-endpoint map of a generalized-alpha stage at @p alpha_f
 *        for a step @p dt, in the time loop's arithmetic.
 *
 * x_stage = x_n + alpha_f dt rate_n predicts the stage; x_end = x_stage / alpha_f
 * + (alpha_f - 1) / alpha_f x_n recovers the endpoint; with @p gamma > 0 (the
 * first-order method) rate_end = (x_end - x_n) / (gamma dt) - (1 - gamma) / gamma
 * rate_n updates the carried rate; the stage lies (1 - alpha_f) dt before the end.
 */
[[nodiscard]] systems::StageEndpointMap
generalizedAlphaStageEndpointMap(double alpha_f, double gamma, double dt);

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_GENERALIZED_ALPHA_H
