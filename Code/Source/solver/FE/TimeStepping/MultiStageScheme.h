/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_MULTI_STAGE_SCHEME_H
#define SVMP_FE_TIMESTEPPING_MULTI_STAGE_SCHEME_H

#include "Backends/Interfaces/GenericVector.h"
#include "Core/Types.h"
#include "Systems/TimeIntegrator.h"
#include "Systems/TransientSystem.h"
#include "TimeStepping/NewtonSolver.h"
#include "TimeStepping/TimeHistory.h"

#include <memory>
#include <optional>

namespace svmp {
namespace FE {
namespace timestepping {

struct StageWeights {
    Real time_derivative{1.0};
    Real non_time_derivative{1.0};
};

/// The weights of the implicit stage of a theta step: the time-derivative terms
/// in full and every other term at @p theta.  Every theta step the time loop
/// solves, and every statement of where it evaluated its residual, reads them.
[[nodiscard]] inline StageWeights thetaStepStageWeights(double theta) noexcept
{
    return {static_cast<Real>(1.0), static_cast<Real>(theta)};
}

/// The weights of the residual a theta step adds at the state it starts from:
/// no time-derivative term and every other term at 1 - @p theta.
[[nodiscard]] inline StageWeights thetaStepAdditionWeights(double theta) noexcept
{
    return {static_cast<Real>(0.0), static_cast<Real>(1.0 - theta)};
}

struct ResidualAdditionSpec {
    std::shared_ptr<const systems::TimeIntegrator> integrator{};
    StageWeights weights{};
    systems::SystemStateView state{};
};

struct ImplicitStageSpec {
    std::shared_ptr<const systems::TimeIntegrator> integrator{};
    StageWeights weights{};
    double solve_time{0.0};
    std::optional<ResidualAdditionSpec> residual_addition{};
};

/**
 * @brief Wrapper around an existing Systems time integrator to scale dt-containing vs dt-free terms.
 *
 * This supports operator-splitting style schemes (e.g. θ-method, trapezoidal stages)
 * without requiring multiple kernel compilations.
 */
class WeightedIntegrator final : public systems::TimeIntegrator {
public:
    WeightedIntegrator(std::shared_ptr<const systems::TimeIntegrator> base,
                       Real time_derivative_weight,
                       Real non_time_derivative_weight);

    [[nodiscard]] std::string name() const override;
    [[nodiscard]] int maxSupportedDerivativeOrder() const noexcept override;

    [[nodiscard]] assembly::TimeIntegrationContext
    buildContext(int max_time_derivative_order, const systems::SystemStateView& state) const override;

private:
    std::shared_ptr<const systems::TimeIntegrator> base_{};
    Real time_derivative_weight_{1.0};
    Real non_time_derivative_weight_{1.0};
};

/// The integrator a residual sample of a stage is assembled with: @p base itself when both @p weights are one,
/// otherwise @p base with its time-derivative and other terms weighted by @p weights (WeightedIntegrator).  The one
/// rule of the solve (MultiStageSolver) and of the samples of a step's integration (StepIntegration).
[[nodiscard]] std::shared_ptr<const systems::TimeIntegrator>
weightedStageIntegrator(std::shared_ptr<const systems::TimeIntegrator> base, const StageWeights& weights);

/**
 * @brief Helper that solves a sequence of implicit stages using Newton + Systems transient assembly.
 */
class MultiStageSolver {
public:
    explicit MultiStageSolver(const NewtonSolver& newton);

    [[nodiscard]] NewtonReport solveImplicitStage(systems::FESystem& system,
                                                 backends::LinearSolver& linear,
                                                 TimeHistory& history,
                                                 NewtonWorkspace& workspace,
                                                 const ImplicitStageSpec& stage,
                                                 backends::GenericVector* scratch_residual_addition) const;

private:
    [[nodiscard]] std::shared_ptr<const systems::TimeIntegrator>
    wrapIntegrator(std::shared_ptr<const systems::TimeIntegrator> base, const StageWeights& weights) const;

    const NewtonSolver& newton_;
};

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_MULTI_STAGE_SCHEME_H
