/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TESTS_UNIT_TIMED_LINEAR_SOLVER_H
#define SVMP_FE_TESTS_UNIT_TIMED_LINEAR_SOLVER_H

/**
 * @file TimedLinearSolver.h
 * @brief A linear solver that forwards to another and times its solves (cost tests).
 */

#include "Backends/Interfaces/LinearSolver.h"

#include <chrono>

namespace svmp::FE::testing {

class TimedLinearSolver final : public backends::LinearSolver {
public:
    explicit TimedLinearSolver(backends::LinearSolver& inner) : inner_(&inner) {}

    [[nodiscard]] backends::BackendKind backendKind() const noexcept override { return inner_->backendKind(); }
    void setOptions(const backends::SolverOptions& options) override { inner_->setOptions(options); }
    [[nodiscard]] const backends::SolverOptions& getOptions() const noexcept override { return inner_->getOptions(); }

    [[nodiscard]] backends::SolverReport solve(const backends::GenericMatrix& A, backends::GenericVector& x,
                                               const backends::GenericVector& b) override
    {
        const auto t0 = std::chrono::steady_clock::now();
        auto report = inner_->solve(A, x, b);
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ++solves;
        return report;
    }

    void setRankOneUpdates(std::span<const backends::RankOneUpdate> updates) override
    {
        inner_->setRankOneUpdates(updates);
    }
    void setReducedFieldUpdates(std::span<const backends::ReducedFieldUpdate> updates) override
    {
        inner_->setReducedFieldUpdates(updates);
    }
    void setEffectiveTimeStep(double dt_eff) override { inner_->setEffectiveTimeStep(dt_eff); }
    void setDirichletDofs(std::span<const GlobalIndex> dofs) override { inner_->setDirichletDofs(dofs); }
    void setGroupedBorderedFieldCouplings(std::span<const backends::GroupedBorderedFieldCoupling> groups) override
    {
        inner_->setGroupedBorderedFieldCouplings(groups);
    }
    [[nodiscard]] bool supportsNativeRankOneUpdates() const noexcept override
    {
        return inner_->supportsNativeRankOneUpdates();
    }
    [[nodiscard]] bool supportsNativeReducedFieldUpdates() const noexcept override
    {
        return inner_->supportsNativeReducedFieldUpdates();
    }
    [[nodiscard]] bool supportsNullspace() const noexcept override { return inner_->supportsNullspace(); }
    void setNullspaceBasis(std::span<const std::vector<double>> basis) override { inner_->setNullspaceBasis(basis); }

    double seconds{0.0};
    int solves{0};

private:
    backends::LinearSolver* inner_{nullptr};
};

/// Per-run cost of a time loop: wall times are the maximum over the ranks.
struct LoopCost {
    double loop_seconds{0.0};   ///< the time loop (every Newton step, assembly, solve, update)
    double solve_seconds{0.0};  ///< linear solves
    int solves{0};
    int steps{0};
    int newton{0};              ///< Newton iterations, all steps
    long long nnz{0};           ///< entries of the Newton matrix (all ranks)
};

} // namespace svmp::FE::testing

#endif // SVMP_FE_TESTS_UNIT_TIMED_LINEAR_SOLVER_H
