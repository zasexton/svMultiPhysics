/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_STEP_CONTROLLER_H
#define SVMP_FE_TIMESTEPPING_STEP_CONTROLLER_H

#include "TimeStepping/NewtonSolver.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace svmp {
namespace FE {
namespace systems {
enum class EnergyBalanceRejectionReason : std::uint8_t;  // Systems/EnergyBalanceLedger.h
} // namespace systems

namespace timestepping {

enum class StepRejectReason : std::uint8_t {
    NonlinearSolveFailed,
    ErrorTooLarge,
    CutTopologyChanged,
    /// A linear solve of the step did not converge (also when pseudo-transient
    /// continuation was tried before the Newton iteration gave up).
    LinearSolveFailed
};

/// The enumerator name of @p reason ("NonlinearSolveFailed", ...); the
/// number for a value outside the enumeration.
[[nodiscard]] std::string stepRejectReasonName(StepRejectReason reason);

/**
 * @brief The energy-balance ledger's reason for an attempt the time loop
 *        rejected with @p reason
 *
 * NonlinearSolveFailed and LinearSolveFailed: NonlinearSolveFailure (the
 * attempt failed in its solve); ErrorTooLarge: StepControllerRejection;
 * CutTopologyChanged: PreacceptRejection (the restored state holds no
 * revisions of a rejected endpoint, so no balance across a topology change is
 * claimed).  std::nullopt for a value outside the enumeration: the ledger has
 * no reason for it.
 */
[[nodiscard]] std::optional<systems::EnergyBalanceRejectionReason>
energyBalanceRejectionReason(StepRejectReason reason) noexcept;

struct StepAttemptInfo {
    double time{0.0};
    double t_end{0.0};
    double dt{0.0};
    double dt_prev{0.0};
    int step_index{0};
    int attempt_index{0};

    // Scheme-dependent (e.g., VSVO-BDF order). 0 means "not provided".
    int scheme_order{0};

    bool nonlinear_converged{true};
    NewtonReport newton{};

    // Optional error estimate (scheme-dependent); <= 0 means "not provided".
    double error_norm{-1.0};

    // Optional companion error estimates for adjacent orders (scheme-dependent).
    // For VSVO-BDF these correspond to (scheme_order-1) and (scheme_order+1).
    double error_norm_low{-1.0};
    double error_norm_high{-1.0};
};

struct StepDecision {
    bool accept{true};
    bool retry{false};
    double next_dt{0.0};
    int next_order{0};
    std::string message{};
};

/**
 * @brief Adaptive step-size policy interface for transient time loops.
 *
 * TimeLoop calls the controller after each attempt to decide whether to accept,
 * retry with a new dt, or continue with an updated dt for the next step.
 */
class StepController {
public:
    virtual ~StepController() = default;

    [[nodiscard]] virtual int maxRetries() const noexcept = 0;

    [[nodiscard]] virtual StepDecision onAccepted(const StepAttemptInfo& info) = 0;

    [[nodiscard]] virtual StepDecision onRejected(const StepAttemptInfo& info,
                                                  StepRejectReason reason) = 0;

    /**
     * @brief Checkpoint support (TimeHistoryCheckpoint.h).
     *
     * checkpointSignature() describes the policy (a restart is refused when it
     * differs); checkpointState() is the state that later decisions depend on.
     * restoreCheckpointState() resumes from them before the restarted loop
     * starts; @p next_order is the order the loop was about to use (0 when the
     * scheme has none). The default signature is empty, which a checkpoint
     * refuses: a controller must describe itself (and its state, when it keeps
     * any) to be checkpointed. The default restore refuses a non-empty state.
     */
    [[nodiscard]] virtual std::string checkpointSignature() const { return {}; }
    [[nodiscard]] virtual std::vector<double> checkpointState() const { return {}; }
    virtual void restoreCheckpointState(std::span<const double> state, int next_order);
};

struct SimpleStepControllerOptions {
    double min_dt{0.0};     ///< 0 disables clamping
    double max_dt{0.0};     ///< 0 disables clamping
    int max_retries{6};

    // Basic dt adaptation based on nonlinear iterations.
    double decrease_factor{0.5};
    double increase_factor{1.2};
    int target_newton_iterations{6};
};

/**
 * @brief Minimal adaptive step controller.
 *
 * - Rejects on nonlinear failure and reduces dt.
 * - On accept, optionally increases/decreases dt based on Newton iterations.
 *
 * This is intended as a safe default; higher-order controllers can be added
 * later (PI/PID, embedded error estimates, VSVO controllers, etc.).
 */
class SimpleStepController final : public StepController {
public:
    explicit SimpleStepController(SimpleStepControllerOptions options);

    [[nodiscard]] int maxRetries() const noexcept override { return options_.max_retries; }

    [[nodiscard]] StepDecision onAccepted(const StepAttemptInfo& info) override;

    [[nodiscard]] StepDecision onRejected(const StepAttemptInfo& info,
                                          StepRejectReason reason) override;

    [[nodiscard]] std::string checkpointSignature() const override;

private:
    [[nodiscard]] double clamp(double dt) const noexcept;

    SimpleStepControllerOptions options_{};
};

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_STEP_CONTROLLER_H
