/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_TIME_HISTORY_CHECKPOINT_H
#define SVMP_FE_TIMESTEPPING_TIME_HISTORY_CHECKPOINT_H

/**
 * @file TimeHistoryCheckpoint.h
 * @brief Checkpoint and restart of a time-dependent FE state, on any number of ranks.
 *
 * A checkpoint holds the accepted state a TimeLoop continues from: every
 * TimeHistory level (u, u_prev1..u_prevD and, when present, the carried rates
 * uDot and uDDot) as partition-independent field-state records
 * (Systems/FieldStateRecords.h), the time, step size, previous step sizes and
 * step index, the loop's next step size and order, the step controller's
 * state, and a signature of the time integrator. A run restarted from it on
 * the same number of ranks continues bit for bit as the uninterrupted run; on
 * another number of ranks the restored state is the same and only the solves
 * see the rank count.
 *
 * Write it from TimeLoopCallbacks::on_step_completed. Restart with the same
 * TimeLoopOptions (scheme, controller, t_end, max_steps) after
 * readTimeHistoryCheckpoint() and set `t0` and `dt` from its result.
 */

#include "TimeStepping/TimeLoop.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace svmp {
namespace FE {
namespace systems {
class TransientSystem;
}
namespace timestepping {

struct TimeHistoryResume {
    double t0{0.0};      ///< the accepted time to put in TimeLoopOptions::t0
    double dt{0.0};      ///< the next step size to put in TimeLoopOptions::dt
    int step_index{0};   ///< accepted steps of the restored history
};

/// The name a checkpoint records for @p scheme ("BackwardEuler", "BDF2", ..., "CG"); "unknown" otherwise.
[[nodiscard]] std::string_view schemeName(SchemeKind scheme) noexcept;

/**
 * @brief Canonical description of the time integration a checkpoint depends on.
 *
 * The scheme with its parameters, the system's temporal order, the integrator
 * a one-step scheme takes from the transient system, and the step controller's
 * signature. A restart refuses a different signature.
 */
[[nodiscard]] std::string integratorSignature(const systems::TransientSystem& transient,
                                              const TimeLoopOptions& options);

/**
 * @brief Whether a record that keeps only a scheme word and a spectral radius was written with @p options.
 *
 * Compares through the per-scheme switch of integratorSignature: the scheme words must be equal, and every
 * option of the scheme's restart identity must be the spectral radius and equal (==) to the recorded one, so
 * -0 equals +0 and NaN never matches.  Schemes whose identity holds other options (theta, TRBDF2, Newmark,
 * the collocation schemes) are refused, because two words cannot identify them; the integrator name of the
 * one-step schemes is not recorded and not compared.
 */
[[nodiscard]] bool integratorWordsMatch(const TimeLoopOptions& options,
                                        std::uint64_t recorded_scheme,
                                        double recorded_spectral_radius) noexcept;

/**
 * @brief Write the accepted state of @p history to @p directory (collective).
 *
 * @p next is the StepResume that TimeLoopCallbacks::on_step_completed passes.
 * Refuses Newton extensions with initializers (their consumption is not
 * recorded) and every system state that FieldStateRecords refuses.
 */
void writeTimeHistoryCheckpoint(const systems::TransientSystem& transient,
                                const TimeHistory& history,
                                const TimeLoopOptions& options,
                                const StepResume& next,
                                const std::filesystem::path& directory);

/**
 * @brief Restore @p history and the step controller of @p options from @p directory (collective).
 *
 * @p history must have the checkpoint's depth (TimeHistory::allocate with the
 * system's DOF count); its vectors are replaced only when every check passes:
 * the same unknown fields, spaces and mesh, the same integrator signature,
 * depth and rate storage, and one value for every DOF.
 */
[[nodiscard]] TimeHistoryResume readTimeHistoryCheckpoint(const systems::TransientSystem& transient,
                                                          const backends::BackendFactory& factory,
                                                          TimeHistory& history,
                                                          const TimeLoopOptions& options,
                                                          const std::filesystem::path& directory);

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_TIME_HISTORY_CHECKPOINT_H
