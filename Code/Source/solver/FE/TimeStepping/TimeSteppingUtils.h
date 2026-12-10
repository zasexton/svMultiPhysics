/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_TIME_STEPPING_UTILS_H
#define SVMP_FE_TIMESTEPPING_TIME_STEPPING_UTILS_H

#include "Core/FEException.h"
#include "Math/FiniteDifference.h"
#include "TimeStepping/TimeHistory.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace svmp {
namespace FE {
namespace systems { class FESystem; }
namespace timestepping {
namespace utils {

/// Project the accepted solution and rates on refreshed master-bearing constraints.
void distributeAcceptedMasterBearingState(systems::FESystem& system, TimeHistory& history);

[[nodiscard]] inline double clampDt(double dt, double min_dt, double max_dt) noexcept
{
    double out = dt;
    if (min_dt > 0.0) {
        out = std::max(out, min_dt);
    }
    if (max_dt > 0.0) {
        out = std::min(out, max_dt);
    }
    return out;
}

struct GeneralizedAlphaFirstOrderParams {
    double alpha_m{0.0};
    double alpha_f{0.0};
    double gamma{0.0};
    friend bool operator==(const GeneralizedAlphaFirstOrderParams&,
                           const GeneralizedAlphaFirstOrderParams&) = default;
};

/**
 * @brief Convert spectral radius at infinity to generalized-α parameters for 1st-order systems.
 *
 * Jansen–Whiting–Hulbert (2000) style parameterization:
 *   alpha_m = (3 - rho_inf) / (2 * (1 + rho_inf))
 *   alpha_f = 1 / (1 + rho_inf)
 *   gamma   = 1/2 + alpha_m - alpha_f
 */
[[nodiscard]] inline GeneralizedAlphaFirstOrderParams
generalizedAlphaFirstOrderFromRhoInf(double rho_inf)
{
    FE_THROW_IF(!(rho_inf >= 0.0 && rho_inf <= 1.0) || !std::isfinite(rho_inf),
                InvalidArgumentException,
                "generalizedAlphaFirstOrderFromRhoInf: rho_inf must be finite and in [0,1]");

    GeneralizedAlphaFirstOrderParams p;
    p.alpha_m = (3.0 - rho_inf) / (2.0 * (1.0 + rho_inf));
    p.alpha_f = 1.0 / (1.0 + rho_inf);
    p.gamma = 0.5 + p.alpha_m - p.alpha_f;
    return p;
}

/** Stage weights of the injected-rate first-order scheme on a nonuniform grid.
 *  The stored rate at t_n is filtered at t_n - lag * previous_step. The next
 *  rate is filtered at t_{n+1} - lag * step. Interpolating between these two
 *  times gives alpha_m at the operator time and gamma at the step midpoint.
 */
[[nodiscard]] inline GeneralizedAlphaFirstOrderParams generalizedAlphaFirstOrderForStep(
    double rho_inf, double previous_step, double step)
{
    auto p = generalizedAlphaFirstOrderFromRhoInf(rho_inf);
    FE_THROW_IF(!std::isfinite(previous_step) || previous_step <= 0.0 ||
                    !std::isfinite(step) || step <= 0.0,
                InvalidArgumentException, "generalized-alpha step lengths must be finite and positive");
    const double lag = p.alpha_f - 0.5;
    if (previous_step == step || lag == 0.0) {
        return p;
    }
    const double scale = std::max(step, previous_step);
    const double h = step / scale;
    const double previous_lag = lag * (previous_step / scale);
    const double span = (1.0 - lag) * h + previous_lag;
    p.alpha_m = (p.alpha_f * h + previous_lag) / span;
    p.gamma = (0.5 * h + previous_lag) / span;
    return p;
}

/**
 * @brief The parameters of an attempt of @p step: the one carried-rate rule
 *
 * A continued carried rate keeps the clock of its last accepted step, so the
 * parameters are those of (previous_step, step); a new rate estimate starts
 * at the current accepted state, so they are those of (step, step).  The
 * caller states whether the rate continues.
 */
[[nodiscard]] inline GeneralizedAlphaFirstOrderParams generalizedAlphaFirstOrderForAttempt(
    double rho_inf, bool continuing_rate, double previous_step, double step)
{
    return generalizedAlphaFirstOrderForStep(rho_inf, continuing_rate ? previous_step : step, step);
}

/**
 * @brief The time of a stage coordinate of a step [start, end] of length dt
 *
 * The end itself at coordinate one, so a stage at the endpoint keeps the
 * end's bits even when start + dt rounds elsewhere; start + coordinate dt
 * otherwise.
 */
[[nodiscard]] inline double stageCoordinateTime(double coordinate, double start, double dt, double end) noexcept
{
    return coordinate == 1.0 ? end : start + coordinate * dt;
}

struct GeneralizedAlphaSecondOrderParams {
    double alpha_m{0.0};
    double alpha_f{0.0};
    double gamma{0.0};
    double beta{0.0};
};

/**
 * @brief Convert spectral radius at infinity to generalized-α parameters for 2nd-order systems.
 *
 * Chung–Hulbert (1993) spectral-radius parameterization expressed in this library’s stage convention:
 *   u_stage = (1 - alpha_f) * u_n + alpha_f * u_{n+1}
 *   a_stage = (1 - alpha_m) * a_n + alpha_m * a_{n+1}
 *
 * With this convention the commonly published Chung–Hulbert parameters
 *   alpha_m^CH = (2*rho_inf - 1) / (rho_inf + 1),
 *   alpha_f^CH = rho_inf / (rho_inf + 1)
 * are transformed as:
 *   alpha_m = 1 - alpha_m^CH = (2 - rho_inf) / (1 + rho_inf)
 *   alpha_f = 1 - alpha_f^CH = 1 / (1 + rho_inf)
 *
 * The resulting (beta,gamma) match the standard second-order accuracy conditions:
 *   gamma = 1/2 + alpha_m - alpha_f
 *   beta  = 1/4 * (1 + alpha_m - alpha_f)^2
 */
[[nodiscard]] inline GeneralizedAlphaSecondOrderParams
generalizedAlphaSecondOrderFromRhoInf(double rho_inf)
{
    FE_THROW_IF(!(rho_inf >= 0.0 && rho_inf <= 1.0) || !std::isfinite(rho_inf),
                InvalidArgumentException,
                "generalizedAlphaSecondOrderFromRhoInf: rho_inf must be finite and in [0,1]");

    GeneralizedAlphaSecondOrderParams p;
    p.alpha_m = (2.0 - rho_inf) / (1.0 + rho_inf);
    p.alpha_f = 1.0 / (1.0 + rho_inf);
    p.gamma = 0.5 + p.alpha_m - p.alpha_f;
    const double c = 1.0 + p.alpha_m - p.alpha_f;
    p.beta = 0.25 * c * c;
    return p;
}

struct SecondOrderStateInitReport {
    bool initialized_velocity{false};
    bool initialized_acceleration{false};
    int velocity_points{0};
    int acceleration_points{0};
};

/**
 * @brief The finite-difference weights of initializeSecondOrderStateFromDisplacementHistory
 *
 * The Fornberg weights of the @p derivative_order derivative at the newest
 * displacement history state, on the time grid of `TimeHistory::dtHistory()`,
 * for the newest min(historyDepth(), max_points) states (weight j for
 * uHistorySpans()[j]); empty when fewer than @p min_points states exist.
 * Storage that keeps its history beside TimeHistory (the bordered global
 * DOFs) takes its rates with the same weights.
 */
[[nodiscard]] inline std::vector<double>
displacementHistoryDerivativeWeights(const TimeHistory& history,
                                     int derivative_order,
                                     int min_points,
                                     int max_points = 6)
{
    const double dt_prev = (history.dtPrev() > 0.0 && std::isfinite(history.dtPrev()))
        ? history.dtPrev()
        : history.dt();
    FE_THROW_IF(!(dt_prev > 0.0) || !std::isfinite(dt_prev), InvalidArgumentException,
                "initializeSecondOrderStateFromDisplacementHistory: dtPrev must be finite and > 0");

    const auto dt_hist = history.dtHistory();
    auto historyDt = [&](int idx) -> double {
        if (idx < 0 || idx >= static_cast<int>(dt_hist.size())) {
            return dt_prev;
        }
        const double v = dt_hist[static_cast<std::size_t>(idx)];
        if (v > 0.0 && std::isfinite(v)) {
            return v;
        }
        return dt_prev;
    };

    const int available = static_cast<int>(history.uHistorySpans().size());
    const int n_points = std::min(available, std::max(1, max_points));
    if (n_points < min_points) {
        return {};
    }

    std::vector<double> nodes;
    nodes.reserve(static_cast<std::size_t>(n_points));
    nodes.push_back(0.0);
    double accum = 0.0;
    for (int j = 1; j < n_points; ++j) {
        accum += historyDt(j - 1);
        nodes.push_back(-accum);
    }

    auto w = math::finiteDifferenceWeights(derivative_order, /*x0=*/0.0, nodes);
    FE_THROW_IF(static_cast<int>(w.size()) != n_points, InvalidArgumentException,
                "initializeSecondOrderStateFromDisplacementHistory: internal weight size mismatch");
    return w;
}

/**
 * @brief Initialize (u̇,ü) by differentiating displacement history in-place.
 *
 * Uses Fornberg finite-difference weights on the time grid implied by
 * `TimeHistory::dtHistory()`. If insufficient displacement history exists for a
 * derivative order, the corresponding output is left unchanged.
 *
 * Notes:
 * - Velocity uses at least 2 displacement states.
 * - Acceleration uses at least 3 displacement states.
 */
[[nodiscard]] inline SecondOrderStateInitReport
initializeSecondOrderStateFromDisplacementHistory(const TimeHistory& history,
                                                  std::span<Real> out_u_dot,
                                                  std::span<Real> out_u_ddot,
                                                  bool overwrite_u_dot = true,
                                                  bool overwrite_u_ddot = true,
                                                  int max_points = 6)
{
    SecondOrderStateInitReport rep;

    const auto u_hist = history.uHistorySpans();
    FE_THROW_IF(u_hist.empty(), InvalidArgumentException,
                "initializeSecondOrderStateFromDisplacementHistory: TimeHistory has no displacement history");

    FE_CHECK_ARG(out_u_dot.size() == u_hist[0].size(), "initializeSecondOrderStateFromDisplacementHistory: uDot size mismatch");
    FE_CHECK_ARG(out_u_ddot.size() == u_hist[0].size(), "initializeSecondOrderStateFromDisplacementHistory: uDDot size mismatch");

    const double dt_prev = (history.dtPrev() > 0.0 && std::isfinite(history.dtPrev()))
        ? history.dtPrev()
        : history.dt();
    FE_THROW_IF(!(dt_prev > 0.0) || !std::isfinite(dt_prev), InvalidArgumentException,
                "initializeSecondOrderStateFromDisplacementHistory: dtPrev must be finite and > 0");

    auto fillDerivative = [&](int derivative_order,
                              std::span<Real> dst,
                              int min_points,
                              int& points_used,
                              bool& flag,
                              bool overwrite) {
        if (!overwrite) {
            points_used = 0;
            return;
        }
        const auto w = displacementHistoryDerivativeWeights(history, derivative_order, min_points, max_points);
        if (w.empty()) {
            points_used = 0;
            return;
        }
        const int n_points = static_cast<int>(w.size());

        std::fill(dst.begin(), dst.end(), static_cast<Real>(0.0));
        for (int j = 0; j < n_points; ++j) {
            const auto uj = u_hist[static_cast<std::size_t>(j)];
            const double alpha = w[static_cast<std::size_t>(j)];
            for (std::size_t i = 0; i < dst.size(); ++i) {
                dst[i] += static_cast<Real>(alpha) * uj[i];
            }
        }

        points_used = n_points;
        flag = true;
    };

    fillDerivative(/*derivative_order=*/1, out_u_dot, /*min_points=*/2,
                   rep.velocity_points, rep.initialized_velocity, overwrite_u_dot);
    fillDerivative(/*derivative_order=*/2, out_u_ddot, /*min_points=*/3,
                   rep.acceleration_points, rep.initialized_acceleration, overwrite_u_ddot);

    return rep;
}

} // namespace utils
} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_TIME_STEPPING_UTILS_H
