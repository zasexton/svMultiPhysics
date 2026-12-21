/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_SYSTEMS_OPERATOR_STAGE_METADATA_H
#define SVMP_FE_SYSTEMS_OPERATOR_STAGE_METADATA_H

/**
 * @file OperatorStageMetadata.h
 * @brief Metadata of an accepted-step measurement taken at a converged
 *        operator stage: the integrator's record name, the stage times and
 *        the mesh geometry stamp the stage was evaluated on.  It is the
 *        time level the integrator issues for each attempt: stage and rate
 *        fractions, rate-stencil time, the operator's rate stencil, the
 *        integrator's capability answers and its named parameters.
 */

#include "Assembly/TimeIntegrationContext.h"
#include "Core/Types.h"
#include "Systems/SummationRounding.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace systems {

/** Rank-local mesh stamp captured with an operator-stage state snapshot. */
struct OperatorStageGeometryMetadata {
    std::uint64_t geometry_revision{0};
    std::uint64_t topology_revision{0};
    std::uint64_t ownership_revision{0};
    std::uint64_t numbering_revision{0};
    std::uint64_t field_layout_revision{0};
    std::uint64_t label_revision{0};
    std::uint64_t active_configuration_epoch{0};
    std::uint64_t coordinate_configuration_key{0};

    [[nodiscard]] friend bool operator==(
        const OperatorStageGeometryMetadata&,
        const OperatorStageGeometryMetadata&) = default;
};

/**
 * @brief What the integrator that issued a time level certifies about every
 *        attempt of its run, for the system it runs.
 *
 * Filled only by FE/TimeStepping (timestepping::operatorStageCapabilities),
 * which answers for the system's temporal order: off the orders the
 * integrator serves, no answer is true.  Consumers branch on these answers,
 * never on a scheme or on the system's temporal order.
 */
struct OperatorStageCapabilities {
    /// Every converged attempt is handed to the candidate-stage hook.
    bool observation_available{false};
    /// The stage of every attempt may be taken from the accepted endpoint
    /// (stage fraction one, no integrator parameters).
    bool endpoint_stage{false};
    /// The stage the operator evaluated at the level's stage fraction (its
    /// state bit for bit, or its rate) cannot be rebuilt from the accepted
    /// endpoint states alone (for example, the integrator carries its rate from
    /// step to step), so the stage state must be captured from the observation
    /// (also at stage fraction one); the level carries the integrator's
    /// parameters.
    bool exact_capture_required{false};
    /// The work done over each attempt may be staged at the accepted endpoint
    /// from the step's two accepted endpoint states: the stage is the endpoint,
    /// and the rate the operator applied is their difference over the step.
    bool endpoint_work_eligible{false};

    [[nodiscard]] friend bool operator==(
        const OperatorStageCapabilities&,
        const OperatorStageCapabilities&) = default;
};

/**
 * @brief Time-integrator-neutral provenance for a prospective accepted stage.
 *
 * `state_time` is the operator time and `rate_time` the time at which the
 * operator sampled its rate (step_start_time + rate_fraction dt).
 * `derivative_fields` states which entries of the supplied exact-rate vector
 * are meaningful time derivatives.
 */
struct OperatorStageMeasurementMetadata {
    /** The issuing integrator's record name, the V1 record identity. */
    std::string scheme_name{};
    int temporal_order{0};
    std::uint64_t prospective_accepted_step{0};
    std::uint64_t prospective_attempt{0};
    Real step_start_time{0.0};
    Real step_end_time{0.0};
    Real state_time{0.0};
    Real rate_time{0.0};
    Real dt{0.0};
    /** Expected rank-local stamp; deliberately excluded from MPI consensus. */
    std::optional<OperatorStageGeometryMetadata> expected_stage_geometry{};
    /**
     * Communicator-certified exact algebraic fingerprint/revision of the
     * copied operator-stage state.  The core compares the supplied token
     * across ranks but cannot independently prove the caller's certification.
     */
    std::uint64_t state_revision{0};
    /**
     * Communicator-certified exact algebraic fingerprint/revision of the
     * copied rate alias, subject to the same caller-certification boundary.
     */
    std::uint64_t rate_revision{0};
    std::vector<FieldId> derivative_fields{};
    /**
     * The stage fraction f of the step at which the operator was evaluated:
     * state_time = step_start_time + f dt (step_end_time when f is one).  A
     * stage state rebuilt from the step's endpoint states is
     * (1 - f) u_start + f u_end (timestepping::operatorStageStateAtStage).
     */
    Real stage_fraction{1.0};
    /** The step fraction at which the rate is sampled: rate_time =
     *  step_start_time + rate_fraction dt. */
    Real rate_fraction{1.0};
    /**
     * The step 1/|a_0| implied by the rate stencil at the stage, in the
     * issuing integrator's arithmetic; state_time - step_start_time for a
     * level without integrator parameters.
     */
    Real rate_stencil_time{0.0};
    /** The operator's first-derivative stencil; present only on a level
     *  issued with a candidate-stage observation. */
    std::optional<assembly::TimeDerivativeStencil> rate_stencil{};
    OperatorStageCapabilities capabilities{};
    /**
     * The issuing integrator's named parameters, in its record order; empty
     * for a level without parameters.  Filled only by FE/TimeStepping.
     * Serialization only: consumers iterate the list and never select an
     * entry by name.
     */
    std::vector<std::pair<std::string, Real>> integrator_parameters{};

    [[nodiscard]] friend bool operator==(
        const OperatorStageMeasurementMetadata&,
        const OperatorStageMeasurementMetadata&) = default;
};

/**
 * @brief Which scheme-neutral identities of a time level hold.
 *
 * Every member is evaluated; a caller tests the members it checks, in its own
 * order, and maps each failure to its own text.  "x ~ y" is
 * finiteValuesAgree(x, y, factor), with x the recorded time.
 */
struct OperatorStageTimeIdentities {
    /// step_start_time, step_end_time, state_time, rate_time and dt are finite.
    bool finite_times{false};
    /// dt > 0.
    bool positive_step{false};
    /// 0 < stage_fraction <= 1 (false for NaN).
    bool stage_fraction{false};
    /// Exact capture exactly when there are integrator parameters, and a
    /// level without parameters has both fractions equal to one.
    bool shape{false};
    /// step_end_time ~ step_start_time + dt.
    bool end_time{false};
    /// Without parameters state_time ~ step_end_time; with them
    /// state_time ~ step_start_time + stage_fraction dt.
    bool state_time{false};
    /// Without parameters rate_time ~ step_end_time; with them
    /// rate_time ~ step_start_time + rate_fraction dt.
    bool rate_time{false};
    /// Without parameters true; with them rate_stencil_time is finite and
    /// positive.
    bool rate_stencil_time{false};
};

/// The identities of @p level, with "~" at @p factor machine epsilons.
[[nodiscard]] inline OperatorStageTimeIdentities operatorStageTimeIdentities(
    const OperatorStageMeasurementMetadata& level, Real factor) noexcept
{
    const bool parameters = !level.integrator_parameters.empty();
    OperatorStageTimeIdentities identities;
    identities.finite_times =
        std::isfinite(level.step_start_time) &&
        std::isfinite(level.step_end_time) &&
        std::isfinite(level.state_time) && std::isfinite(level.rate_time) &&
        std::isfinite(level.dt);
    identities.positive_step = level.dt > Real{0.0};
    identities.stage_fraction = level.stage_fraction > Real{0.0} &&
                                level.stage_fraction <= Real{1.0};
    identities.shape =
        level.capabilities.exact_capture_required == parameters &&
        (parameters || (level.stage_fraction == Real{1.0} &&
                        level.rate_fraction == Real{1.0}));
    identities.end_time = finiteValuesAgree(
        level.step_end_time, level.step_start_time + level.dt, factor);
    identities.state_time =
        parameters
            ? finiteValuesAgree(
                  level.state_time,
                  level.step_start_time + level.stage_fraction * level.dt,
                  factor)
            : finiteValuesAgree(level.state_time, level.step_end_time,
                                factor);
    identities.rate_time =
        parameters
            ? finiteValuesAgree(
                  level.rate_time,
                  level.step_start_time + level.rate_fraction * level.dt,
                  factor)
            : finiteValuesAgree(level.rate_time, level.step_end_time,
                                factor);
    identities.rate_stencil_time =
        !parameters || (std::isfinite(level.rate_stencil_time) &&
                        level.rate_stencil_time > Real{0.0});
    return identities;
}

} // namespace systems
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_SYSTEMS_OPERATOR_STAGE_METADATA_H
