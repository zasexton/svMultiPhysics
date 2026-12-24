/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TIMESTEPPING_TIME_LOOP_H
#define SVMP_FE_TIMESTEPPING_TIME_LOOP_H

#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/LinearSolver.h"
#include "Systems/OperatorStageMetadata.h"
#include "Systems/TransientSystem.h"
#include "TimeStepping/NewtonSolver.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/StepController.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace svmp {
namespace FE {
namespace timestepping {

enum class SchemeKind : std::uint8_t {
    BackwardEuler,
    BDF2,
    ThetaMethod,
    TRBDF2,
    GeneralizedAlpha,
    Newmark,
    VSVO_BDF,
    DG0,
    DG1,
    DG,
    CG1,
    CG2,
    CG
};

enum class CollocationSolveStrategy : std::uint8_t {
    // Assemble and solve the full block system (stages * n_dofs unknowns).
    Monolithic,
    // Nonlinear block Gauss–Seidel over stages (avoids the block Jacobian).
    // Supported for temporalOrder()==1 and temporalOrder()==2 collocation.
    StageGaussSeidel
};

/**
 * Rank-local mesh identity captured with a converged operator stage: the
 * operator-stage geometry stamp, filled by
 * systems::record_support::captureOperatorStageGeometry.
 */
using CandidateStageMeshRevision = systems::OperatorStageGeometryMetadata;

/**
 * @brief Immutable snapshot of a converged time-integration operator stage.
 *
 * The state and rate vectors are copied before any endpoint reconstruction,
 * generated geometry replacement, or history rotation.  The rate vector is
 * obtained by applying the exact first-derivative stencil used by the
 * converged operator; it is meaningful only for the fields listed in
 * `time_level.derivative_fields`.  Algebraic-field entries are deliberately
 * not advertised as rates.  The const backend-vector pointers remain valid
 * only for the duration of the callback; consumers may read them through a
 * const local span or pass them to a `SystemStateView`-based evaluator that
 * creates the backend's global-indexed read view.  Every time, index and
 * stamp of the attempt is read from `time_level`.
 */
struct CandidateStageObservation {
    const backends::GenericVector* state_vector{nullptr};
    const backends::GenericVector* rate_vector{nullptr};
    /**
     * The carried rate the converged operator's first-derivative stencil read
     * for the start of the step (the third input of
     * assembly::TimeIntegrationContext::dt1_carried_rate), copied before the
     * endpoint update; null when the stencil read no carried rate.  Valid for
     * the duration of the callback, like the two vectors above.
     */
    const backends::GenericVector* start_rate_vector{nullptr};
    /**
     * The history slot (>= 1, slot k being u_history[k - 1] of a
     * systems::SystemStateView) in which the stencil read start_rate_vector; 0
     * when it read none.  Read only by CandidateStageStateView.
     */
    int start_rate_history_slot{0};
    /**
     * The bordered global DOFs' values at the converged stage
     * (FESystem::borderedGlobalValues() before the endpoint map), in index
     * order; empty for a system without bordered global fields.
     */
    std::vector<Real> bordered_stage_values{};
    /**
     * The time level the integrator issued for this attempt: the level body
     * of the issuing site (endpointTimeLevel or generalizedAlphaTimeLevel,
     * StepIntegration.h) with the run's capability row and record name,
     * plus what only the observation has: the operator's first-derivative
     * stencil (`rate_stencil`), the derivative fields and the rank-local
     * stage geometry stamp (`expected_stage_geometry`), captured before
     * `on_nonlinear_done` runs.  Consumers that combine the copied state or
     * rate with live mesh geometry must require the stamp and prove that the
     * live revisions still match.
     */
    systems::OperatorStageMeasurementMetadata time_level{};
};

/**
 * @brief While alive, history slot 2 of the bordered global DOFs of a system
 *        is their rate, as the first-order generalized-alpha stage keeps the
 *        field rate in slot 2 (FESystem::setBorderedGlobalRateInSecondSlot;
 *        the previous setting is restored).
 */
class BorderedRateInSecondSlot {
public:
    explicit BorderedRateInSecondSlot(systems::FESystem& system)
        : system_(system)
        , saved_(system.borderedGlobalRateInSecondSlot())
    {
        system_.setBorderedGlobalRateInSecondSlot(true);
    }
    ~BorderedRateInSecondSlot() { system_.setBorderedGlobalRateInSecondSlot(saved_); }
    BorderedRateInSecondSlot(const BorderedRateInSecondSlot&) = delete;
    BorderedRateInSecondSlot& operator=(const BorderedRateInSecondSlot&) = delete;

private:
    systems::FESystem& system_;
    bool saved_{false};
};

/**
 * @brief The state view at which the converged operator of a candidate-stage
 *        observation was evaluated, and the storage its spans point into
 *
 * time = level.state_time; dt = level.dt; effective_dt = level.state_time -
 * level.step_start_time when positive and finite, else level.dt (the stage
 * solve's rule); dt_prev and dt_history from @p history; u and u_vector the
 * observation's state; u_prev, u_prev2, their vectors and u_history from
 * @p history, with the observation's start_rate_vector in history slot
 * start_rate_history_slot when that is not 0; bordered_global_values the
 * observation's bordered_stage_values.  While alive, the bordered global DOFs
 * of @p system read history slot 2 as their rate exactly when
 * start_rate_history_slot is 2 (BorderedRateInSecondSlot).  Assembling an
 * operator with the attempt's integrator at view() reproduces the converged
 * residual: the view states what the operator read, so no consumer knows how
 * an integrator lays out its history.  The observation, the history and the
 * system must outlive the view.
 */
class CandidateStageStateView {
public:
    CandidateStageStateView(const CandidateStageObservation& observation,
                            const TimeHistory& history,
                            systems::FESystem& system);
    /**
     * The view at evaluation sample @p sample_index of the observation's
     * level, whose state is @p sample_state and whose bordered global DOFs'
     * values are @p sample_bordered_values: the rules above at the sample's
     * level (systems::operatorStageSampleLevel), so time is the sample's state
     * time and effective_dt follows from it, with u and u_vector the sample's
     * state and bordered_global_values the sample's values; every other
     * member as above.  Throws InvalidArgumentException for an index the
     * level does not list.  The state and the values must outlive the view.
     */
    CandidateStageStateView(const CandidateStageObservation& observation,
                            std::size_t sample_index,
                            const backends::GenericVector& sample_state,
                            std::span<const Real> sample_bordered_values,
                            const TimeHistory& history,
                            systems::FESystem& system);
    CandidateStageStateView(const CandidateStageStateView&) = delete;
    CandidateStageStateView& operator=(const CandidateStageStateView&) = delete;

    [[nodiscard]] const systems::SystemStateView& view() const noexcept { return view_; }

private:
    /// The view at @p level with the state @p state and the bordered values @p bordered, the start rate and its
    /// slot from @p observation.
    void build(const CandidateStageObservation& observation,
               const systems::OperatorStageMeasurementMetadata& level,
               const backends::GenericVector& state,
               std::span<const Real> bordered,
               const TimeHistory& history,
               systems::FESystem& system);

    std::vector<std::span<const Real>> history_slots_{};
    systems::SystemStateView view_{};
    std::optional<BorderedRateInSecondSlot> bordered_slot_{};
};

struct TimeLoopOptions {
    double t0{0.0};
    double t_end{0.0};
    double dt{0.0};
    int max_steps{1000000};

    [[nodiscard]] double nominalTimeSpan() const noexcept {
        return std::max({1., std::abs(t0), std::abs(t_end), std::abs(t_end-t0),
                         static_cast<double>(max_steps)*std::abs(dt)});
    }
    /// Completion tolerance used to decide whether the native interval admits a solve.
    [[nodiscard]] double clockTolerance() const noexcept {
        return 1000.*std::numeric_limits<double>::epsilon()*nominalTimeSpan();
    }

    bool adjust_last_step{true};
    // When adjust_last_step is enabled, absorb a terminal remainder smaller
    // than this fraction of the current step by slightly enlarging the current
    // step to land exactly on t_end. A value <= 0 disables this test; the
    // whole terminal rule is adjustStepToFinalInterval (below).
    double last_step_absorb_fraction{0.0};
    // The absorption ceiling of the run's first step (adjustStepToFinalInterval's absorption_ceiling): a
    // remainder longer than it is not absorbed by the run's first step.  0 = none.  The run rule of the first
    // step reads it, never the solve of an attempt bound to a support.
    double first_step_absorption_ceiling{0.0};

    SchemeKind scheme{SchemeKind::BackwardEuler};
    double theta{1.0};
    double trbdf2_gamma{0.5857864376269049}; // 2 - sqrt(2)

    // Generalized-α parameterization via spectral radius at infinity (ρ∞).
    // - For temporalOrder()==1, alpha_f sets the Jansen–Whiting–Hulbert state stage.
    //   The carried rate uses alpha_m and gamma for the previous and proposed step lengths.
    // - For systems with temporalOrder()==2: Chung–Hulbert generalized-α for structural dynamics.
    double generalized_alpha_rho_inf{1.0};
    // If uDot storage is missing for a first-order generalized-alpha solve,
    // estimate it from a linear system formed by selectively weighted compiled
    // time-derivative/non-time-derivative terms. This is the exact consistent-rate
    // mass solve for separable M*dt(u)+F(u) forms and a linearized startup estimate
    // for nonlinear terms that nest dt(u). Expensive or structurally singular
    // embedded-domain startup solves can disable it and use the finite-difference
    // history fallback directly.
    bool initialize_first_order_rate_from_pde{true};

    /**
     * @brief Whether the run initializes a first-order rate: the request
     *        above, applied only by the integrator that carries a first-order
     *        rate (first-order generalized-alpha); every other integrator
     *        ignores the request.
     */
    [[nodiscard]] bool initializesFirstOrderRate() const noexcept
    {
        return scheme == SchemeKind::GeneralizedAlpha && initialize_first_order_rate_from_pde;
    }

    // Newmark-β family parameters (structural dynamics).
    // - For systems with temporalOrder()==2, TimeLoop uses a displacement-only Newmark-β update
    //   and requires `TimeHistory` to store velocity/acceleration (`uDot`, `uDDot`).
    // - For systems with temporalOrder()<=1, SchemeKind::Newmark is treated as an alias of
    //   Crank–Nicolson (θ=0.5).
    double newmark_beta{0.25};
    double newmark_gamma{0.5};

    // cG/dG in time (collocation equivalents for first-order systems).
    // For SchemeKind::DG: degree k => (k+1)-stage Radau IIA (order 2k+1).
    // For SchemeKind::CG: degree k => k-stage Gauss collocation (order 2k).
    int dg_degree{1};
    int cg_degree{2};
    CollocationSolveStrategy collocation_solve{CollocationSolveStrategy::Monolithic};
    int collocation_max_outer_iterations{4};
    double collocation_outer_tolerance{0.0}; // 0 disables convergence-based early exit

    NewtonOptions newton{};

    // Optional adaptive step-size controller. If null, TimeLoop uses a fixed dt
    // (with optional last-step adjustment) and throws on nonlinear failure.
    // In distributed runs every decision and failure returned by the controller
    // must be communicator-identical/collective; TimeLoop cannot reconcile
    // rank-divergent retry, rejection, or acceptance decisions.
    std::shared_ptr<StepController> step_controller{};
};

/**
 * @brief Time-loop callbacks and their distributed execution contract.
 *
 * Every rank in the active FE communicator must install the same callback
 * set. Callbacks that execute communicator operations must enter them in the
 * same order, and callbacks that affect acceptance must return the same
 * decision or fail collectively. In particular,
 * `on_step_candidate_discarded` must not throw, while
 * `on_before_step_accept` and `on_step_commit_ready` must coordinate any
 * failure before returning or throwing. TimeLoop explicitly coordinates
 * rank-local `on_candidate_stage` and `on_step_candidate_ready` exceptions
 * and decisions, but it cannot recover peers already blocked inside an
 * asymmetric user-callback collective.
 */
/**
 * @brief What the loop will do next, handed to TimeLoopCallbacks::on_step_completed.
 *
 * `next_dt` is the step size the next step will attempt before any adjustment
 * to the final interval (the controller's decision, or TimeLoopOptions::dt for
 * fixed steps); `next_order` the next variable order (0 when the scheme has
 * none); `step_index` the accepted step count of the history.
 */
struct StepResume {
    double next_dt{0.0};
    int next_order{0};
    int step_index{0};
};

/**
 * @brief The algebra of one support: a backend factory and a linear solver
 *        created for its DOF layout.
 */
struct AttemptAlgebra {
    std::unique_ptr<backends::BackendFactory> factory{};
    std::unique_ptr<backends::LinearSolver> linear{};
};

/**
 * @brief A support built for one attempt: the system's installed DOF layout,
 *        an algebra created for it and the history transferred to it.
 *
 * The system's installed layout is the support's layout when the support is
 * handed to the time loop.  `discard` restores the support installed before
 * this one and must not throw; `adopt` publishes the support once the host
 * holds it.  The history is destroyed before the algebra that made its
 * vectors.
 */
struct AttemptSupport {
    AttemptAlgebra algebra{};
    TimeHistory history{};
    std::function<void()> discard{};
    std::function<void()> adopt{};
};

/// What a support provider decides instead of a support.
enum class AttemptRefusalKind : std::uint8_t {
    Correct,  ///< retry the same interval with a corrected support (no controller retry)
    Reject,   ///< the step controller decides; a run without one throws std::runtime_error(message)
    Propose,  ///< retry at proposed_interval (no controller retry; caps the step's later attempts)
    Stop      ///< end the run with a failure report carrying the message
};

/**
 * @brief A provider's refusal of an attempt.
 *
 * `observed_as` is what rejection observers see; with none the attempt is
 * refused before it opens and nothing is observed.  `message` is the text of
 * the run's report or exception (data of the provider).  `proposed_interval`
 * is the interval of a Propose refusal; `solved` the solve of a refused
 * attempt, when it had one.
 */
struct AttemptRefusal {
    AttemptRefusalKind kind{AttemptRefusalKind::Reject};
    std::optional<StepRejectReason> observed_as{StepRejectReason::CutTopologyChanged};
    std::string message{};
    std::optional<double> proposed_interval{};
    std::optional<NewtonReport> solved{};
};

/**
 * @brief What the time loop hands a support provider when an attempt opens.
 *
 * `level` is the attempt's request level: nextAttemptTimeLevel for the
 * attempt's request step and end, with the solve ordinal as its attempt word.
 * `committed` is the host's accepted history.  `clock_tolerance` is the clock
 * tolerance of the attempt as a one-step run on its interval
 * (TimeLoopOptions::clockTolerance), `controlled` whether the run has a step
 * controller, `proposed_interval` whether the attempt's interval is the
 * step's active proposal, and `correction` the number of same-interval
 * corrections before the attempt.
 */
struct AttemptSupportRequest {
    const systems::OperatorStageMeasurementMetadata& level;
    const TimeHistory& committed;
    double clock_tolerance{0.0};
    bool controlled{false};
    bool proposed_interval{false};
    int correction{0};
};
using AttemptSupportDecision = std::variant<AttemptSupport, AttemptRefusal>;

/**
 * @brief An endpoint support, in phases around the time loop's endpoint
 *        constraint update.
 *
 * `discard` undoes a partial install until `transfer` has returned;
 * `transfer` returns the endpoint support (its algebra and the history
 * transferred to it); `confirm`, when set, runs once the endpoint support is
 * presented and may refuse it.
 */
struct EndpointSupportPlan {
    std::function<void()> discard{};
    std::function<AttemptSupport()> transfer{};
    std::function<std::optional<AttemptRefusal>()> confirm{};
};
/// The stage is the endpoint (monostate), an endpoint support plan, or a refusal.
using EndpointSupportDecision = std::variant<std::monostate, EndpointSupportPlan, AttemptRefusal>;

/// Which support of an attempt was installed.
enum class AttemptSupportRole : std::uint8_t {
    Stage,     ///< bound for the attempt's solve; the time loop ran its layout set-up on it
    Endpoint   ///< presented from the endpoint transfer to the end of commit-ready; never solved on
};

/**
 * @brief The read-only facts of one support installation, handed to
 *        TimeLoopCallbacks::on_support_installed.
 *
 * `epoch` is 1 for the first support a run installs and one more for each
 * later one, of either role.  A discard, rollback, restoration or retry never
 * takes the count back, so two installations of one run never share an
 * epoch.  `step` and `attempt` are the prospective accepted step and the
 * solve ordinal of the attempt's request level (the words the time loop
 * issues); `correction` counts the same-interval corrections before the
 * attempt.
 */
struct SupportInstallation {
    std::uint64_t epoch{0};
    AttemptSupportRole role{AttemptSupportRole::Stage};
    std::uint64_t step{0};
    std::uint64_t attempt{0};
    int correction{0};
};

struct TimeLoopCallbacks {
    /**
     * @brief Open an attempt: the history holds the attempt's interval and the accepted state as its candidate.
     *
     * The attempts a step opens are numbered from 0 in the order they open: the attempt's solve ordinal, which is
     * the attempt word (`prospective_attempt`) of every level the loop issues for it.  @ref on_dt_updated's
     * `attempt_index` counts the step controller's retries instead; the two are equal while every attempt a step
     * opens is a controller retry.
     */
    std::function<void(const TimeHistory&)> on_step_start{};
    /**
     * @brief Optional hook run after step-start history reset and before the physics solve.
     *
     * This is the documented moving-domain insertion point for prescribed/ALE
     * mesh motion at the accepted time level t + dt. The hook runs before
     * `TransientSystem::beginTimeStep()` and before nonlinear iteration/assembly,
     * so geometry-change notifications can invalidate FE caches before use.
     * Remeshing, checkpoint, and output remain later application responsibilities:
     * they should observe the accepted geometry after the nonlinear solve commits.
     *
     * Return false to reject the attempted step before physics assembly.
     */
    std::function<bool(TimeHistory&, double solve_time, double dt)> on_before_physics_solve{};
    std::function<void(const TimeHistory&, const NewtonReport&)> on_nonlinear_done{};
    /**
     * @brief Optional hook run after a nonlinear solve has produced a converged
     * candidate state in `TimeHistory::u()` and before adaptive acceptance or
     * time-history commit.
     *
     * Return false to reject the converged candidate as `ErrorTooLarge`.
     * Adaptive runs retry through the configured StepController; fixed-step
     * runs throw because there is no retry policy.
     */
    std::function<bool(TimeHistory&, const NewtonReport&)> on_before_step_accept{};
    /**
     * @brief Roll back state staged by @ref on_before_step_accept or
     * @ref on_candidate_stage.
     *
     * The hook runs before accepted-state regeneration whenever a prepared
     * candidate is discarded by an adaptive decision or endpoint failure.
     * It must be safe to call after a partially completed preparation hook.
     */
    std::function<void(TimeHistory&)> on_step_candidate_discarded{};
    /**
     * @brief Commit state staged by @ref on_before_step_accept or
     * @ref on_candidate_stage.
     *
     * This hook runs after every retry decision and endpoint finalization,
     * immediately before the first irreversible system acceptance operation.
     */
    std::function<void(TimeHistory&)> on_step_commit_ready{};
    std::function<void(TimeHistory&)> on_step_accepted{};

    std::function<void(const TimeHistory&, StepRejectReason, const NewtonReport&)> on_step_rejected{};
    /// A step controller's decision of the next step; `attempt_index` is the controller's retries in the step
    /// (StepAttemptInfo::attempt_index), not the solve ordinal of @ref on_step_start.
    std::function<void(double old_dt, double new_dt, int step_index, int attempt_index)> on_dt_updated{};
    /**
     * @brief Observe a converged operator stage before endpoint finalization.
     *
     * This hook is supported when the run's integrator observes the attempts
     * of the system (`observation_available` of operatorStageCapabilities for
     * the options and the system's temporal order): today Backward Euler, the
     * explicit `SchemeKind::DG0` route and first-order generalized-alpha, on
     * temporal-order-one systems. It runs before @ref on_before_step_accept. The
     * observer must only stage rollback-capable data: clear it from @ref
     * on_step_candidate_discarded, validate it without publishing from @ref
     * on_step_commit_ready, and publish accepted semantic history only from
     * @ref on_step_accepted after system and history acceptance complete.
     * Installing this hook automatically arms the rollback-capable candidate
     * transaction boundaries, even when @ref on_before_step_accept is unset.
     * Rank-local exceptions from this observer are coordinated by TimeLoop
     * before rollback; the discard and commit callbacks remain subject to the
     * distributed callback contract above.
     */
    std::function<void(const CandidateStageObservation&)>
        on_candidate_stage{};
    /**
     * @brief Final reversible acceptance gate for a projected endpoint.
     *
     * The hook runs after endpoint reconstruction, constraint projection, and
     * generated-state synchronization, but before auxiliary accepted-event
     * finalization, before the adaptive controller records acceptance, before
     * @ref on_step_commit_ready, and before any system/history commit. Return
     * no value to accept or a typed reason to reject. TimeLoop coordinates
     * callback presence, rank-local exceptions, and the returned decision on
     * the active FE communicator. A rejection follows the ordinary bounded
     * retry path; fixed-step runs restore the candidate and then fail.
     *
     * The callback may stage only rollback-capable state. Such state must be
     * cleared by @ref on_step_candidate_discarded and may be published only
     * after the gate accepts through the existing commit/accepted hooks.
     */
    std::function<std::optional<StepRejectReason>(
        TimeHistory&, const NewtonReport&)>
        on_step_candidate_ready{};
    /**
     * @brief Observe a fully accepted step (the checkpoint point).
     *
     * Runs once per accepted step, after @ref on_step_accepted and after the
     * loop's final projection of the accepted state, with the history exactly
     * as the next step will start from it and the loop's next step size and
     * order. A checkpoint written here (TimeHistoryCheckpoint.h) restarts the
     * run exactly. Every rank must install it (it is usually collective).
     */
    std::function<void(const TimeHistory&, const StepResume&)> on_step_completed{};

    /**
     * @name Attempt supports
     *
     * A support provider installs the three hooks below, all or none, and
     * only through the run overload that owns the host's algebra.  Before an
     * attempt opens, the provider builds the attempt's support (DOF layout,
     * history and algebra) or refuses the attempt.  The time loop binds the
     * attempt to the support: it solves on the support's history and algebra,
     * which the host holds during every hook, and restores the host's
     * accepted support on every path that discards the attempt.  At the final
     * candidate gate the provider may refuse the converged stage for a
     * same-interval correction, then move it to an endpoint support.  An
     * accepted support is adopted by the host before acceptance is published.
     * Like on_step_candidate_ready, the gate-time hooks enable the final
     * candidate gate.  Every rank refuses alike; the time loop agrees on each
     * refusal before it acts.  Corrections and proposals consume no
     * controller retry, and the time loop does not bound them: the provider
     * bounds the corrections and proposals of a step, and refuses with Reject
     * or Stop at its bound.
     * @{
     */
    /// Build the support of the attempt @p request describes, or refuse the attempt.
    std::function<AttemptSupportDecision(const AttemptSupportRequest&)> on_attempt_support{};
    /// Refuse the converged stage for a same-interval correction, or accept it (no value).
    std::function<std::optional<AttemptRefusal>(const TimeHistory&, const NewtonReport&)> on_stage_correction{};
    /// Move the converged stage held by the history to an endpoint support, for the attempt's request level.
    std::function<EndpointSupportDecision(TimeHistory& pending,
                                          const systems::OperatorStageMeasurementMetadata& level)>
        on_endpoint_support{};
    /**
     * @brief Observe that a support was installed for the current attempt.
     *
     * Called once per installation, on every rank, after the support is
     * complete (the system's layout and the host's history and algebra are the
     * support's) and before any other hook runs on it: the stage support
     * before the attempt's on_step_start, an endpoint support before its
     * confirmation and the gate hooks presented on it.  Never called in a run
     * without a support provider, and never for a discard, rollback or
     * restoration.  The observer may read the host and create its own
     * resources from the host's algebra; it changes no support, history,
     * algebra or installed layout.  It must coordinate any failure before it
     * throws, as on_before_step_accept and on_step_commit_ready must.
     */
    std::function<void(const SupportInstallation&)> on_support_installed{};
    /** @} */
};

struct TimeLoopReport {
    bool success{true};
    int steps_taken{0};
    double final_time{0.0};
    std::string message{};
};

class TimeLoop {
public:
    explicit TimeLoop(TimeLoopOptions options);

    [[nodiscard]] const TimeLoopOptions& options() const noexcept { return options_; }

    /// Runs on the caller's history and algebra; refuses the support hooks.
    [[nodiscard]] TimeLoopReport run(systems::TransientSystem& transient,
                                     const backends::BackendFactory& factory,
                                     backends::LinearSolver& linear,
                                     TimeHistory& history,
                                     const TimeLoopCallbacks& callbacks = {}) const;

    /**
     * @brief Runs on the host's owners of the history and algebra.
     *
     * Without support hooks this is the run above on @p history, @p *factory
     * and @p *linear.  With them, nothing is solved on the host's accepted
     * support: each attempt is solved on the support the provider builds for
     * it, which the host holds during every hook of the attempt, and an
     * accepted support (its history and algebra) is adopted into the host's
     * owners.
     */
    [[nodiscard]] TimeLoopReport run(systems::TransientSystem& transient,
                                     std::unique_ptr<backends::BackendFactory>& factory,
                                     std::unique_ptr<backends::LinearSolver>& linear,
                                     TimeHistory& history,
                                     const TimeLoopCallbacks& callbacks = {}) const;

private:
    struct HostOwners;
    /// The one body of both runs; @p host_owners is null for the run on the caller's algebra.
    [[nodiscard]] TimeLoopReport run(systems::TransientSystem& transient,
                                     const backends::BackendFactory& factory,
                                     backends::LinearSolver& linear,
                                     TimeHistory& history,
                                     const TimeLoopCallbacks& callbacks,
                                     HostOwners* host_owners) const;

    TimeLoopOptions options_;
};

/// Reapply endpoint constraints after a reconstructed first-order endpoint
/// and its rate have been transferred to another FE layout, and correct the
/// carried rate by the constraint change over the rate-update interval of
/// @p level, the time level the integrator issued for the attempt
/// (timeLevelRateUpdateInterval). Fields without a time derivative carry no
/// rate. Previous solution slots stay at their own times.
void distributeTransferredEndpoint(systems::FESystem& system, TimeHistory& history,
                                   const systems::OperatorTag& residual_op,
                                   const systems::OperatorStageMeasurementMetadata& level);

/// The step of an attempt from @p time with the proposed step @p dt toward
/// @p end: the one terminal rule of a schedule, used by every run whatever its
/// integrator.  With `options.adjust_last_step` off, @p dt is kept.  Otherwise
/// the attempt takes the remainder `end - time` when
///  - the remainder is shorter than @p dt (no overshoot);
///  - the remainder exceeds @p dt by at most
///    `options.last_step_absorb_fraction` of @p dt; or
///  - the landing `time + dt` misses @p end by at most
///    `options.clockTolerance()`.  A landing equal to @p end keeps @p dt.
/// A positive @p absorption_ceiling keeps @p dt whenever the remainder exceeds
/// it; a run passes its first-step ceiling on its first step only (0 = none).
/// A caller solves a step equal to the remainder at @p end.
[[nodiscard]] double adjustStepToFinalInterval(const TimeLoopOptions& options, double time, double dt,
                                               double end, double absorption_ceiling) noexcept;

} // namespace timestepping
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_TIMESTEPPING_TIME_LOOP_H
