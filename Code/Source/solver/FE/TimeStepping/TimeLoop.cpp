/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "TimeStepping/TimeLoop.h"
#include "Systems/CellLocalCondensation.h"

#include "Backends/Interfaces/DofPermutation.h"
#include "Core/FEException.h"
#include "Math/FiniteDifference.h"
#include "Sparsity/DistributedSparsityPattern.h"
#include "Sparsity/SparsityPattern.h"
#include "Systems/ExactAccumulator.h"
#include "Systems/FieldBinding.h"
#include "Systems/MeshBoundaryRecordSupport.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemsExceptions.h"
#include "TimeStepping/GeneralizedAlpha.h"
#include "TimeStepping/CollocationMethods.h"
#include "TimeStepping/ConstantStepRequirement.h"
#include "TimeStepping/MovingMeshTimeIntegration.h"
#include "TimeStepping/MultiStageScheme.h"
#include "TimeStepping/NewmarkBeta.h"
#include "TimeStepping/OverlappingFieldInitialization.h"
#include "TimeStepping/StepIntegration.h"
#include "TimeStepping/TimeSteppingUtils.h"
#include "TimeStepping/VSVO_BDF_Controller.h"
#include "Core/Logger.h"
#include "Core/EnvironmentNames.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cmath>
#include <exception>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(FE_HAS_MPI) && FE_HAS_MPI
#include <mpi.h>
#endif

namespace svmp {
namespace FE {
namespace timestepping {

namespace {

/// The workspace matrix for a monolithic assembly of @p op: the workspace's
/// own matrix, or, when @p op condenses cell-local fields (its Newton matrix
/// then holds no cell-local coupling), a matrix on the operator's monolithic
/// pattern kept in @p holder.
backends::GenericMatrix& monolithicWorkspaceMatrix(const systems::FESystem& sys,
                                                   const systems::OperatorTag& op,
                                                   NewtonWorkspace& workspace,
                                                   std::unique_ptr<backends::GenericMatrix>& holder)
{
    if (sys.cellLocalCondensation(op) == nullptr) {
        return *workspace.jacobian;
    }
    FE_CHECK_NOT_NULL(workspace.factory, "TimeLoop: workspace factory for a monolithic matrix");
    const auto& factory = *workspace.factory;
    const auto* dist = sys.distributedSparsityIfAvailable(op);
    holder = (dist != nullptr && factory.backendKind() != backends::BackendKind::Eigen)
                 ? factory.createMatrix(*dist)
                 : factory.createMatrix(sys.sparsity(op));
    return *holder;
}

class StepCandidateRollbackGuard {
public:
    explicit StepCandidateRollbackGuard(std::function<void()> rollback)
        : rollback_(std::move(rollback))
    {
    }

    StepCandidateRollbackGuard(const StepCandidateRollbackGuard&) = delete;
    StepCandidateRollbackGuard& operator=(
        const StepCandidateRollbackGuard&) = delete;

    ~StepCandidateRollbackGuard()
    {
        if (!armed_) {
            return;
        }
        try {
            discard();
        } catch (...) {
        }
    }

    void arm() noexcept { armed_ = true; }
    [[nodiscard]] bool armed() const noexcept { return armed_; }

    void discard()
    {
        if (!armed_) {
            return;
        }
        armed_ = false;
        if (rollback_) {
            rollback_();
        }
    }

    void release() noexcept { armed_ = false; }

private:
    std::function<void()> rollback_{};
    bool armed_{false};
};

[[nodiscard]] std::pair<int, int> candidateCallbackValueMinMax(
    const systems::FESystem& system,
    int local_value)
{
    // Every int is exact in a double, so the double minimum and maximum are
    // the int ones.
    const auto comm = systems::activeCollectiveCommunicator(system.dofHandler());
    return {static_cast<int>(systems::collectiveMinDouble(local_value, comm)),
            static_cast<int>(systems::collectiveMaxDouble(local_value, comm))};
}

[[nodiscard]] std::pair<bool, bool> candidateStageBooleanMinMax(
    const systems::FESystem& system,
    bool local_value)
{
    const auto [minimum, maximum] = candidateCallbackValueMinMax(
        system, local_value ? 1 : 0);
    return {minimum != 0, maximum != 0};
}

[[nodiscard]] int candidateCallbackBitwiseOr(
    const systems::FESystem& system,
    int local_mask)
{
#if defined(FE_HAS_MPI) && FE_HAS_MPI
    const auto comm = systems::activeCollectiveCommunicator(system.dofHandler());
    if (comm.isParallel()) {
        int global_mask = 0;
        MPI_Allreduce(&local_mask, &global_mask, 1, MPI_INT, MPI_BOR,
                      comm.native());
        return global_mask;
    }
#else
    static_cast<void>(system);
#endif
    return local_mask;
}

// ---------------------------------------------------------------------------
// The bordered global DOFs (D54) keep their history in the system; the time
// loop moves it with the field history.
// ---------------------------------------------------------------------------

// The first rates of the bordered global DOFs from their history slots, with
// the weights of the field rates
// (utils::initializeSecondOrderStateFromDisplacementHistory); zero without
// enough history and for the DOFs without a time derivative.
void initializeBorderedRatesFromHistory(systems::FESystem& system, const TimeHistory& history)
{
    if (!system.hasBorderedGlobalFields()) {
        return;
    }
    const auto n = static_cast<std::size_t>(system.numBorderedGlobalDofs());
    std::vector<Real> rates(n, Real(0.0));
    const auto w = utils::displacementHistoryDerivativeWeights(history, /*derivative_order=*/1, /*min_points=*/2);
    if (!w.empty()) {
        FE_THROW_IF(static_cast<int>(w.size()) > system.borderedGlobalHistoryDepth(), systems::InvalidStateException,
                    "TimeLoop: the first rates read " + std::to_string(w.size()) +
                        " history states and the bordered global DOFs keep " +
                        std::to_string(system.borderedGlobalHistoryDepth()));
        const bool rate_in_second_slot = system.borderedGlobalRateInSecondSlot();
        system.setBorderedGlobalRateInSecondSlot(false);
        for (std::size_t j = 0; j < w.size(); ++j) {
            const auto slot = system.borderedGlobalHistoryValues(static_cast<int>(j + 1u));
            const double alpha = w[j];
            for (std::size_t i = 0; i < n; ++i) {
                rates[i] += static_cast<Real>(alpha) * slot[i];
            }
        }
        system.setBorderedGlobalRateInSecondSlot(rate_in_second_slot);
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (!system.borderedGlobalDofIsTimeDependent(static_cast<GlobalIndex>(i))) {
            rates[i] = Real(0.0);
        }
    }
    system.setBorderedGlobalRates(rates);
}

// The first rates of the bordered global DOFs from the PDE, after the field
// rates: the rows of the global fields of the dt-only system
//   Ct uDot_field + D uDot_global = -c g
// with the bordered blocks of its assembly (D the dt-only Jacobian of the
// global rows, g their residual without dt terms).  The field rows must not
// depend on the global rates (B = 0), which holds when no field row holds
// dt() of a global field; the solve is then the in-matrix solve by blocks.
// A global field without a time derivative, or a row with no rate term,
// takes a zero rate, as the in-matrix rows do.
void initializeBorderedRatesFromPde(systems::FESystem& system,
                                    const backends::GenericVector& field_rates,
                                    double c)
{
    if (!system.hasBorderedGlobalFields()) {
        return;
    }
    const auto& bc = system.borderedCoupling();
    const auto nf = bc.n_field_dofs;
    const auto na = static_cast<std::size_t>(bc.n_aux);
    FE_THROW_IF(!bc.active || na != static_cast<std::size_t>(system.numBorderedGlobalDofs()) ||
                    bc.B.size() != nf * na || bc.Ct.size() != na * nf || bc.D.size() != na * na ||
                    bc.g.size() != na,
                systems::InvalidStateException,
                "TimeLoop: the bordered blocks of the first-rate system do not match the bordered global DOFs");
    FE_THROW_IF(std::any_of(bc.B.begin(), bc.B.end(), [](Real v) { return v != Real(0.0); }),
                NotImplementedException,
                "TimeLoop: the first rates from the PDE solve the field rows without the bordered global "
                "rates, and a field row holds dt() of a global field; initialize the rates from the history "
                "(initialize_first_order_rate_from_pde = false) or use the InMatrix lowering");

    // Ct uDot_field, row by row: the owned field DOFs of every rank, summed exactly.
    const auto view = const_cast<backends::GenericVector&>(field_rates).createGhostedReadView();
    FE_CHECK_NOT_NULL(view.get(), "TimeLoop: first-rate read view");
    const auto& owned = system.dofHandler().getPartition().locallyOwned();
    std::vector<systems::ExactAccumulator> ct_rate(na);
    for (const auto k : owned) {
        const auto rate = view->getVectorEntry(k);
        for (std::size_t i = 0; i < na; ++i) {
            ct_rate[i].add(static_cast<double>(bc.Ct[i * nf + static_cast<std::size_t>(k)] * rate));
        }
    }
    const auto ct_sums = systems::collectiveExactSums(
        ct_rate, systems::activeCollectiveCommunicator(system));

    std::vector<std::size_t> rows;
    for (std::size_t i = 0; i < na; ++i) {
        if (!system.borderedGlobalDofIsTimeDependent(static_cast<GlobalIndex>(i))) {
            continue;
        }
        bool any_rate_term = false;
        for (std::size_t j = 0; j < na; ++j) {
            any_rate_term = any_rate_term || bc.D[i * na + j] != Real(0.0);
        }
        if (any_rate_term) {
            rows.push_back(i);
        }
    }
    const auto m = rows.size();
    std::vector<double> a(m * m, 0.0);
    std::vector<double> x(m, 0.0);
    for (std::size_t r = 0; r < m; ++r) {
        const auto i = rows[r];
        for (std::size_t q = 0; q < m; ++q) {
            a[r * m + q] = static_cast<double>(bc.D[i * na + rows[q]]);
        }
        x[r] = static_cast<double>(bc.g[i] * static_cast<Real>(-c)) - ct_sums[i];
    }
    // Gaussian elimination with partial pivoting on the replicated block.
    for (std::size_t col = 0; col < m; ++col) {
        std::size_t pivot = col;
        for (std::size_t r = col + 1; r < m; ++r) {
            if (std::abs(a[r * m + col]) > std::abs(a[pivot * m + col])) {
                pivot = r;
            }
        }
        FE_THROW_IF(a[pivot * m + col] == 0.0, systems::InvalidStateException,
                    "TimeLoop: the rate block of the bordered global DOFs is singular");
        if (pivot != col) {
            for (std::size_t q = 0; q < m; ++q) {
                std::swap(a[col * m + q], a[pivot * m + q]);
            }
            std::swap(x[col], x[pivot]);
        }
        for (std::size_t r = col + 1; r < m; ++r) {
            const double f = a[r * m + col] / a[col * m + col];
            for (std::size_t q = col; q < m; ++q) {
                a[r * m + q] -= f * a[col * m + q];
            }
            x[r] -= f * x[col];
        }
    }
    for (std::size_t r = m; r-- > 0;) {
        for (std::size_t q = r + 1; q < m; ++q) {
            x[r] -= a[r * m + q] * x[q];
        }
        x[r] /= a[r * m + r];
    }
    std::vector<Real> rates(na, Real(0.0));
    for (std::size_t r = 0; r < m; ++r) {
        rates[rows[r]] = static_cast<Real>(x[r]);
    }
    system.setBorderedGlobalRates(rates);
}

// Communicator-wide AND of a rank-local flag, for the decisions taken after a
// failed attempt.  It reduces on FESystem::activeMpiCommunicator(), which
// stays valid after a failed rebuild left the system without a setup (the
// helpers above use the communicator of the DOF handler that setup() owns).
[[nodiscard]] bool trueOnEveryActiveRank(const systems::FESystem& system,
                                         bool local_value)
{
    return !systems::collectiveAnyTrue(
        !local_value, systems::activeCollectiveCommunicator(system));
}

// Message of an exception captured from a failed attempt.
[[nodiscard]] std::string failedAttemptMessage(
    const std::exception_ptr& failure)
{
    if (!failure) {
        return "none";
    }
    try {
        std::rethrow_exception(failure);
    } catch (const FEException& error) {
        return error.message();
    } catch (const std::exception& error) {
        return error.what();
    } catch (...) {
        return "non-standard exception";
    }
}

// Stops the run after a failed attempt whose accepted state could not be
// restored.  The message names the failure of the attempt first (the cause),
// then why the accepted state is unavailable; the exception of the attempt,
// when there is one, is nested.
[[noreturn]] void throwUnrestorableAttemptFailure(
    const std::string& attempt_failure,
    const std::string& restore_problem,
    const std::exception_ptr& nested_failure)
{
    const std::string message =
        "TimeLoop: the failed step could not be rolled back to the accepted "
        "state, so the run stops without a retry. Step failure: " +
        attempt_failure + " (" + restore_problem + ")";
    if (nested_failure) {
        try {
            std::rethrow_exception(nested_failure);
        } catch (...) {
            std::throw_with_nested(systems::InvalidStateException(message));
        }
    }
    throw systems::InvalidStateException(message);
}

/// Distributes the constraints into every stored solution.  Only for a fresh
/// start, where all slots hold the initial state at the constraint time.
void updateGhostsAndDistributeHistory(const constraints::AffineConstraints& constraints,
                                      TimeHistory& history)
{
    history.updateGhosts();
    if (constraints.empty()) {
        return;
    }

    constraints.distribute(history.u());
    for (int k = 1; k <= history.historyDepth(); ++k) {
        constraints.distribute(history.uPrevK(k));
    }
}

/// Distributes constraints evaluated at the accepted time t_n into u and u_n
/// at stage entry.  Older slots hold values of their own times and keep them.
void updateGhostsAndDistributeAcceptedState(const constraints::AffineConstraints& constraints,
                                            TimeHistory& history)
{
    history.updateGhosts();
    if (constraints.empty()) {
        return;
    }

    constraints.distribute(history.u());
    constraints.distribute(history.uPrev());
}

/// Adds the inhomogeneity rate g_dot(t) to the constrained entries of a rate
/// vector that already holds the homogeneous part W u_dot_m, so each slave
/// carries the rate of its line.  g_dot comes from the constraint values at
/// t, t + dt/2 and t + dt (exact for quadratic data); the constraints are left
/// evaluated at t.  Collective.
void addConstraintInhomogeneityRates(systems::FESystem& system,
                                     backends::GenericVector& rate,
                                     double t,
                                     double dt, double end_time)
{
    if (!candidateStageBooleanMinMax(system, system.constraintDependencyDeclaration().value.time).second) {
        return;
    }
    const auto values_at = [&system, dt](double time) {
        system.updateConstraints(time, dt);
        std::vector<std::pair<GlobalIndex, double>> values;
        system.constraints().forEach([&values](const auto& line) {
            values.emplace_back(line.slave_dof, line.inhomogeneity);
        });
        std::sort(values.begin(), values.end());
        return values;
    };
    const auto g_end = values_at(end_time);
    const auto g_mid = values_at(t + 0.5 * dt);
    const auto g_begin = values_at(t);
    FE_THROW_IF(g_end.size() != g_begin.size() || g_mid.size() != g_begin.size(),
                systems::InvalidStateException,
                "TimeLoop: time-dependent constraint values changed the constrained DOFs over the first step");

    auto view = rate.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "TimeLoop: constraint rate view");
    const auto& owned = system.dofHandler().getPartition().locallyOwned();
    view->beginAssemblyPhase();
    for (std::size_t i = 0; i < g_begin.size(); ++i) {
        const auto slave = g_begin[i].first;
        FE_THROW_IF(g_end[i].first != slave || g_mid[i].first != slave, systems::InvalidStateException,
                    "TimeLoop: time-dependent constraint values changed the constrained DOFs over the first step");
        const double g_dot = (-3.0 * g_begin[i].second + 4.0 * g_mid[i].second - g_end[i].second) / dt;
        if (g_dot != 0.0 && owned.contains(slave)) {
            view->addVectorEntry(slave, view->getVectorEntry(slave) + static_cast<Real>(g_dot),
                                 assembly::AddMode::Insert);
        }
    }
    view->finalizeAssembly();
}

/// Add the rate residual induced by prescribed data before eliminating its
/// columns. For a mass operator this adds M_fc g_dot to the free equations.
void addPrescribedRateResidual(systems::FESystem& system, const backends::BackendFactory& factory,
                               const systems::AssemblyRequest& request, const systems::SystemStateView& initial,
                               const assembly::TimeIntegrationContext& mass_context, backends::GenericVector& residual,
                               double end_time)
{
    auto lift = factory.createVector(residual.size());
    lift->zero();
    addConstraintInhomogeneityRates(system, *lift, initial.time, initial.dt, end_time);
    if (lift->norm() == 0.0) {
        return;
    }
    lift->updateGhosts();
    auto response = factory.createVector(residual.size());
    auto context = mass_context;
    // The current state and its previous value coincide at startup. Slot two
    // supplies the physical rate, independently of the generalized-alpha parameters.
    context.dt1->a = {context.dt1->coeff(0), -context.dt1->coeff(0), Real{1}};
    if (context.dt1_carried_rate.has_value()) {
        context.dt1_carried_rate->a = context.dt1->a;
    }
    auto state = initial;
    state.time_integration = &context;
    std::vector<std::span<const Real>> history(initial.u_history.begin(), initial.u_history.end());
    state.u_history = history;
    const auto evaluate = [&](const backends::GenericVector& rate) {
        state.u_prev2 = rate.localSpan();
        state.u_prev2_vector = &rate;
        history[1] = state.u_prev2;
        auto view = response->createAssemblyView();
        const auto result = system.assemble(request, state, nullptr, view.get());
        FE_THROW_IF(!result.success, FEException, "TimeLoop: prescribed rate assembly failed: " + result.error_message);
        return std::as_const(*response).localSpan();
    };
    const auto at_zero = evaluate(*initial.u_prev2_vector);
    const std::vector<Real> baseline(at_zero.begin(), at_zero.end());
    const auto at_lift = evaluate(*lift);
    auto target = residual.localSpan();
    FE_CHECK_ARG(target.size() == at_lift.size() && baseline.size() == at_lift.size(),
                 "TimeLoop: inconsistent prescribed rate residual layout");
    for (std::size_t i = 0; i < target.size(); ++i) {
        target[i] += at_lift[i] - baseline[i];
    }
}

/// Imposes the interpolant of the endpoint constraint values at a one-step
/// stage time while alive (FESystem::ConstraintStageInterpolation).
class StageConstraintInterpolationScope {
public:
    StageConstraintInterpolationScope(systems::FESystem& system,
                                      double stage_time,
                                      double t,
                                      double end_time,
                                      double alpha_f)
        : system_(system)
    {
        system_.setConstraintStageInterpolation(systems::FESystem::ConstraintStageInterpolation{
            .stage_time = stage_time, .begin_time = t, .end_time = end_time, .end_weight = alpha_f});
    }
    StageConstraintInterpolationScope(const StageConstraintInterpolationScope&) = delete;
    StageConstraintInterpolationScope& operator=(const StageConstraintInterpolationScope&) = delete;
    ~StageConstraintInterpolationScope() { system_.setConstraintStageInterpolation(std::nullopt); }

private:
    systems::FESystem& system_;
};

std::vector<GlobalIndex> collectDirichletDofs(const constraints::AffineConstraints& constraints)
{
    std::vector<GlobalIndex> dirichlet_dofs;
    if (constraints.empty()) {
        return dirichlet_dofs;
    }

    dirichlet_dofs.reserve(constraints.numConstraints());
    constraints.forEach([&dirichlet_dofs](const constraints::AffineConstraints::ConstraintView& cv) {
        if (cv.slave_dof >= 0 && cv.isDirichlet()) {
            dirichlet_dofs.push_back(cv.slave_dof);
        }
    });
    std::sort(dirichlet_dofs.begin(), dirichlet_dofs.end());
    dirichlet_dofs.erase(std::unique(dirichlet_dofs.begin(), dirichlet_dofs.end()),
                         dirichlet_dofs.end());
    return dirichlet_dofs;
}

std::size_t setLinearDirichletDofs(backends::LinearSolver& linear,
                                   const constraints::AffineConstraints& constraints)
{
    const auto dirichlet_dofs = collectDirichletDofs(constraints);
    linear.setDirichletDofs(dirichlet_dofs);
    return dirichlet_dofs.size();
}

[[nodiscard]] bool initializationDiagnosticsEnabled() noexcept
{
    static const bool enabled = [] {
        const char* env = environment::value("SVMP_TIMELOOP_INITIALIZATION_DIAGNOSTICS");
        if (env == nullptr || env[0] == '\0') {
            return false;
        }
        const std::string value(env);
        return !(value == "0" || value == "false" || value == "False" ||
                 value == "off" || value == "OFF" || value == "no" ||
                 value == "NO");
    }();
    return enabled;
}

/// Legacy comparison switch: zero the rate history at constrained DOFs after
/// each generalized-alpha rate update instead of keeping the
/// constraint-consistent finite-difference rates (which carry the
/// inhomogeneity rate g_dot of time-dependent Dirichlet data).
[[nodiscard]] bool zeroConstrainedRatesRequested() noexcept
{
    static const bool enabled = [] {
        const char* env = environment::value("SVMP_ZERO_CONSTRAINED_RATES");
        if (env == nullptr || env[0] == '\0') {
            return false;
        }
        const std::string value(env);
        return !(value == "0" || value == "false" || value == "False" ||
                 value == "off" || value == "OFF" || value == "no" ||
                 value == "NO");
    }();
    return enabled;
}

/// Legacy comparison switch: skip the accepted-step re-distribution of
/// master-bearing (MPC) constraint state into the committed solution and rate
/// history (see the accepted-step block in run()). With the switch set, DOFs
/// that enter or leave interface-tracking MPC sets (e.g. small-cut
/// aggregation) keep their raw finite-difference rates, which carry the
/// free-vs-extension value jump scaled by 1/(gamma*dt).
[[nodiscard]] bool mpcAcceptedStateDistributeDisabled() noexcept
{
    static const bool disabled = [] {
        const char* env = environment::value("SVMP_NO_MPC_STATE_DISTRIBUTE");
        if (env == nullptr || env[0] == '\0') {
            return false;
        }
        const std::string value(env);
        return !(value == "0" || value == "false" || value == "False" ||
                 value == "off" || value == "OFF" || value == "no" ||
                 value == "NO");
    }();
    return disabled;
}

void logInitializationSolveDiagnostics(const char* phase,
                                       const constraints::AffineConstraints& constraints,
                                       std::size_t dirichlet_dofs,
                                       const backends::GenericMatrix& matrix,
                                       const backends::GenericVector& rhs)
{
    if (!initializationDiagnosticsEnabled()) {
        return;
    }

    std::ostringstream oss;
    oss << "TimeLoop: initialization linear solve diagnostics"
        << " diagnostic=timeloop_initialization_linear_solve"
        << " phase='" << phase << "'"
        << " constraints=" << constraints.numConstraints()
        << " dirichlet_dofs=" << dirichlet_dofs
        << " matrix_rows=" << matrix.numRows()
        << " matrix_cols=" << matrix.numCols()
        << " rhs_norm=" << rhs.norm();
    FE_LOG_INFO(oss.str());
}

std::vector<GlobalIndex> collectOwnedExactZeroMassRows(
    const systems::FESystem& system,
    const backends::GenericMatrix& matrix,
    const systems::OperatorTag& op)
{
    std::vector<GlobalIndex> zero_rows;
    const auto owned_dofs =
        system.dofHandler().getPartition().locallyOwned().toVector();
    zero_rows.reserve(owned_dofs.size());

    const auto* distributed = system.distributedSparsityIfAvailable(op);
    const auto permutation = system.dofPermutation();
    const bool distributed_is_permuted =
        distributed != nullptr &&
        distributed->dofIndexing() ==
            sparsity::DistributedSparsityPattern::DofIndexing::NodalInterleaved;

    const auto backendToFe = [&](GlobalIndex backend_dof) {
        if (!distributed_is_permuted) {
            return backend_dof;
        }
        if (!permutation || backend_dof < 0 ||
            static_cast<std::size_t>(backend_dof) >=
                permutation->inverse.size()) {
            return INVALID_GLOBAL_INDEX;
        }
        return permutation->inverse[static_cast<std::size_t>(backend_dof)];
    };

    const auto feToBackend = [&](GlobalIndex fe_dof) {
        if (!distributed_is_permuted) {
            return fe_dof;
        }
        if (!permutation || fe_dof < 0 ||
            static_cast<std::size_t>(fe_dof) >=
                permutation->forward.size()) {
            return INVALID_GLOBAL_INDEX;
        }
        return permutation->forward[static_cast<std::size_t>(fe_dof)];
    };

    const auto rowHasNonzeroInBackendColumns =
        [&](GlobalIndex fe_row, std::span<const GlobalIndex> backend_cols) {
            for (const auto backend_col : backend_cols) {
                const auto fe_col = backendToFe(backend_col);
                if (fe_col < 0 || fe_col >= matrix.numCols()) {
                    continue;
                }
                // Exact comparison is intentional. Small-cut mass is physical,
                // and a non-finite entry is not an empty row to regularize away.
                if (matrix.getEntry(fe_row, fe_col) != Real{0.0}) {
                    return true;
                }
            }
            return false;
        };

    const auto rowIsExactlyEmpty = [&](GlobalIndex fe_row) {
        if (distributed != nullptr && distributed->isFinalized()) {
            const auto backend_row = feToBackend(fe_row);
            if (backend_row >= 0) {
                if (distributed->ownsRow(backend_row)) {
                    const auto local_row =
                        backend_row - distributed->ownedRows().first;

                    const auto local_diag_cols =
                        distributed->getRowDiagCols(local_row);
                    for (const auto local_col : local_diag_cols) {
                        const auto backend_col =
                            distributed->ownedCols().first + local_col;
                        const auto fe_col = backendToFe(backend_col);
                        if (fe_col >= 0 && fe_col < matrix.numCols() &&
                            matrix.getEntry(fe_row, fe_col) != Real{0.0}) {
                            return false;
                        }
                    }

                    const auto local_offdiag_cols =
                        distributed->getRowOffdiagCols(local_row);
                    for (const auto local_col : local_offdiag_cols) {
                        const auto backend_col =
                            distributed->ghostColToGlobal(local_col);
                        const auto fe_col = backendToFe(backend_col);
                        if (fe_col >= 0 && fe_col < matrix.numCols() &&
                            matrix.getEntry(fe_row, fe_col) != Real{0.0}) {
                            return false;
                        }
                    }
                    return true;
                }

                const auto local_ghost_row =
                    distributed->globalToGhostRow(backend_row);
                if (local_ghost_row >= 0) {
                    return !rowHasNonzeroInBackendColumns(
                        fe_row,
                        distributed->getGhostRowCols(local_ghost_row));
                }
            }
        } else {
            const auto& pattern = system.sparsity(op);
            if (pattern.isFinalized() && fe_row < pattern.numRows()) {
                for (const auto col : pattern.getRowSpan(fe_row)) {
                    if (col >= 0 && col < matrix.numCols() &&
                        matrix.getEntry(fe_row, col) != Real{0.0}) {
                        return false;
                    }
                }
                return true;
            }
        }

        // A distributed pattern may not retain a particular non-owned row.
        // The startup solve is performed only once, so prefer a complete
        // numerical scan over guessing from the diagonal in that rare case.
        for (GlobalIndex col = 0; col < matrix.numCols(); ++col) {
            if (matrix.getEntry(fe_row, col) != Real{0.0}) {
                return false;
            }
        }
        return true;
    };

    for (const auto dof : owned_dofs) {
        if (dof < 0 || dof >= matrix.numRows() || dof >= matrix.numCols()) {
            continue;
        }
        // A zero diagonal alone does not imply an algebraic row: mixed and
        // cross-field differential operators can have a valid mass equation
        // entirely in off-diagonal blocks. Regularize only a numerically empty
        // row, retaining every exact nonzero regardless of magnitude.
        if (matrix.getEntry(dof, dof) == Real{0.0} &&
            rowIsExactlyEmpty(dof)) {
            zero_rows.push_back(dof);
        }
    }
    return zero_rows;
}

/// A declared overlap (a cell-local field whose space contains another
/// differential field's, rate rows on their sum) puts every (v, -E v) in the
/// kernel of the mass: the rate rows hold an algebraic split equation and the
/// mass-only start-up rate solve cannot give a consistent rate.
[[noreturn]] void refuseMassOnlyStartUpRate(const systems::FESystem& system, const OverlappingFields& overlap)
{
    FE_THROW(systems::InvalidStateException,
             "TimeLoop: field '" + system.fieldRecord(overlap.covering).name + "' overlaps field '" +
                 system.fieldRecord(overlap.covered).name + "' on operator '" + overlap.residual_operator +
                 "': their combined mass has the kernel (v, -E v), so the first-order generalized-alpha start-up "
                 "rate cannot come from the mass rows. Initialize the state, the multiplier and the carried rate "
                 "with timestepping::initializeOverlappingFields before the first step.");
}

void logFirstOrderRateInitializationResult(
    const backends::SolverReport& report,
    bool accepted,
    std::size_t exact_zero_mass_rows,
    Real rate_norm,
    std::string_view fallback_reason)
{
    std::ostringstream oss;
    oss << "TimeLoop: first-order rate initialization"
        << " diagnostic=timeloop_first_order_rate_initialization"
        << " method=selective_term_linearized_rate_solve"
        << " accepted=" << (accepted ? 1 : 0)
        << " exact_zero_mass_owned_rows_regularized=" << exact_zero_mass_rows
        << " linear_converged=" << (report.converged ? 1 : 0)
        << " linear_iterations=" << report.iterations
        << " initial_residual_norm=" << report.initial_residual_norm
        << " final_residual_norm=" << report.final_residual_norm
        << " relative_residual=" << report.relative_residual
        << " rate_norm=" << rate_norm
        << " fallback_reason='" << fallback_reason << "'";
    FE_LOG_INFO(oss.str());
}

void copyVector(backends::GenericVector& dst, const backends::GenericVector& src)
{
    auto d = dst.localSpan();
    auto s = src.localSpan();
    FE_CHECK_ARG(d.size() == s.size(), "TimeLoop: vector size mismatch");
    std::copy(s.begin(), s.end(), d.begin());
}

/**
 * Roll back optional rate vectors, stored solutions and one-shot nonlinear
 * workspace state unless the enclosing step attempt commits.
 *
 * Generalized-alpha and structural schemes update uDot/uDDot while forming a
 * converged candidate.  Acceptance callbacks and adaptive controllers run
 * after that update and can still reject the candidate.  `u()` is reset from
 * accepted solution history on the next attempt, but rate vectors have no
 * equivalent history slot, so they require an explicit transaction guard.
 * Stored solutions u_n, u_{n-1}, ... are restored as well: a stage solve
 * projects its trial master-bearing lines into them, and a rejected attempt
 * must not leave those values behind.  An initializer consumed by a
 * converged implicit stage is equally provisional: a rejected
 * multistage/adaptive attempt must restore the initializer ledger so the
 * retry reconstructs that discarded correction.  restore() rolls back at a
 * rejection before any rejection callback runs; the destructor rolls back an
 * attempt left by any other path. The native mesh snapshot spans all
 * nonlinear iterates of the attempt, including iterates already committed.
 */
class AttemptStateGuard {
public:
    AttemptStateGuard(systems::FESystem& system,
                      TimeHistory& history,
                      const backends::BackendFactory& factory,
                      TimeHistory::RateStateSnapshot& snapshot,
                      std::vector<std::unique_ptr<backends::GenericVector>>& solution_snapshot,
                      NewtonWorkspace& workspace)
        : system_(system)
        , history_(history)
        , snapshot_(snapshot)
        , solution_snapshot_(solution_snapshot)
        , workspace_(workspace)
        , initializer_ledger_(workspace.initializer_ledger)
    {
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
        if (system_.hasSingleNativeMesh()) {
            mesh_snapshot_ = system_.captureMeshCoordinateSnapshot();
        }
#endif
        history_.snapshotRateState(snapshot_, factory);
        const auto depth = static_cast<std::size_t>(history_.historyDepth());
        solution_snapshot_.resize(depth);
        for (std::size_t k = 0; k < depth; ++k) {
            const auto& stored = history_.uPrevK(static_cast<int>(k + 1u));
            auto& copy = solution_snapshot_[k];
            if (!copy || copy->size() != stored.size()) {
                copy = factory.createVector(stored.size());
                FE_CHECK_NOT_NULL(copy.get(), "TimeLoop: attempt solution snapshot");
            }
            copy->copyFrom(stored);
        }
    }

    AttemptStateGuard(const AttemptStateGuard&) = delete;
    AttemptStateGuard& operator=(const AttemptStateGuard&) = delete;

    ~AttemptStateGuard() noexcept
    {
        try {
            restore();
        } catch (...) {
        }
    }

    /// Restores the accepted rates, stored solutions and initializer ledger.
    void restore()
    {
        if (committed_ || restored_) {
            return;
        }
        restored_ = true;
        history_.restoreRateState(snapshot_);
        workspace_.initializer_ledger = initializer_ledger_;
        for (std::size_t k = 0; k < solution_snapshot_.size(); ++k) {
            history_.uPrevK(static_cast<int>(k + 1u)).copyFrom(*solution_snapshot_[k]);
        }
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
        if (mesh_snapshot_) {
            history_.resetCurrentToPrevious();
            system_.restoreMeshCoordinateSnapshot(std::move(*mesh_snapshot_));
        }
#endif
    }

    void commit() noexcept { committed_ = true; }

private:
    systems::FESystem& system_;
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
    std::optional<systems::FESystem::MeshCoordinateSnapshot> mesh_snapshot_;
#endif
    TimeHistory& history_;
    TimeHistory::RateStateSnapshot& snapshot_;
    std::vector<std::unique_ptr<backends::GenericVector>>& solution_snapshot_;
    NewtonWorkspace& workspace_;
    NewtonInitializerLedger initializer_ledger_{};
    bool committed_{false};
    bool restored_{false};
};

/**
 * A reference/embedded solve may produce a useful comparison state without
 * owning the enclosing time-step attempt.  Its algebraic solution is copied
 * out and then discarded, so an initializer consumed in that solve must be
 * restored in the ledger before the actual candidate solve begins.
 */
class DiscardedInitializerGuard {
public:
    explicit DiscardedInitializerGuard(NewtonWorkspace& workspace)
        : workspace_(workspace)
        , ledger_at_entry_(workspace.initializer_ledger)
    {
    }

    DiscardedInitializerGuard(const DiscardedInitializerGuard&) = delete;
    DiscardedInitializerGuard& operator=(const DiscardedInitializerGuard&) = delete;

    ~DiscardedInitializerGuard() noexcept
    {
        workspace_.initializer_ledger = ledger_at_entry_;
    }

private:
    NewtonWorkspace& workspace_;
    NewtonInitializerLedger ledger_at_entry_{};
};

systems::SystemStateView makeAcceptedTimeStepStateView(const TimeHistory& history,
                                                       double solve_time)
{
    systems::SystemStateView state;
    state.time = solve_time;
    state.dt = history.dt();
    state.effective_dt = history.dt();
    state.dt_prev = history.dtPrev();
    state.u = history.uSpan();
    state.u_prev = history.uPrevSpan();
    state.u_prev2 = history.uPrev2Span();
    state.u_vector = &history.u();
    state.u_prev_vector = &history.uPrev();
    state.u_prev2_vector = &history.uPrev2();
    state.u_history = history.uHistorySpans();
    state.dt_history = history.dtHistory();
    return state;
}

systems::SystemStateView makeRestoredTimeStepStateView(
    const TimeHistory& history,
    double accepted_time,
    double attempted_dt)
{
    systems::SystemStateView state;
    state.time = accepted_time;
    state.dt = history.dtPrev() > 0.0 ? history.dtPrev() : attempted_dt;
    state.effective_dt = state.dt;
    state.dt_prev = history.dtHistory().size() > 1u
                        ? history.dtHistory()[1]
                        : state.dt;
    state.u = history.uPrevSpan();
    state.u_prev = history.uPrev2Span();
    state.u_prev2 = history.historyDepth() >= 3
                        ? history.uPrevKSpan(3)
                        : history.uPrev2Span();
    state.u_vector = &history.uPrev();
    state.u_prev_vector = &history.uPrev2();
    state.u_prev2_vector = history.historyDepth() >= 3
                               ? &history.uPrevK(3)
                               : &history.uPrev2();
    state.dt_history = history.dtHistory();
    return state;
}

void zeroVectorEntries(std::span<const GlobalIndex> dofs, backends::GenericVector& vec)
{
    if (dofs.empty()) {
        return;
    }

    auto view = vec.createAssemblyView();
    FE_CHECK_NOT_NULL(view.get(), "TimeLoop: zeroVectorEntries view");
    view->beginAssemblyPhase();
    view->zeroVectorEntries(dofs);
    view->finalizeAssembly();
}

using FieldDofRange = std::pair<GlobalIndex, GlobalIndex>;

void copyVectorRanges(std::span<const FieldDofRange> ranges, backends::GenericVector& dst, backends::GenericVector& src)
{
    if (ranges.empty()) {
        return;
    }

    auto dst_view = dst.createAssemblyView();
    auto src_view = src.createAssemblyView();
    FE_CHECK_NOT_NULL(dst_view.get(), "TimeLoop: copyVectorRanges dst view");
    FE_CHECK_NOT_NULL(src_view.get(), "TimeLoop: copyVectorRanges src view");

    dst_view->beginAssemblyPhase();
    for (const auto& [first, last] : ranges) {
        for (auto dof = first; dof < last; ++dof) {
            dst_view->addVectorEntry(dof, src_view->getVectorEntry(dof), assembly::AddMode::Insert);
        }
    }
    dst_view->finalizeAssembly();
}

struct GeneralizedAlphaAlgebraicDofs {
    std::vector<GlobalIndex> all;
    std::vector<FieldDofRange> stage_only;
};

GeneralizedAlphaAlgebraicDofs generalizedAlphaAlgebraicDofs(
    const systems::FESystem& system, const std::vector<FieldId>& dt_fields)
{
    GeneralizedAlphaAlgebraicDofs dofs;
    if (dt_fields.empty()) {
        return dofs;
    }
    const auto* endpoints = system.findAttachment<systems::EndpointAlgebraicFields>();
    const auto& fmap = system.fieldMap();
    for (std::size_t i = 0; i < fmap.numFields(); ++i) {
        const auto field = system.findFieldByName(fmap.getField(i).name);
        if (std::find(dt_fields.begin(), dt_fields.end(), field) != dt_fields.end()) {
            continue;
        }
        const auto [first, last] = fmap.getFieldDofRange(i);
        for (auto dof = first; dof < last; ++dof) {
            dofs.all.push_back(dof);
        }
        if (first != last && (!endpoints || !endpoints->algebraic_fields.contains(field))) {
            dofs.stage_only.emplace_back(first, last);
        }
    }
    return dofs;
}

class Dt1NoHistoryIntegrator final : public systems::TimeIntegrator {
public:
    [[nodiscard]] std::string name() const override { return "Dt1NoHistory"; }
    [[nodiscard]] int maxSupportedDerivativeOrder() const noexcept override { return 1; }

    [[nodiscard]] assembly::TimeIntegrationContext
    buildContext(int max_time_derivative_order, const systems::SystemStateView& state) const override
    {
        assembly::TimeIntegrationContext ctx;
        ctx.integrator_name = name();

        if (max_time_derivative_order <= 0) {
            return ctx;
        }
        FE_THROW_IF(max_time_derivative_order > maxSupportedDerivativeOrder(),
                    InvalidArgumentException,
                    "TimeIntegrator '" + name() + "' does not support dt(·," + std::to_string(max_time_derivative_order) + ")");

        const double dt = state.dt;
        FE_THROW_IF(!(dt > 0.0) || !std::isfinite(dt), InvalidArgumentException,
                    "TimeIntegrator '" + name() + "': dt must be finite and > 0");

        assembly::TimeDerivativeStencil s;
        s.order = 1;
        s.a.assign(1, static_cast<Real>(1.0 / dt));
        ctx.dt1 = s;
        return ctx;
    }
};

class Dt12NoHistoryIntegrator final : public systems::TimeIntegrator {
public:
    [[nodiscard]] std::string name() const override { return "Dt12NoHistory"; }
    [[nodiscard]] int maxSupportedDerivativeOrder() const noexcept override { return 2; }

    [[nodiscard]] assembly::TimeIntegrationContext
    buildContext(int max_time_derivative_order, const systems::SystemStateView& state) const override
    {
        assembly::TimeIntegrationContext ctx;
        ctx.integrator_name = name();

        if (max_time_derivative_order <= 0) {
            return ctx;
        }
        FE_THROW_IF(max_time_derivative_order > maxSupportedDerivativeOrder(),
                    InvalidArgumentException,
                    "TimeIntegrator '" + name() + "' does not support dt(·," + std::to_string(max_time_derivative_order) + ")");

        const double dt = state.dt;
        FE_THROW_IF(!(dt > 0.0) || !std::isfinite(dt), InvalidArgumentException,
                    "TimeIntegrator '" + name() + "': dt must be finite and > 0");

        if (max_time_derivative_order >= 1) {
            assembly::TimeDerivativeStencil s;
            s.order = 1;
            s.a.assign(1, static_cast<Real>(1.0 / dt));
            ctx.dt1 = s;
        }

        if (max_time_derivative_order >= 2) {
            assembly::TimeDerivativeStencil s;
            s.order = 2;
            s.a.assign(1, static_cast<Real>(1.0 / (dt * dt)));
            ctx.dt2 = s;
        }

        return ctx;
    }
};

class DerivativeWeightedIntegrator final : public systems::TimeIntegrator {
public:
    DerivativeWeightedIntegrator(std::shared_ptr<const systems::TimeIntegrator> base,
                                 Real time_derivative_weight,
                                 Real non_time_derivative_weight,
                                 Real dt1_term_weight,
                                 Real dt2_term_weight)
        : base_(std::move(base))
        , time_derivative_weight_(time_derivative_weight)
        , non_time_derivative_weight_(non_time_derivative_weight)
        , dt1_term_weight_(dt1_term_weight)
        , dt2_term_weight_(dt2_term_weight)
    {
        FE_CHECK_NOT_NULL(base_.get(), "DerivativeWeightedIntegrator::base");
    }

    [[nodiscard]] std::string name() const override { return base_->name(); }
    [[nodiscard]] int maxSupportedDerivativeOrder() const noexcept override { return base_->maxSupportedDerivativeOrder(); }

    [[nodiscard]] assembly::TimeIntegrationContext
    buildContext(int max_time_derivative_order, const systems::SystemStateView& state) const override
    {
        auto ctx = base_->buildContext(max_time_derivative_order, state);
        ctx.time_derivative_term_weight = time_derivative_weight_;
        ctx.non_time_derivative_term_weight = non_time_derivative_weight_;
        ctx.dt1_term_weight = dt1_term_weight_;
        ctx.dt2_term_weight = dt2_term_weight_;
        return ctx;
    }

private:
    std::shared_ptr<const systems::TimeIntegrator> base_{};
    Real time_derivative_weight_{1.0};
    Real non_time_derivative_weight_{1.0};
    Real dt1_term_weight_{1.0};
    Real dt2_term_weight_{1.0};
};

/// The collocation buffers of a layout, created on first use.
struct CollocationWorkspace {
    int stages{0};

    std::unique_ptr<backends::GenericMatrix> jacobian{};
    std::unique_ptr<backends::GenericVector> residual{};
    std::unique_ptr<backends::GenericVector> delta{};
    std::unique_ptr<backends::GenericVector> stage_values{};   // concatenated U (size stages*n_dofs)
    std::unique_ptr<backends::GenericVector> stage_combination{}; // scratch (size n_dofs)
    std::unique_ptr<backends::GenericVector> dv0{}; // scratch dt*v_n (size n_dofs)

    std::shared_ptr<const systems::TimeIntegrator> dt_integrator{};
};

/**
 * @brief The layout epoch of a run: the set-up and the resources of one DOF layout the run solves on
 *
 * A layout is the system's installed DOF layout with the history and the algebra (backend factory and linear
 * solver) given for it.  Binding the epoch to a layout does, in this order, the part of a run's set-up that is sized
 * by or bound to that layout:
 *  - the history's clock: time @p time, step @p dt, and @p dt as the previous step when the history holds none;
 *  - the Newton solver, its workspace allocated on the layout, the stage solver over it, and the sparsity revision
 *    the workspace was allocated for;
 *  - the history repacked for the factory and the linear solver's options completed by the system;
 *  - the step history checked for a variable-step restart and primed;
 *  - the strong constraints at @p time, distributed into every stored state at step 0, and their rows marked on
 *    the linear solver;
 *  - the scratch vectors, and the stage-observation vectors when @p observes_candidate_stages.
 *
 * The buffers that attempts fill on first use (the attempt snapshots and the collocation buffers) start empty.  The
 * rest of a run's set-up (its option checks, integrators, collective agreements, refusals, clock tolerance and
 * retry budget) does not depend on the layout and is made once per run.
 *
 * A run binds the epoch once, at its start, to the history and algebra it is given; a run whose attempts are bound
 * to supports binds it once per support instead.  Binding again first releases the resources of the earlier layout,
 * and every member keeps its address, so a reference to a member stays valid across bindings.  The epoch is not
 * movable: the stage solver refers to the Newton solver.
 */
struct LayoutEpoch {
    /// An epoch bound to no layout: the Newton and stage solvers exist, and nothing is allocated.
    explicit LayoutEpoch(const TimeLoopOptions& options)
    {
        newton.emplace(options.newton);
        stages.emplace(*newton);
    }

    LayoutEpoch(systems::TransientSystem& transient, const backends::BackendFactory& factory,
                backends::LinearSolver& linear, TimeHistory& history, const TimeLoopOptions& options, double time,
                double dt, bool observes_candidate_stages)
    {
        bind(transient, factory, linear, history, options, time, dt, observes_candidate_stages);
    }

    /// Binds the epoch to the installed layout with @p history and the algebra (@p factory, @p linear).
    void bind(systems::TransientSystem& transient, const backends::BackendFactory& factory,
              backends::LinearSolver& linear, TimeHistory& history, const TimeLoopOptions& options, double time,
              double dt, bool observes_candidate_stages)
    {
        release();
        n_dofs = transient.system().dofHandler().getNumDofs();
        history.setTime(time);
        history.setDt(dt);
        if (!(history.dtPrev() > 0.0)) {
            history.setPrevDt(dt);
        }

        newton.emplace(options.newton);
        newton->allocateWorkspace(transient.system(), factory, workspace);
        stages.emplace(*newton);
        workspace_sparsity_revision = transient.system().sparsityPatternRevision();

        // Ensure time-history vectors use the same backend layout as the solver workspace.
        // For backends like FSILS, vectors created before any matrix exists may not share
        // the matrix's internal ordering, which would corrupt updates like u <- u - du.
        history.repack(factory);
        linear.setOptions(transient.system().augmentSolverOptions(linear.getOptions()));

        if (options.scheme == SchemeKind::VSVO_BDF && history.stepIndex() > 0) {
            // Restart sanity check: variable-step schemes require dtHistory() to match the provided
            // displacement history. Avoid silently fabricating older dt values via primeDtHistory().
            const int required_dt_history = std::min(history.stepIndex(), history.historyDepth());
            FE_THROW_IF(!history.dtHistoryIsValid(required_dt_history),
                        InvalidArgumentException,
                        "TimeLoop: VSVO_BDF restart requires a consistent dtHistory() (use TimeHistory::setDtHistory)");
        }
        history.primeDtHistory(history.dtPrev() > 0.0 ? history.dtPrev() : history.dt());

        // Ensure the stored time-history states satisfy strong constraints (Dirichlet, etc.).
        //
        // Many transient formulations include dt(u) terms that use uPrev/uPrev2. If the history
        // states do not satisfy inhomogeneous Dirichlet data at the epoch's time (e.g., a nonzero
        // boundary value), the first nonlinear solve can start from an inconsistent dt(u) jump and
        // fail to converge.
        //
        // For fresh runs (stepIndex==0), treat all allocated history states as the initial condition
        // at that time and distribute constraints accordingly.  A restart evaluates the constraints at
        // the restored time before any stage-entry distribution; its stored history keeps its own
        // times' values.
        {
            auto& sys = transient.system();
            const auto& constraints = sys.constraints();
            // Constraint lines are rank-local; the update and the ghost exchange
            // below are collective.
            if (candidateStageBooleanMinMax(sys, !constraints.empty()).second) {
                sys.updateConstraints(time, history.dt());
                if (history.stepIndex() == 0) {
                    updateGhostsAndDistributeHistory(constraints, history);
                }
            }
        }
        setLinearDirichletDofs(linear, transient.system().constraints());

        scratch_vec0 = factory.createVector(n_dofs);
        scratch_vec1 = factory.createVector(n_dofs);
        scratch_vec2 = factory.createVector(n_dofs);
        generalized_alpha_rate_n = factory.createVector(n_dofs);
        if (observes_candidate_stages) {
            candidate_stage_state = factory.createVector(n_dofs);
            candidate_stage_rate = factory.createVector(n_dofs);
            candidate_stage_start_rate = factory.createVector(n_dofs);
        }
        FE_CHECK_NOT_NULL(scratch_vec0.get(), "TimeLoop scratch_vec0");
        FE_CHECK_NOT_NULL(scratch_vec1.get(), "TimeLoop scratch_vec1");
        FE_CHECK_NOT_NULL(scratch_vec2.get(), "TimeLoop scratch_vec2");
        FE_CHECK_NOT_NULL(generalized_alpha_rate_n.get(),
                          "TimeLoop generalized-alpha rate_n scratch");
        if (observes_candidate_stages) {
            FE_CHECK_NOT_NULL(candidate_stage_state.get(),
                              "TimeLoop candidate-stage state scratch");
            FE_CHECK_NOT_NULL(candidate_stage_rate.get(),
                              "TimeLoop candidate-stage rate scratch");
            FE_CHECK_NOT_NULL(candidate_stage_start_rate.get(),
                              "TimeLoop candidate-stage start-rate scratch");
        }
    }

    /// Releases the resources of the bound layout: the workspace, the scratch and stage-observation vectors, the
    /// attempt snapshots and the collocation buffers (vectors made by the layout's algebra).
    void release() noexcept
    {
        workspace = NewtonWorkspace{};
        workspace_sparsity_revision = 0;
        scratch_vec0.reset();
        scratch_vec1.reset();
        scratch_vec2.reset();
        generalized_alpha_rate_n.reset();
        candidate_stage_state.reset();
        candidate_stage_rate.reset();
        candidate_stage_start_rate.reset();
        attempt_rate_state_snapshot = TimeHistory::RateStateSnapshot{};
        attempt_solution_snapshot.clear();
        collocation = CollocationWorkspace{};
    }

    LayoutEpoch(const LayoutEpoch&) = delete;
    LayoutEpoch& operator=(const LayoutEpoch&) = delete;

    GlobalIndex n_dofs{0};
    std::optional<NewtonSolver> newton{};       // created after the clock is set
    NewtonWorkspace workspace{};
    std::optional<MultiStageSolver> stages{};   // refers to *newton
    std::uint64_t workspace_sparsity_revision{0};
    std::unique_ptr<backends::GenericVector> scratch_vec0{};
    std::unique_ptr<backends::GenericVector> scratch_vec1{};
    std::unique_ptr<backends::GenericVector> scratch_vec2{};
    std::unique_ptr<backends::GenericVector> generalized_alpha_rate_n{};
    std::unique_ptr<backends::GenericVector> candidate_stage_state{};
    std::unique_ptr<backends::GenericVector> candidate_stage_rate{};
    std::unique_ptr<backends::GenericVector> candidate_stage_start_rate{};
    // Reused by every attempt. Once rate state exists, this owns at most one
    // checkpoint vector per rate, so adaptive runs pay O(n_dofs) copies but no
    // per-step backend-vector allocation.
    TimeHistory::RateStateSnapshot attempt_rate_state_snapshot{};
    std::vector<std::unique_ptr<backends::GenericVector>> attempt_solution_snapshot{};
    CollocationWorkspace collocation{};
};

/**
 * @brief The binding of an attempt to its support (TimeLoopCallbacks, "Attempt supports")
 *
 * While bound, the host's history object holds the support's history and the host's owners hold its algebra; the
 * host's accepted history and algebra wait in the support.  The run binds its layout epoch to the support after the
 * binding is made.  release() returns the host its accepted history and algebra, releases the epoch's resources
 * (vectors made by the support's algebra) and discards the support; the destructor does so for a binding that is
 * still bound.  keep() leaves the support with the host instead: the bound history, and the algebra of the endpoint
 * support when one was moved into the history, or else the bound algebra.  The algebra the run solves on follows the
 * host's owners.
 */
class SupportBinding {
public:
    SupportBinding(TimeHistory& history, std::unique_ptr<backends::BackendFactory>& factory,
                   std::unique_ptr<backends::LinearSolver>& linear, AttemptSupport support, LayoutEpoch& layout,
                   const backends::BackendFactory*& bound_factory, backends::LinearSolver*& bound_linear)
        : history_(history)
        , factory_(factory)
        , linear_(linear)
        , support_(std::move(support))
        , layout_(layout)
        , bound_factory_(bound_factory)
        , bound_linear_(bound_linear)
    {
        if (!support_.algebra.factory || !support_.algebra.linear) {
            if (support_.discard) {
                support_.discard();
            }
            FE_THROW(InvalidArgumentException, "TimeLoop: an attempt support holds no backend factory or linear solver");
        }
        exchange();
        bound_ = true;
    }

    SupportBinding(const SupportBinding&) = delete;
    SupportBinding& operator=(const SupportBinding&) = delete;

    ~SupportBinding() noexcept
    {
        try {
            release();
        } catch (...) {
        }
    }

    /// Returns the host its accepted support, releases the epoch's resources and discards the bound support.
    void release()
    {
        if (!bound_) {
            return;
        }
        bound_ = false;
        exchange();
        layout_.release();
        if (support_.discard) {
            support_.discard();
        }
    }

    /// The host keeps the bound history, with the algebra of @p endpoint when it holds one, else the bound algebra.
    void keep(std::optional<AttemptSupport>& endpoint) noexcept
    {
        bound_ = false;
        layout_.release();
        if (endpoint) {
            factory_.swap(endpoint->algebra.factory);
            linear_.swap(endpoint->algebra.linear);
        }
        follow();
    }

    /// Publishes the support the host keeps: @p endpoint when it holds one, else the bound support.
    void adopt(std::optional<AttemptSupport>& endpoint) const
    {
        const auto& adopted = endpoint ? endpoint->adopt : support_.adopt;
        if (adopted) {
            adopted();
        }
    }

private:
    void exchange() noexcept
    {
        std::swap(history_, support_.history);
        factory_.swap(support_.algebra.factory);
        linear_.swap(support_.algebra.linear);
        follow();
    }

    void follow() noexcept
    {
        bound_factory_ = factory_.get();
        bound_linear_ = linear_.get();
    }

    TimeHistory& history_;
    std::unique_ptr<backends::BackendFactory>& factory_;
    std::unique_ptr<backends::LinearSolver>& linear_;
    AttemptSupport support_;
    LayoutEpoch& layout_;
    const backends::BackendFactory*& bound_factory_;
    backends::LinearSolver*& bound_linear_;
    bool bound_{false};
};

/**
 * @brief The presentation of an endpoint support during one hook: the host's history object and owners hold the
 *        endpoint support's history and algebra, and get the bound support's back afterwards.  The algebra the run
 *        solves on stays the bound support's.
 */
class EndpointPresentation {
public:
    EndpointPresentation(TimeHistory& history, std::unique_ptr<backends::BackendFactory>& factory,
                         std::unique_ptr<backends::LinearSolver>& linear, AttemptSupport& endpoint) noexcept
        : history_(history), factory_(factory), linear_(linear), endpoint_(endpoint)
    {
        exchange();
    }

    EndpointPresentation(const EndpointPresentation&) = delete;
    EndpointPresentation& operator=(const EndpointPresentation&) = delete;

    ~EndpointPresentation() noexcept { exchange(); }

private:
    void exchange() noexcept
    {
        std::swap(history_, endpoint_.history);
        factory_.swap(endpoint_.algebra.factory);
        linear_.swap(endpoint_.algebra.linear);
    }

    TimeHistory& history_;
    std::unique_ptr<backends::BackendFactory>& factory_;
    std::unique_ptr<backends::LinearSolver>& linear_;
    AttemptSupport& endpoint_;
};

/// An attempt's clock on a history for the duration of a scope: its attempt step and end are set on construction
/// and restored on destruction.
class AttemptClockScope {
public:
    AttemptClockScope(TimeHistory& history, double dt, double end) noexcept
        : history_(history), dt_(history.dt()), end_(history.attemptEndTime())
    {
        history_.setAttemptInterval(dt, end);
    }

    AttemptClockScope(const AttemptClockScope&) = delete;
    AttemptClockScope& operator=(const AttemptClockScope&) = delete;

    ~AttemptClockScope() noexcept { history_.setAttemptInterval(dt_, end_); }

private:
    TimeHistory& history_;
    double dt_;
    double end_;
};

/// Where a provider's refusal came from: the support request, the stage correction or the endpoint support.
enum class RefusalSource : std::uint8_t { Request, Correction, Endpoint };

/// Agrees on @p refusal (none when this rank refuses nothing) across the active FE communicator: its source,
/// kind, observed reason and proposed interval.
void agreeOnRefusal(const systems::FESystem& system, RefusalSource source, const AttemptRefusal* refusal)
{
    const std::array<std::uint64_t, 5> words{
        static_cast<std::uint64_t>(source),
        refusal != nullptr ? 1u : 0u,
        refusal != nullptr ? static_cast<std::uint64_t>(refusal->kind) : 0u,
        refusal != nullptr && refusal->observed_as ? static_cast<std::uint64_t>(*refusal->observed_as) + 1u : 0u,
        refusal != nullptr && refusal->proposed_interval ? std::bit_cast<std::uint64_t>(*refusal->proposed_interval)
                                                         : 0u};
    systems::requireWordConsensus(words, systems::activeCollectiveCommunicator(system.dofHandler()),
                                  "TimeLoop: ranks refused an attempt differently");
}

} // namespace

CandidateStageStateView::CandidateStageStateView(const CandidateStageObservation& observation,
                                                 const TimeHistory& history,
                                                 systems::FESystem& system)
{
    FE_CHECK_NOT_NULL(observation.state_vector, "CandidateStageStateView: observation state");
    build(observation, observation.time_level, *observation.state_vector, observation.bordered_stage_values, history,
          system);
}

CandidateStageStateView::CandidateStageStateView(const CandidateStageObservation& observation,
                                                 std::size_t sample_index,
                                                 const backends::GenericVector& sample_state,
                                                 std::span<const Real> sample_bordered_values,
                                                 const TimeHistory& history,
                                                 systems::FESystem& system)
{
    FE_THROW_IF(sample_index >= observation.time_level.evaluation_samples.size(), InvalidArgumentException,
                "CandidateStageStateView: the observation's level lists no evaluation sample " +
                    std::to_string(sample_index));
    build(observation, systems::operatorStageSampleLevel(observation.time_level, sample_index), sample_state,
          sample_bordered_values, history, system);
}

void CandidateStageStateView::build(const CandidateStageObservation& observation,
                                    const systems::OperatorStageMeasurementMetadata& level,
                                    const backends::GenericVector& state,
                                    std::span<const Real> bordered,
                                    const TimeHistory& history,
                                    systems::FESystem& system)
{
    const int slot = observation.start_rate_history_slot;
    FE_THROW_IF(slot < 0 || (slot > 0 && observation.start_rate_vector == nullptr), InvalidArgumentException,
                "CandidateStageStateView: a start-rate history slot needs the observation's start rate");
    const auto spans = history.uHistorySpans();
    history_slots_.assign(spans.begin(), spans.end());
    std::span<const Real> start_rate{};
    if (slot > 0) {
        FE_THROW_IF(static_cast<std::size_t>(slot) > history_slots_.size(), InvalidArgumentException,
                    "CandidateStageStateView: the history has no slot " + std::to_string(slot) +
                        " for the observation's start rate");
        start_rate = observation.start_rate_vector->localSpan();
        history_slots_[static_cast<std::size_t>(slot - 1)] = start_rate;
    }
    view_.time = level.state_time;
    view_.dt = level.dt;
    const double stage_dt = level.state_time - level.step_start_time;
    view_.effective_dt = (std::isfinite(stage_dt) && stage_dt > 0.0) ? stage_dt : level.dt;
    view_.dt_prev = history.dtPrev();
    view_.u = state.localSpan();
    view_.u_vector = &state;
    view_.u_prev = slot == 1 ? start_rate : history.uPrevSpan();
    view_.u_prev_vector = slot == 1 ? observation.start_rate_vector : &history.uPrev();
    view_.u_prev2 = slot == 2 ? start_rate : history.uPrev2Span();
    view_.u_prev2_vector = slot == 2 ? observation.start_rate_vector : &history.uPrev2();
    view_.u_history = history_slots_;
    view_.dt_history = history.dtHistory();
    view_.bordered_global_values = bordered;
    if (slot == 2) {
        bordered_slot_.emplace(system);
    }
}

void utils::distributeAcceptedMasterBearingState(systems::FESystem& system, TimeHistory& history)
{
    // Interface-tracking MPC constraints (e.g. small-cut
    // aggregation) re-classify their slave sets in the
    // accepted-step refresh, which runs inside the
    // accepted-step callback. A DOF that changed
    // status during this step carries a finite-difference rate
    // polluted by the jump between its free trajectory and the
    // extension trajectory scaled by 1/(gamma*dt); the
    // alpha_m-weighted mass term broadcasts that pulse into
    // neighboring momentum rows on the next stage solve, which
    // shows up as a band-localized velocity-error floor under
    // h- and dt-refinement (open-vessel MMS). Re-impose the
    // constraint-consistent state on master-bearing lines
    // only: values follow the extension, rates follow the
    // masters' rates (the exact derivative of a constraint
    // with time-constant coefficients). Dirichlet lines are
    // untouched so their finite-difference rates keep carrying
    // g_dot (see zeroConstrainedRatesRequested above).
    if (!mpcAcceptedStateDistributeDisabled()) {
        const auto& accepted_constraints =
            system.constraints();
        // Constraint lines are rank-local; updateGhosts() is
        // collective, so the decision must be communicator-wide.
        if (candidateStageBooleanMinMax(
                system,
                !accepted_constraints.empty() &&
                    accepted_constraints.hasMasterBearingLines())
                .second) {
            history.updateGhosts();
            accepted_constraints.distributeMasterBearing(history.u());
            accepted_constraints.distributeMasterBearing(history.uPrev());
            if (history.hasUDotState()) {
                accepted_constraints.distributeMasterBearingHomogeneous(
                    history.uDot());
            }
            if (history.hasUDDotState()) {
                accepted_constraints.distributeMasterBearingHomogeneous(
                    history.uDDot());
            }
        }
    }
}

void distributeTransferredEndpoint(systems::FESystem& system, TimeHistory& history, const systems::OperatorTag& residual_op,
                                   const systems::OperatorStageMeasurementMetadata& level)
{
    const Real interval = timeLevelRateUpdateInterval(level);
    FE_CHECK_ARG(std::isfinite(interval) && interval > 0, "invalid generalized-alpha endpoint interval");
    const auto before = std::as_const(history).uSpan();
    const std::vector<Real> projected(before.begin(), before.end());
    system.constraints().updateGhostsAndDistribute(history.u());
    if (!history.hasUDotState()) return;
    const auto constrained = std::as_const(history).uSpan();
    auto rate = history.uDotSpan();
    FE_CHECK_ARG(rate.size() == constrained.size() && projected.size() == rate.size(),
                 "inconsistent transferred generalized-alpha endpoint vectors");
    for (std::size_t i = 0; i < rate.size(); ++i)
        rate[i] += (constrained[i] - projected[i]) / interval;
    const auto algebraic = generalizedAlphaAlgebraicDofs(system, system.timeDerivativeFields(residual_op));
    zeroVectorEntries(algebraic.all, history.uDot());
    history.uDot().updateGhosts();
}

double adjustStepToFinalInterval(const TimeLoopOptions& options, double time, double dt, double end,
                                 double absorption_ceiling) noexcept
{
    if (!options.adjust_last_step) {
        return dt;
    }

    const double remaining = end - time;
    if (!(absorption_ceiling <= 0.0 || remaining <= absorption_ceiling)) {
        return dt;
    }
    if (remaining < dt) {
        return remaining;
    }

    const double fraction = options.last_step_absorb_fraction;
    if (fraction > 0.0 && dt > 0.0) {
        const double terminal_remainder = remaining - dt;
        if (terminal_remainder > 0.0 && terminal_remainder <= fraction * dt) {
            return remaining;
        }
    }

    // A step whose landing misses the end by at most the clock tolerance would
    // leave a remainder that no step solves; a landing on the end leaves none.
    const double landing = time + dt;
    if (landing != end && landing + options.clockTolerance() >= end) {
        return remaining;
    }

    return dt;
}

TimeLoop::TimeLoop(TimeLoopOptions options)
    : options_(std::move(options))
{
    FE_THROW_IF(!(options_.dt > 0.0) || !std::isfinite(options_.dt),
                InvalidArgumentException,
                "TimeLoop: dt must be finite and > 0");
    FE_THROW_IF(!(options_.t_end >= options_.t0) || !std::isfinite(options_.t0) || !std::isfinite(options_.t_end),
                InvalidArgumentException,
                "TimeLoop: t0/t_end must be finite and t_end >= t0");
    FE_THROW_IF(options_.max_steps <= 0, InvalidArgumentException,
                "TimeLoop: max_steps must be > 0");
    FE_THROW_IF(options_.last_step_absorb_fraction < 0.0 ||
                    !std::isfinite(options_.last_step_absorb_fraction),
                InvalidArgumentException,
                "TimeLoop: last_step_absorb_fraction must be finite and >= 0");

    if (options_.scheme == SchemeKind::ThetaMethod) {
        FE_THROW_IF(!(options_.theta >= 0.0 && options_.theta <= 1.0) || !std::isfinite(options_.theta),
                    InvalidArgumentException,
                    "TimeLoop: theta must be finite and in [0,1]");
    }
    if (options_.scheme == SchemeKind::TRBDF2) {
        FE_THROW_IF(!(options_.trbdf2_gamma > 0.0 && options_.trbdf2_gamma < 1.0) || !std::isfinite(options_.trbdf2_gamma),
                    InvalidArgumentException,
                    "TimeLoop: trbdf2_gamma must be finite and in (0,1)");
    }
    if (options_.scheme == SchemeKind::GeneralizedAlpha) {
        (void)utils::generalizedAlphaFirstOrderFromRhoInf(options_.generalized_alpha_rho_inf);
    }
    if (options_.scheme == SchemeKind::Newmark) {
        FE_THROW_IF(!(options_.newmark_beta > 0.0) || !std::isfinite(options_.newmark_beta),
                    InvalidArgumentException,
                    "TimeLoop: newmark_beta must be finite and > 0");
        FE_THROW_IF(!(options_.newmark_gamma > 0.0) || !std::isfinite(options_.newmark_gamma),
                    InvalidArgumentException,
                    "TimeLoop: newmark_gamma must be finite and > 0");
    }
    if (options_.scheme == SchemeKind::DG) {
        FE_THROW_IF(options_.dg_degree < 0, InvalidArgumentException,
                    "TimeLoop: dg_degree must be >= 0");
        FE_THROW_IF(options_.dg_degree > 10, InvalidArgumentException,
                    "TimeLoop: dg_degree too large (max 10)");
    }
    if (options_.scheme == SchemeKind::CG) {
        FE_THROW_IF(options_.cg_degree < 1, InvalidArgumentException,
                    "TimeLoop: cg_degree must be >= 1");
        FE_THROW_IF(options_.cg_degree > 10, InvalidArgumentException,
                    "TimeLoop: cg_degree too large (max 10)");
    }
    if (options_.scheme == SchemeKind::DG1 || options_.scheme == SchemeKind::DG ||
        options_.scheme == SchemeKind::CG2 || options_.scheme == SchemeKind::CG) {
        FE_THROW_IF(options_.collocation_max_outer_iterations <= 0, InvalidArgumentException,
                    "TimeLoop: collocation_max_outer_iterations must be > 0");
        FE_THROW_IF(options_.collocation_outer_tolerance < 0.0 || !std::isfinite(options_.collocation_outer_tolerance),
                    InvalidArgumentException,
                    "TimeLoop: collocation_outer_tolerance must be finite and >= 0");
    }
    if (options_.scheme == SchemeKind::VSVO_BDF) {
        FE_THROW_IF(!options_.step_controller, InvalidArgumentException,
                    "TimeLoop: VSVO_BDF requires a step_controller");
    }
}

/// The host's owners of the history's algebra, for a run whose attempts are bound to supports.
struct TimeLoop::HostOwners {
    std::unique_ptr<backends::BackendFactory>& factory;
    std::unique_ptr<backends::LinearSolver>& linear;
};

TimeLoopReport TimeLoop::run(systems::TransientSystem& transient,
                             const backends::BackendFactory& factory,
                             backends::LinearSolver& linear,
                             TimeHistory& history,
                             const TimeLoopCallbacks& callbacks) const
{
    FE_THROW_IF(callbacks.on_attempt_support || callbacks.on_stage_correction || callbacks.on_endpoint_support,
                InvalidArgumentException,
                "TimeLoop: the attempt-support hooks need the run on the host's owners of its algebra");
    return run(transient, factory, linear, history, callbacks, nullptr);
}

TimeLoopReport TimeLoop::run(systems::TransientSystem& transient,
                             std::unique_ptr<backends::BackendFactory>& factory,
                             std::unique_ptr<backends::LinearSolver>& linear,
                             TimeHistory& history,
                             const TimeLoopCallbacks& callbacks) const
{
    FE_THROW_IF(!factory || !linear, InvalidArgumentException,
                "TimeLoop: the host's owners hold no backend factory or linear solver");
    HostOwners owners{factory, linear};
    return run(transient, *factory, *linear, history, callbacks, &owners);
}

TimeLoopReport TimeLoop::run(systems::TransientSystem& transient,
                             const backends::BackendFactory& factory,
                             backends::LinearSolver& linear,
                             TimeHistory& history,
                             const TimeLoopCallbacks& callbacks,
                             HostOwners* host_owners) const
{
    TimeLoopReport report;

    auto bdf1 = std::make_shared<systems::BackwardDifferenceIntegrator>();
    auto bdf2 = std::make_shared<systems::BDF2Integrator>();
    std::optional<utils::GeneralizedAlphaFirstOrderParams> ga1_params;
    std::optional<utils::GeneralizedAlphaSecondOrderParams> ga2_params;
    std::shared_ptr<const GeneralizedAlphaFirstOrderIntegrator> generalized_alpha_fo;
    std::shared_ptr<const GeneralizedAlphaSecondOrderIntegrator> generalized_alpha_so;
    std::shared_ptr<const NewmarkBetaIntegrator> newmark_beta;
    if (options_.scheme == SchemeKind::GeneralizedAlpha) {
        // Structural generalized-alpha also finalizes first-order monolithic auxiliary rates.
        ga1_params = utils::generalizedAlphaFirstOrderFromRhoInf(options_.generalized_alpha_rho_inf);
    }
    if (options_.scheme == SchemeKind::Newmark) {
        newmark_beta = std::make_shared<const NewmarkBetaIntegrator>(NewmarkBetaIntegratorOptions{
            .beta = options_.newmark_beta,
            .gamma = options_.newmark_gamma,
        });
    }

    FE_THROW_IF(transient.system().dofHandler().getNumDofs() <= 0, systems::InvalidStateException,
                "TimeLoop: system has no DOFs");

    // An endpoint callback may be installed only on ranks that have local
    // geometry. Those without one still participate in the endpoint decision.
    const bool has_endpoint_synchronization = candidateCallbackBitwiseOr(
        transient.system(), options_.newton.synchronize_state ? 1 : 0) != 0;
    const bool has_attempt_history = has_endpoint_synchronization && candidateCallbackBitwiseOr(
        transient.system(), systems::shadowFields(transient.system()).empty() ? 0 : 1) != 0;
    const bool candidate_stage_observer_enabled =
        static_cast<bool>(callbacks.on_candidate_stage);
    // A support provider installs its three hooks together, and only through
    // the run on the host's owners (TimeLoopCallbacks, "Attempt supports").
    const bool support_provider = static_cast<bool>(callbacks.on_attempt_support);
    FE_THROW_IF(support_provider != static_cast<bool>(callbacks.on_stage_correction) ||
                    support_provider != static_cast<bool>(callbacks.on_endpoint_support),
                InvalidArgumentException,
                "TimeLoop: a support provider installs on_attempt_support, on_stage_correction and "
                "on_endpoint_support together");
    FE_THROW_IF(support_provider && host_owners == nullptr, InvalidArgumentException,
                "TimeLoop: the attempt-support hooks need the run on the host's owners of its algebra");
    // Every hook that judges or transforms the final candidate runs inside the
    // final candidate gate.
    const bool candidate_acceptance_gate_enabled =
        static_cast<bool>(callbacks.on_step_candidate_ready) ||
        static_cast<bool>(callbacks.on_stage_correction) ||
        static_cast<bool>(callbacks.on_endpoint_support);
    const auto [candidate_stage_observer_minimum,
                candidate_stage_observer_maximum] =
        candidateStageBooleanMinMax(
            transient.system(), candidate_stage_observer_enabled);
    FE_THROW_IF(
        candidate_stage_observer_minimum !=
            candidate_stage_observer_maximum,
        systems::InvalidStateException,
        "TimeLoop: candidate-stage observer presence differs across the "
        "active FE communicator");
    const auto [candidate_acceptance_gate_minimum,
                candidate_acceptance_gate_maximum] =
        candidateStageBooleanMinMax(
            transient.system(), candidate_acceptance_gate_enabled);
    FE_THROW_IF(
        candidate_acceptance_gate_minimum !=
            candidate_acceptance_gate_maximum,
        systems::InvalidStateException,
        "TimeLoop: final candidate acceptance-gate presence differs across "
        "the active FE communicator");
    const auto [support_provider_minimum, support_provider_maximum] =
        candidateStageBooleanMinMax(transient.system(), support_provider);
    FE_THROW_IF(support_provider_minimum != support_provider_maximum,
                systems::InvalidStateException,
                "TimeLoop: attempt-support provider presence differs across the active FE communicator");

    // The one capability row and record name of every time level of this run (options_ and the system's temporal
    // order are fixed in a run).
    const auto stage_capabilities = operatorStageCapabilities(options_, transient.system().temporalOrder());
    const auto stage_record_name = operatorStageRecordName(options_);
    // A candidate-stage observer needs an integrator that hands it every converged attempt of this system.
    FE_THROW_IF(
        candidate_stage_observer_enabled &&
            !stage_capabilities.observation_available,
        NotImplementedException,
        "TimeLoop: candidate-stage observation currently supports "
        "Backward Euler, the explicit DG0 route, and first-order "
        "generalized-alpha only when the system temporal order is "
        "exactly one");

    if (transient.system().hasBorderedGlobalFields()) {
        // The bordered global DOFs keep their history in the system, and this
        // loop moves it with the field history for the one-step and BDF2
        // schemes below.
        const auto scheme = options_.scheme;
        const bool supported =
            scheme == SchemeKind::BackwardEuler || scheme == SchemeKind::DG0 ||
            scheme == SchemeKind::BDF2 || scheme == SchemeKind::ThetaMethod || scheme == SchemeKind::CG1 ||
            (scheme == SchemeKind::GeneralizedAlpha && transient.system().temporalOrder() <= 1);
        FE_THROW_IF(!supported && !transient.system().timeDerivativeFields().empty(), NotImplementedException,
                    "TimeLoop: the bordered lowering of global fields supports Backward Euler, BDF2, the theta "
                    "method and first-order generalized alpha; use the InMatrix lowering for this scheme");
        transient.system().setBorderedGlobalHistoryDepth(std::max(2, history.historyDepth()));
    }

    const double t0 = options_.t0;
    const double t_end = options_.t_end;

    // The algebra the run solves on: the one it is given, or, while an attempt is bound to a support, the
    // support's, which the host's owners then hold.
    const backends::BackendFactory* bound_factory = &factory;
    backends::LinearSolver* bound_linear = &linear;

    // The run's layout epoch (LayoutEpoch), on the history and algebra it is given, from t0 with the nominal step.
    // A run with a support provider solves nothing on the host's accepted support: it binds the epoch to each
    // attempt's support instead.  The run reads the layout's count and resources through the names below.
    LayoutEpoch layout = support_provider
        ? LayoutEpoch(options_)
        : LayoutEpoch(transient, factory, linear, history, options_, t0, options_.dt,
                      static_cast<bool>(callbacks.on_candidate_stage));
    const GlobalIndex& n_dofs = layout.n_dofs;
    NewtonSolver& newton = *layout.newton;
    NewtonWorkspace& workspace = layout.workspace;
    MultiStageSolver& stages = *layout.stages;
    auto& scratch_vec0 = layout.scratch_vec0;
    auto& scratch_vec1 = layout.scratch_vec1;
    auto& scratch_vec2 = layout.scratch_vec2;
    auto& generalized_alpha_rate_n = layout.generalized_alpha_rate_n;
    auto& candidate_stage_state = layout.candidate_stage_state;
    auto& candidate_stage_rate = layout.candidate_stage_rate;
    auto& candidate_stage_start_rate = layout.candidate_stage_start_rate;

    // Interface-tracking constraints can change their slave/master topology
    // between steps, which re-augments the system sparsity patterns. The
    // workspace Jacobian was allocated from the epoch's pattern; backends
    // with immutable stored patterns (Eigen CSR) silently drop writes outside
    // it, so the matrix must be reallocated whenever the pattern revision moves.
    auto ensure_workspace_matches_sparsity = [&]() {
        const auto revision = transient.system().sparsityPatternRevision();
        // The pattern revision follows the rank-local constraint structure,
        // while allocateWorkspace() is collective.
        if (!candidateStageBooleanMinMax(
                 transient.system(), revision != layout.workspace_sparsity_revision)
                 .second) {
            return;
        }
        newton.allocateWorkspace(transient.system(), *bound_factory, workspace);
        layout.workspace_sparsity_revision = revision;
    };

    // A formulation that requires constant steps refuses a run that changes
    // the step by design.
    if (const auto* requirement = findConstantStepRequirement(transient.system());
        requirement != nullptr && (options_.step_controller || options_.scheme == SchemeKind::VSVO_BDF)) {
        std::string owners;
        for (const auto& owner : requirement->owners) {
            owners += (owners.empty() ? "" : ", ") + owner;
        }
        FE_THROW(systems::InvalidStateException,
                 "TimeLoop: " + owners + " requires constant steps (its energy statement telescopes across steps "
                     "of one length); refusing a run with " +
                     std::string(options_.scheme == SchemeKind::VSVO_BDF ? "the variable-step, variable-order BDF scheme"
                                                                         : "a step controller") +
                     ". Run with a fixed step and no step controller.");
    }

    // The first-order generalized-alpha start-up rate solve refuses a declared
    // overlap on its residual operator.  Refused here, before the step loop, so
    // that a retrying step controller does not turn it into a failed attempt.
    if (options_.initializesFirstOrderRate() &&
        !history.hasUDotState()) {
        if (const auto* overlap = findOverlappingFields(transient.system());
            overlap != nullptr && overlap->residual_operator == options_.newton.residual_op &&
            transient.system().temporalOrder() <= 1 &&
            !transient.system().timeDerivativeFields(options_.newton.residual_op).empty()) {
            refuseMassOnlyStartUpRate(transient.system(), *overlap);
        }
    }

    auto dt12_nohistory = std::make_shared<const Dt12NoHistoryIntegrator>();

    auto ensureSecondOrderKinematics = [&](bool overwrite_u_dot, bool overwrite_u_ddot, bool require_u_ddot) {
        if (!overwrite_u_dot && !overwrite_u_ddot) {
            return;
        }

        history.ensureSecondOrderState(*bound_factory);

        const auto init = utils::initializeSecondOrderStateFromDisplacementHistory(
            history,
            history.uDot().localSpan(),
            history.uDDot().localSpan(),
            /*overwrite_u_dot=*/overwrite_u_dot,
            /*overwrite_u_ddot=*/overwrite_u_ddot);
        bool acceleration_initialized = init.initialized_acceleration;

        auto& sys = transient.system();
        const auto& constraints = sys.constraints();

        if (overwrite_u_ddot && !acceleration_initialized) {
            // Fall back to a residual-based acceleration initialization at the current time:
            //   M a_n + other(u_n, v_n, t_n) = 0  =>  M a_n = -other
            //
            // This is intended as a robust restart path when only displacement (and optionally velocity)
            // history is available.
            const double dt = (history.dtPrev() > 0.0 && std::isfinite(history.dtPrev()))
                ? history.dtPrev()
                : history.dt();
            FE_THROW_IF(!(dt > 0.0) || !std::isfinite(dt), systems::InvalidStateException,
                        "TimeLoop: cannot initialize (uDot,uDDot) with invalid dt");

            FE_THROW_IF(!workspace.isAllocated(), systems::InvalidStateException,
                        "TimeLoop: Newton workspace not allocated for (uDot,uDDot) initialization");
            FE_CHECK_NOT_NULL(dt12_nohistory.get(), "TimeLoop: dt12_nohistory integrator");

            std::unique_ptr<backends::GenericMatrix> monolithic_mass;
            auto& mass = monolithicWorkspaceMatrix(transient.system(), options_.newton.jacobian_op, workspace,
                                                   monolithic_mass);
            auto& rhs = *workspace.residual;
            auto& u_prev_scratch = *workspace.delta;

            const auto u_n = history.uPrevSpan();
            const auto v_n = history.uDotSpan();
            auto u_prev = u_prev_scratch.localSpan();
            FE_CHECK_ARG(u_prev.size() == u_n.size() && v_n.size() == u_n.size(),
                         "TimeLoop: size mismatch in (uDot,uDDot) initialization");

            for (std::size_t i = 0; i < u_prev.size(); ++i) {
                u_prev[i] = u_n[i] - static_cast<Real>(dt) * v_n[i];
            }
            if (!constraints.empty()) {
                constraints.distributeHomogeneous(u_prev_scratch);
            }

            rhs.zero();
            auto rhs_view = rhs.createAssemblyView();
            FE_CHECK_NOT_NULL(rhs_view.get(), "TimeLoop: initialization rhs assembly view");

            systems::SystemStateView state;
            state.time = history.time();
            state.dt = dt;
            state.dt_prev = history.dtPrev();
            state.u = u_n;
            state.u_prev = std::span<const Real>(u_prev.data(), u_prev.size());
            state.u_prev2 = u_n; // satisfies validation; dt2 terms are disabled below.

            auto other_integrator = std::make_shared<const DerivativeWeightedIntegrator>(
                bdf1,
                /*time_derivative_weight=*/static_cast<Real>(1.0),
                /*non_time_derivative_weight=*/static_cast<Real>(1.0),
                /*dt1_term_weight=*/static_cast<Real>(1.0),
                /*dt2_term_weight=*/static_cast<Real>(0.0));
            systems::TransientSystem transient_other(sys, other_integrator);
            systems::AssemblyRequest req_other;
            req_other.op = options_.newton.residual_op;
            req_other.want_vector = true;
            req_other.zero_outputs = true;

            transient_other.system().beginTimeStep();
            (void)transient_other.assemble(req_other, state, nullptr, rhs_view.get());

            auto b = rhs.localSpan();
            for (auto& v : b) {
                v = -v;
            }

            mass.zero();
            auto mass_view = mass.createAssemblyView();
            FE_CHECK_NOT_NULL(mass_view.get(), "TimeLoop: initialization mass assembly view");

            auto mass_integrator = std::make_shared<const DerivativeWeightedIntegrator>(
                dt12_nohistory,
                /*time_derivative_weight=*/static_cast<Real>(1.0),
                /*non_time_derivative_weight=*/static_cast<Real>(0.0),
                /*dt1_term_weight=*/static_cast<Real>(0.0),
                // Dt12NoHistory provides dt(u,2) with coeff 1/dt^2; scale so dt(u,2) is interpreted as "a".
                /*dt2_term_weight=*/static_cast<Real>(dt * dt));
            systems::TransientSystem transient_mass(sys, mass_integrator);
            systems::AssemblyRequest req_mass;
            req_mass.op = options_.newton.jacobian_op;
            req_mass.want_matrix = true;
            req_mass.zero_outputs = true;

            systems::SystemStateView state_mass;
            state_mass.time = history.time();
            state_mass.dt = dt;
            state_mass.dt_prev = history.dtPrev();
            state_mass.u = u_n;

            transient_mass.system().beginTimeStep();
            (void)transient_mass.assemble(req_mass, state_mass, mass_view.get(), nullptr);

            history.uDDot().zero();
            const auto init_dirichlet_dofs = setLinearDirichletDofs(*bound_linear, constraints);
            logInitializationSolveDiagnostics("u_ddot", constraints, init_dirichlet_dofs, mass, rhs);
            const auto solve_rep = bound_linear->solve(mass, history.uDDot(), rhs);
            if (!solve_rep.converged) {
                if (require_u_ddot) {
                    FE_THROW(systems::InvalidStateException,
                             "TimeLoop: failed to initialize uDDot from residual (linear solve did not converge)");
                }
                history.uDDot().zero();
            } else {
                acceleration_initialized = true;
            }
        }

        if (!constraints.empty()) {
            if (overwrite_u_dot) {
                constraints.distributeHomogeneous(history.uDot());
            }
            if (overwrite_u_ddot) {
                constraints.distributeHomogeneous(history.uDDot());
            }
        }

        if (require_u_ddot && overwrite_u_ddot && !acceleration_initialized) {
            // If we got here, the residual-based fallback did not throw but also didn't
            // manage to establish a usable acceleration. Do not proceed silently.
            FE_THROW(systems::InvalidStateException,
                     "TimeLoop: missing initial uDDot for 2nd-order scheme; provide TimeHistory::uDDot or displacement history >= 3");
        }
    };

    auto solveThetaStep = [&](double theta, double solve_time, double dt) -> NewtonReport {
        ImplicitStageSpec stage;
        stage.integrator = bdf1;
        stage.weights = thetaStepStageWeights(theta);
        stage.solve_time = solve_time;

        ResidualAdditionSpec add;
        add.integrator = bdf1;
        add.weights = thetaStepAdditionWeights(theta);

        systems::SystemStateView prev_state;
        prev_state.time = history.time();
        prev_state.dt = dt;
        prev_state.dt_prev = history.dtPrev();
        prev_state.u = history.uPrevSpan();
        prev_state.u_prev = history.uPrevSpan();
        prev_state.u_prev2 = history.uPrev2Span();
        prev_state.u_vector = &history.uPrev();
        prev_state.u_prev_vector = &history.uPrev();
        prev_state.u_prev2_vector = &history.uPrev2();
        prev_state.u_history = history.uHistorySpans();
        prev_state.dt_history = history.dtHistory();
        // The bordered global DOFs of the previous state: their committed values.
        prev_state.bordered_global_values = transient.system().borderedGlobalCommittedValues();

        add.state = prev_state;
        stage.residual_addition = add;

        return stages.solveImplicitStage(transient.system(), *bound_linear, history, workspace, stage, scratch_vec0.get());
    };

    auto writeStructuralHistoryConstants = [](double alpha_m,
                                             double alpha_f,
                                             double beta,
                                             double gamma,
                                             double dt,
                                             std::span<const Real> u_n,
                                             std::span<const Real> v_n,
                                             std::span<const Real> a_n,
                                             std::span<Real> out_const_a,
                                             std::span<Real> out_const_v) {
        FE_THROW_IF(!(alpha_f > 0.0) || !std::isfinite(alpha_f), InvalidArgumentException,
                    "TimeLoop: structural scheme requires finite alpha_f > 0");
        FE_THROW_IF(!(beta > 0.0) || !std::isfinite(beta), InvalidArgumentException,
                    "TimeLoop: structural scheme requires finite beta > 0");
        FE_THROW_IF(!(gamma > 0.0) || !std::isfinite(gamma), InvalidArgumentException,
                    "TimeLoop: structural scheme requires finite gamma > 0");
        FE_THROW_IF(!(dt > 0.0) || !std::isfinite(dt), InvalidArgumentException,
                    "TimeLoop: structural scheme requires finite dt > 0");
        FE_CHECK_ARG(u_n.size() == v_n.size() && u_n.size() == a_n.size(), "TimeLoop: structural state size mismatch");
        FE_CHECK_ARG(out_const_a.size() == u_n.size() && out_const_v.size() == u_n.size(),
                     "TimeLoop: structural constants size mismatch");

        const double inv_dt = 1.0 / dt;
        const double inv_beta = 1.0 / beta;
        const double inv_beta_dt = inv_beta * inv_dt;
        const double inv_beta_dt2 = inv_beta_dt * inv_dt;

        const double a_c_u = -(alpha_m / alpha_f) * inv_beta_dt2;
        const double a_c_v = -alpha_m * inv_beta_dt;
        const double a_c_a = 1.0 - alpha_m * (0.5 * inv_beta);

        const double v_c_u = -gamma * inv_beta_dt;
        const double v_c_v = 1.0 - alpha_f * gamma * inv_beta;
        const double v_c_a = alpha_f * dt * (1.0 - gamma * (0.5 * inv_beta));

        for (std::size_t i = 0; i < u_n.size(); ++i) {
            out_const_a[i] = static_cast<Real>(a_c_u) * u_n[i] + static_cast<Real>(a_c_v) * v_n[i] + static_cast<Real>(a_c_a) * a_n[i];
            out_const_v[i] = static_cast<Real>(v_c_u) * u_n[i] + static_cast<Real>(v_c_v) * v_n[i] + static_cast<Real>(v_c_a) * a_n[i];
        }
    };

    class OffsetSystemView final : public assembly::GlobalSystemView {
    public:
        OffsetSystemView(assembly::GlobalSystemView& inner, GlobalIndex row_offset, GlobalIndex col_offset)
            : inner_(&inner)
            , row_offset_(row_offset)
            , col_offset_(col_offset)
        {
        }

        void addMatrixEntries(std::span<const GlobalIndex> dofs,
                              std::span<const Real> local_matrix,
                              assembly::AddMode mode) override
        {
            addMatrixEntries(dofs, dofs, local_matrix, mode);
        }

        void addMatrixEntries(std::span<const GlobalIndex> row_dofs,
                              std::span<const GlobalIndex> col_dofs,
                              std::span<const Real> local_matrix,
                              assembly::AddMode mode) override
        {
            FE_CHECK_NOT_NULL(inner_, "OffsetSystemView::inner");
            shifted_rows_.resize(row_dofs.size());
            shifted_cols_.resize(col_dofs.size());
            for (std::size_t i = 0; i < row_dofs.size(); ++i) {
                shifted_rows_[i] = row_dofs[i] + row_offset_;
            }
            for (std::size_t j = 0; j < col_dofs.size(); ++j) {
                shifted_cols_[j] = col_dofs[j] + col_offset_;
            }
            inner_->addMatrixEntries(shifted_rows_, shifted_cols_, local_matrix, mode);
        }

        void addMatrixEntry(GlobalIndex row, GlobalIndex col, Real value, assembly::AddMode mode) override
        {
            FE_CHECK_NOT_NULL(inner_, "OffsetSystemView::inner");
            inner_->addMatrixEntry(row + row_offset_, col + col_offset_, value, mode);
        }

        void setDiagonal(std::span<const GlobalIndex> dofs, std::span<const Real> values) override
        {
            FE_THROW_IF(dofs.size() != values.size(), InvalidArgumentException, "OffsetSystemView::setDiagonal: size mismatch");
            for (std::size_t i = 0; i < dofs.size(); ++i) {
                setDiagonal(dofs[i], values[i]);
            }
        }

        void setDiagonal(GlobalIndex dof, Real value) override
        {
            addMatrixEntry(dof, dof, value, assembly::AddMode::Insert);
        }

        void zeroRows(std::span<const GlobalIndex> rows, bool set_diagonal) override
        {
            FE_CHECK_NOT_NULL(inner_, "OffsetSystemView::inner");
            shifted_rows_.resize(rows.size());
            for (std::size_t i = 0; i < rows.size(); ++i) {
                shifted_rows_[i] = rows[i] + row_offset_;
            }
            inner_->zeroRows(shifted_rows_, set_diagonal);
        }

        void addVectorEntries(std::span<const GlobalIndex> dofs,
                              std::span<const Real> local_vector,
                              assembly::AddMode mode) override
        {
            FE_CHECK_NOT_NULL(inner_, "OffsetSystemView::inner");
            shifted_rows_.resize(dofs.size());
            for (std::size_t i = 0; i < dofs.size(); ++i) {
                shifted_rows_[i] = dofs[i] + row_offset_;
            }
            inner_->addVectorEntries(shifted_rows_, local_vector, mode);
        }

        void addVectorEntry(GlobalIndex dof, Real value, assembly::AddMode mode) override
        {
            FE_CHECK_NOT_NULL(inner_, "OffsetSystemView::inner");
            inner_->addVectorEntry(dof + row_offset_, value, mode);
        }

        void setVectorEntries(std::span<const GlobalIndex> dofs, std::span<const Real> values) override
        {
            FE_CHECK_NOT_NULL(inner_, "OffsetSystemView::inner");
            shifted_rows_.resize(dofs.size());
            for (std::size_t i = 0; i < dofs.size(); ++i) {
                shifted_rows_[i] = dofs[i] + row_offset_;
            }
            inner_->setVectorEntries(shifted_rows_, values);
        }

        void zeroVectorEntries(std::span<const GlobalIndex> dofs) override
        {
            FE_CHECK_NOT_NULL(inner_, "OffsetSystemView::inner");
            shifted_rows_.resize(dofs.size());
            for (std::size_t i = 0; i < dofs.size(); ++i) {
                shifted_rows_[i] = dofs[i] + row_offset_;
            }
            inner_->zeroVectorEntries(shifted_rows_);
        }

        void beginAssemblyPhase() override
        {
            FE_CHECK_NOT_NULL(inner_, "OffsetSystemView::inner");
            inner_->beginAssemblyPhase();
        }

        void endAssemblyPhase() override
        {
            FE_CHECK_NOT_NULL(inner_, "OffsetSystemView::inner");
            inner_->endAssemblyPhase();
        }

        void finalizeAssembly() override
        {
            FE_CHECK_NOT_NULL(inner_, "OffsetSystemView::inner");
            inner_->finalizeAssembly();
        }

        [[nodiscard]] assembly::AssemblyPhase getPhase() const noexcept override
        {
            return inner_ ? inner_->getPhase() : assembly::AssemblyPhase::NotStarted;
        }

        [[nodiscard]] bool hasMatrix() const noexcept override { return inner_ ? inner_->hasMatrix() : false; }
        [[nodiscard]] bool hasVector() const noexcept override { return inner_ ? inner_->hasVector() : false; }
        [[nodiscard]] GlobalIndex numRows() const noexcept override { return inner_ ? inner_->numRows() : 0; }
        [[nodiscard]] GlobalIndex numCols() const noexcept override { return inner_ ? inner_->numCols() : 0; }
        [[nodiscard]] std::string backendName() const override { return inner_ ? inner_->backendName() : "<null>"; }

        void zero() override
        {
            FE_CHECK_NOT_NULL(inner_, "OffsetSystemView::inner");
            inner_->zero();
        }

	    private:
	        assembly::GlobalSystemView* inner_{nullptr};
	        GlobalIndex row_offset_{0};
	        GlobalIndex col_offset_{0};
	        std::vector<GlobalIndex> shifted_rows_{};
	        std::vector<GlobalIndex> shifted_cols_{};
	    };

	    using CollocationMethod = collocation::CollocationMethod;
	    using CollocationFamily = collocation::CollocationFamily;
	    using SecondOrderCollocationData = collocation::SecondOrderCollocationData;

	    std::unordered_map<int, CollocationMethod> collocation_gauss{};
	    std::unordered_map<int, CollocationMethod> collocation_radau{};

	    auto getCollocationMethod = [&](CollocationFamily family, int stages) -> const CollocationMethod& {
	        auto& cache = (family == CollocationFamily::Gauss) ? collocation_gauss : collocation_radau;
	        auto it = cache.find(stages);
	        if (it != cache.end()) {
	            return it->second;
	        }
	        auto [ins_it, inserted] = cache.emplace(stages, collocation::buildCollocationMethod(family, stages));
	        FE_CHECK_ARG(inserted, "TimeLoop: failed to cache collocation method");
	        return ins_it->second;
	    };

	    std::unordered_map<int, SecondOrderCollocationData> collocation_so_gauss{};
	    std::unordered_map<int, SecondOrderCollocationData> collocation_so_radau{};

	    auto getSecondOrderCollocationData = [&](CollocationFamily family, int stages) -> const SecondOrderCollocationData& {
	        auto& cache = (family == CollocationFamily::Gauss) ? collocation_so_gauss : collocation_so_radau;
	        auto it = cache.find(stages);
	        if (it != cache.end()) {
	            return it->second;
	        }
	        const auto& method = getCollocationMethod(family, stages);
	        auto [ins_it, inserted] = cache.emplace(stages, collocation::buildSecondOrderCollocationData(method));
	        FE_CHECK_ARG(inserted, "TimeLoop: failed to cache collocation second-order data");
	        return ins_it->second;
	    };

    auto& collocation = layout.collocation;

    auto ensureCollocationWorkspace = [&](int stages_needed, bool need_block_system) {
        const bool stage_ok =
            collocation.stage_values && collocation.stage_combination && collocation.dv0 &&
            collocation.stages == stages_needed;
        const bool block_ok =
            collocation.jacobian && collocation.residual && collocation.delta;

        if (stage_ok && (!need_block_system || block_ok)) {
            return;
        }

        CollocationWorkspace next{};
        next.stages = stages_needed;
        next.dt_integrator = std::make_shared<const Dt12NoHistoryIntegrator>();
        next.stage_values = bound_factory->createVector(static_cast<GlobalIndex>(stages_needed) * n_dofs);
        next.stage_combination = bound_factory->createVector(n_dofs);
        next.dv0 = bound_factory->createVector(n_dofs);

        FE_CHECK_NOT_NULL(next.stage_values.get(), "TimeLoop: collocation stage_values");
        FE_CHECK_NOT_NULL(next.stage_combination.get(), "TimeLoop: collocation stage_combination");
        FE_CHECK_NOT_NULL(next.dv0.get(), "TimeLoop: collocation dv0");

        if (need_block_system) {
            const auto& base_pattern = transient.system().sparsity(options_.newton.jacobian_op);
            sparsity::SparsityPattern block_pattern(static_cast<GlobalIndex>(stages_needed) * n_dofs,
                                                    static_cast<GlobalIndex>(stages_needed) * n_dofs);

            for (int bi = 0; bi < stages_needed; ++bi) {
                const GlobalIndex row_offset = static_cast<GlobalIndex>(bi) * n_dofs;
                for (GlobalIndex r = 0; r < n_dofs; ++r) {
                    const auto cols = base_pattern.getRowSpan(r);
                    for (int bj = 0; bj < stages_needed; ++bj) {
                        const GlobalIndex col_offset = static_cast<GlobalIndex>(bj) * n_dofs;
                        for (const GlobalIndex c : cols) {
                            block_pattern.addEntry(row_offset + r, col_offset + c);
                        }
                    }
                }
            }
            block_pattern.finalize();

            next.jacobian = bound_factory->createMatrix(block_pattern);
            next.residual = bound_factory->createVector(static_cast<GlobalIndex>(stages_needed) * n_dofs);
            next.delta = bound_factory->createVector(static_cast<GlobalIndex>(stages_needed) * n_dofs);

            FE_CHECK_NOT_NULL(next.jacobian.get(), "TimeLoop: collocation jacobian");
            FE_CHECK_NOT_NULL(next.residual.get(), "TimeLoop: collocation residual");
            FE_CHECK_NOT_NULL(next.delta.get(), "TimeLoop: collocation delta");

            next.jacobian->zero();
            next.residual->zero();
            next.delta->zero();
        }

        next.stage_values->zero();
        next.stage_combination->zero();
        next.dv0->zero();

        collocation = std::move(next);
    };

    auto solveCollocationStep = [&](const CollocationMethod& method,
                                    double t_step,
                                    double t_end_step,
                                    double dt_step) -> NewtonReport {
        FE_THROW_IF(method.stages <= 0, InvalidArgumentException, "TimeLoop: invalid collocation method");
        FE_THROW_IF(static_cast<int>(method.c.size()) != method.stages ||
                        static_cast<int>(method.row_sums.size()) != method.stages ||
                        static_cast<int>(method.ainv.size()) != method.stages * method.stages,
                    InvalidArgumentException,
                    "TimeLoop: invalid collocation method coefficients");
        if (!method.stiffly_accurate) {
            FE_THROW_IF(static_cast<int>(method.final_w.size()) != method.stages, InvalidArgumentException,
                        "TimeLoop: collocation method requires final_w");
        }

        const int temporal_order = transient.system().temporalOrder();
        FE_THROW_IF(temporal_order != 1 && temporal_order != 2, NotImplementedException,
                    "TimeLoop: cG/dG collocation supports temporal order 1 (dt(u)) or 2 (dt(u,2))");

        const bool use_stage_gauss_seidel =
            (options_.collocation_solve == CollocationSolveStrategy::StageGaussSeidel);
        FE_THROW_IF(!use_stage_gauss_seidel &&
                        !options_.newton.field_residual_criteria.empty(),
                    InvalidArgumentException,
                    "TimeLoop: monolithic collocation does not support "
                    "Newton field_residual_criteria; use the "
                    "StageGaussSeidel collocation solve strategy");

        ensureCollocationWorkspace(method.stages, /*need_block_system=*/!use_stage_gauss_seidel);

        auto& sys = transient.system();
        const auto& constraints = sys.constraints();
        const bool timed_constraints =
            candidateStageBooleanMinMax(sys, sys.constraintDependencyDeclaration().value.time).second;
        const auto stageTime = [&](int i) {
            return utils::stageCoordinateTime(method.c[static_cast<std::size_t>(i)], t_step, dt_step, t_end_step);
        };
        const auto updateConstraintTime = [&](double time) {
            if (timed_constraints) sys.updateConstraints(time, dt_step);
        };

        const CollocationFamily family = method.stiffly_accurate ? CollocationFamily::RadauIIA : CollocationFamily::Gauss;
        const SecondOrderCollocationData* so_data = nullptr;
        if (temporal_order == 2) {
            so_data = &getSecondOrderCollocationData(family, method.stages);
        }

        if (temporal_order == 2) {
            const bool had_u_dot = history.hasUDotState();
            ensureSecondOrderKinematics(/*overwrite_u_dot=*/!had_u_dot,
                                        /*overwrite_u_ddot=*/false,
                                        /*require_u_ddot=*/false);
        }

        updateConstraintTime(t_step);
        updateGhostsAndDistributeAcceptedState(constraints, history);
        const auto u_n = history.uPrevSpan();
        FE_CHECK_ARG(static_cast<GlobalIndex>(u_n.size()) == n_dofs, "TimeLoop: collocation u_n size mismatch");

        auto U_all = collocation.stage_values->localSpan();
        FE_CHECK_ARG(U_all.size() == static_cast<std::size_t>(method.stages) * static_cast<std::size_t>(n_dofs),
                     "TimeLoop: collocation stage_values size mismatch");

        // Initial guess: set all stages to u_n.
        for (int s = 0; s < method.stages; ++s) {
            auto Ui = U_all.subspan(static_cast<std::size_t>(s) * static_cast<std::size_t>(n_dofs),
                                    static_cast<std::size_t>(n_dofs));
            std::copy(u_n.begin(), u_n.end(), Ui.begin());
        }
        const auto distributeStages = [&] {
            if (!timed_constraints && constraints.empty()) return;
            for (int s = 0; s < method.stages; ++s) {
                updateConstraintTime(stageTime(s));
                auto Ui = U_all.subspan(static_cast<std::size_t>(s) * static_cast<std::size_t>(n_dofs),
                                        static_cast<std::size_t>(n_dofs));
                constraints.distribute(reinterpret_cast<double*>(Ui.data()), static_cast<GlobalIndex>(Ui.size()));
            }
        };
        distributeStages();

        if (temporal_order == 2) {
            auto dv0 = collocation.dv0->localSpan();
            const auto v_n = history.uDotSpan();
            FE_CHECK_ARG(dv0.size() == v_n.size(), "TimeLoop: collocation dv0 size mismatch");
            for (std::size_t i = 0; i < dv0.size(); ++i) {
                dv0[i] = static_cast<Real>(dt_step) * v_n[i];
            }
        }

        NewtonReport rep;

        if (use_stage_gauss_seidel) {
            rep.converged = true;
            rep.iterations = 0;
            rep.residual_norm0 = 0.0;
            rep.residual_norm = 0.0;

            const int max_outer = options_.collocation_max_outer_iterations;
            const double user_tol = options_.collocation_outer_tolerance;
            const double u_scale = std::max(1.0, history.uPrev().norm());
            const double tiny_tol = 10.0 * std::numeric_limits<double>::epsilon() * u_scale;

            systems::AssemblyRequest req_dt;
            req_dt.op = options_.newton.residual_op;
            req_dt.want_vector = true;
            req_dt.zero_outputs = false; // we explicitly clear scratch vectors

            auto dt1_only = std::make_shared<const DerivativeWeightedIntegrator>(
                collocation.dt_integrator,
                /*time_derivative_weight=*/static_cast<Real>(1.0),
                /*non_time_derivative_weight=*/static_cast<Real>(0.0),
                /*dt1_term_weight=*/static_cast<Real>(1.0),
                /*dt2_term_weight=*/static_cast<Real>(0.0));
            auto transient_dt1 = std::make_unique<systems::TransientSystem>(sys, dt1_only);
            FE_CHECK_NOT_NULL(transient_dt1.get(), "TimeLoop: collocation transient_dt1");

            std::unique_ptr<systems::TransientSystem> transient_dt2{};
            if (temporal_order == 2) {
                FE_CHECK_NOT_NULL(so_data, "TimeLoop: collocation second-order data");
                auto dt2_only = std::make_shared<const DerivativeWeightedIntegrator>(
                    collocation.dt_integrator,
                    /*time_derivative_weight=*/static_cast<Real>(1.0),
                    /*non_time_derivative_weight=*/static_cast<Real>(0.0),
                    /*dt1_term_weight=*/static_cast<Real>(0.0),
                    /*dt2_term_weight=*/static_cast<Real>(1.0));
                transient_dt2 = std::make_unique<systems::TransientSystem>(sys, dt2_only);
                FE_CHECK_NOT_NULL(transient_dt2.get(), "TimeLoop: collocation transient_dt2");
            }

            auto stage_old = scratch_vec2->localSpan();
            FE_CHECK_ARG(stage_old.size() == u_n.size(), "TimeLoop: collocation stage_old size mismatch");

            double last_update = 0.0;
            for (int outer = 0; outer < max_outer; ++outer) {
                double max_update = 0.0;
                double max_res = 0.0;
                bool all_converged = true;

                for (int i = 0; i < method.stages; ++i) {
                    const double stage_time = stageTime(i);
                    updateConstraintTime(stage_time);
                    auto Ui = U_all.subspan(static_cast<std::size_t>(i) * static_cast<std::size_t>(n_dofs),
                                            static_cast<std::size_t>(n_dofs));
                    FE_CHECK_ARG(Ui.size() == stage_old.size(), "TimeLoop: collocation stage size mismatch");

                    std::copy(Ui.begin(), Ui.end(), stage_old.begin());

                    auto u_guess = history.uSpan();
                    FE_CHECK_ARG(u_guess.size() == Ui.size(), "TimeLoop: collocation history.u size mismatch");
                    std::copy(Ui.begin(), Ui.end(), u_guess.begin());

                    scratch_vec0->zero();
                    auto add_view = scratch_vec0->createAssemblyView();
                    FE_CHECK_NOT_NULL(add_view.get(), "TimeLoop: collocation GS residual-add view");

                    systems::SystemStateView add_state;
                    add_state.time = stage_time;
                    add_state.dt = dt_step;
                    add_state.dt_prev = history.dtPrev();

                    Real dt1_coeff = static_cast<Real>(0.0);
                    Real dt2_coeff = static_cast<Real>(0.0);

                    auto w = collocation.stage_combination->localSpan();
                    if (temporal_order == 1) {
                        std::fill(w.begin(), w.end(), static_cast<Real>(0.0));
                        for (int j = 0; j < method.stages; ++j) {
                            if (j == i) continue;
                            const double a = method.ainv[static_cast<std::size_t>(i * method.stages + j)];
                            const auto Uj = U_all.subspan(static_cast<std::size_t>(j) * static_cast<std::size_t>(n_dofs),
                                                          static_cast<std::size_t>(n_dofs));
                            for (std::size_t k = 0; k < w.size(); ++k) {
                                w[k] += static_cast<Real>(a) * Uj[k];
                            }
                        }
                        const double ssum = method.row_sums[static_cast<std::size_t>(i)];
                        for (std::size_t k = 0; k < w.size(); ++k) {
                            w[k] -= static_cast<Real>(ssum) * u_n[k];
                        }
                        if (!constraints.empty()) {
                            constraints.distributeHomogeneous(*collocation.stage_combination);
                        }

                        add_state.u = std::span<const Real>(w.data(), w.size());
                        transient_dt1->system().beginTimeStep();
                        (void)transient_dt1->assemble(req_dt, add_state, nullptr, add_view.get());

                        const double aii = method.ainv[static_cast<std::size_t>(i * method.stages + i)];
                        dt1_coeff = static_cast<Real>(aii);
                        dt2_coeff = static_cast<Real>(0.0);
                    } else {
                        FE_CHECK_NOT_NULL(so_data, "TimeLoop: collocation second-order data");
                        FE_CHECK_NOT_NULL(transient_dt2.get(), "TimeLoop: collocation transient_dt2");
                        const auto dv0 = collocation.dv0->localSpan();

                        // Constant part for dt(u).
                        std::fill(w.begin(), w.end(), static_cast<Real>(0.0));
                        const double c1_u0 = so_data->d1_u0[static_cast<std::size_t>(i)];
                        const double c1_dv0 = so_data->d1_dv0[static_cast<std::size_t>(i)];
                        for (std::size_t k = 0; k < w.size(); ++k) {
                            w[k] += static_cast<Real>(c1_u0) * u_n[k] + static_cast<Real>(c1_dv0) * dv0[k];
                        }
                        for (int j = 0; j < method.stages; ++j) {
                            if (j == i) continue;
                            const double a1 = so_data->d1[static_cast<std::size_t>(i * method.stages + j)];
                            const auto Uj = U_all.subspan(static_cast<std::size_t>(j) * static_cast<std::size_t>(n_dofs),
                                                          static_cast<std::size_t>(n_dofs));
                            for (std::size_t k = 0; k < w.size(); ++k) {
                                w[k] += static_cast<Real>(a1) * Uj[k];
                            }
                        }
                        if (!constraints.empty()) {
                            constraints.distributeHomogeneous(*collocation.stage_combination);
                        }

                        add_state.u = std::span<const Real>(w.data(), w.size());
                        transient_dt1->system().beginTimeStep();
                        (void)transient_dt1->assemble(req_dt, add_state, nullptr, add_view.get());

                        // Constant part for dt(u,2) added into the same residual-add vector.
                        std::fill(w.begin(), w.end(), static_cast<Real>(0.0));
                        const double c2_u0 = so_data->d2_u0[static_cast<std::size_t>(i)];
                        const double c2_dv0 = so_data->d2_dv0[static_cast<std::size_t>(i)];
                        for (std::size_t k = 0; k < w.size(); ++k) {
                            w[k] += static_cast<Real>(c2_u0) * u_n[k] + static_cast<Real>(c2_dv0) * dv0[k];
                        }
                        for (int j = 0; j < method.stages; ++j) {
                            if (j == i) continue;
                            const double a2 = so_data->d2[static_cast<std::size_t>(i * method.stages + j)];
                            const auto Uj = U_all.subspan(static_cast<std::size_t>(j) * static_cast<std::size_t>(n_dofs),
                                                          static_cast<std::size_t>(n_dofs));
                            for (std::size_t k = 0; k < w.size(); ++k) {
                                w[k] += static_cast<Real>(a2) * Uj[k];
                            }
                        }
                        if (!constraints.empty()) {
                            constraints.distributeHomogeneous(*collocation.stage_combination);
                        }

                        add_state.u = std::span<const Real>(w.data(), w.size());
                        transient_dt2->system().beginTimeStep();
                        (void)transient_dt2->assemble(req_dt, add_state, nullptr, add_view.get());

                        const double a1ii = so_data->d1[static_cast<std::size_t>(i * method.stages + i)];
                        const double a2ii = so_data->d2[static_cast<std::size_t>(i * method.stages + i)];
                        dt1_coeff = static_cast<Real>(a1ii);
                        dt2_coeff = static_cast<Real>(a2ii);
                    }

                    auto stage_integrator = std::make_shared<const DerivativeWeightedIntegrator>(
                        collocation.dt_integrator,
                        /*time_derivative_weight=*/static_cast<Real>(1.0),
                        /*non_time_derivative_weight=*/static_cast<Real>(1.0),
                        /*dt1_term_weight=*/dt1_coeff,
                        /*dt2_term_weight=*/dt2_coeff);
                    systems::TransientSystem transient_stage(sys, stage_integrator);
                    const auto nr_i = newton.solveStep(transient_stage, *bound_linear, stage_time, history, workspace, scratch_vec0.get());

                    rep.iterations += nr_i.iterations;
                    rep.linear = nr_i.linear;
                    max_res = std::max(max_res, nr_i.residual_norm);
                    if (outer == 0) {
                        rep.residual_norm0 = std::max(rep.residual_norm0, nr_i.residual_norm0);
                    }
                    all_converged = all_converged && nr_i.converged;

                    auto u_new = history.uSpan();
                    std::copy(u_new.begin(), u_new.end(), Ui.begin());

                    double diff2 = 0.0;
                    for (std::size_t k = 0; k < u_new.size(); ++k) {
                        const double diff = static_cast<double>(u_new[k] - stage_old[k]);
                        diff2 += diff * diff;
                    }
                    max_update = std::max(max_update, std::sqrt(diff2));
                }

                rep.residual_norm = max_res;
                last_update = max_update;

                if (!all_converged) {
                    rep.converged = false;
                    return rep;
                }

                const double tol = (user_tol > 0.0) ? user_tol : tiny_tol;
                if (max_update <= tol) {
                    break;
                }
            }

            if (user_tol > 0.0 && last_update > user_tol) {
                rep.converged = false;
                return rep;
            }
        } else {
            const int max_it = options_.newton.max_iterations;
            double prev_residual_norm = -1.0;
            for (int it = 0; it < max_it; ++it) {
            collocation.jacobian->zero();
            collocation.residual->zero();

            systems::AssemblyRequest req_matrix;
            req_matrix.op = options_.newton.jacobian_op;
            req_matrix.want_matrix = true;
            req_matrix.zero_outputs = false;

            systems::AssemblyRequest req_vector;
            req_vector.op = options_.newton.residual_op;
            req_vector.want_vector = true;
            req_vector.zero_outputs = false;

            for (int i = 0; i < method.stages; ++i) {
                const double stage_time = stageTime(i);
                updateConstraintTime(stage_time);
                const GlobalIndex row_offset = static_cast<GlobalIndex>(i) * n_dofs;

                auto Ui = U_all.subspan(static_cast<std::size_t>(i) * static_cast<std::size_t>(n_dofs),
                                        static_cast<std::size_t>(n_dofs));

                if (temporal_order == 1) {
                    // Assemble dt(u) term residual using the A^{-1} combination.
                    {
                        auto w = collocation.stage_combination->localSpan();
                        std::fill(w.begin(), w.end(), static_cast<Real>(0.0));

                        for (int j = 0; j < method.stages; ++j) {
                            const double a = method.ainv[static_cast<std::size_t>(i * method.stages + j)];
                            const auto Uj = U_all.subspan(static_cast<std::size_t>(j) * static_cast<std::size_t>(n_dofs),
                                                          static_cast<std::size_t>(n_dofs));
                            for (std::size_t k = 0; k < Uj.size(); ++k) {
                                w[k] += static_cast<Real>(a) * Uj[k];
                            }
                        }

                        const double ssum = method.row_sums[static_cast<std::size_t>(i)];
                        for (std::size_t k = 0; k < w.size(); ++k) {
                            w[k] -= static_cast<Real>(ssum) * u_n[k];
                        }

                        auto dt_only = std::make_shared<const WeightedIntegrator>(collocation.dt_integrator,
                                                                                  /*time_derivative_weight=*/static_cast<Real>(1.0),
                                                                                  /*non_time_derivative_weight=*/static_cast<Real>(0.0));
                        systems::TransientSystem transient_dt(sys, dt_only);

                        systems::SystemStateView state;
                        state.time = stage_time;
                        state.dt = dt_step;
                        state.dt_prev = history.dtPrev();
                        state.u = std::span<const Real>(w.data(), w.size());

                        auto r_view = collocation.residual->createAssemblyView();
                        FE_CHECK_NOT_NULL(r_view.get(), "TimeLoop: collocation residual view");
                        OffsetSystemView r_block(*r_view, row_offset, /*col_offset=*/0);
                        sys.beginTimeStep();
                        (void)transient_dt.assemble(req_vector, state, nullptr, &r_block);
                    }

                    // Assemble non-dt residual at U_i.
                    {
                        auto non_dt = std::make_shared<const WeightedIntegrator>(collocation.dt_integrator,
                                                                                 /*time_derivative_weight=*/static_cast<Real>(0.0),
                                                                                 /*non_time_derivative_weight=*/static_cast<Real>(1.0));
                        systems::TransientSystem transient_nd(sys, non_dt);

                        systems::SystemStateView state;
                        state.time = stage_time;
                        state.dt = dt_step;
                        state.dt_prev = history.dtPrev();
                        state.u = std::span<const Real>(Ui.data(), Ui.size());

                        auto r_view = collocation.residual->createAssemblyView();
                        FE_CHECK_NOT_NULL(r_view.get(), "TimeLoop: collocation residual view");
                        OffsetSystemView r_block(*r_view, row_offset, /*col_offset=*/0);
                        sys.beginTimeStep();
                        (void)transient_nd.assemble(req_vector, state, nullptr, &r_block);
                    }

                    // Assemble Jacobian blocks.
                    for (int j = 0; j < method.stages; ++j) {
                        const GlobalIndex col_offset = static_cast<GlobalIndex>(j) * n_dofs;
                        const double a = method.ainv[static_cast<std::size_t>(i * method.stages + j)];

                        auto dt_block = std::make_shared<const WeightedIntegrator>(collocation.dt_integrator,
                                                                                   /*time_derivative_weight=*/static_cast<Real>(a),
                                                                                   /*non_time_derivative_weight=*/static_cast<Real>(0.0));
                        systems::TransientSystem transient_dt(sys, dt_block);

                        systems::SystemStateView state;
                        state.time = stage_time;
                        state.dt = dt_step;
                        state.dt_prev = history.dtPrev();
                        state.u = std::span<const Real>(Ui.data(), Ui.size());

                        auto J_view = collocation.jacobian->createAssemblyView();
                        FE_CHECK_NOT_NULL(J_view.get(), "TimeLoop: collocation jacobian view");
                        OffsetSystemView J_block(*J_view, row_offset, col_offset);
                        sys.beginTimeStep();
                        (void)transient_dt.assemble(req_matrix, state, &J_block, nullptr);
                    }

                    // Non-dt Jacobian (diagonal stage block only).
                    {
                        auto non_dt = std::make_shared<const WeightedIntegrator>(collocation.dt_integrator,
                                                                                 /*time_derivative_weight=*/static_cast<Real>(0.0),
                                                                                 /*non_time_derivative_weight=*/static_cast<Real>(1.0));
                        systems::TransientSystem transient_nd(sys, non_dt);

                        systems::SystemStateView state;
                        state.time = stage_time;
                        state.dt = dt_step;
                        state.dt_prev = history.dtPrev();
                        state.u = std::span<const Real>(Ui.data(), Ui.size());

                        auto J_view = collocation.jacobian->createAssemblyView();
                        FE_CHECK_NOT_NULL(J_view.get(), "TimeLoop: collocation jacobian view");
                        OffsetSystemView J_block(*J_view, row_offset, row_offset);
                        sys.beginTimeStep();
                        (void)transient_nd.assemble(req_matrix, state, &J_block, nullptr);
                    }
                } else {
                    FE_CHECK_NOT_NULL(so_data, "TimeLoop: collocation second-order data");
                    const auto dv0 = collocation.dv0->localSpan();

                    // Assemble dt(u) residual using Hermite stage derivatives.
                    {
                        auto w = collocation.stage_combination->localSpan();
                        std::fill(w.begin(), w.end(), static_cast<Real>(0.0));

                        const double c_u0 = so_data->d1_u0[static_cast<std::size_t>(i)];
                        const double c_dv0 = so_data->d1_dv0[static_cast<std::size_t>(i)];
                        for (std::size_t k = 0; k < w.size(); ++k) {
                            w[k] += static_cast<Real>(c_u0) * u_n[k] + static_cast<Real>(c_dv0) * dv0[k];
                        }
                        for (int j = 0; j < method.stages; ++j) {
                            const double a = so_data->d1[static_cast<std::size_t>(i * method.stages + j)];
                            const auto Uj = U_all.subspan(static_cast<std::size_t>(j) * static_cast<std::size_t>(n_dofs),
                                                          static_cast<std::size_t>(n_dofs));
                            for (std::size_t k = 0; k < Uj.size(); ++k) {
                                w[k] += static_cast<Real>(a) * Uj[k];
                            }
                        }

                        auto dt1_only = std::make_shared<const DerivativeWeightedIntegrator>(
                            collocation.dt_integrator,
                            /*time_derivative_weight=*/static_cast<Real>(1.0),
                            /*non_time_derivative_weight=*/static_cast<Real>(0.0),
                            /*dt1_term_weight=*/static_cast<Real>(1.0),
                            /*dt2_term_weight=*/static_cast<Real>(0.0));
                        systems::TransientSystem transient_dt(sys, dt1_only);

                        systems::SystemStateView state;
                        state.time = stage_time;
                        state.dt = dt_step;
                        state.dt_prev = history.dtPrev();
                        state.u = std::span<const Real>(w.data(), w.size());

                        auto r_view = collocation.residual->createAssemblyView();
                        FE_CHECK_NOT_NULL(r_view.get(), "TimeLoop: collocation residual view");
                        OffsetSystemView r_block(*r_view, row_offset, /*col_offset=*/0);
                        sys.beginTimeStep();
                        (void)transient_dt.assemble(req_vector, state, nullptr, &r_block);
                    }

                    // Assemble dt(u,2) residual using Hermite stage derivatives.
                    {
                        auto w = collocation.stage_combination->localSpan();
                        std::fill(w.begin(), w.end(), static_cast<Real>(0.0));

                        const double c_u0 = so_data->d2_u0[static_cast<std::size_t>(i)];
                        const double c_dv0 = so_data->d2_dv0[static_cast<std::size_t>(i)];
                        for (std::size_t k = 0; k < w.size(); ++k) {
                            w[k] += static_cast<Real>(c_u0) * u_n[k] + static_cast<Real>(c_dv0) * dv0[k];
                        }
                        for (int j = 0; j < method.stages; ++j) {
                            const double a = so_data->d2[static_cast<std::size_t>(i * method.stages + j)];
                            const auto Uj = U_all.subspan(static_cast<std::size_t>(j) * static_cast<std::size_t>(n_dofs),
                                                          static_cast<std::size_t>(n_dofs));
                            for (std::size_t k = 0; k < Uj.size(); ++k) {
                                w[k] += static_cast<Real>(a) * Uj[k];
                            }
                        }

                        auto dt2_only = std::make_shared<const DerivativeWeightedIntegrator>(
                            collocation.dt_integrator,
                            /*time_derivative_weight=*/static_cast<Real>(1.0),
                            /*non_time_derivative_weight=*/static_cast<Real>(0.0),
                            /*dt1_term_weight=*/static_cast<Real>(0.0),
                            /*dt2_term_weight=*/static_cast<Real>(1.0));
                        systems::TransientSystem transient_dt(sys, dt2_only);

                        systems::SystemStateView state;
                        state.time = stage_time;
                        state.dt = dt_step;
                        state.dt_prev = history.dtPrev();
                        state.u = std::span<const Real>(w.data(), w.size());

                        auto r_view = collocation.residual->createAssemblyView();
                        FE_CHECK_NOT_NULL(r_view.get(), "TimeLoop: collocation residual view");
                        OffsetSystemView r_block(*r_view, row_offset, /*col_offset=*/0);
                        sys.beginTimeStep();
                        (void)transient_dt.assemble(req_vector, state, nullptr, &r_block);
                    }

                    // Assemble non-dt residual at U_i.
                    {
                        auto non_dt = std::make_shared<const DerivativeWeightedIntegrator>(
                            collocation.dt_integrator,
                            /*time_derivative_weight=*/static_cast<Real>(0.0),
                            /*non_time_derivative_weight=*/static_cast<Real>(1.0),
                            /*dt1_term_weight=*/static_cast<Real>(0.0),
                            /*dt2_term_weight=*/static_cast<Real>(0.0));
                        systems::TransientSystem transient_nd(sys, non_dt);

                        systems::SystemStateView state;
                        state.time = stage_time;
                        state.dt = dt_step;
                        state.dt_prev = history.dtPrev();
                        state.u = std::span<const Real>(Ui.data(), Ui.size());

                        auto r_view = collocation.residual->createAssemblyView();
                        FE_CHECK_NOT_NULL(r_view.get(), "TimeLoop: collocation residual view");
                        OffsetSystemView r_block(*r_view, row_offset, /*col_offset=*/0);
                        sys.beginTimeStep();
                        (void)transient_nd.assemble(req_vector, state, nullptr, &r_block);
                    }

                    // Assemble Jacobian blocks (dt terms).
                    for (int j = 0; j < method.stages; ++j) {
                        const GlobalIndex col_offset = static_cast<GlobalIndex>(j) * n_dofs;
                        const double a1 = so_data->d1[static_cast<std::size_t>(i * method.stages + j)];
                        const double a2 = so_data->d2[static_cast<std::size_t>(i * method.stages + j)];

                        auto dt_block = std::make_shared<const DerivativeWeightedIntegrator>(
                            collocation.dt_integrator,
                            /*time_derivative_weight=*/static_cast<Real>(1.0),
                            /*non_time_derivative_weight=*/static_cast<Real>(0.0),
                            /*dt1_term_weight=*/static_cast<Real>(a1),
                            /*dt2_term_weight=*/static_cast<Real>(a2));
                        systems::TransientSystem transient_dt(sys, dt_block);

                        systems::SystemStateView state;
                        state.time = stage_time;
                        state.dt = dt_step;
                        state.dt_prev = history.dtPrev();
                        state.u = std::span<const Real>(Ui.data(), Ui.size());

                        auto J_view = collocation.jacobian->createAssemblyView();
                        FE_CHECK_NOT_NULL(J_view.get(), "TimeLoop: collocation jacobian view");
                        OffsetSystemView J_block(*J_view, row_offset, col_offset);
                        sys.beginTimeStep();
                        (void)transient_dt.assemble(req_matrix, state, &J_block, nullptr);
                    }

                    // Non-dt Jacobian (diagonal stage block only).
                    {
                        auto non_dt = std::make_shared<const DerivativeWeightedIntegrator>(
                            collocation.dt_integrator,
                            /*time_derivative_weight=*/static_cast<Real>(0.0),
                            /*non_time_derivative_weight=*/static_cast<Real>(1.0),
                            /*dt1_term_weight=*/static_cast<Real>(0.0),
                            /*dt2_term_weight=*/static_cast<Real>(0.0));
                        systems::TransientSystem transient_nd(sys, non_dt);

                        systems::SystemStateView state;
                        state.time = stage_time;
                        state.dt = dt_step;
                        state.dt_prev = history.dtPrev();
                        state.u = std::span<const Real>(Ui.data(), Ui.size());

                        auto J_view = collocation.jacobian->createAssemblyView();
                        FE_CHECK_NOT_NULL(J_view.get(), "TimeLoop: collocation jacobian view");
                        OffsetSystemView J_block(*J_view, row_offset, row_offset);
                        sys.beginTimeStep();
                        (void)transient_nd.assemble(req_matrix, state, &J_block, nullptr);
                    }
                }
            }

            rep.residual_norm = collocation.residual->norm();
            if (it == 0) {
                rep.residual_norm0 = rep.residual_norm;
            }

            const bool abs_enabled = options_.newton.abs_tolerance > 0.0;
            const bool rel_enabled = options_.newton.rel_tolerance > 0.0;
            const bool abs_ok = abs_enabled && rep.residual_norm <= options_.newton.abs_tolerance;
            const bool rel_ok = rel_enabled
                && (rep.residual_norm0 > 0.0
                       ? (rep.residual_norm / rep.residual_norm0 <= options_.newton.rel_tolerance)
                       : abs_ok);
            if (abs_ok || rel_ok) {
                rep.converged = true;
                rep.iterations = it;
                break;
            }

            // Legacy-compatible stagnation detection: once the residual has
            // decreased from its initial value, accept the best achievable
            // precision even if further reduction stalls.
            if (it > 0 && options_.newton.stagnation_tolerance > 0.0 &&
                prev_residual_norm > 0.0 && std::isfinite(prev_residual_norm) &&
                rep.residual_norm0 > 0.0 && rep.residual_norm < rep.residual_norm0) {
                const double ratio = rep.residual_norm / prev_residual_norm;
                if (ratio >= options_.newton.stagnation_tolerance) {
                    rep.converged = true;
                    rep.iterations = it;
                    break;
                }
            }
            prev_residual_norm = rep.residual_norm;

            collocation.delta->zero();
            rep.linear = bound_linear->solve(*collocation.jacobian, *collocation.delta, *collocation.residual);
            FE_THROW_IF(!rep.linear.converged, FEException,
                        "TimeLoop: linear solve did not converge: " + rep.linear.message);

            // Newton update on stage values: U <- U - dU
            auto dU = collocation.delta->localSpan();
            FE_CHECK_ARG(dU.size() == U_all.size(), "TimeLoop: collocation delta size mismatch");
            for (std::size_t k = 0; k < U_all.size(); ++k) {
                U_all[k] -= dU[k];
            }
            distributeStages();

            if (options_.newton.step_tolerance > 0.0) {
                const double step_norm = collocation.delta->norm();
                if (step_norm <= options_.newton.step_tolerance) {
                    rep.converged = true;
                    rep.iterations = it + 1;
                    break;
                }
            }
        }

        if (!rep.converged) {
            rep.iterations = options_.newton.max_iterations;
            return rep;
        }
        }

        // Write u_{n+1} to history.u so TimeHistory::acceptStep shifts correctly.
        if (temporal_order == 1) {
            if (method.stiffly_accurate) {
                const int s = method.final_stage;
                FE_THROW_IF(s < 0 || s >= method.stages, InvalidArgumentException,
                            "TimeLoop: invalid stiffly-accurate final stage index");
                const auto U_final = U_all.subspan(static_cast<std::size_t>(s) * static_cast<std::size_t>(n_dofs),
                                                   static_cast<std::size_t>(n_dofs));
                auto u_out = history.uSpan();
                FE_CHECK_ARG(u_out.size() == U_final.size(), "TimeLoop: collocation output size mismatch");
                std::copy(U_final.begin(), U_final.end(), u_out.begin());
            } else {
                auto u_out = history.uSpan();
                FE_CHECK_ARG(u_out.size() == u_n.size(), "TimeLoop: collocation output size mismatch");
                std::copy(u_n.begin(), u_n.end(), u_out.begin());
                for (int j = 0; j < method.stages; ++j) {
                    const double wj = method.final_w[static_cast<std::size_t>(j)];
                    const auto Uj = U_all.subspan(static_cast<std::size_t>(j) * static_cast<std::size_t>(n_dofs),
                                                  static_cast<std::size_t>(n_dofs));
                    for (std::size_t k = 0; k < u_out.size(); ++k) {
                        u_out[k] += static_cast<Real>(wj) * (Uj[k] - u_n[k]);
                    }
                }
            }
        } else {
            FE_CHECK_NOT_NULL(so_data, "TimeLoop: collocation second-order data");

            auto u_out = history.uSpan();
            if (method.stiffly_accurate) {
                const int s = method.final_stage;
                FE_THROW_IF(s < 0 || s >= method.stages, InvalidArgumentException,
                            "TimeLoop: invalid stiffly-accurate final stage index");
                const auto U_final = U_all.subspan(static_cast<std::size_t>(s) * static_cast<std::size_t>(n_dofs),
                                                   static_cast<std::size_t>(n_dofs));
                FE_CHECK_ARG(u_out.size() == U_final.size(), "TimeLoop: collocation output size mismatch");
                std::copy(U_final.begin(), U_final.end(), u_out.begin());
            } else {
                const auto dv0 = collocation.dv0->localSpan();
                FE_CHECK_ARG(u_out.size() == u_n.size(), "TimeLoop: collocation output size mismatch");
                for (std::size_t k = 0; k < u_out.size(); ++k) {
                    u_out[k] = static_cast<Real>(so_data->u1_u0) * u_n[k] +
                        static_cast<Real>(so_data->u1_dv0) * dv0[k];
                }
                for (int j = 0; j < method.stages; ++j) {
                    const double wj = so_data->u1[static_cast<std::size_t>(j)];
                    const auto Uj = U_all.subspan(static_cast<std::size_t>(j) * static_cast<std::size_t>(n_dofs),
                                                  static_cast<std::size_t>(n_dofs));
                    for (std::size_t k = 0; k < u_out.size(); ++k) {
                        u_out[k] += static_cast<Real>(wj) * Uj[k];
                    }
                }
            }
        }

        if (!method.stiffly_accurate) updateConstraintTime(t_end_step);
        if (!constraints.empty()) {
            auto u_out = history.uSpan();
            constraints.distribute(reinterpret_cast<double*>(u_out.data()),
                                   static_cast<GlobalIndex>(u_out.size()));
        }

        return rep;
    };

    const VSVO_BDF_Controller* vsvo_controller = nullptr;
    std::vector<std::shared_ptr<const systems::TimeIntegrator>> vsvo_integrators;
    std::unique_ptr<backends::GenericVector> vsvo_work{};
    int order_next = 0;

    const double time_tol = options_.clockTolerance();

    const bool adaptive = static_cast<bool>(options_.step_controller);
    const int max_retries = adaptive ? std::max(0, options_.step_controller->maxRetries()) : 0;
    // The installations of supports in this run (SupportInstallation::epoch): never restored.
    std::uint64_t support_epoch = 0;
    const auto noticeInstallation = [&](AttemptSupportRole role,
                                        const systems::OperatorStageMeasurementMetadata& level,
                                        int correction) {
        ++support_epoch;
        if (callbacks.on_support_installed) {
            callbacks.on_support_installed(SupportInstallation{.epoch = support_epoch,
                                                               .role = role,
                                                               .step = level.prospective_accepted_step,
                                                               .attempt = level.prospective_attempt,
                                                               .correction = correction});
        }
    };
    double dt_next = options_.dt;
    auto& attempt_rate_state_snapshot = layout.attempt_rate_state_snapshot;
    auto& attempt_solution_snapshot = layout.attempt_solution_snapshot;

	    if (options_.scheme == SchemeKind::VSVO_BDF) {
	        FE_THROW_IF(!adaptive, InvalidArgumentException,
	                    "TimeLoop: VSVO_BDF scheme requires a step_controller");
	        vsvo_controller = dynamic_cast<const VSVO_BDF_Controller*>(options_.step_controller.get());
	        FE_THROW_IF(vsvo_controller == nullptr, InvalidArgumentException,
	                    "TimeLoop: VSVO_BDF scheme requires a VSVO_BDF_Controller");
	        const int system_temporal_order = transient.system().temporalOrder();
	        FE_THROW_IF(system_temporal_order > 2, NotImplementedException,
	                    "TimeLoop: VSVO_BDF supports temporal order <= 2");
	        const int deriv_order = (system_temporal_order >= 2) ? 2 : 1;
	        FE_THROW_IF(history.historyDepth() < vsvo_controller->maxOrder() + deriv_order, InvalidArgumentException,
	                    "TimeLoop: VSVO_BDF requires history depth >= max_order + temporal_order");

	        const int max_order = vsvo_controller->maxOrder();
	        vsvo_integrators.resize(static_cast<std::size_t>(max_order + 1));
	        for (int p = 1; p <= max_order; ++p) {
	            vsvo_integrators[static_cast<std::size_t>(p)] = std::make_shared<const systems::BDFIntegrator>(p);
        }

	        vsvo_work = bound_factory->createVector(n_dofs);
	        FE_CHECK_NOT_NULL(vsvo_work.get(), "TimeLoop: vsvo_work");
	        order_next = vsvo_controller->startOrder();
	    }

    for (int step = 0; step < options_.max_steps; ++step) {
        const double t = history.time();
        if (t + time_tol >= t_end) {
            report.success = true;
            report.steps_taken = step;
            report.final_time = t_end;
            history.setTime(t_end);
            return report;
        }

        double dt = dt_next;
        FE_THROW_IF(!(dt > 0.0) || !std::isfinite(dt), systems::InvalidStateException, "TimeLoop: invalid dt");
        int order = order_next;

        // The run's first step absorbs no remainder longer than the first-step ceiling.
        const double absorption_ceiling = step == 0 ? options_.first_step_absorption_ceiling : 0.0;
        const double remaining0 = t_end - t;
        if (options_.adjust_last_step) {
            if (remaining0 <= time_tol) {
                report.success = true;
                report.steps_taken = step;
                report.final_time = t_end;
                history.setTime(t_end);
                return report;
            }
            dt = adjustStepToFinalInterval(options_, t, dt, t_end, absorption_ceiling);
        }

        bool accepted = false;
        NewtonReport nr;

        // The step's two attempt counters: `attempt` counts the controller's
        // retries (StepAttemptInfo and on_dt_updated carry it), and the solve
        // ordinal counts the attempts that on_step_start opens in the step;
        // the ordinal is the attempt word of every level the loop issues for
        // the attempt.  They differ only in a run with a support provider,
        // whose corrections and proposals open attempts without a controller
        // retry; in every other run each attempt is a controller retry.
        int opened_attempts = 0;
        // The step's support state (a run with a support provider): the
        // active proposal, which caps the step's later attempts until a
        // controller retry proposes a shorter step; the interval a correction
        // retries; and the corrections made on it.
        std::optional<double> proposal{};
        std::optional<std::pair<double, double>> corrected_interval{};
        int corrections = 0;
        // A controller's retry decision: the next attempt's step and order.
        const auto retryAt = [&](const StepDecision& decision) {
            dt = decision.next_dt;
            if (decision.next_order > 0) {
                order = decision.next_order;
            }
            if (proposal && dt < *proposal) {
                proposal.reset();
            }
        };
        // What a provider's refusal makes of the step once it is observed and
        // the host holds its accepted support: a retry that consumes no
        // controller retry (Correct, Propose), a controller retry (Reject
        // answered with a retry), or the end of the run with `report`.
        enum class RefusalOutcome : std::uint8_t { SameStepRetry, ControllerRetry, End };
        const auto answerRefusal = [&](const AttemptRefusal& refusal, StepRejectReason reason,
                                       const StepAttemptInfo& info, double request_dt, double request_end,
                                       int attempt) {
            switch (refusal.kind) {
                case AttemptRefusalKind::Correct:
                    corrected_interval.emplace(request_dt, request_end);
                    ++corrections;
                    return RefusalOutcome::SameStepRetry;
                case AttemptRefusalKind::Propose:
                    FE_THROW_IF(!refusal.proposed_interval || !(*refusal.proposed_interval > 0.0) ||
                                    !std::isfinite(*refusal.proposed_interval),
                                systems::InvalidStateException,
                                "TimeLoop: a proposed attempt interval must be finite and > 0");
                    proposal = *refusal.proposed_interval;
                    return RefusalOutcome::SameStepRetry;
                case AttemptRefusalKind::Reject: {
                    if (!adaptive) {
                        throw std::runtime_error(refusal.message);
                    }
                    const auto decision = options_.step_controller->onRejected(info, reason);
                    if (!decision.retry || attempt >= max_retries) {
                        report.success = false;
                        report.steps_taken = step;
                        report.final_time = t;
                        report.message = decision.message.empty() ? refusal.message
                                                                  : refusal.message + ": " + decision.message;
                        return RefusalOutcome::End;
                    }
                    FE_THROW_IF(!(decision.next_dt > 0.0) || !std::isfinite(decision.next_dt),
                                systems::InvalidStateException,
                                "TimeLoop: step controller returned invalid dt");
                    if (callbacks.on_dt_updated) {
                        callbacks.on_dt_updated(info.dt, decision.next_dt, step, attempt);
                    }
                    retryAt(decision);
                    return RefusalOutcome::ControllerRetry;
                }
                case AttemptRefusalKind::Stop:
                    break;
            }
            report.success = false;
            report.steps_taken = step;
            report.final_time = t;
            report.message = refusal.message;
            return RefusalOutcome::End;
        };
        // The controller's view of an attempt refused on the host's accepted
        // support, at the request step.
        const auto refusedAttemptInfo = [&](double request_dt, int attempt, const NewtonReport& solved) {
            StepAttemptInfo info;
            info.time = t;
            info.t_end = t_end;
            info.dt = request_dt;
            info.dt_prev = history.dtPrev();
            info.step_index = step;
            info.attempt_index = attempt;
            info.nonlinear_converged = solved.converged;
            info.newton = solved;
            return info;
        };
        for (int attempt = 0; attempt <= max_retries; ++attempt) {
            const double remaining = t_end - t;
            if (options_.adjust_last_step) {
                if (remaining <= time_tol) {
                    accepted = true;
                    report.success = true;
                    report.steps_taken = step;
                    report.final_time = t_end;
                    history.setTime(t_end);
                    return report;
                }
                if (!support_provider) {
                    dt = adjustStepToFinalInterval(options_, t, dt, t_end, absorption_ceiling);
                }
            }

            double solve_time = options_.adjust_last_step && dt == remaining ? t_end : t + dt;

            // A run with a support provider binds the attempt to the support
            // built for its request (TimeLoopCallbacks, "Attempt supports").
            // The run rules fix the request step and end: the step's active
            // proposal, or the controller's or fixed step under the run's one
            // terminal rule; a correction retries its attempt's request.  The
            // attempt is then solved as a one-step run on its request
            // interval: its solve step is the terminal rule of that interval,
            // with the attempt's clock tolerance and no first-step ceiling.
            std::optional<SupportBinding> binding;
            systems::OperatorStageMeasurementMetadata request_level{};
            double request_dt = 0.0;
            double request_end = 0.0;
            if (support_provider) {
                const auto same_interval = std::exchange(corrected_interval, std::nullopt);
                if (!same_interval) {
                    corrections = 0;
                }
                if (same_interval) {
                    request_dt = same_interval->first;
                    request_end = same_interval->second;
                } else if (proposal) {
                    request_dt = *proposal;
                    request_end = t + request_dt;
                } else {
                    request_dt = options_.adjust_last_step
                        ? adjustStepToFinalInterval(options_, t, dt, t_end, absorption_ceiling)
                        : dt;
                    request_end = options_.adjust_last_step && request_dt == remaining ? t_end : t + request_dt;
                }
                auto attempt_options = options_;
                attempt_options.t0 = t;
                attempt_options.t_end = request_end;
                attempt_options.dt = request_dt;
                attempt_options.max_steps = 1;
                request_level = nextAttemptTimeLevel(options_, transient.system().temporalOrder(), history,
                                                     request_dt, request_end,
                                                     static_cast<std::uint64_t>(opened_attempts));
                auto decision = callbacks.on_attempt_support(AttemptSupportRequest{
                    .level = request_level,
                    .committed = history,
                    .clock_tolerance = attempt_options.clockTolerance(),
                    .controlled = adaptive,
                    .proposed_interval = proposal.has_value(),
                    .correction = corrections,
                });
                if (auto* refusal = std::get_if<AttemptRefusal>(&decision)) {
                    // A refusal before the attempt opens.  An observed one
                    // opens the attempt on the host's accepted support with the
                    // request clock, and is rejected there.
                    agreeOnRefusal(transient.system(), RefusalSource::Request, refusal);
                    const NewtonReport solved = refusal->solved.value_or(NewtonReport{});
                    if (refusal->observed_as) {
                        const AttemptClockScope request_clock(history, request_dt, request_end);
                        ++opened_attempts;
                        if (callbacks.on_step_start) {
                            callbacks.on_step_start(history);
                        }
                        if (callbacks.on_step_rejected) {
                            callbacks.on_step_rejected(history, *refusal->observed_as, solved);
                        }
                    }
                    const auto outcome = answerRefusal(
                        *refusal, refusal->observed_as.value_or(StepRejectReason::CutTopologyChanged),
                        refusedAttemptInfo(request_dt, attempt, solved), request_dt, request_end, attempt);
                    if (outcome == RefusalOutcome::End) {
                        return report;
                    }
                    if (outcome == RefusalOutcome::SameStepRetry) {
                        --attempt;
                    }
                    continue;
                }
                binding.emplace(history, host_owners->factory, host_owners->linear,
                                std::move(std::get<AttemptSupport>(decision)), layout, bound_factory, bound_linear);
                layout.bind(transient, *bound_factory, *bound_linear, history, options_, t, request_dt,
                            static_cast<bool>(callbacks.on_candidate_stage));
                dt = adjustStepToFinalInterval(attempt_options, t, request_dt, request_end, /*absorption_ceiling=*/0.0);
                solve_time = attempt_options.adjust_last_step && dt == request_end - t ? request_end : t + dt;
            }

            // Candidate-rate updates are transactional until this attempt
            // reaches the irreversible system/history acceptance boundary.
            // Every earlier continue/return/throw path restores both values
            // and allocation state automatically.
            AttemptStateGuard attempt_state(
                transient.system(),
                history,
                *bound_factory,
                attempt_rate_state_snapshot,
                attempt_solution_snapshot,
                workspace);
            // The endpoint support of a bound attempt, presented to the hooks
            // from its transfer until it is moved into the bound history at
            // the end of commit-ready, or discarded with the candidate.
            std::optional<AttemptSupport> endpoint_support{};

            history.setAttemptInterval(dt, solve_time);
            history.resetCurrentToPrevious();
            if (binding) {
                // The bound stage support is complete: notice it before any
                // hook of the attempt runs on it.
                noticeInstallation(AttemptSupportRole::Stage, request_level, corrections);
            }
            const int solve_ordinal = opened_attempts++;
            if (callbacks.on_step_start) {
                callbacks.on_step_start(history);
            }

            const double dt_prev_step = history.dtPrev();

            if (has_attempt_history) {
                std::exception_ptr failure;
                try {
                    if (options_.newton.synchronize_state) {
                        options_.newton.synchronize_state(makeAcceptedTimeStepStateView(history, t),
                            NewtonOptions::StateSynchronizationPoint::TimeStepAttemptHistory);
                    }
                } catch (...) {
                    failure = std::current_exception();
                }
                (void)systems::agreeOnLocalPhase(transient.system(), failure, true,
                                                 "attempt_history", "TimeLoop");
            }
            if (callbacks.on_before_physics_solve) {
                const bool moving_domain_ok = callbacks.on_before_physics_solve(history, solve_time, dt);
                FE_THROW_IF(!moving_domain_ok, FEException,
                            "TimeLoop: before-physics-solve callback rejected the step");
            }
            ensure_workspace_matches_sparsity();
            transient.system().beginTimeStep();

            int scheme_order = 0;
            double error_norm = -1.0;
            double error_norm_low = -1.0;
            double error_norm_high = -1.0;
            bool used_collocation = false;
            CollocationFamily collocation_family_used = CollocationFamily::Gauss;
            std::optional<double> monolithic_aux_stage_alpha_f{};
            int collocation_stages_used = 0;
            bool generalized_alpha_first_order_rate_n_saved = false;
            GeneralizedAlphaAlgebraicDofs algebraic_dofs;
            std::optional<CandidateStageObservation>
                prepared_candidate_stage{};

            // The issuing site states the history slot in which its
            // operator's stencil read a carried start rate (0: none).
            auto prepareCandidateStageObservation = [
                &](const systems::TimeIntegrator& stage_integrator,
                    int start_rate_history_slot,
                    const auto& make_level) {
                if (!callbacks.on_candidate_stage) {
                    return;
                }
                FE_CHECK_NOT_NULL(candidate_stage_state.get(),
                                  "TimeLoop candidate-stage state scratch");
                FE_CHECK_NOT_NULL(candidate_stage_rate.get(),
                                  "TimeLoop candidate-stage rate scratch");
                FE_CHECK_NOT_NULL(candidate_stage_start_rate.get(),
                                  "TimeLoop candidate-stage start-rate scratch");

                // The issuing site's level body, called only for a listener:
                // a run without one builds no level.  The level is the
                // observation's only record of the attempt: its order, its
                // step word and its attempt word (the solve ordinal), both
                // int counts as std::uint64_t, which the readiness predicates
                // check against the int range, its times and its integrator
                // parameters.
                const int level_order = transient.system().temporalOrder();
                auto level = make_level(
                    level_order,
                    static_cast<std::uint64_t>(history.stepIndex() + 1),
                    static_cast<std::uint64_t>(solve_ordinal));

                // What the converged operator read: the stage state, the
                // carried start rate in its history slot and the bordered
                // global DOFs' stage values, copied before any endpoint
                // update.
                auto state_copy = candidate_stage_state->localSpan();
                auto rate_copy = candidate_stage_rate->localSpan();
                const auto current = history.uSpan();
                FE_CHECK_ARG(
                    state_copy.size() == current.size() &&
                        rate_copy.size() == current.size(),
                    "TimeLoop: candidate-stage scratch size mismatch");
                std::copy(current.begin(), current.end(), state_copy.begin());
                CandidateStageObservation observation{
                    .state_vector = candidate_stage_state.get(),
                    .rate_vector = candidate_stage_rate.get(),
                    .start_rate_vector = nullptr,
                    .start_rate_history_slot = start_rate_history_slot,
                    .bordered_stage_values = {},
                    .time_level = level,
                };
                if (start_rate_history_slot != 0) {
                    copyVector(*candidate_stage_start_rate,
                               history.uPrevK(start_rate_history_slot));
                    observation.start_rate_vector =
                        candidate_stage_start_rate.get();
                }
                auto& stage_system = transient.system();
                if (stage_system.hasBorderedGlobalFields()) {
                    const auto bordered = stage_system.borderedGlobalValues();
                    observation.bordered_stage_values.assign(bordered.begin(),
                                                             bordered.end());
                }

                const CandidateStageStateView stage_state(observation, history, stage_system);
                const auto& stage_view = stage_state.view();
                const auto time_context =
                    stage_integrator.buildContext(/*max_time_derivative_order=*/1,
                                                  stage_view);
                FE_THROW_IF(
                    !time_context.dt1.has_value(),
                    systems::InvalidStateException,
                    "TimeLoop: candidate-stage observation requested but "
                    "the converged operator did not provide a first-derivative stencil");

                const auto& stencil = *time_context.dt1;
                FE_THROW_IF(
                    stencil.a.empty(),
                    systems::InvalidStateException,
                    "TimeLoop: candidate-stage first-derivative stencil is empty");

                const auto history_states = stage_view.u_history;
                FE_THROW_IF(
                    stencil.a.size() > history_states.size() + 1u,
                    systems::InvalidStateException,
                    "TimeLoop: candidate-stage first-derivative stencil "
                    "requires unavailable history state");
                // The rate the stencil gives at the view the operator read.
                moving_mesh::applyTimeDerivativeStencil(
                    stage_view.u, history_states.first(stencil.a.size() - 1u),
                    stencil, rate_copy);

                std::optional<CandidateStageMeshRevision>
                    stage_mesh_revision;
                try {
                    const auto& mesh =
                        transient.system().meshAccess();
                    if (mesh.revisionTrackingAvailable()) {
                        stage_mesh_revision = systems::record_support::
                            captureOperatorStageGeometry(mesh);
                    }
                } catch (const std::exception& error) {
                    throw systems::InvalidStateException(
                        "TimeLoop: candidate-stage mesh revision capture "
                        "failed: " +
                        std::string(error.what()));
                } catch (...) {
                    throw systems::InvalidStateException(
                        "TimeLoop: candidate-stage mesh revision capture "
                        "failed with an unknown exception");
                }

                // What only the observation has: the operator's stencil, the
                // derivative fields and the stage stamp.
                auto& observed_level = observation.time_level;
                observed_level.rate_stencil = stencil;
                observed_level.derivative_fields =
                    transient.system().timeDerivativeFields(
                        options_.newton.residual_op);
                observed_level.expected_stage_geometry =
                    std::move(stage_mesh_revision);
                prepared_candidate_stage = std::move(observation);
            };

            bool threw = false;
            std::exception_ptr caught_exception{};
            try {
                if (options_.scheme == SchemeKind::BackwardEuler || options_.scheme == SchemeKind::DG0) {
                    nr = newton.solveStep(transient, *bound_linear, solve_time, history, workspace);
                    if (nr.converged) {
                        prepareCandidateStageObservation(
                            transient.integrator(), /*start_rate_history_slot=*/0,
                            [&](int level_order,
                                std::uint64_t level_step,
                                std::uint64_t level_attempt) {
                                return endpointTimeLevel(
                                    stage_capabilities, stage_record_name,
                                    level_order, level_step, level_attempt,
                                    t, solve_time, dt);
                            });
                    }
                } else if (options_.scheme == SchemeKind::BDF2) {
                    if (const auto theta = startingThetaAtStep(startingStepTheta(options_), history.stepIndex())) {
                        // Use a 2nd-order starter (Crank–Nicolson) so the global BDF2
                        // scheme reaches its expected temporal order.
                        nr = solveThetaStep(*theta, solve_time, dt);
                    } else {
                        systems::TransientSystem transient_step(transient.system(), bdf2);
                        nr = newton.solveStep(transient_step, *bound_linear, solve_time, history, workspace);
                    }
                } else if (options_.scheme == SchemeKind::ThetaMethod) {
                    nr = solveThetaStep(options_.theta, solve_time, dt);
                } else if (options_.scheme == SchemeKind::Newmark) {
                    const int temporal_order = transient.system().temporalOrder();
                    if (temporal_order <= 1) {
                        nr = solveThetaStep(/*theta=*/0.5, solve_time, dt);
                    } else if (temporal_order == 2) {
                        FE_CHECK_NOT_NULL(newmark_beta.get(), "TimeLoop: NewmarkBeta integrator");
                        const bool had_u_dot = history.hasUDotState();
                        const bool had_u_ddot = history.hasUDDotState();
                        ensureSecondOrderKinematics(/*overwrite_u_dot=*/!had_u_dot,
                                                    /*overwrite_u_ddot=*/!had_u_ddot,
                                                    /*require_u_ddot=*/!had_u_ddot);

                        // Ensure (u_n, v_n, a_n) values are ghost-consistent before constructing constants.
                        updateGhostsAndDistributeAcceptedState(transient.system().constraints(), history);

                        // Save displacement history since we overwrite the first two slots with
                        // scheme-specific constant vectors.
                        copyVector(*scratch_vec1, history.uPrev());
                        copyVector(*scratch_vec2, history.uPrev2());

                        struct RestoreGuard {
                            TimeHistory& history;
                            backends::GenericVector& saved_prev;
                            backends::GenericVector& saved_prev2;
                            ~RestoreGuard()
                            {
                                copyVector(history.uPrev(), saved_prev);
                                copyVector(history.uPrev2(), saved_prev2);
                            }
                        } restore{history, *scratch_vec1, *scratch_vec2};

                        const auto u_n = scratch_vec1->localSpan();
                        const auto v_n = history.uDotSpan();
                        const auto a_n = history.uDDotSpan();

                        writeStructuralHistoryConstants(/*alpha_m=*/1.0,
                                                       /*alpha_f=*/1.0,
                                                       /*beta=*/options_.newmark_beta,
                                                       /*gamma=*/options_.newmark_gamma,
                                                       dt,
                                                       u_n,
                                                       v_n,
                                                       a_n,
                                                       history.uPrev().localSpan(),
                                                       history.uPrev2().localSpan());

                        systems::TransientSystem transient_step(transient.system(), newmark_beta);
                        nr = newton.solveStep(transient_step, *bound_linear, solve_time, history, workspace);
                    } else {
                        FE_THROW(NotImplementedException, "TimeLoop: Newmark supports temporal order <= 2");
                    }
                } else if (options_.scheme == SchemeKind::DG1 || options_.scheme == SchemeKind::DG ||
                           options_.scheme == SchemeKind::CG2 || options_.scheme == SchemeKind::CG) {
                    CollocationFamily family = CollocationFamily::Gauss;
                    int degree = 1;
                    if (options_.scheme == SchemeKind::DG1) {
                        family = CollocationFamily::RadauIIA;
                        degree = 1;
                    } else if (options_.scheme == SchemeKind::DG) {
                        family = CollocationFamily::RadauIIA;
                        degree = (order > 0) ? order : options_.dg_degree;
                        degree = std::max(0, std::min(10, degree));
                    } else if (options_.scheme == SchemeKind::CG2) {
                        family = CollocationFamily::Gauss;
                        degree = 2;
                    } else {
                        family = CollocationFamily::Gauss;
                        degree = (order > 0) ? order : options_.cg_degree;
                        degree = std::max(1, std::min(10, degree));
                    }

                    if (family == CollocationFamily::RadauIIA && degree == 0) {
                        // dG(0) is Backward Euler.
                        scheme_order = 1;
                        nr = newton.solveStep(transient, *bound_linear, solve_time, history, workspace);
                    } else {
                        const int stages = (family == CollocationFamily::RadauIIA) ? (degree + 1) : degree;
                        const auto& method = getCollocationMethod(family, stages);
                        used_collocation = true;
                        collocation_family_used = family;
                        collocation_stages_used = method.stages;
                        scheme_order = method.order;
                        nr = solveCollocationStep(method, t, solve_time, dt);
                    }
                } else if (options_.scheme == SchemeKind::CG1) {
                    nr = solveThetaStep(/*theta=*/0.5, solve_time, dt);
                } else if (options_.scheme == SchemeKind::GeneralizedAlpha) {
                    const int temporal_order = transient.system().temporalOrder();
	                    if (temporal_order <= 1) {
                        // A continued algorithmic rate carries the clock of its last accepted step.
                        // A new rate estimate starts at the current accepted state.
                        const auto step_params = utils::generalizedAlphaFirstOrderForAttempt(
                            options_.generalized_alpha_rho_inf,
                            /*continuing_rate=*/history.stepIndex() > 0 && history.hasUDotState(), dt_prev_step,
                            dt);
                        if (!generalized_alpha_fo || *ga1_params != step_params) {
                            ga1_params = step_params;
                            generalized_alpha_fo = std::make_shared<const GeneralizedAlphaFirstOrderIntegrator>(
                                GeneralizedAlphaFirstOrderIntegratorOptions{
                                    .alpha_m = step_params.alpha_m,
                                    .alpha_f = step_params.alpha_f,
                                    .gamma = step_params.gamma,
                                    .history_rate_order = 0,
                                });
                        }

	                        auto& sys = transient.system();
	                        const auto& constraints = sys.constraints();
	                            const auto dt_fields = sys.timeDerivativeFields(options_.newton.residual_op);
                            algebraic_dofs = generalizedAlphaAlgebraicDofs(sys, dt_fields);
                            const auto& nondt_dofs = algebraic_dofs.all;

	                        // Ensure uDot storage exists and is initialized before the stage solve.
	                        const bool had_u_dot = history.hasUDotState();
	                        history.ensureSecondOrderState(*bound_factory);
                        if (!had_u_dot) {
                            // Compute an optional linearized initial-rate estimate by separating compiled
                            // terms tagged with a time derivative from terms without one. For a separable
                            // first-order residual M*dt(u) + F(u), this is the usual consistent-rate mass
                            // solve. A nonlinear term that nests dt(u) with spatial state remains one tagged
                            // term, so this construction is deliberately an estimate rather than an exact
                            // nonlinear DAE consistency solve. It still avoids the degenerate uDot=0 startup
                            // for supported transient formulations.
                            // The separation acts on the integral terms as written: the compiler splits an
                            // integrand at its top-level sums only, and a term that holds dt() anywhere is
                            // a rate term as a whole.  (dt(y) - g) * v is one rate term, so g is left out of
                            // the rate-free residual and its tangent enters the rate matrix; dt(y) * v - g * v
                            // is a rate term and a rate-free term, as meant.  Authors write rate terms as
                            // separate integrals (decision D71: no change of this startup in wave 3).
                            history.uDot().zero();

                            if (!options_.initialize_first_order_rate_from_pde) {
                                (void)utils::initializeSecondOrderStateFromDisplacementHistory(
                                    history,
                                    history.uDot().localSpan(),
                                    history.uDDot().localSpan(),
                                    /*overwrite_u_dot=*/true,
                                    /*overwrite_u_ddot=*/false);
                                initializeBorderedRatesFromHistory(sys, history);
                            } else if (!dt_fields.empty()) {
                                // The same refusal as before the step loop, for
                                // a rate state released inside the run.
                                if (const auto* overlap = findOverlappingFields(sys);
                                    overlap != nullptr &&
                                    overlap->residual_operator == options_.newton.residual_op) {
                                    refuseMassOnlyStartUpRate(sys, *overlap);
                                }
                                // Initial consistency is an equation for
                                // uDot_n at the accepted state u_n. Explicit
                                // forcing and time-dependent constraints must
                                // therefore be evaluated at t_n, not at the
                                // subsequent generalized-alpha stage time.
                                const double initialization_time = t;
                                sys.updateConstraints(initialization_time, dt);
                                ensure_workspace_matches_sparsity();
                                sys.beginTimeStep();
                                // Slot 2 holds the rate below, for the bordered
                                // global DOFs as for the fields.
                                std::optional<BorderedRateInSecondSlot> bordered_rate_slot;
                                bordered_rate_slot.emplace(sys);
                                const auto init_dirichlet_dofs = setLinearDirichletDofs(*bound_linear, constraints);

                                systems::SystemStateView init_state{};
                                init_state.time = initialization_time;
                                init_state.dt = dt;
                                init_state.dt_prev = history.dtPrev();
                                init_state.u = history.uSpan();
                                init_state.u_prev = history.uPrevSpan();
                                // GeneralizedAlphaFirstOrderIntegrator with
                                // history_rate_order==0 reserves history slot 2
                                // for the injected rate uDot^n.  The regular
                                // displacement history must not be exposed in
                                // that slot while constructing or assembling
                                // the initialization operator.
                                init_state.u_prev2 = history.uDotSpan();
                                init_state.u_vector = &history.u();
                                init_state.u_prev_vector = &history.uPrev();
                                init_state.u_prev2_vector = &history.uDot();
                                std::vector<std::span<const Real>> init_u_history(
                                    history.uHistorySpans().begin(),
                                    history.uHistorySpans().end());
                                FE_THROW_IF(init_u_history.size() < 2u,
                                            systems::InvalidStateException,
                                            "TimeLoop: first-order generalized-alpha rate initialization requires two history slots");
                                init_u_history[1] = history.uDotSpan();
                                init_state.u_history = init_u_history;
                                init_state.dt_history = history.dtHistory();

                                auto ctx_base = generalized_alpha_fo->buildContext(temporal_order, init_state);
                                const auto* dt1 = ctx_base.dt1 ? &(*ctx_base.dt1) : nullptr;
                                const double c = dt1 ? static_cast<double>(dt1->coeff(/*history_index=*/0)) : 0.0;

                                const bool can_solve = (dt1 != nullptr) && std::isfinite(c) && (std::abs(c) > 0.0);

                                if (can_solve) {
                                    // Assemble the residual from compiled terms that contain no dt terminal.
                                    assembly::TimeIntegrationContext ctx_non_dt = ctx_base;
                                    ctx_non_dt.time_derivative_term_weight = 0.0;
                                    ctx_non_dt.non_time_derivative_term_weight = 1.0;

                                    auto& r_non_dt = *scratch_vec0;
                                    r_non_dt.zero();
                                    auto r_view = r_non_dt.createAssemblyView();
                                    FE_CHECK_NOT_NULL(r_view.get(), "TimeLoop: uDot init residual view");

                                    systems::AssemblyRequest req_r;
                                    req_r.op = options_.newton.residual_op;
                                    req_r.want_vector = true;
                                    systems::SystemStateView state_r = init_state;
                                    state_r.time_integration = &ctx_non_dt;
                                    const auto ar_r = sys.assemble(req_r, state_r, nullptr, r_view.get());
                                    FE_THROW_IF(!ar_r.success, FEException,
                                                "TimeLoop: uDot initialization residual assembly failed: " + ar_r.error_message);

                                    // Assemble the Jacobian of compiled terms tagged with a dt terminal, with
                                    // all untagged terms disabled.
                                    assembly::TimeIntegrationContext ctx_dt_only = ctx_base;
                                    ctx_dt_only.time_derivative_term_weight = 1.0;
                                    ctx_dt_only.non_time_derivative_term_weight = 0.0;
                                    if (!zeroConstrainedRatesRequested() &&
                                        candidateStageBooleanMinMax(sys, sys.constraintDependencyDeclaration().value.time).second) {
                                        addPrescribedRateResidual(sys, *bound_factory, req_r, init_state, ctx_dt_only, r_non_dt, solve_time);
                                    }

                                    std::unique_ptr<backends::GenericMatrix> monolithic_A;
                                    auto& A = monolithicWorkspaceMatrix(sys, options_.newton.jacobian_op, workspace,
                                                                        monolithic_A);
                                    A.zero();
                                    auto A_view = A.createAssemblyView();
                                    FE_CHECK_NOT_NULL(A_view.get(), "TimeLoop: uDot init matrix view");

                                    systems::AssemblyRequest req_A;
                                    req_A.op = options_.newton.jacobian_op;
                                    req_A.want_matrix = true;
                                    systems::SystemStateView state_A = init_state;
                                    state_A.time_integration = &ctx_dt_only;
                                    const auto ar_A = sys.assemble(req_A, state_A, A_view.get(), nullptr);
                                    FE_THROW_IF(!ar_A.success, FEException,
                                                "TimeLoop: uDot initialization matrix assembly failed: " + ar_A.error_message);

                                    // Build RHS b = -c * r_non_dt. For a separable residual this gives
                                    //   (c*M) * uDot = -c * F(u)  =>  M * uDot = -F(u).
                                    // Mixed nonlinear dt terms instead produce the documented linearized
                                    // startup estimate.
                                    auto& b = *scratch_vec1;
                                    copyVector(b, r_non_dt);
                                    b.scale(static_cast<Real>(-c));
                                    if (!nondt_dofs.empty()) {
                                        auto b_mod = b.createAssemblyView();
                                        FE_CHECK_NOT_NULL(b_mod.get(), "TimeLoop: uDot init rhs view");
                                        b_mod->beginAssemblyPhase();
                                        b_mod->zeroVectorEntries(nondt_dofs);
                                        b_mod->finalizeAssembly();

                                        auto A_mod = A.createAssemblyView();
                                        FE_CHECK_NOT_NULL(A_mod.get(), "TimeLoop: uDot init matrix modify view");
                                        A_mod->beginAssemblyPhase();
                                        A_mod->zeroRows(nondt_dofs, /*set_diagonal=*/true);
                                        A_mod->finalizeAssembly();
                                    }

                                    // Cut-domain differential fields are
                                    // field-wide in the symbolic dt scan, but
                                    // their mass operator is present only on
                                    // the retained physical side.  Rows on
                                    // the complementary side are exact zeros
                                    // in this dt-only initialization problem.
                                    // They represent no rate equation; make
                                    // those rates homogeneous instead of
                                    // passing a singular matrix to the linear
                                    // backend.  The subsequent monolithic
                                    // stage still solves their algebraic
                                    // extension equations normally.
                                    const auto exact_zero_mass_dofs =
                                        collectOwnedExactZeroMassRows(
                                            sys,
                                            A,
                                            options_.newton.jacobian_op);
                                    // These rows are rank-local. Every rank must participate
                                    // in vector and matrix finalization when any rank has one.
                                    if (!trueOnEveryActiveRank(sys, exact_zero_mass_dofs.empty())) {
                                        auto b_zero = b.createAssemblyView();
                                        FE_CHECK_NOT_NULL(
                                            b_zero.get(),
                                            "TimeLoop: uDot zero-mass rhs view");
                                        b_zero->beginAssemblyPhase();
                                        b_zero->zeroVectorEntries(
                                            exact_zero_mass_dofs);
                                        b_zero->finalizeAssembly();

                                        auto A_zero = A.createAssemblyView();
                                        FE_CHECK_NOT_NULL(
                                            A_zero.get(),
                                            "TimeLoop: uDot zero-mass matrix view");
                                        A_zero->beginAssemblyPhase();
                                        A_zero->zeroRows(
                                            exact_zero_mass_dofs,
                                            /*set_diagonal=*/true);
                                        A_zero->finalizeAssembly();
                                    }

                                    // Solve A * uDot = b.
                                    // The dt-only Jacobian assembled above can be structurally incompatible with
                                    // certain specialized saddle-point solvers (e.g., block-Schur), since it
                                    // intentionally disables all non-dt terms and may eliminate required coupling
                                    // blocks. For this one-time initialization solve, fall back to a generic Krylov
                                    // method when the configured linear solver is block-Schur.
                                    const auto saved_opts = bound_linear->getOptions();
                                    struct RestoreSolverOptionsGuard {
                                        backends::LinearSolver& linear;
                                        backends::SolverOptions opts;
                                        ~RestoreSolverOptionsGuard() noexcept
                                        {
                                            try {
                                                linear.setOptions(opts);
                                            } catch (...) {
                                            }
                                        }
                                    } restore_linear_opts{*bound_linear, saved_opts};

                                    backends::SolverOptions init_opts = saved_opts;
                                    if (init_opts.method == backends::SolverMethod::BlockSchur) {
                                        init_opts.method = backends::SolverMethod::GMRES;
                                        init_opts.max_iter = std::max(init_opts.max_iter, 50);
                                        bound_linear->setOptions(init_opts);
                                    }

                                    backends::SolverReport rep{};
                                    // A solve that threw left no residual
                                    // history: its zero norms must not pass
                                    // the inexact-acceptance targets below.
                                    bool solve_failed = false;
                                    try {
                                        logInitializationSolveDiagnostics(
                                            "u_dot", constraints, init_dirichlet_dofs, A, b);
                                        rep = bound_linear->solve(A, history.uDot(), b);
                                    } catch (const std::exception&) {
                                        rep.converged = false;
                                        rep.message = "linear_solve_exception";
                                        solve_failed = true;
                                    }
                                    solve_failed = solve_failed || rep.numerical_breakdown;

                                    const Real solved_rate_norm = history.uDot().norm();
                                    bool accept_udot_init_solve =
                                        !solve_failed && rep.converged &&
                                        std::isfinite(
                                            static_cast<double>(solved_rate_norm));
                                    if (!accept_udot_init_solve && !solve_failed &&
                                        std::isfinite(rep.initial_residual_norm) &&
                                        std::isfinite(rep.final_residual_norm)) {
                                        const Real rhs_norm = std::max<Real>(
                                            static_cast<Real>(rep.initial_residual_norm),
                                            static_cast<Real>(1e-30));
                                        const Real requested_target = std::max(
                                            init_opts.abs_tol,
                                            init_opts.rel_tol * rhs_norm);
                                        const bool meets_requested_target =
                                            std::isfinite(static_cast<double>(requested_target)) &&
                                            rep.final_residual_norm <= requested_target;

                                        bool meets_nonlinear_floor = false;
                                        if (options_.newton.abs_tolerance > 0.0 &&
                                            std::isfinite(rep.relative_residual)) {
                                            const Real nonlinear_floor =
                                                static_cast<Real>(options_.newton.abs_tolerance);
                                            const Real relaxed_relative_target =
                                                init_opts.rel_tol > 0.0
                                                    ? static_cast<Real>(2.0) * init_opts.rel_tol
                                                    : std::numeric_limits<Real>::infinity();
                                            meets_nonlinear_floor =
                                                std::isfinite(static_cast<double>(nonlinear_floor)) &&
                                                std::isfinite(static_cast<double>(relaxed_relative_target)) &&
                                                rep.final_residual_norm <= nonlinear_floor &&
                                                rep.relative_residual <= relaxed_relative_target;
                                        }

                                        accept_udot_init_solve =
                                            std::isfinite(static_cast<double>(
                                                solved_rate_norm)) &&
                                            (meets_requested_target ||
                                             meets_nonlinear_floor);
                                    }

                                    if (!accept_udot_init_solve) {
                                        // Fall back to a finite-difference uDot (may be zero at the first step).
                                        (void)utils::initializeSecondOrderStateFromDisplacementHistory(
                                            history,
                                            history.uDot().localSpan(),
                                            history.uDDot().localSpan(),
                                            /*overwrite_u_dot=*/true,
                                            /*overwrite_u_ddot=*/false);
                                        bordered_rate_slot.reset();
                                        initializeBorderedRatesFromHistory(sys, history);
                                    } else {
                                        rep.converged = true;
                                        initializeBorderedRatesFromPde(sys, history.uDot(), c);
                                    }
                                    logFirstOrderRateInitializationResult(
                                        rep,
                                        accept_udot_init_solve,
                                        exact_zero_mass_dofs.size(),
                                        history.uDot().norm(),
                                        accept_udot_init_solve
                                            ? "none"
                                            : (rep.message.empty()
                                                   ? "linear_solve_not_accepted"
                                                   : rep.message));
                                } else {
                                    (void)utils::initializeSecondOrderStateFromDisplacementHistory(
                                        history,
                                        history.uDot().localSpan(),
                                        history.uDDot().localSpan(),
                                        /*overwrite_u_dot=*/true,
                                        /*overwrite_u_ddot=*/false);
                                    bordered_rate_slot.reset();
                                    initializeBorderedRatesFromHistory(sys, history);
                                }
                            }
                        }
	                        if (!nondt_dofs.empty()) {
	                            zeroVectorEntries(nondt_dofs, history.uDot());
	                        }
	                        // Keep the constraint-consistent rate history at strong-Dirichlet
	                        // DOFs on stage entry. Zeroing here hands the stage solve an
	                        // injected wall rate of 0 instead of the discrete g_dot carried by
	                        // the end-of-step update, so the alpha_m-weighted mass term sees a
	                        // spurious wall acceleration and pumps a y-alternating velocity
	                        // error into the first interior cell row for moving-wall data
	                        // (open-vessel MMS sawtooth; constant Dirichlet data is unaffected
	                        // because its finite-difference rate is already zero). True MPC
	                        // slave rates stay consistent without redistribution because the
	                        // rate update is linear in the values.
	                        // The one exception is first-rate initialization: the
	                        // linearized uDot solve writes Dirichlet-row artifacts
	                        // (~ -c * r at constrained rows, growing as 1/dt) into the
	                        // constrained entries, which must be sanitized before the first
	                        // stage solve or Newton stalls (seen on MMS nx16 dt=0.01). The
	                        // sanitized entries then receive the rate of their line,
	                        // W u_dot_m + g_dot: a zero rate for g = t would give the first
	                        // stage the rate alpha_m / gamma (5/4 at rho_inf = 0.5) instead
	                        // of 1. Set SVMP_ZERO_CONSTRAINED_RATES=1 to restore zeroing on
	                        // every step.
	                        if (!constraints.empty() &&
	                            (!had_u_dot || zeroConstrainedRatesRequested())) {
	                            constraints.distributeHomogeneous(history.uDot());
	                        }
	                        if (!had_u_dot && !zeroConstrainedRatesRequested()) {
	                            addConstraintInhomogeneityRates(sys, history.uDot(), t, dt, solve_time);
	                            ensure_workspace_matches_sparsity();
	                            if (!nondt_dofs.empty()) {
	                                zeroVectorEntries(nondt_dofs, history.uDot());
	                            }
	                        }

                        // Ensure (u_n, uDot_n) values are ghost-consistent before constructing constants.
                        updateGhostsAndDistributeAcceptedState(transient.system().constraints(), history);

                        // Save displacement history (u^{n-1}) since we overwrite uPrev2 with uDot^n
                        // for the stage solve.
                        copyVector(*scratch_vec2, history.uPrev2());

                        struct RestoreGuard {
                            TimeHistory& history;
                            backends::GenericVector& saved_prev2;
                            ~RestoreGuard()
                            {
                                copyVector(history.uPrev2(), saved_prev2);
                            }
                        } restore{history, *scratch_vec2};

                        // Inject uDot^n into the u^{n-1} history slot; the integrator uses it via
                        // history_rate_order==0 to keep generalized-α one-step in (u,uDot).
                        copyVector(history.uPrev2(), history.uDot());
                        // The bordered global DOFs read their rate in slot 2 as well.
                        BorderedRateInSecondSlot bordered_rate_slot(sys);

                        systems::TransientSystem transient_stage(transient.system(), generalized_alpha_fo);
                        const double stage_time = utils::stageCoordinateTime(ga1_params->alpha_f, t, dt, solve_time);
                        // The stage-to-endpoint map of this step, applied to the fields
                        // here and by the system to the state it owns.
                        const auto stage_endpoint = generalizedAlphaStageEndpointMap(
                            ga1_params->alpha_f, ga1_params->gamma, dt);

                        // Predictor for the stage unknown u_{n+alpha_f}: start from u^n and extrapolate using uDot^n.
                        {
                            auto cur = history.uSpan();
                            const auto v = history.uDotSpan();
                            FE_CHECK_ARG(cur.size() == v.size(), "TimeLoop: generalized-alpha predictor size mismatch");
                            const Real alpha_dt = stage_endpoint.predictor_rate_scale;
                            for (std::size_t i = 0; i < cur.size(); ++i) {
                                cur[i] += alpha_dt * v[i];
                            }
                            constraints.updateGhostsAndDistribute(history.u());
                            if (sys.hasBorderedGlobalFields()) {
                                sys.predictBorderedGlobalStage(stage_endpoint);
                            }
                        }

                        {
                            const StageConstraintInterpolationScope stage_constraints(
                                sys, stage_time, t, solve_time, ga1_params->alpha_f);
                            nr = newton.solveStep(transient_stage, *bound_linear, stage_time, history, workspace);
                        }
                        if (nr.converged) {
                            // The stencil read the injected rate in slot 2.
                            prepareCandidateStageObservation(
                                *generalized_alpha_fo, /*start_rate_history_slot=*/2,
                                [&](int level_order,
                                    std::uint64_t level_step,
                                    std::uint64_t level_attempt) {
                                    return generalizedAlphaTimeLevel(
                                        stage_capabilities, stage_record_name,
                                        *ga1_params, level_order, level_step,
                                        level_attempt, t, solve_time, dt,
                                        stage_time,
                                        utils::stageCoordinateTime(
                                            ga1_params->alpha_m, t, dt,
                                            solve_time));
                                });
                            const Real inv_af = stage_endpoint.stage_scale;
                            const Real c_prev = stage_endpoint.previous_scale;
                            if (!algebraic_dofs.stage_only.empty()) {
                                copyVector(*scratch_vec0, history.u());
                            }
                            auto cur = history.uSpan();
                            const auto prev = history.uPrevSpan();
                            FE_CHECK_ARG(cur.size() == prev.size(), "TimeLoop: generalized-alpha size mismatch");
                            // The Newton unknown is u_{n+alpha_f}. Recover the endpoint from
                            // the accepted u_n for differential fields and declared algebraic
                            // interpolants (including fluid pressure).
                            for (std::size_t i = 0; i < cur.size(); ++i) {
                                cur[i] = static_cast<Real>(inv_af) * cur[i] + static_cast<Real>(c_prev) * prev[i];
                            }
                            copyVectorRanges(algebraic_dofs.stage_only, history.u(), *scratch_vec0);

                            // Update uDot_{n+1} (stored as TimeHistory::uDot) for use by later stages
	                            // and end-of-step finalization.
                            const Real inv_gamma_dt = stage_endpoint.increment_scale;
                            const Real c_old = stage_endpoint.previous_rate_scale;
                            auto v = history.uDotSpan();
                            FE_CHECK_ARG(v.size() == cur.size(), "TimeLoop: generalized-alpha uDot size mismatch");
	                            copyVector(*generalized_alpha_rate_n,
	                                       history.uDot());
	                            generalized_alpha_first_order_rate_n_saved =
	                                true;
	                            for (std::size_t i = 0; i < cur.size(); ++i) {
	                                const Real v_n = v[i];
	                                v[i] = static_cast<Real>(inv_gamma_dt) * (cur[i] - prev[i]) -
	                                    static_cast<Real>(c_old) * v_n;
	                            }
	                            if (!nondt_dofs.empty()) {
	                                zeroVectorEntries(nondt_dofs, history.uDot());
	                            }
                            if (sys.hasBorderedGlobalFields()) {
                                // The bordered global DOFs: the same endpoint and rate.
                                sys.finalizeBorderedGlobalStage(stage_endpoint);
                            }
                            // Do NOT distribute the homogeneous constraints into uDot here.
                            // The update above already produces constraint-consistent rates:
                            // constrained VALUES satisfy the (possibly time-dependent) affine
                            // relations at both time levels, so the finite-difference rate
                            // carries the inhomogeneity rate g_dot(t) automatically.
                            // distributeHomogeneous would zero g_dot at Dirichlet DOFs, so the
                            // injected-rate stencil sees a wall acceleration of (alpha_m/gamma)
                            // times the true value; the consistent-mass coupling then pumps a
                            // secular, h- and dt-independent velocity error into wall-adjacent
                            // cells for moving-wall data (observed as the bottom-wall sawtooth
                            // in the open-vessel MMS). Set SVMP_ZERO_CONSTRAINED_RATES=1 to
                            // restore the legacy zeroing for comparison.
                            if (!constraints.empty() && zeroConstrainedRatesRequested()) {
                                constraints.distributeHomogeneous(history.uDot());
                            }
                            monolithic_aux_stage_alpha_f = ga1_params->alpha_f;
                        }
                    } else if (temporal_order == 2) {
                        if (!ga2_params.has_value()) {
                            ga2_params = utils::generalizedAlphaSecondOrderFromRhoInf(options_.generalized_alpha_rho_inf);
                            generalized_alpha_so = std::make_shared<const GeneralizedAlphaSecondOrderIntegrator>(
                                GeneralizedAlphaSecondOrderIntegratorOptions{
                                    .alpha_m = ga2_params->alpha_m,
                                    .alpha_f = ga2_params->alpha_f,
                                    .beta = ga2_params->beta,
                                    .gamma = ga2_params->gamma,
                                });
                        }
                        FE_CHECK_NOT_NULL(generalized_alpha_so.get(), "TimeLoop: generalized-alpha(2nd-order) integrator");
                        const bool had_u_dot = history.hasUDotState();
                        const bool had_u_ddot = history.hasUDDotState();
                        ensureSecondOrderKinematics(/*overwrite_u_dot=*/!had_u_dot,
                                                    /*overwrite_u_ddot=*/!had_u_ddot,
                                                    /*require_u_ddot=*/!had_u_ddot);

                        // Ensure (u_n, v_n, a_n) values are ghost-consistent before constructing constants.
                        updateGhostsAndDistributeAcceptedState(transient.system().constraints(), history);

                        // Save displacement history since we overwrite the first two slots with
                        // scheme-specific constant vectors.
                        copyVector(*scratch_vec1, history.uPrev());
                        copyVector(*scratch_vec2, history.uPrev2());

                        struct RestoreGuard {
                            TimeHistory& history;
                            backends::GenericVector& saved_prev;
                            backends::GenericVector& saved_prev2;
                            ~RestoreGuard()
                            {
                                copyVector(history.uPrev(), saved_prev);
                                copyVector(history.uPrev2(), saved_prev2);
                            }
                        } restore{history, *scratch_vec1, *scratch_vec2};

                        const auto u_n = scratch_vec1->localSpan();
                        const auto v_n = history.uDotSpan();
                        const auto a_n = history.uDDotSpan();

                        writeStructuralHistoryConstants(ga2_params->alpha_m,
                                                       ga2_params->alpha_f,
                                                       ga2_params->beta,
                                                       ga2_params->gamma,
                                                       dt,
                                                       u_n,
                                                       v_n,
                                                       a_n,
                                                       history.uPrev().localSpan(),
                                                       history.uPrev2().localSpan());

                        systems::TransientSystem transient_stage(transient.system(), generalized_alpha_so);
                        const double stage_time = utils::stageCoordinateTime(ga2_params->alpha_f, t, dt, solve_time);
                        {
                            const StageConstraintInterpolationScope stage_constraints(
                                transient.system(), stage_time, t, solve_time, ga2_params->alpha_f);
                            nr = newton.solveStep(transient_stage, *bound_linear, stage_time, history, workspace);
                        }
                        if (nr.converged) {
                            const double inv_af = 1.0 / ga2_params->alpha_f;
                            const double c_prev = (ga2_params->alpha_f - 1.0) * inv_af;
                            auto cur = history.uSpan();
                            FE_CHECK_ARG(cur.size() == u_n.size(), "TimeLoop: generalized-alpha(2nd-order) size mismatch");
                            for (std::size_t i = 0; i < cur.size(); ++i) {
                                cur[i] = static_cast<Real>(inv_af) * cur[i] + static_cast<Real>(c_prev) * u_n[i];
                            }
                            monolithic_aux_stage_alpha_f = ga2_params->alpha_f;
                        }
                    } else {
                        FE_THROW(NotImplementedException, "TimeLoop: GeneralizedAlpha supports temporal order <= 2");
                    }
	                } else if (options_.scheme == SchemeKind::VSVO_BDF) {
	                    FE_CHECK_NOT_NULL(vsvo_controller, "TimeLoop: VSVO_BDF controller");
	                    FE_CHECK_NOT_NULL(vsvo_work.get(), "TimeLoop: VSVO_BDF predictor");
	                    const int system_temporal_order = transient.system().temporalOrder();

	                    order = std::max(vsvo_controller->minOrder(), std::min(order, vsvo_controller->maxOrder()));
	                    if (system_temporal_order == 2) {
	                        // VSVO_BDF is primarily intended for first-order systems. For dt(·,2) problems,
	                        // restrict to order 1 and rely on the embedded Newmark reference for error control.
	                        order = 1;
	                    }
	                    // Starter ramp: for LTE-based control, order p needs "real" history through u^{n-p}.
	                    const int max_order_by_history = std::max(1, history.stepIndex());
	                    order = std::max(vsvo_controller->minOrder(),
	                                     std::min(order, std::min(vsvo_controller->maxOrder(), max_order_by_history)));
	                    scheme_order = order;

	                    const bool need_startup_reference =
	                        (order == 1) &&
	                        ((system_temporal_order <= 1 && history.stepIndex() == 0) || system_temporal_order == 2);
		                    bool have_reference_solution = false;
		                    if (need_startup_reference) {
                        DiscardedInitializerGuard
                            reference_initializer_state(workspace);
	                        // Bootstrap VSVO error estimation on the very first step. With no "real" history
                        // yet, extrapolation-based predictors reduce to u_pred = u^n and the correction
                        // u^{n+1} - u_pred measures solution change (O(dt)), not the local truncation
                        // error (O(dt^2) for BDF1). Use an embedded pair (BE vs CN) to obtain an
                        // O(dt^2) error estimate without requiring additional history.
                        NewtonReport nr_ref;
	                        if (system_temporal_order <= 1) {
	                            nr_ref = solveThetaStep(/*theta=*/0.5, solve_time, dt);
	                        } else if (system_temporal_order == 2) {
	                            auto newmark_ref = std::make_shared<const NewmarkBetaIntegrator>(NewmarkBetaIntegratorOptions{
	                                .beta = options_.newmark_beta,
	                                .gamma = options_.newmark_gamma,
	                            });

                            const bool had_u_dot = history.hasUDotState();
                            const bool had_u_ddot = history.hasUDDotState();
                            ensureSecondOrderKinematics(/*overwrite_u_dot=*/!had_u_dot,
                                                        /*overwrite_u_ddot=*/!had_u_ddot,
                                                        /*require_u_ddot=*/!had_u_ddot);

                            updateGhostsAndDistributeAcceptedState(transient.system().constraints(), history);

                            copyVector(*scratch_vec0, history.uPrev());
                            copyVector(*scratch_vec2, history.uPrev2());

                            struct RestoreGuard {
                                TimeHistory& history;
                                backends::GenericVector& saved_prev;
                                backends::GenericVector& saved_prev2;
                                ~RestoreGuard()
                                {
                                    copyVector(history.uPrev(), saved_prev);
                                    copyVector(history.uPrev2(), saved_prev2);
                                }
                            } restore{history, *scratch_vec0, *scratch_vec2};

                            const auto u_n = scratch_vec0->localSpan();
                            const auto v_n = history.uDotSpan();
                            const auto a_n = history.uDDotSpan();

                            writeStructuralHistoryConstants(/*alpha_m=*/1.0,
                                                           /*alpha_f=*/1.0,
                                                           options_.newmark_beta,
                                                           options_.newmark_gamma,
                                                           dt,
                                                           u_n,
                                                           v_n,
                                                           a_n,
                                                           history.uPrev().localSpan(),
                                                           history.uPrev2().localSpan());

                            systems::TransientSystem transient_ref(transient.system(), newmark_ref);
                            nr_ref = newton.solveStep(transient_ref, *bound_linear, solve_time, history, workspace);
	                        } else {
	                            FE_THROW(NotImplementedException, "TimeLoop: VSVO_BDF supports temporal order <= 2");
	                        }
                        if (nr_ref.converged) {
                            copyVector(*scratch_vec1, history.u());
                            have_reference_solution = true;

                            // Reset internal states and solution guess before solving the actual BDF step.
                            transient.system().beginTimeStep();
                            history.resetCurrentToPrevious();
                        } else {
                            nr = nr_ref;
                            threw = false;
                            error_norm = -1.0;
                            transient.system().beginTimeStep();
                            history.resetCurrentToPrevious();
                        }
                    }

                    if (need_startup_reference && !have_reference_solution) {
                        // Reference solve failed; treat this attempt as a nonlinear failure so the
                        // controller can reduce dt and retry.
                        // `nr` already holds the reference report.
                    } else {
                    auto powInt = [](double x, int p) -> double {
                        double out = 1.0;
                        for (int i = 0; i < p; ++i) {
                            out *= x;
                        }
                        return out;
                    };

                    auto factorial = [](int n) -> double {
                        double out = 1.0;
                        for (int i = 2; i <= n; ++i) {
                            out *= static_cast<double>(i);
                        }
                        return out;
                    };

                    // The predictor has been copied to the state before either estimate is evaluated.
                    // The backend norm sums each global row once, even when local spans contain ghosts.
                    const auto scaledErrorRms = [&]() {
                        const auto count = std::max(GlobalIndex{1}, vsvo_work->size());
                        return vsvo_work->norm() / std::sqrt(static_cast<double>(count));
                    };

	                    auto computeLTENorm = [&](int p, double dt_step) -> double {
	                        if (p < vsvo_controller->minOrder() || p > vsvo_controller->maxOrder()) {
	                            return -1.0;
	                        }
	                        const int deriv_order = (system_temporal_order >= 2) ? 2 : 1;
	                        const int p1 = p + deriv_order;
	                        const int required_step_index = p + deriv_order - 1;
	                        const int required_history_depth = p + deriv_order;
	                        // Need `required_history_depth` "real" past states to form dd_{p1}.
	                        if (history.stepIndex() < required_step_index) {
	                            return -1.0;
	                        }
	                        if (history.historyDepth() < required_history_depth) {
	                            return -1.0;
	                        }

                        FE_THROW_IF(!(dt_step > 0.0) || !std::isfinite(dt_step),
                                    systems::InvalidStateException,
                                    "TimeLoop: VSVO_BDF invalid dt for LTE estimate");

                        const auto dt_hist = history.dtHistory();
                        const double dt_prev = (history.dtPrev() > 0.0 && std::isfinite(history.dtPrev()))
                            ? history.dtPrev()
                            : dt_step;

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

	                        // Nodes for the derivative stencil at t_{n+1} shifted by t_{n+1}.
	                        const int method_points = p + deriv_order;
	                        const int dd_points = method_points + 1;
	                        std::vector<double> nodes_method;
	                        nodes_method.reserve(static_cast<std::size_t>(method_points));
	                        nodes_method.push_back(0.0);
	                        double accum = 0.0;
	                        for (int j = 1; j < method_points; ++j) {
	                            accum += (j == 1) ? dt_step : historyDt(j - 2);
	                            nodes_method.push_back(-accum);
	                        }

	                        const auto a = math::finiteDifferenceWeights(/*derivative_order=*/deriv_order,
	                                                                     /*x0=*/0.0,
	                                                                     nodes_method);
	                        FE_THROW_IF(static_cast<int>(a.size()) != method_points, systems::InvalidStateException,
	                                    "TimeLoop: VSVO_BDF LTE weight size mismatch (method)");

	                        // Error constant for the derivative approximation on the polynomial t^{p1}.
	                        double c = 0.0;
	                        for (int j = 0; j < method_points; ++j) {
	                            c += a[static_cast<std::size_t>(j)] * powInt(nodes_method[static_cast<std::size_t>(j)], p1);
	                        }

	                        // dd_{p1} from dd_points states {u^{n+1}, u^n, ...}.
	                        std::vector<double> nodes_dd;
	                        nodes_dd.reserve(static_cast<std::size_t>(dd_points));
	                        nodes_dd.push_back(0.0);
	                        accum = 0.0;
	                        for (int j = 1; j < dd_points; ++j) {
	                            accum += (j == 1) ? dt_step : historyDt(j - 2);
	                            nodes_dd.push_back(-accum);
	                        }

	                        const auto w = math::finiteDifferenceWeights(/*derivative_order=*/p1, /*x0=*/0.0, nodes_dd);
	                        FE_THROW_IF(static_cast<int>(w.size()) != dd_points, systems::InvalidStateException,
	                                    "TimeLoop: VSVO_BDF LTE weight size mismatch (dd)");

	                        const double denom = factorial(p1);
                        FE_THROW_IF(!(denom > 0.0) || !std::isfinite(denom),
                                    systems::InvalidStateException,
                                    "TimeLoop: VSVO_BDF invalid factorial for LTE estimate");
	                        double dt_scale = dt_step;
	                        if (deriv_order >= 2) {
	                            dt_scale *= dt_step;
	                        }
	                        const double fac = dt_scale * c / denom;

                        const double atol = vsvo_controller->absTol();
                        const double rtol = vsvo_controller->relTol();
                        const auto u_np1 = history.uSpan();
                        auto scaled_error = vsvo_work->localSpan();
                        FE_CHECK_ARG(u_np1.size() == scaled_error.size(), "TimeLoop: VSVO_BDF LTE size mismatch");

                        for (std::size_t i = 0; i < u_np1.size(); ++i) {
                            double deriv = w[0] * static_cast<double>(u_np1[i]);
                            for (int j = 1; j < dd_points; ++j) {
                                const auto uj = history.uPrevKSpan(j);
                                deriv += w[static_cast<std::size_t>(j)] * static_cast<double>(uj[i]);
                            }
                            const double scale = atol + rtol * std::abs(static_cast<double>(u_np1[i]));
                            scaled_error[i] = static_cast<Real>(fac * deriv / scale);
                        }
                        return scaledErrorRms();
                    };

                    auto computePredictor = [&](int p, double dt_step) {
                        auto dst = vsvo_work->localSpan();
                        std::fill(dst.begin(), dst.end(), static_cast<Real>(0.0));

                        std::vector<double> nodes;
                        const int n_points = std::min(history.historyDepth(), p + 1);
                        nodes.reserve(static_cast<std::size_t>(n_points));
                        nodes.push_back(0.0);

                        const auto dt_hist = history.dtHistory();
                        const double dt_prev = (history.dtPrev() > 0.0 && std::isfinite(history.dtPrev()))
                            ? history.dtPrev()
                            : dt_step;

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

                        double accum = 0.0;
                        for (int j = 1; j < n_points; ++j) {
                            accum += historyDt(j - 1);
                            nodes.push_back(-accum);
                        }

                        const auto w = math::lagrangeWeights(dt_step, nodes);
                        FE_THROW_IF(static_cast<int>(w.size()) != n_points, systems::InvalidStateException,
                                    "TimeLoop: VSVO_BDF predictor weight mismatch");

                        for (int j = 0; j < n_points; ++j) {
                            const auto src = history.uPrevKSpan(j + 1);
                            const double alpha = w[static_cast<std::size_t>(j)];
                            FE_CHECK_ARG(src.size() == dst.size(), "TimeLoop: VSVO_BDF predictor size mismatch");
                            for (std::size_t i = 0; i < dst.size(); ++i) {
                                dst[i] += static_cast<Real>(alpha) * src[i];
                            }
                        }
                    };

                    computePredictor(order, dt);
                    copyVector(history.u(), *vsvo_work);

                    auto integrator = vsvo_integrators[static_cast<std::size_t>(order)];
                    FE_CHECK_NOT_NULL(integrator.get(), "TimeLoop: VSVO_BDF integrator");
                    systems::TransientSystem transient_step(transient.system(), integrator);
                    nr = newton.solveStep(transient_step, *bound_linear, solve_time, history, workspace);

                    if (nr.converged) {
                        if (have_reference_solution) {
                            // Embedded reference estimate (first step only).
                            const double atol = vsvo_controller->absTol();
                            const double rtol = vsvo_controller->relTol();

                            const auto u = history.uSpan();
                            const auto ref = scratch_vec1->localSpan();
                            auto scaled_error = vsvo_work->localSpan();
                            FE_CHECK_ARG(u.size() == ref.size() && u.size() == scaled_error.size(),
                                         "TimeLoop: VSVO_BDF size mismatch");
                            for (std::size_t i = 0; i < u.size(); ++i) {
                                const double scale = atol + rtol * std::abs(static_cast<double>(u[i]));
                                scaled_error[i] = static_cast<Real>((u[i] - ref[i]) / scale);
                            }
                            error_norm = scaledErrorRms();
                        } else {
                            error_norm = computeLTENorm(order, dt);
                            error_norm_low = computeLTENorm(order - 1, dt);
                            error_norm_high = computeLTENorm(order + 1, dt);
                        }
                    }
                    }
                } else if (options_.scheme == SchemeKind::TRBDF2) {
                    const double dt_saved = dt;
                    const double dt_prev_saved = history.dtPrev();
                    copyVector(*scratch_vec1, history.uPrev());
                    copyVector(*scratch_vec2, history.uPrev2());

                    bool restore_on_exit = true;
                    struct RestoreGuard {
                        TimeHistory& history;
                        double dt_saved, end_time_saved;
                        double dt_prev_saved;
                        backends::GenericVector& saved_prev;
                        backends::GenericVector& saved_prev2;
                        bool& restore_on_exit;

                        ~RestoreGuard() noexcept
                        {
                            if (!restore_on_exit) {
                                return;
                            }
                            try {
                                history.setAttemptInterval(dt_saved, end_time_saved);
                                history.setPrevDt(dt_prev_saved);
                                copyVector(history.uPrev(), saved_prev);
                                copyVector(history.uPrev2(), saved_prev2);
                                history.resetCurrentToPrevious();
                            } catch (...) {
                                // Best-effort restoration: never throw from destructor.
                            }
                        }
                    } restore_guard{history, dt_saved, solve_time, dt_prev_saved, *scratch_vec1, *scratch_vec2, restore_on_exit};

                    const double gamma = options_.trbdf2_gamma;
                    const double dt1 = gamma * dt;
                    const double dt2 = dt - dt1;
                    FE_THROW_IF(!(dt1 > 0.0) || !(dt2 > 0.0), systems::InvalidStateException, "TimeLoop: invalid TRBDF2 substep sizes");

                    // Stage 1: trapezoidal rule over dt1 (theta = 1/2).
                    history.setDt(dt1);
                    history.resetCurrentToPrevious();

                    const double stage1_time = t + dt1;
                    ImplicitStageSpec stage1;
                    stage1.integrator = bdf1;
                    stage1.weights = thetaStepStageWeights(0.5);
                    stage1.solve_time = stage1_time;

                    ResidualAdditionSpec stage1_add;
                    stage1_add.integrator = bdf1;
                    stage1_add.weights = thetaStepAdditionWeights(0.5);

                    systems::SystemStateView stage1_prev_state;
                    stage1_prev_state.time = history.time();
                    stage1_prev_state.dt = dt1;
                    stage1_prev_state.dt_prev = dt_prev_saved;
                    stage1_prev_state.u = scratch_vec1->localSpan();
                    stage1_prev_state.u_prev = scratch_vec1->localSpan();
                    stage1_prev_state.u_prev2 = scratch_vec2->localSpan();
                    stage1_prev_state.u_vector = scratch_vec1.get();
                    stage1_prev_state.u_prev_vector = scratch_vec1.get();
                    stage1_prev_state.u_prev2_vector = scratch_vec2.get();
                    stage1_prev_state.u_history = history.uHistorySpans();
                    stage1_prev_state.dt_history = history.dtHistory();

                    stage1_add.state = stage1_prev_state;
                    stage1.residual_addition = stage1_add;

                    nr = stages.solveImplicitStage(transient.system(), *bound_linear, history, workspace, stage1, scratch_vec0.get());

                    if (nr.converged) {
                        // Stage 2: BDF2 over dt2 using {u^{n+1}, u^{n+gamma}, u^n}.
                        history.setDt(dt2);
                        history.setPrevDt(dt1);

                        copyVector(history.uPrev2(), *scratch_vec1);      // u^{n}
                        copyVector(history.uPrev(), history.u());         // u^{n+gamma}
                        history.resetCurrentToPrevious();                 // initial guess = u^{n+gamma}

                        systems::TransientSystem transient_stage2(transient.system(), bdf2);
                        const double stage2_time = solve_time;
                        nr = newton.solveStep(transient_stage2, *bound_linear, stage2_time, history, workspace);

                        // Restore u^n so acceptStep shifts history correctly for the full step.
                        copyVector(history.uPrev(), *scratch_vec1);
                        // Restore u^{n-1} as well so deeper history (if present) shifts correctly.
                        copyVector(history.uPrev2(), *scratch_vec2);

                        // Only full accepted steps belong in the history used by subsequent stencils.
                        history.setAttemptInterval(dt_saved, solve_time);
                        history.setPrevDt(dt_prev_saved);
                        restore_on_exit = false;
                    }
                } else {
                    FE_THROW(NotImplementedException, "TimeLoop: unsupported scheme");
                }
            } catch (const InadmissibleGeneratedGeometry& error) {
                // A collectively inadmissible stage is a rejected nonlinear
                // attempt. The accepted-state restore still runs before retry.
                threw = true;
                caught_exception = std::current_exception();
                nr = NewtonReport{};
                nr.converged = false;
                nr.external_state_discontinuity = true;
                nr.failure_message = error.what();
            } catch (const LinearSolveFailure& error) {
                threw = true;
                caught_exception = std::current_exception();
                nr = NewtonReport{};
                nr.converged = false;
                nr.linear_solve_failures = 1;
                nr.failure_message = error.message();
            } catch (const FEException& error) {
                threw = true;
                caught_exception = std::current_exception();
                nr = NewtonReport{};
                nr.converged = false;
                nr.failure_message = error.message();
            }

            bool callback_converged_on_all_ranks = nr.converged;
            if (candidate_stage_observer_enabled ||
                candidate_acceptance_gate_enabled) {
                const auto [converged_minimum,
                            converged_maximum] =
                    candidateStageBooleanMinMax(
                        transient.system(), nr.converged);
                callback_converged_on_all_ranks =
                    converged_minimum && converged_maximum;
                if (converged_minimum != converged_maximum) {
                    nr.converged = false;
                    threw = true;
                    if (!caught_exception) {
                        caught_exception = std::make_exception_ptr(
                            systems::InvalidStateException(
                                "TimeLoop: candidate-callback convergence "
                                "status differed across the active FE "
                                "communicator"));
                    }
                }
            }

            if (candidate_stage_observer_enabled) {
                const bool local_observation_ready =
                    nr.converged && prepared_candidate_stage.has_value();
                const auto [ready_minimum, ready_maximum] =
                    candidateStageBooleanMinMax(
                        transient.system(), local_observation_ready);
                if (callback_converged_on_all_ranks &&
                    (!ready_minimum || !ready_maximum)) {
                    nr.converged = false;
                    threw = true;
                    if (!caught_exception) {
                        caught_exception = std::make_exception_ptr(
                            systems::InvalidStateException(
                                "TimeLoop: candidate-stage preparation "
                                "failed or differed across the active FE "
                                "communicator"));
                    }
                } else if (callback_converged_on_all_ranks) {
                    // Local snapshot construction above must finish on every
                    // active rank before a backend ghost exchange begins.  A
                    // rank-local construction failure must meet its peers in
                    // the readiness reductions, not leave them blocked in a
                    // PETSc/Trilinos overlap refresh.
                    const bool local_scratch_ready =
                        candidate_stage_state != nullptr &&
                        candidate_stage_rate != nullptr;
                    const auto [scratch_ready_minimum,
                                scratch_ready_maximum] =
                        candidateStageBooleanMinMax(
                            transient.system(), local_scratch_ready);
                    if (!scratch_ready_minimum || !scratch_ready_maximum) {
                        nr.converged = false;
                        threw = true;
                        caught_exception = std::make_exception_ptr(
                            systems::InvalidStateException(
                                "TimeLoop: candidate-stage ghost refresh "
                                "scratch readiness failed on an active FE "
                                "communicator rank"));
                    } else {
                        std::exception_ptr local_state_refresh_failure;
                        try {
                            candidate_stage_state->updateGhosts();
                        } catch (...) {
                            local_state_refresh_failure =
                                std::current_exception();
                        }
                        const auto [state_refresh_success_minimum,
                                    state_refresh_success_maximum] =
                            candidateStageBooleanMinMax(
                                transient.system(),
                                local_state_refresh_failure == nullptr);
                        if (!state_refresh_success_minimum ||
                            !state_refresh_success_maximum) {
                            nr.converged = false;
                            threw = true;
                            caught_exception =
                                local_state_refresh_failure
                                    ? local_state_refresh_failure
                                    : std::make_exception_ptr(
                                          systems::InvalidStateException(
                                              "TimeLoop: candidate-stage state "
                                              "ghost refresh failed on another "
                                              "active FE communicator rank"));
                        } else {
                            // State and rate refreshes are separate collective
                            // phases.  The state-success fence above prevents a
                            // rank that reports a state-refresh failure from
                            // meeting peers in the rate backend collective.
                            std::exception_ptr local_rate_refresh_failure;
                            try {
                                candidate_stage_rate->updateGhosts();
                            } catch (...) {
                                local_rate_refresh_failure =
                                    std::current_exception();
                            }
                            const auto [rate_refresh_success_minimum,
                                        rate_refresh_success_maximum] =
                                candidateStageBooleanMinMax(
                                    transient.system(),
                                    local_rate_refresh_failure == nullptr);
                            if (!rate_refresh_success_minimum ||
                                !rate_refresh_success_maximum) {
                                nr.converged = false;
                                threw = true;
                                caught_exception =
                                    local_rate_refresh_failure
                                        ? local_rate_refresh_failure
                                        : std::make_exception_ptr(
                                              systems::InvalidStateException(
                                                  "TimeLoop: candidate-stage "
                                                  "rate ghost refresh failed "
                                                  "on another active FE "
                                                  "communicator rank"));
                            }
                        }
                    }
                }
            }

            if (callbacks.on_nonlinear_done) {
                callbacks.on_nonlinear_done(history, nr);
            }

            auto make_step_attempt_info = [&](bool nonlinear_converged) {
                StepAttemptInfo info;
                info.time = t;
                info.t_end = t_end;
                info.dt = dt;
                info.dt_prev = dt_prev_step;
                info.step_index = step;
                info.attempt_index = attempt;
                info.scheme_order = scheme_order;
                info.nonlinear_converged = nonlinear_converged;
                info.newton = nr;
                info.error_norm = error_norm;
                info.error_norm_low = error_norm_low;
                info.error_norm_high = error_norm_high;
                return info;
            };

            using StateSyncPoint =
                NewtonOptions::StateSynchronizationPoint;
            // A hook on the presented endpoint support while one is
            // presented, else on the bound history.
            const auto presented = [&](auto&& hook) -> decltype(auto) {
                if (!endpoint_support) {
                    return hook();
                }
                const EndpointPresentation shown(history, host_owners->factory, host_owners->linear, *endpoint_support);
                return hook();
            };
            StepCandidateRollbackGuard candidate_rollback_guard([&] {
                if (callbacks.on_step_candidate_discarded) {
                    presented([&] { callbacks.on_step_candidate_discarded(history); });
                }
                // An endpoint support presented until this discard restores
                // the bound support's install.
                if (endpoint_support) {
                    if (endpoint_support->discard) {
                        endpoint_support->discard();
                    }
                    endpoint_support.reset();
                }
            });
            auto restoreAcceptedGeneratedState = [&]() {
                // Accepted rates and stored solutions first: the stage solve
                // may have projected trial constraint values into u_n, and
                // every callback below (including rejection observers) must
                // see the accepted state.
                attempt_state.restore();
                candidate_rollback_guard.discard();
                if (options_.newton.synchronize_state) {
                    auto restored_state = makeRestoredTimeStepStateView(
                        history, t, dt);
                    options_.newton.synchronize_state(
                        restored_state,
                        StateSyncPoint::RestoredTimeStepState);
                }

                // A nonlinear stage, candidate callback, or adaptive decision
                // may have left generated quadrature/curvature/active-set data
                // at a speculative state.  Rebuild it from u_n before retry or
                // terminal rejection.  The first callback may reconstruct
                // state-dependent constraints; project the already accepted
                // state at its own time before regenerating dependent data.
                const double accepted_dt =
                    history.dtPrev() > 0.0 ? history.dtPrev() : dt;
                transient.system().updateConstraints(t, accepted_dt);
                ensure_workspace_matches_sparsity();
                history.updateGhosts();
                // updateGhostsAndDistribute() exchanges ghosts collectively
                // before its own (rank-local) empty() check.
                transient.system().constraints().updateGhostsAndDistribute(
                    history.uPrev());
                // The rejected endpoint must not remain exposed through u()
                // after a fixed-step failure or while rejection callbacks
                // inspect the restored attempt. Recreate the current vector
                // from the accepted history only after accepted-time
                // constraints have been reimposed on uPrev().
                history.resetCurrentToPrevious();
                history.u().updateGhosts();

                if (options_.newton.synchronize_state) {
                    const auto restored_state =
                        makeRestoredTimeStepStateView(
                            history, t, dt);
                    options_.newton.synchronize_state(
                        restored_state,
                        StateSyncPoint::RestoredProjectedTimeStepState);
                }
            };
            // Restores the accepted state before `failure` propagates.  A
            // restore that fails as well must not replace the failure that
            // caused it.
            auto restoreAcceptedGeneratedStateAndRethrow =
                [&](const std::exception_ptr& failure) {
                    try {
                        restoreAcceptedGeneratedState();
                    } catch (...) {
                        const auto restore_failure =
                            std::current_exception();
                        throwUnrestorableAttemptFailure(
                            failedAttemptMessage(failure),
                            "restoring the accepted state then failed: " +
                                failedAttemptMessage(restore_failure),
                            failure);
                    }
                    std::rethrow_exception(failure);
                };
            // Restores the accepted state after a failed nonlinear solve,
            // before a retry or the terminal report.  The rollback inside the
            // solve can itself fail; when that failure left the FE system
            // without a setup (a structural constraint refresh rebuilds the
            // whole setup, and a failure inside it leaves none), the restore
            // would stop on "FESystem: setup() has not been called" and hide
            // the failure, and a retry would start from an unusable state.
            // Both conditions are decided on every rank; either one stops the
            // run with the failure of the step first.  The reductions run on
            // this failure path only.
            auto restoreAcceptedStateAfterFailedSolve = [&]() {
                const auto attempt_failure = [&]() -> std::string {
                    if (threw && caught_exception) {
                        return failedAttemptMessage(caught_exception);
                    }
                    return nr.failure_message.empty()
                               ? std::string(
                                     "nonlinear solve did not converge")
                               : nr.failure_message;
                };
                const std::exception_ptr nested_failure =
                    threw ? caught_exception : std::exception_ptr{};
                if (!trueOnEveryActiveRank(
                        transient.system(),
                        transient.system().isSetup())) {
                    throwUnrestorableAttemptFailure(
                        attempt_failure(),
                        transient.system().isSetup()
                            ? "the rollback of the nonlinear solve left the "
                              "FE system without a setup on another rank"
                            : "the rollback of the nonlinear solve left the "
                              "FE system without a setup",
                        nested_failure);
                }
                std::exception_ptr restore_failure;
                try {
                    restoreAcceptedGeneratedState();
                } catch (...) {
                    restore_failure = std::current_exception();
                }
                if (!trueOnEveryActiveRank(transient.system(),
                                           restore_failure == nullptr)) {
                    throwUnrestorableAttemptFailure(
                        attempt_failure(),
                        restore_failure != nullptr
                            ? "restoring the accepted state failed: " +
                                  failedAttemptMessage(restore_failure)
                            : std::string(
                                  "restoring the accepted state failed on "
                                  "another rank"),
                        nested_failure);
                }
            };

            if (nr.converged && candidate_stage_observer_enabled) {
                candidate_rollback_guard.arm();
                std::exception_ptr local_callback_failure;
                try {
                    FE_THROW_IF(
                        !prepared_candidate_stage.has_value(),
                        systems::InvalidStateException,
                        "TimeLoop: converged candidate is missing its exact "
                        "operator-stage observation");
                    callbacks.on_candidate_stage(
                        *prepared_candidate_stage);
                } catch (...) {
                    local_callback_failure =
                        std::current_exception();
                }
                const auto [callback_success_minimum,
                            callback_success_maximum] =
                    candidateStageBooleanMinMax(
                        transient.system(),
                        local_callback_failure == nullptr);
                if (!callback_success_minimum ||
                    !callback_success_maximum) {
                    const auto callback_failure =
                        local_callback_failure
                            ? local_callback_failure
                            : std::make_exception_ptr(
                                  systems::InvalidStateException(
                                      "TimeLoop: candidate-stage observer "
                                      "failed on another active FE "
                                      "communicator rank"));
                    restoreAcceptedGeneratedStateAndRethrow(callback_failure);
                }
            }

            bool accept_step = nr.converged;

            if (accept_step) {
                bool before_step_accept = true;
                if (callbacks.on_before_step_accept) {
                    candidate_rollback_guard.arm();
                    try {
                        before_step_accept =
                            callbacks.on_before_step_accept(history, nr);
                    } catch (...) {
                        const auto callback_failure =
                            std::current_exception();
                        restoreAcceptedGeneratedStateAndRethrow(callback_failure);
                    }
                }
                if (!before_step_accept) {
                    restoreAcceptedGeneratedState();
                    if (callbacks.on_step_rejected) {
                        callbacks.on_step_rejected(
                            history, StepRejectReason::ErrorTooLarge, nr);
                    }
                    if (!adaptive) {
                        FE_THROW(
                            FEException,
                            "TimeLoop: converged step rejected before accept");
                    }

                    const auto info = make_step_attempt_info(/*nonlinear_converged=*/true);
                    const auto decision =
                        options_.step_controller->onRejected(
                            info, StepRejectReason::ErrorTooLarge);
                    if (!decision.retry) {
                        report.success = false;
                        report.steps_taken = step;
                        report.final_time = history.time();
                        const std::string base =
                            decision.message.empty()
                                ? "TimeLoop: converged step rejected before accept"
                                : decision.message;
                        if (info.error_norm > 0.0 && std::isfinite(info.error_norm)) {
                            report.message = base + " (dt=" +
                                std::to_string(info.dt) + ", order=" +
                                std::to_string(info.scheme_order) +
                                ", error_norm=" +
                                std::to_string(info.error_norm) + ")";
                        } else {
                            report.message = base + " (dt=" +
                                std::to_string(info.dt) + ", order=" +
                                std::to_string(info.scheme_order) + ")";
                        }
                        return report;
                    }

                    const double new_dt = decision.next_dt;
                    FE_THROW_IF(!(new_dt > 0.0) || !std::isfinite(new_dt),
                                systems::InvalidStateException,
                                "TimeLoop: step controller returned invalid dt");
                    if (callbacks.on_dt_updated) {
                        callbacks.on_dt_updated(dt, new_dt, step, attempt);
                    }
                    retryAt(decision);
                    continue;
                }

                const int temporal_order = transient.system().temporalOrder();
                if (temporal_order == 2 && history.hasSecondOrderState()) {
                    if (options_.scheme == SchemeKind::Newmark) {
                        const double beta = options_.newmark_beta;
                        const double gamma = options_.newmark_gamma;

                        auto u_np1 = history.uSpan();
                        const auto u_n = history.uPrevSpan();
                        auto v_n = history.uDotSpan();
                        auto a_n = history.uDDotSpan();

                        const double inv_beta = 1.0 / beta;
                        const double inv_dt = 1.0 / dt;
                        const double inv_beta_dt = inv_beta * inv_dt;
                        const double inv_beta_dt2 = inv_beta_dt * inv_dt;

                        const double a_c_a = (1.0 - 0.5 * inv_beta);
                        for (std::size_t i = 0; i < u_np1.size(); ++i) {
                            const Real u0 = u_n[i];
                            const Real v0 = v_n[i];
                            const Real a0 = a_n[i];
                            const Real u1 = u_np1[i];

                            const Real a1 = static_cast<Real>(inv_beta_dt2) * (u1 - u0 - static_cast<Real>(dt) * v0) +
                                static_cast<Real>(a_c_a) * a0;
                            const Real v1 = v0 + static_cast<Real>(dt) * (static_cast<Real>(1.0 - gamma) * a0 +
                                                                         static_cast<Real>(gamma) * a1);
                            a_n[i] = a1;
                            v_n[i] = v1;
                        }
                    } else if (options_.scheme == SchemeKind::GeneralizedAlpha) {
                        if (!ga2_params.has_value()) {
                            ga2_params = utils::generalizedAlphaSecondOrderFromRhoInf(options_.generalized_alpha_rho_inf);
                        }
                        const double beta = ga2_params->beta;
                        const double gamma = ga2_params->gamma;

                        auto u_np1 = history.uSpan();
                        const auto u_n = history.uPrevSpan();
                        auto v_n = history.uDotSpan();
                        auto a_n = history.uDDotSpan();

                        const double inv_beta = 1.0 / beta;
                        const double inv_dt = 1.0 / dt;
                        const double inv_beta_dt = inv_beta * inv_dt;
                        const double inv_beta_dt2 = inv_beta_dt * inv_dt;

                        const double a_c_a = (1.0 - 0.5 * inv_beta);
                        for (std::size_t i = 0; i < u_np1.size(); ++i) {
                            const Real u0 = u_n[i];
                            const Real v0 = v_n[i];
                            const Real a0 = a_n[i];
                            const Real u1 = u_np1[i];

                            const Real a1 = static_cast<Real>(inv_beta_dt2) * (u1 - u0 - static_cast<Real>(dt) * v0) +
                                static_cast<Real>(a_c_a) * a0;
                            const Real v1 = v0 + static_cast<Real>(dt) * (static_cast<Real>(1.0 - gamma) * a0 +
                                                                         static_cast<Real>(gamma) * a1);
                            a_n[i] = a1;
                            v_n[i] = v1;
                        }
                    } else if (used_collocation) {
                        const auto& so_data = getSecondOrderCollocationData(collocation_family_used, collocation_stages_used);

                        auto U_all = collocation.stage_values->localSpan();
                        FE_CHECK_ARG(U_all.size() == static_cast<std::size_t>(collocation_stages_used) * static_cast<std::size_t>(n_dofs),
                                     "TimeLoop: collocation stage_values size mismatch on accept");

                        const auto u_n = history.uPrevSpan();
                        const auto dv0 = collocation.dv0->localSpan();
                        FE_CHECK_ARG(u_n.size() == dv0.size(), "TimeLoop: collocation u_n/dv0 size mismatch");

                        auto scratch = collocation.stage_combination->localSpan();
                        FE_CHECK_ARG(scratch.size() == u_n.size(), "TimeLoop: collocation scratch size mismatch");

                        // v_{n+1} = p'(1)/dt, where p'(1) is expressed in terms of (u_n, dt*v_n, U_j).
                        std::fill(scratch.begin(), scratch.end(), static_cast<Real>(0.0));
                        for (std::size_t k = 0; k < scratch.size(); ++k) {
                            scratch[k] =
                                static_cast<Real>(so_data.du1_u0) * u_n[k] +
                                static_cast<Real>(so_data.du1_dv0) * dv0[k];
                        }
                        for (int j = 0; j < collocation_stages_used; ++j) {
                            const double cj = so_data.du1[static_cast<std::size_t>(j)];
                            const auto Uj = U_all.subspan(static_cast<std::size_t>(j) * static_cast<std::size_t>(n_dofs),
                                                          static_cast<std::size_t>(n_dofs));
                            for (std::size_t k = 0; k < scratch.size(); ++k) {
                                scratch[k] += static_cast<Real>(cj) * Uj[k];
                            }
                        }
                        {
                            const double inv_dt = 1.0 / dt;
                            auto v_np1 = history.uDotSpan();
                            FE_CHECK_ARG(v_np1.size() == scratch.size(), "TimeLoop: collocation uDot size mismatch");
                            for (std::size_t k = 0; k < scratch.size(); ++k) {
                                v_np1[k] = static_cast<Real>(inv_dt) * scratch[k];
                            }
                        }

                        // a_{n+1} = p''(1)/dt^2.
                        std::fill(scratch.begin(), scratch.end(), static_cast<Real>(0.0));
                        for (std::size_t k = 0; k < scratch.size(); ++k) {
                            scratch[k] =
                                static_cast<Real>(so_data.ddu1_u0) * u_n[k] +
                                static_cast<Real>(so_data.ddu1_dv0) * dv0[k];
                        }
                        for (int j = 0; j < collocation_stages_used; ++j) {
                            const double cj = so_data.ddu1[static_cast<std::size_t>(j)];
                            const auto Uj = U_all.subspan(static_cast<std::size_t>(j) * static_cast<std::size_t>(n_dofs),
                                                          static_cast<std::size_t>(n_dofs));
                            for (std::size_t k = 0; k < scratch.size(); ++k) {
                                scratch[k] += static_cast<Real>(cj) * Uj[k];
                            }
                        }
                        {
                            const double inv_dt2 = 1.0 / (dt * dt);
                            auto a_np1 = history.uDDotSpan();
                            FE_CHECK_ARG(a_np1.size() == scratch.size(), "TimeLoop: collocation uDDot size mismatch");
                            for (std::size_t k = 0; k < scratch.size(); ++k) {
                                a_np1[k] = static_cast<Real>(inv_dt2) * scratch[k];
                            }
                        }
                    }
                }

                const bool needs_endpoint_finalization =
                    (options_.scheme == SchemeKind::GeneralizedAlpha) ||
                    (used_collocation && collocation_family_used == CollocationFamily::Gauss);

                std::exception_ptr inadmissible_endpoint;
                const auto synchronize_endpoint = [&](StateSyncPoint point) {
                    if (!has_endpoint_synchronization) {
                        return true;
                    }
                    std::exception_ptr local_failure;
                    bool inadmissible = false;
                    if (options_.newton.synchronize_state) {
                        try {
                            const auto endpoint = makeAcceptedTimeStepStateView(history, solve_time);
                            options_.newton.synchronize_state(endpoint, point);
                        } catch (const InadmissibleGeneratedGeometry&) {
                            local_failure = std::current_exception();
                            inadmissible = true;
                        } catch (...) {
                            local_failure = std::current_exception();
                        }
                    }
                    // A structural error on any rank must propagate on every
                    // rank before any peer projects the candidate or retries.
                    constexpr int admissible = 0;
                    constexpr int retryable = 1;
                    constexpr int fatal = 2;
                    const int local_status = local_failure ? (inadmissible ? retryable : fatal) : admissible;
                    const int status = candidateCallbackBitwiseOr(transient.system(), local_status);
                    if ((status & fatal) != 0) {
                        const auto failure = local_failure && !inadmissible
                            ? local_failure
                            : std::make_exception_ptr(systems::InvalidStateException(
                                  "TimeLoop: endpoint synchronization failed on another rank"));
                        restoreAcceptedGeneratedStateAndRethrow(failure);
                    }
                    if ((status & retryable) != 0) {
                        inadmissible_endpoint = local_failure
                            ? local_failure
                            : std::make_exception_ptr(InadmissibleGeneratedGeometry(
                                  "TimeLoop: trial endpoint geometry was inadmissible on another rank"));
                    }
                    return status == admissible;
                };

                if (needs_endpoint_finalization &&
                    synchronize_endpoint(StateSyncPoint::EndpointCandidateState)) {
                    // The nonlinear solve for generalized-alpha (and
                    // non-endpoint Gauss collocation) leaves generated
                    // state at an intermediate stage.  Refresh endpoint
                    // topology first, apply its constraints to u_{n+1},
                    // and only then regenerate curvature/extension data.
                    // This occurs before the final reversible candidate gate
                    // and before the adaptive controller records acceptance,
                    // so a topology-sensitive gate can still restore and
                    // retry the projected endpoint transactionally.
                    transient.system().updateConstraints(solve_time, dt);
                    ensure_workspace_matches_sparsity();
                    history.updateGhosts();
                    // Do not apply endpoint-time inhomogeneities to
                    // u_n/u_{n-1}; those vectors represent their own
                    // accepted times.  Only the endpoint candidate is
                    // projected here.  updateGhostsAndDistribute() exchanges
                    // ghosts collectively before its rank-local empty() check.
                    transient.system().constraints().
                        updateGhostsAndDistribute(history.u());

                    if (generalized_alpha_first_order_rate_n_saved) {
                        FE_THROW_IF(
                            !ga1_params.has_value() ||
                                !history.hasUDotState(),
                            systems::InvalidStateException,
                            "TimeLoop: missing first-order generalized-alpha endpoint rate state");
                        const double gamma = ga1_params->gamma;
                        const double inv_gamma_dt = 1.0 / (gamma * dt);
                        const double c_old = (1.0 - gamma) / gamma;
                        const auto u_np1 = history.uSpan();
                        const auto u_n = history.uPrevSpan();
                        const auto rate_n =
                            generalized_alpha_rate_n->localSpan();
                        auto rate_np1 = history.uDotSpan();
                        FE_CHECK_ARG(
                            u_np1.size() == u_n.size() &&
                                u_np1.size() == rate_n.size() &&
                                u_np1.size() == rate_np1.size(),
                            "TimeLoop: generalized-alpha endpoint rate reconstruction size mismatch");
                        for (std::size_t i = 0; i < u_np1.size(); ++i) {
                            rate_np1[i] =
                                static_cast<Real>(inv_gamma_dt) *
                                    (u_np1[i] - u_n[i]) -
                                static_cast<Real>(c_old) * rate_n[i];
                        }
                        zeroVectorEntries(algebraic_dofs.all, history.uDot());
                    }

                    synchronize_endpoint(StateSyncPoint::ProjectedEndpointCandidateState);
                }

                std::optional<StepRejectReason>
                    final_candidate_rejection{};
                // A provider's refusal at the gate, with where it came from.
                std::optional<std::pair<RefusalSource, AttemptRefusal>> gate_refusal{};
                if (inadmissible_endpoint) {
                    final_candidate_rejection = StepRejectReason::CutTopologyChanged;
                } else if (candidate_acceptance_gate_enabled) {
                    candidate_rollback_guard.arm();
                    std::exception_ptr local_gate_failure;
                    try {
                        if (binding) {
                            // The support hooks of a bound attempt: a same-
                            // interval correction of the converged stage, then
                            // its endpoint support, then the participants'
                            // gate on the presented support.
                            if (auto correction = callbacks.on_stage_correction(history, nr)) {
                                gate_refusal.emplace(RefusalSource::Correction, std::move(*correction));
                            } else {
                                auto answer = callbacks.on_endpoint_support(history, request_level);
                                if (auto* refused = std::get_if<AttemptRefusal>(&answer)) {
                                    gate_refusal.emplace(RefusalSource::Endpoint, std::move(*refused));
                                } else if (auto* plan = std::get_if<EndpointSupportPlan>(&answer)) {
                                    // The endpoint constraints at the request
                                    // interval, the transfer, the distribution
                                    // and the interval; a failure before the
                                    // endpoint support is presented is undone
                                    // at once (the provider undoes a failed
                                    // transfer itself).
                                    try {
                                        FE_THROW_IF(!plan->transfer, InvalidArgumentException,
                                                    "TimeLoop: an endpoint support plan has no transfer");
                                        transient.system().updateConstraints(request_end, request_dt);
                                    } catch (...) {
                                        if (plan->discard) {
                                            plan->discard();
                                        }
                                        throw;
                                    }
                                    auto endpoint = plan->transfer();
                                    try {
                                        if (systems::collectiveAnyTrue(
                                                !transient.system().constraints().empty(),
                                                systems::activeCollectiveCommunicator(transient.system()))) {
                                            distributeTransferredEndpoint(transient.system(), endpoint.history,
                                                                          options_.newton.residual_op, request_level);
                                        }
                                        endpoint.history.setAttemptInterval(request_dt, request_end);
                                    } catch (...) {
                                        if (endpoint.discard) {
                                            endpoint.discard();
                                        }
                                        throw;
                                    }
                                    endpoint_support.emplace(std::move(endpoint));
                                    presented([&] {
                                        noticeInstallation(AttemptSupportRole::Endpoint, request_level, corrections);
                                    });
                                    if (plan->confirm) {
                                        if (auto unconfirmed = plan->confirm()) {
                                            gate_refusal.emplace(RefusalSource::Endpoint, std::move(*unconfirmed));
                                        }
                                    }
                                }
                            }
                            if (!gate_refusal && callbacks.on_step_candidate_ready) {
                                final_candidate_rejection =
                                    presented([&] { return callbacks.on_step_candidate_ready(history, nr); });
                            }
                            if (gate_refusal) {
                                final_candidate_rejection = gate_refusal->second.observed_as.value_or(
                                    gate_refusal->first == RefusalSource::Correction
                                        ? StepRejectReason::ErrorTooLarge
                                        : StepRejectReason::CutTopologyChanged);
                            }
                        } else {
                            final_candidate_rejection =
                                callbacks.on_step_candidate_ready(history, nr);
                        }
                    } catch (...) {
                        local_gate_failure = std::current_exception();
                    }

                    const auto [gate_success_minimum,
                                gate_success_maximum] =
                        candidateStageBooleanMinMax(
                            transient.system(),
                            local_gate_failure == nullptr);
                    if (!gate_success_minimum || !gate_success_maximum) {
                        const auto gate_failure =
                            local_gate_failure
                                ? local_gate_failure
                                : std::make_exception_ptr(
                                      systems::InvalidStateException(
                                          "TimeLoop: final candidate "
                                          "acceptance gate failed on another "
                                          "active FE communicator rank"));
                        restoreAcceptedGeneratedStateAndRethrow(gate_failure);
                    }

                    constexpr int maximum_known_reason =
                        static_cast<int>(
                            StepRejectReason::CutTopologyChanged);
                    const int local_reason =
                        final_candidate_rejection.has_value()
                            ? static_cast<int>(
                                  *final_candidate_rejection)
                            : -1;
                    const bool local_reason_valid =
                        local_reason >= -1 &&
                        local_reason <= maximum_known_reason;
                    const auto [reason_valid_minimum,
                                reason_valid_maximum] =
                        candidateStageBooleanMinMax(
                            transient.system(), local_reason_valid);
                    if (!reason_valid_minimum ||
                        !reason_valid_maximum) {
                        restoreAcceptedGeneratedState();
                        FE_THROW(
                            systems::InvalidStateException,
                            "TimeLoop: final candidate acceptance gate "
                            "returned an invalid rejection reason on an "
                            "active FE communicator rank");
                    }

                    const int local_reason_mask =
                        local_reason >= 0
                            ? (1 << local_reason)
                            : 0;
                    const int global_reason_mask =
                        candidateCallbackBitwiseOr(
                            transient.system(), local_reason_mask);
                    if ((global_reason_mask &
                         (global_reason_mask - 1)) != 0) {
                        restoreAcceptedGeneratedState();
                        FE_THROW(
                            systems::InvalidStateException,
                            "TimeLoop: final candidate acceptance gate "
                            "returned conflicting rejection reasons across "
                            "the active FE communicator");
                    }
                    if (global_reason_mask != 0) {
                        int global_reason = 0;
                        int remaining_mask = global_reason_mask;
                        while ((remaining_mask >>= 1) != 0) {
                            ++global_reason;
                        }
                        final_candidate_rejection =
                            static_cast<StepRejectReason>(
                                global_reason);
                    } else {
                        final_candidate_rejection.reset();
                    }
                    // The ranks that reject also agree on the provider's
                    // refusal, if any, before the loop acts on it.
                    if (binding && final_candidate_rejection) {
                        try {
                            agreeOnRefusal(transient.system(),
                                           gate_refusal ? gate_refusal->first : RefusalSource::Correction,
                                           gate_refusal ? &gate_refusal->second : nullptr);
                        } catch (...) {
                            restoreAcceptedGeneratedStateAndRethrow(std::current_exception());
                        }
                    }
                }

                if (final_candidate_rejection.has_value()) {
                    const auto rejection_reason =
                        *final_candidate_rejection;
                    restoreAcceptedGeneratedState();
                    // A refused endpoint support is observed on the host's
                    // accepted support once the attempt is unbound (below), not
                    // on the bound stage.
                    const bool endpoint_refusal = gate_refusal && gate_refusal->first == RefusalSource::Endpoint;
                    if (!endpoint_refusal && callbacks.on_step_rejected) {
                        callbacks.on_step_rejected(
                            history, rejection_reason, nr);
                    }
                    if (gate_refusal) {
                        const auto& refusal = gate_refusal->second;
                        // The controller sees a refused stage at its solve
                        // step and a refused endpoint at the request step.
                        auto info = make_step_attempt_info(/*nonlinear_converged=*/true);
                        binding->release();
                        if (endpoint_refusal) {
                            const NewtonReport solved = refusal.solved.value_or(nr);
                            {
                                const AttemptClockScope request_clock(history, request_dt, request_end);
                                if (callbacks.on_step_rejected) {
                                    callbacks.on_step_rejected(history, rejection_reason, solved);
                                }
                            }
                            info = refusedAttemptInfo(request_dt, attempt, solved);
                        }
                        const auto outcome =
                            answerRefusal(refusal, rejection_reason, info, request_dt, request_end, attempt);
                        if (outcome == RefusalOutcome::End) {
                            return report;
                        }
                        if (outcome == RefusalOutcome::SameStepRetry) {
                            --attempt;
                        }
                        continue;
                    }
                    if (!adaptive) {
                        if (inadmissible_endpoint) {
                            std::rethrow_exception(inadmissible_endpoint);
                        }
                        FE_THROW(
                            FEException,
                            "TimeLoop: projected candidate rejected by the "
                            "final acceptance gate before commit");
                    }

                    const auto info = make_step_attempt_info(
                        /*nonlinear_converged=*/true);
                    const auto decision =
                        options_.step_controller->onRejected(
                            info, rejection_reason);
                    if (!decision.retry || (inadmissible_endpoint && attempt == max_retries)) {
                        report.success = false;
                        report.steps_taken = step;
                        report.final_time = history.time();
                        const std::string base =
                            decision.message.empty()
                                ? "TimeLoop: projected candidate rejected by "
                                  "the final acceptance gate"
                                : decision.message;
                        if (info.error_norm > 0.0 &&
                            std::isfinite(info.error_norm)) {
                            report.message =
                                base + " (dt=" +
                                std::to_string(info.dt) + ", order=" +
                                std::to_string(info.scheme_order) +
                                ", error_norm=" +
                                std::to_string(info.error_norm) + ")";
                        } else {
                            report.message =
                                base + " (dt=" +
                                std::to_string(info.dt) + ", order=" +
                                std::to_string(info.scheme_order) + ")";
                        }
                        if (inadmissible_endpoint) {
                            report.message += " (" + failedAttemptMessage(inadmissible_endpoint) + ")";
                        }
                        return report;
                    }

                    const double new_dt = decision.next_dt;
                    FE_THROW_IF(
                        !(new_dt > 0.0) || !std::isfinite(new_dt),
                        systems::InvalidStateException,
                        "TimeLoop: step controller returned invalid dt");
                    if (callbacks.on_dt_updated) {
                        callbacks.on_dt_updated(
                            dt, new_dt, step, attempt);
                    }
                    retryAt(decision);
                    continue;
                }

                if (adaptive) {
                    const auto info = make_step_attempt_info(
                        /*nonlinear_converged=*/true);
                    const auto decision =
                        options_.step_controller->onAccepted(info);
                    if (!decision.accept) {
                        restoreAcceptedGeneratedState();
                        if (callbacks.on_step_rejected) {
                            callbacks.on_step_rejected(
                                history,
                                StepRejectReason::ErrorTooLarge,
                                nr);
                        }
                        if (!decision.retry) {
                            report.success = false;
                            report.steps_taken = step;
                            report.final_time = history.time();
                            const std::string base =
                                decision.message.empty()
                                    ? "TimeLoop: step rejected"
                                    : decision.message;
                            if (info.error_norm > 0.0 &&
                                std::isfinite(info.error_norm)) {
                                report.message =
                                    base + " (dt=" +
                                    std::to_string(info.dt) + ", order=" +
                                    std::to_string(info.scheme_order) +
                                    ", error_norm=" +
                                    std::to_string(info.error_norm) + ")";
                            } else {
                                report.message =
                                    base + " (dt=" +
                                    std::to_string(info.dt) + ", order=" +
                                    std::to_string(info.scheme_order) + ")";
                            }
                            return report;
                        }

                        const double new_dt = decision.next_dt;
                        FE_THROW_IF(
                            !(new_dt > 0.0) || !std::isfinite(new_dt),
                            systems::InvalidStateException,
                            "TimeLoop: step controller returned invalid dt");
                        if (callbacks.on_dt_updated) {
                            callbacks.on_dt_updated(
                                dt, new_dt, step, attempt);
                        }
                        retryAt(decision);
                        continue;
                    }

                    if (decision.next_dt > 0.0 &&
                        std::isfinite(decision.next_dt)) {
                        const double old = dt_next;
                        dt_next = decision.next_dt;
                        if (callbacks.on_dt_updated && old != dt_next) {
                            callbacks.on_dt_updated(
                                old, dt_next, step, attempt);
                        }
                    }
                    if (decision.next_order > 0) {
                        order_next = decision.next_order;
                    }
                }

                if (monolithic_aux_stage_alpha_f.has_value()) {
                    // The second-order scheme carries no first-order rate update.
                    const double gamma =
                        ga1_params.has_value() ? ga1_params->gamma : -1.0;
                    transient.system().finalizeMonolithicAuxiliaryStageState(
                        generalizedAlphaStageEndpointMap(*monolithic_aux_stage_alpha_f, gamma, dt),
                        static_cast<Real>(dt),
                        static_cast<Real>(solve_time));
                }
                // A commit-ready callback may itself cross an external
                // publication boundary.  It signals that recovery is no
                // longer safe by refusing candidate discard in the catch
                // below, which retains the candidate rate/workspace state.
                if (candidate_rollback_guard.armed()) {
                    try {
                        if (callbacks.on_step_commit_ready) {
                            presented([&] { callbacks.on_step_commit_ready(history); });
                        }
                        // A presented endpoint support becomes the bound
                        // candidate; its algebra is adopted with it.
                        if (endpoint_support) {
                            history = std::move(endpoint_support->history);
                        }
                        candidate_rollback_guard.release();
                    } catch (...) {
                        const auto commit_failure = std::current_exception();
                        try {
                            candidate_rollback_guard.discard();
                        } catch (...) {
                            // A discard callback that refuses recovery marks an
                            // irreversible or unresolved publication boundary.
                            // Preserve the candidate rate/workspace state rather
                            // than independently rolling it back during unwind.
                            attempt_state.commit();
                            throw;
                        }
                        restoreAcceptedGeneratedStateAndRethrow(commit_failure);
                    }
                }
                // All retry decisions are complete.  From this boundary
                // onward a fatal exception must retain candidate rates rather
                // than rolling them back independently of an accepted or
                // partially accepted system state.
                // Commit-ready field transfer may replace the vector storage.
                // Bind the accepted views after its final reversible update.
                const auto accepted_time_step_state =
                    makeAcceptedTimeStepStateView(history, solve_time);
                attempt_state.commit();
                transient.system().acceptGeometricNonlinearityState(
                    accepted_time_step_state,
                    systems::GeometricNonlinearityUpdatePoint::AcceptedTimeStep);
                transient.system().commitTimeStep();
                history.setAttemptInterval(dt, solve_time);
                history.acceptStep(dt);
                if (temporal_order == 2 && options_.scheme == SchemeKind::VSVO_BDF && history.hasSecondOrderState()) {
                    (void)utils::initializeSecondOrderStateFromDisplacementHistory(
                        history,
                        history.uDot().localSpan(),
                        history.uDDot().localSpan(),
                        /*overwrite_u_dot=*/true,
                        /*overwrite_u_ddot=*/true);
                    const auto& constraints = transient.system().constraints();
                    if (!constraints.empty()) {
                        constraints.distributeHomogeneous(history.uDot());
                        constraints.distributeHomogeneous(history.uDDot());
                    }
                }
                if (binding) {
                    // Adoption, before acceptance is published: the accepted
                    // state is projected on its support's master-bearing
                    // constraints, the host keeps the support (the earlier
                    // accepted history and algebra are destroyed with the
                    // binding), and the support is published.
                    utils::distributeAcceptedMasterBearingState(transient.system(), history);
                    binding->keep(endpoint_support);
                    binding->adopt(endpoint_support);
                }
                if (callbacks.on_step_accepted) {
                    callbacks.on_step_accepted(history);
                }

                utils::distributeAcceptedMasterBearingState(transient.system(), history);
                if (callbacks.on_step_completed) {
                    callbacks.on_step_completed(
                        history,
                        StepResume{.next_dt = dt_next,
                                   .next_order = order_next,
                                   .step_index = history.stepIndex()});
                }
                accepted = true;
                break;
            }

            const auto solve_rejection_reason =
                nr.external_state_discontinuity ? StepRejectReason::CutTopologyChanged
                : nr.linear_solve_failures > 0  ? StepRejectReason::LinearSolveFailed
                                                : StepRejectReason::NonlinearSolveFailed;

            if (!adaptive) {
                restoreAcceptedStateAfterFailedSolve();
                if (nr.external_state_discontinuity &&
                    callbacks.on_step_rejected) {
                    callbacks.on_step_rejected(
                        history, solve_rejection_reason, nr);
                }
                if (threw && caught_exception) {
                    try {
                        std::rethrow_exception(caught_exception);
                    } catch (FEException& e) {
                        e.add_context("TimeLoop: nonlinear solve threw an exception");
                        throw;
                    }
                }
                if (nr.external_state_discontinuity) {
                    FE_THROW(
                        FEException,
                        "TimeLoop: external-state discontinuity requires an adaptive step controller");
                }
                // Name the step and the last Newton state: the status line of
                // an FEException alone does not say what failed.
                std::ostringstream failure;
                failure << std::setprecision(6)
                        << "TimeLoop: nonlinear solve did not converge in step "
                        << history.stepIndex() << " (t=" << history.time()
                        << ", dt=" << dt << ") after " << nr.iterations
                        << " Newton iterations: ||r||=" << nr.residual_norm
                        << ", ||r0||=" << nr.residual_norm0;
                if (!nr.failure_message.empty()) {
                    failure << "; " << nr.failure_message;
                }
                throw FEException(failure.str(), __FILE__, __LINE__,
                                  __func__, FEStatus::ConvergenceError);
            }

            restoreAcceptedStateAfterFailedSolve();
            if (callbacks.on_step_rejected) {
                callbacks.on_step_rejected(
                    history, solve_rejection_reason, nr);
            }

            const auto info = make_step_attempt_info(/*nonlinear_converged=*/false);

            const auto decision = options_.step_controller->onRejected(
                info, solve_rejection_reason);
            if (!decision.retry) {
                report.success = false;
                report.steps_taken = step;
                report.final_time = history.time();
                report.message = decision.message.empty() ? "TimeLoop: step rejected" : decision.message;
                // Adaptive retry policy must not erase the exception that made
                // the nonlinear attempt fail.  Without this, an assembly or
                // backend exception is reduced to the generic "nonlinear solve
                // failed" message after the final retry, which makes a
                // production failure impossible to diagnose from its log.
                if (threw && caught_exception) {
                    try {
                        std::rethrow_exception(caught_exception);
                    } catch (const std::exception& error) {
                        report.message += " (exception: ";
                        report.message += error.what();
                        report.message += ")";
                    } catch (...) {
                        report.message += " (exception: non-standard exception)";
                    }
                }
                return report;
            }

            const double new_dt = decision.next_dt;
            FE_THROW_IF(!(new_dt > 0.0) || !std::isfinite(new_dt), systems::InvalidStateException,
                        "TimeLoop: step controller returned invalid dt");
            if (callbacks.on_dt_updated) {
                callbacks.on_dt_updated(dt, new_dt, step, attempt);
            }
            retryAt(decision);
        }

        if (!accepted) {
            report.success = false;
            report.steps_taken = step;
            report.final_time = history.time();
            report.message = "TimeLoop: step failed after retries";
            return report;
        }
    }

    // If the loop exits because step == max_steps, the final accepted step may
    // have advanced time to t_end. The accepted time is a running sum
    // (TimeHistory::acceptStep adds dt), and each addition rounds by at most
    // eps/2 * |t|, so after N steps the sum can lie up to about
    // N * eps/2 * nominal_time_span from t_end (for example 6.6e-12 short
    // after 15,800 fixed steps to t_end = 24.49, while time_tol is 5.4e-12).
    // Accept twice that worst-case bound here, but less than half a step (so
    // a missing step is never taken for round-off). Only this check uses it:
    // runs that end inside the loop, or pass time_tol, are unchanged.
    const double t = history.time();
    const double last_dt =
        history.dtPrev() > 0.0 ? history.dtPrev() : std::abs(options_.dt);
    const double accumulated_time_tol = std::max(
        time_tol,
        std::min(static_cast<double>(options_.max_steps) *
                     std::numeric_limits<double>::epsilon() *
                     options_.nominalTimeSpan(),
                 0.5 * last_dt));
    if (t + accumulated_time_tol >= t_end) {
        report.success = true;
        report.steps_taken = options_.max_steps;
        report.final_time = t_end;
        history.setTime(t_end);
        return report;
    }

    report.success = false;
    report.steps_taken = options_.max_steps;
    report.final_time = t;
    {
        std::ostringstream oss;
        oss << std::setprecision(17)
            << "TimeLoop: max_steps exceeded (steps=" << options_.max_steps
            << " final_time=" << t << " t_end=" << t_end
            << " shortfall=" << (t_end - t)
            << " tolerance=" << accumulated_time_tol << ")";
        report.message = oss.str();
    }
    return report;
}

} // namespace timestepping
} // namespace FE
} // namespace svmp
