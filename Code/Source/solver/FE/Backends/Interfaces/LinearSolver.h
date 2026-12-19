/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_BACKENDS_LINEAR_SOLVER_H
#define SVMP_FE_BACKENDS_LINEAR_SOLVER_H

#include "Backends/Interfaces/BackendKind.h"
#include "Backends/Interfaces/GenericMatrix.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Backends/Utils/BackendOptions.h"
#include "Core/Types.h"

#include <span>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace backends {

/// Represents a symmetric rank-1 perturbation: J += sigma * v * v^T
/// where v is stored as a sparse vector of (global_dof_index, value) pairs.
///
/// In MPI, `v` is expected to be ownership-partitioned: each global DOF
/// appears on exactly one rank, typically the owner. Solver-side consumers
/// perform their own overlap exchange / collective reductions and must not
/// receive a globally replicated sparse vector.
struct RankOneUpdate {
    Real sigma{0.0};
    std::vector<std::pair<GlobalIndex, Real>> v;
    /// Per-node component indices that participate in this rank-1 update.
    /// Empty means all components (backward compat). When set, the backend
    /// uses these instead of inferring from block layout or dof count.
    std::vector<int> active_components{};
    /// True when this rank-1 update comes from a legacy coupled boundary
    /// formulation that should be translated to a native FSILS face.
    /// Generic algebraic rank-1 updates should leave this false.
    bool prefer_native_face{false};
};

/// Represents a reduced field update: J += sigma * u * v^T
/// where the left and right factors are sparse vectors of
/// (global_dof_index, value) pairs.
///
/// In MPI, both factors are expected to be ownership-partitioned: each global
/// DOF appears on exactly one rank, typically the owner. Solver-side consumers
/// may expand these into overlap-local support if their native operator layout
/// requires ghost copies.
struct ReducedFieldUpdate {
    Real sigma{0.0};
    std::vector<std::pair<GlobalIndex, Real>> left;
    std::vector<std::pair<GlobalIndex, Real>> right;
    /// Per-node component indices that participate in this reduced update.
    /// Empty means all components (backward compat). When set, the backend
    /// uses these instead of inferring from block layout or dof count.
    std::vector<int> active_components{};
    /// Internal grouping id for coupled bordered condensation. `-1` means the
    /// update is standalone and should be treated independently.
    int grouped_coupling_id{-1};
};

/// Exact grouped bordered coupling data for condensed monolithic auxiliary
/// states. This keeps the grouped auxiliary matrix `D` separate from the field
/// factors `B`/`C`, instead of flattening everything to independent
/// `D^{-1}C`-based updates up front.
struct GroupedBorderedFieldCoupling {
    struct Mode {
        std::vector<std::pair<GlobalIndex, Real>> left;   ///< Column of B
        std::vector<std::pair<GlobalIndex, Real>> right;  ///< Row of C
        std::vector<int> active_components{};
    };

    int grouped_coupling_id{-1};
    std::vector<Real> aux_matrix;  ///< Dense D block (n_aux x n_aux), row-major
    std::vector<Mode> modes;       ///< One mode per auxiliary unknown
};

class LinearSolver {
public:
    virtual ~LinearSolver() = default;

    [[nodiscard]] virtual BackendKind backendKind() const noexcept = 0;

    virtual void setOptions(const SolverOptions& options) = 0;
    [[nodiscard]] virtual const SolverOptions& getOptions() const noexcept = 0;

    [[nodiscard]] virtual SolverReport solve(const GenericMatrix& A,
                                             GenericVector& x,
                                             const GenericVector& b) = 0;

    /// Provide rank-1 updates (J += sigma * v * v^T) for preconditioner correction.
    /// Backends that support native handling (e.g. FSILS face mechanism) will use these
    /// for both the matrix-free mat-vec and the preconditioner correction.
    virtual void setRankOneUpdates(std::span<const RankOneUpdate> /*updates*/) {}

    /// Provide reduced field updates (J += sigma * u * v^T) for preconditioner
    /// correction and matrix-free operator application.
    ///
    /// Backends that do not support native handling should ignore these and
    /// let the caller assemble the updates explicitly into the matrix.
    virtual void setReducedFieldUpdates(std::span<const ReducedFieldUpdate> /*updates*/) {}

    /// Provide an "effective" time step size for the current nonlinear stage (the stage's
    /// effective step, as the time integrator defines it). Backends may use this to scale
    /// equation rows internally for improved conditioning and to match legacy solver
    /// conventions for coupled boundary-condition linearization.
    ///
    /// Default is a no-op.
    virtual void setEffectiveTimeStep(double /*dt_eff*/) {}

    /// Provide the set of Dirichlet-constrained DOFs for the current solve.
    ///
    /// Some backends (notably FSILS) use this information to apply the same
    /// boundary-condition handling as the legacy solver (e.g., via FSILS faces)
    /// to improve robustness of specialized solvers like BlockSchur.
    ///
    /// DOF indices are in the FE system's global numbering.
    ///
    /// Default is a no-op.
    virtual void setDirichletDofs(std::span<const GlobalIndex> /*dofs*/) {}

    /// Provide grouped bordered field couplings for exact Schur-side coarse /
    /// Woodbury treatment of condensed monolithic auxiliary states.
    ///
    /// Default is a no-op.
    virtual void setGroupedBorderedFieldCouplings(
        std::span<const GroupedBorderedFieldCoupling> /*groups*/) {}

    /// Returns true if this backend handles rank-1 updates natively (mat-vec + preconditioner).
    [[nodiscard]] virtual bool supportsNativeRankOneUpdates() const noexcept { return false; }

    /// Returns true if this backend handles reduced field updates natively
    /// (mat-vec + preconditioner) without requiring explicit sparse assembly.
    [[nodiscard]] virtual bool supportsNativeReducedFieldUpdates() const noexcept { return false; }

    /// Returns true if this backend can handle nullspace basis vectors natively.
    ///
    /// Currently the GaugeRegistry resolver always chooses algebraic enforcement
    /// (pinning/mean-zero) and does not assign EnforcementPolicy::SolverNullspace.
    /// This API exists for future explicit opt-in to solver-side nullspace handling
    /// (e.g., for problems where algebraic enforcement is undesirable).
    [[nodiscard]] virtual bool supportsNullspace() const noexcept { return false; }

    /// Provide an orthonormal nullspace basis for the operator.
    ///
    /// Each inner span is one mode vector of length n_dofs.  The solver should
    /// project the residual and/or solution to remove components in the nullspace
    /// after each Krylov iteration or at convergence.
    ///
    /// Currently dormant: the resolver always uses algebraic enforcement, so
    /// buildNullspaceBasis() returns empty and the Newton bridge passes an empty
    /// span.  Backends that implement this (FSILS, PETSc) are ready for future
    /// SolverNullspace opt-in paths.
    ///
    /// The spans are valid only for the duration of the next solve() call.
    virtual void setNullspaceBasis(std::span<const std::vector<double>> /*basis*/) {}
};

} // namespace backends
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_BACKENDS_LINEAR_SOLVER_H
