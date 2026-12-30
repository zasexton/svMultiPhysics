#ifndef SVMP_FE_CONSTRAINTS_SYSTEMCONSTRAINT_H
#define SVMP_FE_CONSTRAINTS_SYSTEMCONSTRAINT_H

/**
 * @file SystemConstraint.h
 * @brief Constraints that require mesh + DOF access for lowering
 *
 * Some constraints (e.g., strong Dirichlet specified by boundary marker) need
 * access to mesh topology and the finalized DOF maps to determine which DOFs
 * are constrained.
 *
 * This interface allows those constraints to be declared during the definition
 * phase and lowered/applied during `FESystem::setup()`.
 */

#include "Constraints/AffineConstraints.h"
#include "Constraints/ConstraintDependency.h"
#include "Systems/SetupStoragePlan.h"

#include <optional>
#include <string>

namespace svmp {
namespace FE {

namespace systems { class FESystem; }

namespace constraints {

class ISystemConstraint {
public:
    virtual ~ISystemConstraint() = default;

    /**
     * @brief Apply this constraint into the system's AffineConstraints
     *
     * Called during `FESystem::setup()` after field DOFs are distributed/finalized
     * and before constraints are closed/synchronized.
     */
    virtual void apply(const systems::FESystem& system, AffineConstraints& constraints) = 0;

    /**
     * @brief Update inhomogeneities for a new time (for time-dependent constraints)
     *
     * Called by `FESystem::updateConstraints(...)` after `setup()` has completed.
     */
    virtual bool updateValues(const systems::FESystem& system,
                              AffineConstraints& constraints,
                              double time,
                              double dt) = 0;

    [[nodiscard]] virtual bool isTimeDependent() const noexcept = 0;

    /**
     * @brief Revision domains that can invalidate this setup-time constraint.
     *
     * Mesh-aware system constraints default to depending structurally on
     * boundary topology/labels/ownership/numbering and FE DOF layout because
     * setup-time lowering maps mesh entities to algebraic DOFs. Subclasses
     * with geometry-dependent values should add value.geometry dependencies.
     */
    [[nodiscard]] virtual ConstraintDependencyDeclaration dependencyDeclaration() const
    {
        ConstraintDependencyDeclaration out;
        out.structural = ConstraintDependencyMask::meshBoundaryTopology();
        merge_into(out.structural, ConstraintDependencyMask::feDofLayout());
        if (isTimeDependent()) {
            out.value.time = true;
        }
        return out;
    }

    /**
     * @brief Storage required to lower this setup-time constraint.
     *
     * Implementations must state their requirements explicitly so FE setup can
     * avoid conservative topology/global-lookup allocation while still failing
     * deterministically when a constraint needs unavailable metadata.
     */
    [[nodiscard]] virtual systems::SetupStorageRequirements storageRequirements() const noexcept = 0;

    /**
     * @brief Parameters of this constraint for the ordered constraint manifest
     *
     * One line of space-separated key=value pairs naming what the constraint
     * acts on (field, marker, side, values), used by
     * FESystem::constraintManifestLines() to compare the registered
     * constraint set before and after a refactoring.  It must depend only on
     * definition-time data (no mesh, DOF or rank state).  The default is
     * empty: the manifest then shows the type alone.
     */
    [[nodiscard]] virtual std::string manifestDescription() const { return {}; }

    // ---- Keeping the closed constraint state of an unchanged rebuild ----
    //
    // FESystem::rebuildConstraintState() keeps its closed constraint state,
    // and applies nothing, when on every rank every constraint states a key
    // equal to the one of the last full rebuild, the system's layout and mesh
    // revision words are unchanged, and the constraint object is unmodified
    // since.  A constraint that states no key is applied in every rebuild.

    /**
     * @brief Rank-local key of every input that can change this constraint's
     *        lines, values or printed records
     *
     * Covers what apply(), and updateValues() at the system's constraint time,
     * read, except the lines registered before this constraint and the
     * system's FE layout and mesh revision words.  Every process setting the
     * apply reads (an environment value; the logger level of a record that
     * onLinesKept() prints from storage) is part of the key, or the result is
     * no key.  A key reads the definition and the system's current state,
     * never the constraint object's lines and nothing an apply writes, so it
     * has the same value anywhere in a rebuild.  Runs no collective; a throw
     * counts as no key.  The constraint may keep what it computed for the
     * apply() or onLinesKept() of the same rebuild; releaseInputKey() drops it.
     */
    [[nodiscard]] virtual std::optional<ConstraintInputKey> inputKey(const systems::FESystem& system)
    {
        (void)system;
        return std::nullopt;
    }

    /**
     * @brief Drop what inputKey() kept
     *
     * Called on every system constraint when a rebuild that computed keys ends,
     * on success and on failure, so nothing reaches an apply outside the
     * rebuild that computed it.  Runs no collective.
     */
    virtual void releaseInputKey() noexcept {}

    /**
     * @brief Whether this class can state a key at all
     *
     * A property of the class: a constant that reads no option, environment,
     * logger or runtime state (each such case is an inputKey() that returns no
     * key).  When some constraint returns false, the system computes no key
     * and rebuilds in full on every rank.
     */
    [[nodiscard]] virtual bool statesInputKey() const noexcept { return false; }

    /**
     * @brief Refresh, in a kept rebuild, what this constraint keeps beside its
     *        lines
     *
     * Called in registration order on every constraint of a kept rebuild, in
     * place of apply(), with the kept closed constraint set.  It refreshes the
     * state the constraint holds beside its lines (reports, records,
     * publication ordinals) and prints the records apply() would print.  It
     * may run collectives, in the same order on every rank.
     */
    virtual void onLinesKept(const systems::FESystem& system, const AffineConstraints& closed)
    {
        (void)system;
        (void)closed;
    }
};

} // namespace constraints
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_CONSTRAINTS_SYSTEMCONSTRAINT_H
