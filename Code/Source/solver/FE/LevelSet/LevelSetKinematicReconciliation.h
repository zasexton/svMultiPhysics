#pragma once

/**
 * @file
 * @ingroup fe_level_set
 * @brief Accepted-step reconciliation of a transported P1 level set with the
 *        kinematic interface flux of its own transport velocity.
 */

#include "Assembly/Assembler.h"
#include "Core/Types.h"
#include "Dofs/DofHandler.h"
#include "LevelSet/LevelSetOptions.h"

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace svmp::FE::level_set {

/// Damping of a fixed-point update that no longer contracts.
enum class LevelSetKinematicDamping {
    NotTried,  ///< the update contracted, or the iteration was too early to judge
    Applied,   ///< the half step kept every cell's transported cut class
    Refused,   ///< the half step would have changed a cell's cut class
};

/**
 * @brief One fixed-point iteration of a reconciliation that failed.
 *
 * A row describes the iterate that the iteration produced, with the
 * acceptance test of the returned endpoint (balance, unplaced volume,
 * connected-interface budgets) evaluated as if the iteration had stopped
 * there.  The volume tolerance is the sum of its three terms
 * (remainder_term + correction_term + roundoff_term).  All values are
 * communicator-global and identical on every rank.
 */
struct LevelSetKinematicIterationRecord {
    // 1-based index of the integration within the solve (the first attempt,
    // then each retry in the order the solve makes them) and how it runs.
    int attempt{0};
    bool field_roundoff_stop{false};  // may stop at the field's coefficient roundoff
    bool connected_patch{false};      // searches the connected cut-cell patch for a shared node
    bool shared_traces{false};        // varies the shared interior traces
    bool ring_refill{false};          // refills a partly saturated ring
    int iteration{0};                 // 1-based
    bool balance_pending{false};      // the nodal test had passed earlier; iterating on for the balance
    // Largest nodal change of the iteration, and of those above the node's
    // own roundoff 64 eps |phi_t,i - c|: its DOF, that roundoff and its weight
    // gbar_i; the number of nodes that changed above their roundoff.
    Real largest_change{0};
    Real largest_change_above_roundoff{0};
    std::size_t largest_change_dof{0};
    Real largest_change_roundoff{0};
    Real largest_change_weight{0};
    std::size_t changing_dofs{0};
    // The nodal test passes when largest_change_above_roundoff <= nodal_tolerance,
    // the relative solver tolerance times largest_correction = max_i |delta_i|.
    Real nodal_tolerance{0};
    Real largest_correction{0};
    LevelSetKinematicDamping damping{LevelSetKinematicDamping::NotTried};
    // sum_i gbar_i |delta_i| and the volume that no node could take.
    Real correction_volume{0};
    Real unplaced_volume{0};
    // sum_i gbar_i 64 eps |phi_t,i - c|: the nodal roundoff carried through
    // the interface weights.
    Real nodal_roundoff_volume{0};
    // V - V_prev - dt (F_prev + F) / 2 of the iterate, and the three terms of
    // its volume tolerance: |temporal remainder|, the relative solver
    // tolerance times correction_volume, and 128 eps times the volume scale.
    Real volume_defect{0};
    Real remainder_term{0};
    Real correction_term{0};
    Real roundoff_term{0};
    Real largest_component_defect{0};
    // Owned cells (summed) whose cut class differs from the transported one.
    std::size_t changed_cut_class_cells{0};
    bool balance_holds{false};
};

/**
 * @brief Outcome of one kinematic reconciliation.
 *
 * Volumes are the sharp P1 cut measures of {phi < isovalue}.  All values are
 * communicator-global and identical on every rank.
 */
struct LevelSetKinematicReconciliationResult {
    // A correction whose sharp volume attains the kinematic target: a
    // converged one, or the first endpoint at or past the iteration limit
    // that met the acceptance test (converged false, diagnostic "reconciled
    // on balance at the iteration limit").  On failure the caller's endpoint
    // vector is unchanged.
    bool success{false};
    // True when at least one coefficient changed.
    bool applied{false};
    bool converged{false};
    int iterations{0};
    std::size_t previous_interface_cells{0u};
    std::size_t current_interface_cells{0u};
    std::size_t corrected_dofs{0u};
    // Nodes whose correction would have changed their sign class (negative,
    // within tolerance of zero, positive) or moved them more than halfway
    // toward the isovalue.  They move halfway; the rest of their share of the
    // volume change goes to the other nodes of their cells (redistributed)
    // or, if its connected cut-cell patch cannot take it, remains unplaced.
    std::size_t sign_preserving_redistributed_dofs{0u};
    std::size_t sign_preserving_skipped_dofs{0u};
    // Nodes left at their transported value because the correction would
    // have changed the class of an adjacent cut: its fragment collapsed
    // (measure at most the tolerance), nearly tangent (at most its square
    // root) or regular, with the measure taken on the cell's reference
    // element as the generated-interface builder takes it, or a side's
    // volume rule pruned for a volume fraction below
    // CutIntegrationContext::minGeneratedCutVolumeFraction().  The volume
    // they would have moved goes to the eligible nodes of their cells like
    // the limited part of a share (counted as redistributed or skipped),
    // except where that would change the class of a cell.
    std::size_t degeneracy_frozen_dofs{0u};
    // The frozen DOFs themselves (ascending field DOF numbers, identical on
    // every rank).
    std::vector<std::size_t> degeneracy_frozen_dof_indices{};
    // Vertices of impermeable boundary facets cut by the transported level
    // set, which follow the wall characteristic; those whose characteristic
    // left the sampled impermeable wall (they keep their transported value);
    // and those whose wall value was limited like any other node.
    // Wall-trace nodes of a connected interface whose volume budget cannot
    // be met otherwise take part in the interior correction instead.
    std::size_t wall_trace_dofs{0u};
    std::size_t wall_trace_unresolved_dofs{0u};
    std::size_t wall_trace_limited_dofs{0u};
    std::size_t wall_trace_released_dofs{0u};
    Real previous_negative_volume{0.0};
    Real transported_negative_volume{0.0};
    Real reconciled_negative_volume{0.0};
    // int_Gamma w . n ds at the previous and at the reconciled endpoint.
    Real previous_interface_flux{0.0};
    Real current_interface_flux{0.0};
    // dt (previous_interface_flux + current_interface_flux) / 2.
    Real kinematic_volume_change{0.0};
    // Each endpoint volume change minus the trapezoidal flux on its own geometry.
    Real transported_volume_error{0.0};
    Real reconciled_volume_error{0.0};
    Real max_abs_correction{0.0};
    std::string diagnostic{};
    // Sharp-volume acceptance includes roundoff, the scaled solve tolerance,
    // and the trapezoidal time error of a pointwise kinematically exact trace.
    Real volume_tolerance{};
    Real transported_interface_flux{};
    bool volume_balance_satisfied{false};
    // A finite candidate exhausted the nonlinear correction or could not
    // attain the physical budget subject to the transported cut topology.
    bool retryable_failure{false};
    // Components handed to a surviving interface (LevelSetComponentHandoffOptions)
    // and the signed negative-side volume their recipients took, summed.
    std::size_t handed_off_components{0u};
    Real handed_off_volume{0.0};
    Real handed_off_absolute_volume{0.0};
    // Removable coefficients reflected across the isovalue before reconciling.
    std::size_t removed_feature_dofs{0u};
    // Global ids of the cells of the handed-off components (sorted, identical
    // on every rank).
    std::vector<GlobalIndex> handed_off_cells{};
    // Transported nodes put back on their side before reconciling because
    // their whole patch lay in one phase (set by the accepted-step
    // maintenance when its sign-definite patch bounds apply).
    std::size_t spurious_crossings_removed{0u};
};

/*
 * Optional volume handoff of compact components whose interface vanished or
 * appeared during the step (LevelSetComponentHandoffOptions, off by default).
 *
 * A component has vanished when it had a cut cell before the step and none
 * at the transported endpoint on any rank, and its cells all lie on one side
 * there; it is new when it had no cut cell before the step and its cells all
 * lay on one side then.  It qualifies when the region that disappeared (its
 * previous measure) or appeared (its transported measure) is compact
 * relative to h_C = min |K|^(1/d) over its cells: measure at most
 * maximum_measure_factor * h_C^d and diameter (over its vertices and cut
 * points) at most maximum_diameter_factor * h_C, no node of it was swept by a
 * cell outside every component, and another component has a transported
 * interface point within maximum_recipient_distance_factor * h_C.  The
 * nearest such component (the one with the smallest global cell id on a
 * tie) then takes T = K_d - dV_d, the donor's trapezoidal flux volume minus
 * its actual volume change, in addition to its own budget, so the transfers
 * sum to zero.  The donor's nodes keep their values.  A new component's
 * trapezoidal budget has no previous flux, so it cannot follow a region that
 * appeared within the step; its recipient takes the difference.  A recipient
 * that cannot place T, and a component that does not qualify, fail as
 * without the handoff.
 */

/// Physical endpoint of a candidate representation, measured with its actual
/// transport velocity. Measuring never performs a level-set correction.
struct LevelSetKinematicEndpoint {
    bool success{false};
    Real negative_volume{};
    Real interface_flux{};
    std::string diagnostic;
};

/**
 * @brief Local slope psi'(phi) of a change of representation before -> after
 *        that keeps the interface, at every level-set DOF.
 *
 * The cell-measure-weighted mean, over the affine simplices around the DOF
 * that the change touched, of |grad after| / |grad before|; 1 where no such
 * cell has a nonzero gradient.  A plane rescaled by s has slope s
 * everywhere, a redistanced field 1 / |grad before| near its interface.
 * Collective on the level-set DOF communicator; identical on every rank and
 * for every partition (the cells' parts are summed per DOF in global cell
 * order).
 */
[[nodiscard]] std::vector<Real> levelSetRepresentationSlope(
    const assembly::IMeshAccess& mesh,
    const dofs::DofHandler& level_set_dofs,
    std::span<const Real> before,
    std::span<const Real> after);

[[nodiscard]] LevelSetKinematicEndpoint measureLevelSetKinematicEndpoint(
    const assembly::IMeshAccess& mesh,
    const dofs::DofHandler& level_set_dofs,
    const dofs::DofHandler& velocity_dofs,
    const spaces::FunctionSpace& velocity_space,
    Real isovalue,
    Real tolerance,
    std::span<const Real> level_set,
    std::span<const Real> velocity);

/**
 * @brief Reconcile a transported P1 level set with the kinematic interface
 *        flux of its transport velocity.
 *
 * For a P1 level set phi on simplices the negative-side measure
 * V(phi) = |{phi <= c}| has the exact nodal derivative dV/dphi_i = -g_i
 * on a regular cut, with the same sign-class band for the volume and interface.
 *     g_i(phi) = int_{Gamma(phi)} N_i / |grad phi| ds,
 * and the kinematic interface flux of a velocity w splits into nodal parts
 *     F(phi, w) = int_{Gamma(phi)} w . n ds = sum_i f_i,
 *     f_i(phi, w) = int_{Gamma(phi)} N_i (w . grad phi) / |grad phi| ds.
 * A Galerkin transport step phi_p -> phi_t satisfies the kinematic condition
 * phi_t + w . grad phi = 0 only in the L2(Omega) sense, so the change of V
 * differs from the trapezoidal interface flux dt (F_p + F_t) / 2.  The
 * difference concentrates where the transport velocity varies on the mesh
 * scale, for example at a moving contact line.
 *
 * With the transported rate d = (phi_t - phi_p) / dt held fixed, form the
 * lumped interface residual r_i = ((M_p + M(phi)) d + f_p + f(phi,w_t))_i / 2,
 * M_ij = int_Gamma N_i N_j / |grad phi|, and gbar_i = (g_p + g(phi))_i / 2.
 * On each simplex K let E_K = V_K(phi) - V_K(phi_p) + gbar_K . (phi-phi_p).
 * Its exact swept-volume defect E_K is distributed among the same interface
 * test nodes with weights gbar_K,i / sum_j gbar_K,j. The local update is
 * gbar_i (phi_i - phi_t,i) = -dt r_i + sum_K E_K gbar_K,i / sum_j gbar_K,j.
 * Summing these equations gives the physical trapezoidal normal flux for
 * the exact sharp-volume change, including flow through an open domain.
 * On an uncorrected cell whose trace already satisfies d + w.grad(phi) = 0
 * pointwise, use the unmodified kinematics and retain its temporal quadrature
 * remainder in the attainable volume tolerance. This preserves an exactly
 * transported plane.
 * No node changes its sign class or moves toward the isovalue by more than
 * half of its transported distance. The limited part of a nodal share is
 * moved to the other nodes of its cells using their lumped weights. Nodes of
 * a cell whose cut would change its class (the fragment degeneracy of the
 * generated-interface builder, measured on the reference element, or the
 * pruning of a side's volume rule by the geometry snapshot) keep their
 * transported value; the volume they would have moved goes to the eligible
 * nodes of their cells in the same way, except into a cell whose class that
 * would change. If those nodes are blocked, the unused share follows successive
 * connected cut-cell rings to available trace nodes. When a rejected search
 * leaves a partly saturated ring, a retry apportions its bounded remainder
 * among the nodes in that ring that accepted the full increment. Pinned
 * interface vertices retain their coefficients and contribute their complete
 * flux in this allocation.
 * Interface components are connected through the cut edges of their cells and
 * through the nodes the interface swept over. At a node shared by components,
 * each component first redistributes its part to its own trace nodes. If the
 * transported field still fails a component budget, a bounded retry may vary
 * shared interior vertices outside the zero band and donor components. It
 * charges each incident component for its part of the accepted motion and
 * verifies every component's sharp-volume budget on the returned geometry.
 * Volume that no node can take is summed over its connected interface.
 * The cut topology of the accepted state is preserved.
 *
 * On a boundary facet where w . n vanishes at both time levels the trace of
 * phi is transported by the tangential velocity alone, so a root on that wall
 * moves along the wall characteristic (s' = w_parallel on a 2D wall), whatever
 * the interior interface does.  Every vertex of such a facet cut by the
 * transported level set takes the previous level set at the foot of its
 * backward wall characteristic over the step (step-mean tangential velocity,
 * sampled at the Lagrange points of the velocity order), scaled by one positive
 * factor per connected wall trace (the ratio of the transported to the
 * characteristic slopes across its roots), which leaves every root in place.  These vertices keep that value; the rest of their
 * share goes to the other trace nodes.  A vertex whose characteristic leaves
 * the sampled impermeable wall keeps its transported value.  The volume budget
 * takes precedence: if a connected interface cannot meet it with its wall
 * traces held, its wall-trace nodes join the interior correction.
 *
 * Supported cells are affine Triangle3 (2D) and Tetra4 (3D) with one scalar
 * level-set DOF per vertex and no other level-set DOFs. Corner-only linear
 * velocities can be used without a space. Pass the velocity FE space for a
 * higher-order field so its full trace and quadrature degree can be used.
 * Coefficient spans are complete
 * (replicated) field slices indexed by the field DOF numbering.  On a
 * distributed mesh only owned cells contribute and the nodal sums are reduced
 * on the level-set DOF communicator.
 *
 * @param isovalue    level-set value of the interface
 * @param tolerance   sign-class tolerance (values within it count as zero)
 * @param dt          accepted time-step size
 * @param velocity_space space associated with the supplied velocity DOFs
 * @param handoff     optional handoff of vanished compact components
 * @param removable_dofs with an enabled handoff, coefficients of features to
 *                    remove (identical on every rank): they are reflected
 *                    across the isovalue first, and the result is kept only
 *                    if it reconciles with at least one component handed off;
 *                    otherwise the transported candidate is reconciled as is
 */
// Partition independence.  Every nodal sum is formed from each owned cell's
// own part and added per node in increasing global cell ID, scalar sums are
// exact (ExactAccumulator), over ranks and over replicated values alike, and
// components, nodes, splits and boundary facets are taken in orders keyed by
// global cell IDs.  So the reconciled field and the reported interface sums
// do not depend on the partition or its DOF numbering.  The sharp volumes
// come from computeLevelSetCutCellVolume, summed as that service sums them:
// the reported volumes, and an acceptance test decided within their
// round-off, can still depend on the partition.  The mesh provides global
// cell IDs (IMeshAccess::getCellGlobalId).
//
// Stopping and acceptance.  The fixed point stops when the largest nodal
// change above the node's roundoff is at most the relative solver tolerance
// times the largest correction, and is accepted when the returned endpoint
// meets its volume budget (the acceptance test: sharp volume change against
// the trapezoidal flux within the attainable volume tolerance, nothing
// unplaced, every connected interface within its own budget).  A node of
// nearly vanishing interface weight, whose coefficient the volume barely
// determines, can keep the nodal test from being met after the volume has
// settled.  So an iteration that reaches its limit accepts the first
// endpoint, from the limit on and for a bounded number of further
// iterations, that meets the acceptance test with the tolerance's correction
// term taken from the smallest correction volume of the solve (an iterate
// cannot widen its own tolerance); it reports it as not converged.  An
// iteration that finds none fails.
//
// failed_iterations: when given, a reconciliation that fails repeats its
// solve (collectively, with the same inputs, so with the same outcome) and
// stores one row per fixed-point iteration of every attempt of that solve
// there; a reconciliation that succeeds leaves it empty.  The result is the
// same with or without it.
[[nodiscard]] LevelSetKinematicReconciliationResult
reconcileLevelSetWithKinematicFlux(
    const assembly::IMeshAccess& mesh,
    const dofs::DofHandler& level_set_dofs,
    const dofs::DofHandler& velocity_dofs,
    Real isovalue,
    Real tolerance,
    Real dt,
    std::span<const Real> previous_level_set,
    std::span<const Real> transported_level_set,
    std::span<const Real> previous_velocity,
    std::span<const Real> transported_velocity,
    std::vector<Real>& reconciled_level_set,
    const spaces::FunctionSpace* velocity_space = nullptr,
    const LevelSetComponentHandoffOptions* handoff = nullptr,
    std::span<const std::size_t> removable_dofs = {},
    std::vector<LevelSetKinematicIterationRecord>* failed_iterations = nullptr);

} // namespace svmp::FE::level_set
