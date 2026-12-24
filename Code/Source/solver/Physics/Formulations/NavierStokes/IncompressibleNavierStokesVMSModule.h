#ifndef SVMP_PHYSICS_FORMULATIONS_NAVIERSTOKES_INCOMPRESSIBLE_NAVIER_STOKES_VMS_MODULE_H
#define SVMP_PHYSICS_FORMULATIONS_NAVIERSTOKES_INCOMPRESSIBLE_NAVIER_STOKES_VMS_MODULE_H

/**
 * @file IncompressibleNavierStokesVMSModule.h
 * @brief Unsteady incompressible Navier–Stokes formulation using FE/Forms (residual-based VMS + backflow stabilization)
 *
 * This module installs a coupled velocity/pressure system:
 *   ρ (∂u/∂t + (u·∇)u - f) + ∇p - ∇·(2 μ(γ) ε(u)) = 0      in Ω
 *   ∇·u = 0                                                in Ω
 *
 * with residual-based VMS static subscales:
 *   u' = -τ_M R_m,
 *   p' = -τ_C (∇·u),
 *
 * assembled in a subscale-consistent way that yields SUPG/PSPG/LSIC-like
 * contributions without separate "add-on" terms.
 *
 * where R_m is the strong momentum residual:
 *   R_m = ρ (∂u/∂t + (u·∇)u - f) + ∇p - ∇·(2 μ(γ) ε(u)).
 *
 * Optional outflow pressure + backflow stabilization on boundary marker Γ:
 * - traction:    σn = -p_out n     -> adds +∫ p_out (n·v) ds(Γ)
 * - backflow:    +∫ β ρ max(0,-u·n) (u·v) ds(Γ)
 *
 * The header declares every option type of the formulation: the
 * Navier–Stokes options, the free-surface boundary options and the two-fluid
 * options (D50), with the bulk-integrand types and the public names.
 *
 * Notes:
 * - This formulation is written entirely in FE/Forms expressions and lowered
 *   to FE/Systems kernels via `installCoupledResidual(...)`.
 * - Time dependence is expressed symbolically using `dt(u)`; the application
 *   must assemble through a transient time-integration context (see
 *   `FE::systems::TransientSystem` or set `SystemStateView::time_integration`).
 */

#include "Physics/Core/PhysicsJITPolicy.h"
#include "Physics/Core/PhysicsModule.h"

#include "FE/Analysis/ConstraintRangeCertificate.h"
#include "FE/Constraints/SmallCutAggregationConstraint.h"
#include "FE/Core/EnvironmentNames.h"
#include "FE/Core/LogRecord.h"
#include "FE/Core/OptionSchema.h"
#include "FE/Forms/BoundaryConditions.h"
#include "FE/Forms/ConstitutiveModel.h"
#include "FE/Forms/DynamicSubscale.h"
#include "FE/Forms/FormExpr.h"
#include "FE/Interfaces/ContactLineGeometryCertificate.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "FE/LevelSet/ConservativePhaseRecordSchema.h"
#include "FE/LevelSet/LevelSetPhaseGeometryReconciliation.h"
#include "FE/LevelSet/LevelSetRecordLabels.h"
#include "FE/LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h"
#include "FE/Spaces/FunctionSpace.h"
#include "FE/Systems/FormsInstaller.h"
#include "FE/Systems/PlanarMaterialComponentBalance.h"
#include "FE/Systems/PlanarMaterialP1Field.h"
#include "FE/Systems/SystemCollectives.h"
#include "FE/Systems/SystemSetup.h"
#include "FE/Systems/TimeSeries.h"
#include "FE/TimeStepping/TimeHistoryCheckpoint.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace svmp {
namespace FE {
namespace systems {
class FESystem;
} // namespace systems
namespace level_set {
class LevelSetGeometry;
} // namespace level_set
namespace interfaces {
struct GeneratedInterfaceBoundaryIntersectionMarkerKey;
} // namespace interfaces
} // namespace FE

namespace Physics {
namespace formulations {
namespace navier_stokes {

// ---------------------------------------------------------------------------
// Free-surface boundary options (physical option types of the incompressible
// free-surface formulations)
// ---------------------------------------------------------------------------

enum class FreeSurfaceImplementation : std::uint8_t {
    FittedALE,
    UnfittedLevelSet
};

/**
 * @brief Ownership role of a free-surface-shaped interface declaration
 *
 * ExteriorOnePhaseBoundary retains the liquid/exterior-pressure boundary
 * contract. InternalMaterialInterfaceVolume is a phase-local implementation
 * detail for a coupled two-fluid owner: it restricts volume and stabilization
 * terms to one cut side but installs no interface traction, kinematic law,
 * pressure anchor, contact law, or boundary-energy declaration.
 */
enum class FreeSurfaceBoundaryRole : std::uint8_t {
    ExteriorOnePhaseBoundary,
    InternalMaterialInterfaceVolume
};

enum class FreeSurfacePhysicalModel : std::uint8_t {
    OnePhaseLiquidPrescribedExteriorPressure
};

enum class FreeSurfaceActiveDomain : std::uint8_t {
    None,
    LevelSetNegative,
    LevelSetPositive
};

// Geometry of a generated (unfitted) interface: the piecewise-linear corner
// geometry or the high-order implicit surface (the FE level-set
// GeneratedInterfaceGeometryMode of the cut request).
enum class FreeSurfaceGeneratedInterfaceGeometry : std::uint8_t {
    LinearCorner,
    HighOrderImplicit
};

// Newton tangent of the generated geometry: quadrature refreshed and frozen
// within a step, or differentiated with respect to the level set (the FE
// level-set GeometryTangentPolicy of the cut request).
enum class LevelSetGeometryTangentPolicy : std::uint8_t {
    RefreshedFrozenQuadrature,
    DifferentiatedQuadrature
};

// Penalty and Nitsche (schema-1 fluid kinematic rows on fitted boundaries)
// were retired by decision D47 Q9.
enum class FreeSurfaceKinematicEnforcement : std::uint8_t {
    None,
    // Fitted ALE only.  The fluid keeps its natural dynamic traction
    // condition on the free surface (no fluid kinematic row).  The normal
    // kinematics (w - u).n = 0 are enforced on the mesh displacement by a
    // consistent Nitsche row: the penalty
    //     gamma_N * deltat_eff / h_n * (w - u).n * (psi.n)
    // installed by the Navier-Stokes module, plus the consistency term that
    // removes the mesh-motion operator's own normal flux, installed by the
    // mesh-motion module on the boundaries this relation declares.
    MeshNitsche
};

enum class FreeSurfaceNormalKinematicPolicy : std::uint8_t {
    None,
    MatchFluidNormalVelocity
};

enum class FreeSurfaceTangentialMeshPolicy : std::uint8_t {
    Free,
    SmoothingOnly,
    Prescribed
};

/**
 * @brief Semi-implicit capillary term for the outer generated-state loop
 *
 * NormalIncrement adds the lagged normal-increment term
 *     gamma*dt_eff * int_{Gamma_h} grad_Gamma((u - u_ref).n_h)
 *                                  . grad_Gamma(v.n_h),
 * with grad_Gamma(w.n_h) = P_h (grad w)^T n_h and dt_eff the integrator's
 * 1/a0.  u_ref is the velocity of the iterate that generated Gamma_h; the
 * application overwrites it at every generated-state refresh, so the term
 * vanishes in every freshly refreshed residual and changes only the
 * Jacobian of the frozen inner solves (design note
 * free_surface_semi_implicit_surface_tension_design.md, section 3.3).
 */
enum class FreeSurfaceSurfaceTensionSemiImplicit : std::uint8_t {
    None,
    NormalIncrement
};

/**
 * @brief Physics-side model for the wall intersection of one free surface
 *
 * The free-surface boundary owns these declarations.  FE geometry remains
 * generic: later fitted and unfitted implementations can use the wall marker,
 * optional contact-line marker, and scalar model parameters to install the
 * appropriate Physics residuals or constraints.
 */
struct FreeSurfaceContactLine {
    using ScalarValue = FE::forms::bc::ScalarValue;

    struct None {};

    struct Pinned {
        int wall_boundary_marker{-1};
        int contact_line_marker{-1};
    };

    struct PrescribedAngle {
        int wall_boundary_marker{-1};
        int contact_line_marker{-1};

        // Radians, measured through the liquid phase. wall_normal points
        // outward from the liquid and into the solid. With n the outward
        // liquid-interface normal, Young geometry is
        //     n . wall_normal = -cos(contact_angle_radians).
        ScalarValue contact_angle_radians{1.57079632679489661923};
        std::array<ScalarValue, 3> wall_normal{
            ScalarValue{0.0}, ScalarValue{0.0}, ScalarValue{0.0}};

        // Optional sharp Navier slip on the wetted portion of this wall.
        // Omitting the value retains the no-slip prescribed-angle model.
        std::optional<ScalarValue> slip_length{};
    };

    struct DynamicRenE {
        int wall_boundary_marker{-1};
        int contact_line_marker{-1};

        // Ren--E sharp-interface law:
        //     xi V_CL = gamma (cos(theta_e) - cos(theta_d)),
        //     xi = 1 / mobility.
        // Navier wall slip is intrinsic to this alternative, so an
        // invalid dynamic/no-slip combination is not representable.
        ScalarValue equilibrium_contact_angle_radians{
            1.57079632679489661923};
        std::array<ScalarValue, 3> wall_normal{
            ScalarValue{0.0}, ScalarValue{0.0}, ScalarValue{0.0}};
        ScalarValue mobility{0.0};
        ScalarValue slip_length{0.0};
        // Contact_line_law_enforcement=Strong: the Ren-E law is an essential
        // condition on the contact-point velocity (FE
        // ContactPointVelocityConstraint) instead of the weak line friction
        // and Young term.  Default Weak.
        bool strong_law{false};
    };

    using Configuration =
        std::variant<None, Pinned, PrescribedAngle, DynamicRenE>;

    Configuration configuration{None{}};
};

struct FreeSurfaceCutCellStabilization {
    using ScalarValue = FE::forms::bc::ScalarValue;

    bool enabled{false};
    // The velocity gradient-jump ghost penalty was retired: small-cut
    // aggregation now constrains both velocity and pressure cut-space
    // rows. Pressure jump stabilization and VMS/PSPG remain separate
    // assembled terms; aggregation is not a standalone stability proof
    // for that combined mixed method.
    ScalarValue pressure_gradient_penalty{1.0};
};

/**
 * @brief Physics-side free-surface relation on a fitted or embedded interface
 *
 * This option only declares Navier-Stokes free-surface equations.  The FE
 * layer remains physics-agnostic and supplies the generic form vocabulary,
 * moving-geometry terminals, and integration domains.
 */
struct FreeSurfaceBoundary {
    using ScalarValue = FE::forms::bc::ScalarValue;

    FreeSurfaceBoundaryRole role{
        FreeSurfaceBoundaryRole::ExteriorOnePhaseBoundary};
    FreeSurfaceImplementation implementation{FreeSurfaceImplementation::FittedALE};

    // Fitted ALE free surfaces integrate on ds(boundary_marker).
    int boundary_marker{-1};

    // Unfitted/level-set free surfaces integrate on dI(interface_marker).
    int interface_marker{-1};
    std::string level_set_field_name{"level_set"};
    std::string generated_interface_domain_id{"free_surface"};
    FreeSurfaceGeneratedInterfaceGeometry generated_interface_geometry{
        FreeSurfaceGeneratedInterfaceGeometry::LinearCorner};
    LevelSetGeometryTangentPolicy geometry_tangent_policy{
        LevelSetGeometryTangentPolicy::RefreshedFrozenQuadrature};
    FE::Real level_set_isovalue{0.0};

    // Optional active-domain restriction for unfitted level-set volume terms.
    // The volume terms integrate over the exact cut volume of that side.
    FreeSurfaceActiveDomain active_domain{FreeSurfaceActiveDomain::None};

    // Dynamic stress balance: sigma(u,p)n = (-p_ext - gamma*kappa)n.
    // Curvature is positive for a convex liquid surface with n pointing
    // outward from the active liquid, so static equilibrium gives the
    // Young--Laplace jump p_liquid - p_ext = gamma*kappa.
    ScalarValue external_pressure{0.0};
    // Literal constant only.  Variable surface tension requires the
    // tangential Marangoni term grad_Gamma(gamma), which is not currently
    // implemented and therefore fails closed during module validation.
    ScalarValue surface_tension{0.0};

    // Constant surface tension is the variational surface-energy force
    // (SurfaceStress, the only capillary form; decisions D47 Q2(b) and D48)
    //     gamma (I - n_g tensor n_g) : grad(v)
    // with n_g supplied by the same generated-interface rule as dI (unfitted)
    // or by the current boundary (fitted).  At a moving contact line it must
    // be paired with wall energy -gamma*cos(theta_e), not with a second
    // cos(theta_d) force.
    // Optional semi-implicit capillary term (see the enum above).  It is
    // admitted only for unfitted LinearCorner CutVolume interfaces with a
    // literal positive gamma; everything else fails closed.
    FreeSurfaceSurfaceTensionSemiImplicit surface_tension_semi_implicit{
        FreeSurfaceSurfaceTensionSemiImplicit::None};

    // No curvature input: the supplied curvature and the raw level-set
    // curvature of CurvatureTraction (decision D47 Q2) and the projected
    // curvature field of KinematicAreaGradientTraction (decision D48) were
    // retired, and so was the fitted SurfaceStress opt-in: the fitted form
    // integrates gamma (I - n n) : grad(v) over the current boundary.

    // Fitted ALE kinematic relation: (u - meshVelocity()) · n = 0.
    FreeSurfaceNormalKinematicPolicy normal_kinematic_policy{
        FreeSurfaceNormalKinematicPolicy::MatchFluidNormalVelocity};
    FreeSurfaceTangentialMeshPolicy tangential_mesh_policy{
        FreeSurfaceTangentialMeshPolicy::SmoothingOnly};
    std::array<ScalarValue, 3> prescribed_tangential_mesh_velocity{
        ScalarValue{0.0}, ScalarValue{0.0}, ScalarValue{0.0}};
    // Boundary-local tangential weight. Prescribed uses it for the
    // projected mesh-velocity penalty; SmoothingOnly uses it for the
    // tangential surface-gradient functional. Free intentionally adds no
    // tangential boundary row.
    ScalarValue tangential_mesh_penalty{1.0};
    FreeSurfaceKinematicEnforcement kinematic_enforcement{
        FreeSurfaceKinematicEnforcement::None};
    // Local to this fitted free-surface boundary. Generic weak velocity
    // conditions retain the module-level Nitsche policy below.
    FE::Real kinematic_nitsche_gamma{10.0};

    FreeSurfaceCutCellStabilization cut_cell_stabilization{};
    std::vector<FreeSurfaceContactLine> contact_lines{};

    // AgFEM-style small-cut aggregation: slave ill-posed cut-cell
    // velocity and pressure DOFs to polynomial extensions from nearby
    // full-active cells. The row-construction guards bound path length,
    // extrapolation distance, coefficient magnitude, and row norm; no
    // penalty coefficient is tuned by this constraint. Pressure
    // stabilization and VMS/PSPG remain part of the effective mixed
    // method and require joint qualification. Requires order-1
    // vertex-DOF velocity and pressure spaces.
    // Default ON: with the velocity ghost penalty retired, small-cut
    // aggregation is the conditioning mechanism for unfitted cut bands.
    bool small_cut_aggregation{true};
    /// Advect the material front on a fixed Triangle3 mesh and solve for a
    /// separate P1 field on each connected portion of a basis support.
    bool carry_material_interface{false};
    /// Maximum stage correction and time-step-scaled velocity defect in mesh length units.
    FE::Real material_interface_displacement_tolerance{1.e-9};
    // Bound the distance and algebraic amplification of every aggregate
    // extension row.  These defaults match the FE constraint contract;
    // keeping them boundary-local makes the effective production state
    // explicit and allows different interfaces to be qualified
    // independently.
    FE::constraints::SmallCutAggregationGuardOptions
        small_cut_aggregation_guards{};

    // The keys of the boundary condition this boundary was read from (empty
    // when it is built in code).  The effective-configuration artifact
    // records from it where each resolved value came from (decision D47).
    FE::options::OptionInput input{};
};

/**
 * @brief The momentum transport of a moving domain (ALE), set in code only
 *
 * With w the mesh velocity and a = u - w the velocity relative to the mesh:
 * - Legacy: rho (dt(u) + (a.grad) u + div(w) u), the moving-control-volume
 *   term on the non-conservative transport (the default; a uniform flow on a
 *   non-uniformly moving mesh leaves the residual rho div(w) u);
 * - NonConservative: rho (dt(u) + (a.grad) u);
 * - Conservative: rho (dt(u) + (a.grad) u + div(a) u + div(w) u), the time
 *   derivative and the transport both in conservation form, so the two
 *   divergence terms cancel for a uniform flow.
 * The strong residual of the VMS subscales follows the same choice.
 */
/**
 * @brief The stabilization of the equal-order bulk equations.
 *
 * ResidualVMS: residual-based variational multiscale stabilization with
 * static subscales (SUPG, PSPG, LSIC, cross stress), tau_M with the
 * 4 ct_m^2 / dt^2 term (Bazilevs et al. 2007); the default.
 *
 * ContinuousInteriorPenalty: the Galerkin bulk equations with symmetric
 * penalties on the jumps of the velocity and pressure gradients across
 * interior facets (Burman and Hansbo 2006; Burman, Fernandez and Hansbo
 * 2006; Burman and Fernandez 2007, 2008; Burman, Ern and Fernandez 2017).
 * Its weights hold no time step, so the stabilization does not weaken as
 * dt -> 0 (Burman and Fernandez 2008 prove pressure stability of symmetric
 * stabilization without a lower bound on the step).  Fitted meshes only for
 * now: a cut phase needs the interior facets of its active mesh.
 *
 * DynamicASGS: dynamic algebraic subgrid scales (Codina, Principe, Guasch
 * and Badia 2007; Badia and Codina 2009).  The velocity subscale z is a field
 * of its own, a cell-wise discontinuous vector copy of the velocity space, and
 * U = u + z is the total velocity.  With the advector a = u, the skew
 * transport T_a v = rho [(a . grad) v + (div a) v / 2] and D v = div(2 mu
 * eps(v)), the equations are, for all v, q and cell-wise w,
 *   (rho dt(U), v) + (T_a u, v) + (2 mu eps(u), eps(v)) - (p, div v)
 *       - (z, T_a v + D v)_h = (rho f, v)
 *   (q, div u) - (grad q, z)_h = 0
 *   (rho dt(U), w)_h + (T_a u - D u + grad p, w)_h + (beta z, w)_h = (rho f, w)_h,
 * so z obeys rho dt(z) + P(beta z) = -P R with the strong momentum residual
 * R and the cell L2 projector P, and the coarse correction carries the plus
 * sign against the adjoint.  The damping
 *   beta = sqrt((c_nu mu / h^2)^2 + (c_a rho |u| / h)^2)
 * holds no time step, so the pressure control does not fade as dt -> 0
 * (c_nu and c_a per cell type and degree: dynamicSubscaleDampingCoefficients).
 * Each dt() term is its own integral (FE::forms::dynamicSubscaleForms builds
 * the subscale rows; navierStokesVMSIntegrands states the equations).  With
 * constant steps the scheme obeys the integrator's discrete energy identity
 * (FE::timestepping::energyLawForStep), so the option requires constant steps
 * (FE::timestepping::requireConstantSteps).  The combined mass is singular on
 * (v, -v); the first step starts from FE overlap initialization
 * (FE::timestepping::initializeOverlappingFields).  The Newton solves
 * eliminate z cell by cell (FESystem::condenseCellLocalFields), and keep the
 * monolithic solve, with the reason logged, where condensation cannot run.
 * Fitted meshes, constant viscosity, a fixed domain, constant steps and
 * walls (no open boundary) only for now.
 */
enum class NavierStokesStabilization : std::uint8_t {
    ResidualVMS,
    ContinuousInteriorPenalty,
    DynamicASGS,
};

/**
 * @brief Face penalties of the continuous interior penalty stabilization,
 *        one count per interior facet.
 *
 * Burman, Ern and Fernandez (2017, eq. 2.7 and their numerical section) use
 * 0.01 for the convection and pressure penalties with the face diameter as
 * h.  Here h is the facet-normal length 2|K|/|F|, which on triangles is the
 * face diameter or down to half of it, so the h^3 pressure weight of their
 * 0.01 corresponds to 0.01-0.08 here; 0.03 is taken in that range (the
 * manufactured study of test_NavierStokesVMSManufactured: pressure within
 * 1.5x of the operator with tau free of the time step at every step size,
 * spatial pressure rate 1.5).  The divergence penalty is an engineering
 * choice at the convection value.
 */
struct ContinuousInteriorPenaltyCoefficients {
    FE::Real streamline{0.01};   // gamma_b: rho h^2 xi |beta.n| [grad u]n . [grad v]n
    FE::Real divergence{0.01};   // gamma_d: rho h^2 xi |beta| [div u][div v]
    FE::Real pressure{0.03};     // gamma_p: h^3 / max(mu, rho |beta| h) [grad p].[grad q]
};

/**
 * @brief The constants of the subscale damping of the dynamic subgrid scales,
 *
 *   beta = sqrt((c_nu mu / h^2)^2 + (c_a rho |u| / h)^2),   h = h() (cell diameter),
 *
 * one pair per element family and polynomial degree of the velocity.  c_nu
 * makes the stress-divergence cross term of the energy identity positive
 * (the inverse-estimate condition); c_a sets the advective time scale.  The
 * derivation is at dynamicSubscaleDampingCoefficients (the module source).
 */
struct DynamicSubscaleDampingCoefficients {
    FE::Real viscous{0.0};     // c_nu
    FE::Real advective{0.0};   // c_a
};

/// The damping constants of a velocity of degree @p order on @p cell, or
/// nothing when no derivation covers that element (the option refuses it).
[[nodiscard]] std::optional<DynamicSubscaleDampingCoefficients>
dynamicSubscaleDampingCoefficients(FE::ElementType cell, int order);

enum class ALEMomentumForm : std::uint8_t {
    Legacy,
    NonConservative,
    Conservative
};

/**
 * @brief Named velocity-row operators for the conservative free-surface split
 *
 * These diagnostic operators are installed only when they are requested
 * (`IncompressibleNavierStokesVMSOptions::conservative_balance_diagnostics`,
 * set for the static-capillary initialization, or the environment switch
 * `SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC`) and the
 * active free-surface configuration uses constant-gamma `SurfaceStress`.
 * Their residual vectors satisfy `physical_potential_virtual_work =
 * surface_energy_virtual_work + gravitational_potential_virtual_work`,
 * `pressure_representability_load_virtual_work = prescribed exterior-
 * pressure virtual work + physical_potential_virtual_work`, and
 * `conservative_balance = pressure_virtual_work +
 * physical_potential_virtual_work` on the same generated cut/contact and
 * active-volume rules as the production momentum residual.  Here
 * `pressure_virtual_work` contains both the unknown liquid-pressure term and
 * the prescribed exterior-pressure term, while the representability load
 * deliberately excludes the unknown pressure.
 */
struct FreeSurfaceConservativeBalanceDiagnosticOperators {
    inline static constexpr std::string_view pressure_virtual_work{
        "equations_diagnostic_ns_free_surface_pressure_virtual_work"};
    inline static constexpr std::string_view surface_energy_virtual_work{
        "equations_diagnostic_ns_free_surface_surface_energy_virtual_work"};
    inline static constexpr std::string_view
        gravitational_potential_virtual_work{
            "equations_diagnostic_ns_free_surface_gravitational_potential_virtual_work"};
    inline static constexpr std::string_view physical_potential_virtual_work{
        "equations_diagnostic_ns_free_surface_physical_potential_virtual_work"};
    inline static constexpr std::string_view
        pressure_representability_load_virtual_work{
            "equations_diagnostic_ns_free_surface_pressure_representability_load_virtual_work"};
    inline static constexpr std::string_view conservative_balance{
        "equations_diagnostic_ns_free_surface_conservative_balance"};
    // Symmetric mixed diagnostic operator
    //
    //     K = [ 0   G  ] ,
    //         [ G^T 0  ]
    //
    // where G maps pressure coefficients to velocity-test virtual work.  The
    // Newton diagnostic uses this one matrix for both G and G^T actions, so it
    // remains backend independent without requiring a GenericMatrix transpose
    // API or forming normal equations.
    inline static constexpr std::string_view pressure_representability_pair{
        "equations_diagnostic_ns_free_surface_pressure_representability_pair"};
};

/**
 * System-registered residual operators used by the accepted-stage
 * free-surface work account.
 *
 * Each installed operator is an exact additive group from the production
 * residual.  Pairing its constrained residual with the converged state and
 * multiplying by minus the step duration gives signed work added to modeled
 * stored energy.  The system declaration records the effective operator tag,
 * so application code does not depend on these suffixes.
 */
struct FreeSurfaceResidualWorkOperatorSuffixes {
    inline static constexpr std::string_view convection{
        "free_surface_work_convection"};
    inline static constexpr std::string_view pressure_continuity{
        "free_surface_work_pressure_continuity"};
    inline static constexpr std::string_view nonconservative_body_force{
        "free_surface_work_nonconservative_body_force"};
    inline static constexpr std::string_view weak_boundary{
        "free_surface_work_weak_boundary"};
    inline static constexpr std::string_view vms_pspg{
        "free_surface_work_vms_pspg"};
    inline static constexpr std::string_view ghost_penalty{
        "free_surface_work_ghost_penalty"};
};

/// Prescribed vector field (velocity space) holding u_ref.  The
/// Navier--Stokes module registers it when any free surface requests
/// NormalIncrement; the application refreshes it from the velocity unknown.
inline constexpr std::string_view
    kFreeSurfaceSemiImplicitReferenceVelocityFieldName =
        "ns_free_surface_semi_implicit_reference_velocity";

struct IncompressibleNavierStokesVMSOptions {
    using ScalarValue = FE::forms::bc::ScalarValue;
    using FreeSurfaceContactLine = navier_stokes::FreeSurfaceContactLine;
    using FreeSurfaceCutCellStabilization =
        navier_stokes::FreeSurfaceCutCellStabilization;
    using FreeSurfaceSmallCutAggregationGuards =
        FE::constraints::SmallCutAggregationGuardOptions;
    using FreeSurfaceBoundary = navier_stokes::FreeSurfaceBoundary;

    inline static constexpr int current_configuration_schema_version{2};
    FreeSurfacePhysicalModel free_surface_physical_model{
        FreeSurfacePhysicalModel::OnePhaseLiquidPrescribedExteriorPressure};

    struct VelocityDirichletBC {
        int boundary_marker{-1};
        std::array<ScalarValue, 3> value{ScalarValue{0.0}, ScalarValue{0.0}, ScalarValue{0.0}};
        std::array<bool, 3> active_components{true, true, true};
        /// The time functions the values read (FormExpr::parameter), declared
        /// on the system before the condition is installed.
        std::vector<FE::systems::TimeFunctionDeclaration> time_functions{};
        /// The Nitsche penalty multiplier gamma of a weak condition
        /// (<Penalty_parameter>); unset: nitsche_gamma.
        std::optional<FE::Real> nitsche_gamma{};
    };

    struct PressureDirichletBC {
        int boundary_marker{-1};
        ScalarValue value{0.0};
    };

    /**
     * @brief Traction Neumann BC for momentum equation
     *
     * Represents: σn = t̄ on boundary marker Γ(marker).
     */
    struct TractionNeumannBC {
        int boundary_marker{-1};
        std::array<ScalarValue, 3> traction{ScalarValue{0.0}, ScalarValue{0.0}, ScalarValue{0.0}};
    };

    /**
     * @brief Traction Robin BC for momentum equation
     *
     * Represents: σn + α u = r on Γ(marker), where α is scalar and r is vector-valued.
     */
    struct TractionRobinBC {
        int boundary_marker{-1};
        ScalarValue alpha{0.0};
        std::array<ScalarValue, 3> rhs{ScalarValue{0.0}, ScalarValue{0.0}, ScalarValue{0.0}};
    };

    struct PressureOutflowBC {
        int boundary_marker{-1};
        ScalarValue pressure{0.0};

        // Dimensionless backflow coefficient (0 disables the term).
        ScalarValue backflow_beta{0.0};
    };

    /**
     * @brief Example coupled pressure outflow (RCR-style demo) for Navier–Stokes
     *
     * Defines a boundary functional Q = ∫_Γ (u·n) ds on `boundary_marker` and
     * evolves an auxiliary scalar X via:
     *   C dX/dt = Q - (X - Pd)/Rd
     *
     * The applied traction is σn = -p_out n with p_out = X + Rp*Q (or the
     * purely resistive limit when C=0).
     *
     * Notes:
     * - When deployed through the generalized AuxiliaryState path in
     *   `NavierStokesBCFactories.h`, the monolithic outlet Jacobian includes
     *   the exact FE-backed input coupling for `Q`.
     */
    struct CoupledRCROutflowBC {
        int boundary_marker{-1};
        FE::Real Rp{0.0};
        FE::Real C{0.0};
        FE::Real Rd{1.0};
        FE::Real Pd{0.0};
        FE::Real X0{0.0};

        // Dimensionless backflow coefficient (0 disables the term).
        ScalarValue backflow_beta{0.0};

        std::string functional_name{};
        std::string state_name{};
    };

    /**
     * @brief Two-capacitor RCRCR outlet model for Navier-Stokes
     *
     * Defines a boundary flow functional Q = ∫_Γ (u·n) ds and evolves two
     * capacitive node pressures:
     *
     *   C1 dP1/dt = Q - (P1 - P2) / Rm
     *   C2 dP2/dt = (P1 - P2) / Rm - (P2 - Pd) / Rd
     *
     * The applied traction is σn = -p_out n with
     *
     *   p_out = P1 + Rp * Q
     *
     * This extends the standard RCR outlet with an additional capacitive
     * storage node and intermediate resistance.
     */
    struct CoupledRCRCROutflowBC {
        int boundary_marker{-1};
        FE::Real Rp{0.0};
        FE::Real C1{0.0};
        FE::Real Rm{1.0};
        FE::Real C2{0.0};
        FE::Real Rd{1.0};
        FE::Real Pd{0.0};
        FE::Real P10{0.0};
        FE::Real P20{0.0};

        ScalarValue backflow_beta{0.0};

        std::string functional_name{};
    };

    std::string velocity_field_name{"u"};
    std::string pressure_field_name{"p"};
    // Owning coupled operator for the Navier--Stokes residual. A level-set
    // contact condition is installed only on that field's independently
    // resolved owner formulation.
    std::string operator_tag{"equations"};

    FE::Real density{1.0};

    // If viscosity_model is set, mu is computed as mu = mu(gamma) where:
    //   gamma = sqrt(2 * ε(u):ε(u)),   ε(u) = sym(grad(u)).
    //
    // If viscosity_model is null, viscosity is treated as a constant mu.
    FE::Real viscosity{0.01};
    std::shared_ptr<const FE::forms::ConstitutiveModel> viscosity_model{};

    // Constant body force (length-3; only first dim components are used).
    std::array<FE::Real, 3> body_force{0.0, 0.0, 0.0};
    std::array<ScalarValue, 3> body_force_spacetime{
        ScalarValue{0.0}, ScalarValue{0.0}, ScalarValue{0.0}};
    bool has_body_force_spacetime{false};
    // Momentum source given at the mesh vertices in time (a temporal and
    // spatial values table): the prescribed field "Momentum_source_table",
    // expanded in each cell's basis (FE::systems::meshVertexDataField).
    std::optional<FE::systems::MeshVertexData> body_force_vertex_data{};
    std::string body_force_field_name{};
    bool auto_register_body_force_field{true};
    bool rotating_frame_coriolis_enabled{false};
    std::array<ScalarValue, 3> rotating_frame_angular_velocity{
        ScalarValue{0.0}, ScalarValue{0.0}, ScalarValue{0.0}};

    struct HydrostaticPressureInitialization {
        bool enabled{false};
        std::array<FE::Real, 3> reference_point{0.0, 0.0, 0.0};
        FE::Real reference_pressure{0.0};
        std::string field_name{};
    };
    HydrostaticPressureInitialization hydrostatic_pressure_initialization{};

    enum class NodePressureConstraintIdType : std::uint8_t {
        GlobalVertexGid,
        LocalVertexId
    };

    struct NodePressureConstraint {
        FE::GlobalIndex node_id{FE::INVALID_GLOBAL_INDEX};
        FE::Real pressure{0.0};
    };

    struct NodePressureConstraintOptions {
        NodePressureConstraintIdType id_type{NodePressureConstraintIdType::GlobalVertexGid};
        std::vector<NodePressureConstraint> values{};
    };
    NodePressureConstraintOptions node_pressure_constraints{};

    // Enable the convective term rho * (u · ∇) u.
    //
    // This can be disabled to recover a (possibly unsteady) Stokes formulation.
    bool enable_convection{true};

    // ALE/moving-domain options. Disabled by default to preserve static-mesh behavior.
    //
    // When enabled, the domain moves with a coupled mesh displacement unknown
    // and the mesh velocity is its time derivative.  Physics remains
    // responsible for the ALE-specific residual choices.
    bool enable_ale{false};
    bool include_moving_control_volume_transient{true};   // Legacy only
    ALEMomentumForm ale_momentum_form{ALEMomentumForm::Legacy};
    std::string mesh_velocity_field_name{"mesh_velocity"};
    std::string mesh_displacement_field_name{"mesh_displacement"};
    bool auto_register_mesh_displacement_field{false};
    FE::forms::GeometryTangentPath moving_mesh_tangent_path{
        FE::forms::GeometryTangentPath::SymbolicRequired};
    // C++ only, no input key (D61 item 4, D65): Complete makes the moving
    // domain's tangent differentiate every geometric quantity in the mesh
    // displacement (FE::forms::ShapeDerivative); no deck selects it.
    FE::forms::ShapeDerivative moving_mesh_shape_derivative{
        FE::forms::ShapeDerivative::FrameExplicit};

    // Enable stabilization of the equal-order bulk equations; `stabilization`
    // selects the method (residual-based VMS by default).
    bool enable_vms{true};
    NavierStokesStabilization stabilization{NavierStokesStabilization::ResidualVMS};
    ContinuousInteriorPenaltyCoefficients continuous_interior_penalty{};
    core::PhysicsJITPolicy jit_policy{};

    // The equation and domain keys of the input this module was translated
    // from, with their resolved values and sources, as members of the
    // artifact's "resolved" section (written by the input translation,
    // decision D47; empty when the options are built in code).
    std::string resolved_input_json{};

    // Volume tau_M uses the physical step dt between endpoints (Bazilevs et al., 2007, Eq. 63).
    //   tau_M = 1 / (rho * sqrt(4*(ct_m/dt)^2 + a^T K a + ct_c*(K:K)*nu^2 + epsilon))
    // where a is the advective velocity, K is the cell's inverse-length metric and nu = mu/rho.
    FE::Real ct_m{1.0};
    FE::Real ct_c{36.0};

    // Positive floor on the squared frequency in tau_M (inverse time squared).
    FE::Real stabilization_epsilon{1e-12};

    // Optional boundary conditions.
    std::vector<VelocityDirichletBC> velocity_dirichlet{};
    std::vector<VelocityDirichletBC> velocity_dirichlet_weak{};
    std::vector<PressureDirichletBC> pressure_dirichlet{};
    std::vector<TractionNeumannBC> traction_neumann{};
    std::vector<TractionRobinBC> traction_robin{};
    std::vector<PressureOutflowBC> pressure_outflow{};
    std::vector<FreeSurfaceBoundary> free_surface{};
    std::vector<CoupledRCROutflowBC> coupled_outflow_rcr{};
    std::vector<CoupledRCRCROutflowBC> coupled_outflow_rcrcr{};

    // Install the conservative-balance diagnostic operators (see
    // FreeSurfaceConservativeBalanceDiagnosticOperators).  The Application
    // sets it when the static-capillary initialization is configured, since
    // its startup certificate reads them; the environment switch
    // SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC requests them for
    // observation as well.  Observation only: the residual and Jacobian of
    // the production operator do not change.
    bool conservative_balance_diagnostics{false};

    // Weak Dirichlet (Nitsche) options for velocity.
    FE::Real nitsche_gamma{10.0};
    bool nitsche_symmetric{true};
    bool nitsche_scale_with_p{true};
    // Generated active-boundary symmetric routes are accepted only when the
    // exact current-state trace certificate proves at least this fraction of
    // the bulk-plus-penalty energy norm.  This is not applied to fitted or
    // unsymmetric routes, but it remains serialized configuration and must
    // always be finite and strictly between zero and one.
    FE::Real generated_boundary_nitsche_minimum_energy_ratio{0.25};
};

// ---------------------------------------------------------------------------
// Option predicates the forms read (formerly FreeSurface/FreeSurfaceQueries;
// decisions D50 and D52).  They read only option fields.
// ---------------------------------------------------------------------------

enum class ContactLineKind : std::uint8_t {
    None,
    Pinned,
    PrescribedAngle,
    DynamicRenE
};

[[nodiscard]] inline bool isUnfittedLevelSet(const FreeSurfaceBoundary& bc) noexcept
{
    return bc.implementation == FreeSurfaceImplementation::UnfittedLevelSet;
}

[[nodiscard]] inline bool isExteriorOnePhaseBoundary(
    const FreeSurfaceBoundary& bc) noexcept
{
    return bc.role == FreeSurfaceBoundaryRole::ExteriorOnePhaseBoundary;
}

[[nodiscard]] inline bool isInternalMaterialInterfaceVolume(
    const FreeSurfaceBoundary& bc) noexcept
{
    return bc.role ==
        FreeSurfaceBoundaryRole::InternalMaterialInterfaceVolume;
}

[[nodiscard]] inline bool surfaceStressActive(
    const FreeSurfaceBoundary& bc) noexcept
{
    return !FE::forms::bc::isZeroConstantScalarValue(bc.surface_tension);
}

inline bool usesSemiImplicitNormalIncrement(const FreeSurfaceBoundary& bc) noexcept
{
    return bc.surface_tension_semi_implicit ==
           FreeSurfaceSurfaceTensionSemiImplicit::NormalIncrement;
}

[[nodiscard]] inline int freeSurfaceMarker(const FreeSurfaceBoundary& bc)
{
    return isUnfittedLevelSet(bc) ? bc.interface_marker : bc.boundary_marker;
}

[[nodiscard]] inline ContactLineKind contactLineKind(
    const FreeSurfaceContactLine& contact_line) noexcept
{
    if (std::holds_alternative<FreeSurfaceContactLine::Pinned>(
            contact_line.configuration)) {
        return ContactLineKind::Pinned;
    }
    if (std::holds_alternative<FreeSurfaceContactLine::PrescribedAngle>(
            contact_line.configuration)) {
        return ContactLineKind::PrescribedAngle;
    }
    if (std::holds_alternative<FreeSurfaceContactLine::DynamicRenE>(
            contact_line.configuration)) {
        return ContactLineKind::DynamicRenE;
    }
    return ContactLineKind::None;
}

[[nodiscard]] inline int contactLineWallBoundaryMarker(
    const FreeSurfaceContactLine& contact_line) noexcept
{
    return std::visit(
        [](const auto& configuration) noexcept -> int {
            using Configuration = std::decay_t<decltype(configuration)>;
            if constexpr (std::is_same_v<Configuration,
                                         FreeSurfaceContactLine::None>) {
                return -1;
            } else {
                return configuration.wall_boundary_marker;
            }
        },
        contact_line.configuration);
}

[[nodiscard]] inline int contactLineMarker(
    const FreeSurfaceContactLine& contact_line) noexcept
{
    return std::visit(
        [](const auto& configuration) noexcept -> int {
            using Configuration = std::decay_t<decltype(configuration)>;
            if constexpr (std::is_same_v<Configuration,
                                         FreeSurfaceContactLine::None>) {
                return -1;
            } else {
                return configuration.contact_line_marker;
            }
        },
        contact_line.configuration);
}

[[nodiscard]] inline const IncompressibleNavierStokesVMSOptions::ScalarValue&
contactLineAngleRadians(const FreeSurfaceContactLine& contact_line)
{
    return std::visit(
        [](const auto& configuration)
            -> const IncompressibleNavierStokesVMSOptions::ScalarValue& {
            using Configuration = std::decay_t<decltype(configuration)>;
            if constexpr (std::is_same_v<
                              Configuration,
                              FreeSurfaceContactLine::PrescribedAngle>) {
                return configuration.contact_angle_radians;
            } else if constexpr (std::is_same_v<
                                     Configuration,
                                     FreeSurfaceContactLine::DynamicRenE>) {
                return configuration.equilibrium_contact_angle_radians;
            } else {
                throw std::logic_error(
                    "contactLineAngleRadians requires an angle-bearing contact configuration");
            }
        },
        contact_line.configuration);
}

[[nodiscard]] inline const IncompressibleNavierStokesVMSOptions::ScalarValue&
contactLineMobility(const FreeSurfaceContactLine& contact_line)
{
    const auto* configuration =
        std::get_if<FreeSurfaceContactLine::DynamicRenE>(
            &contact_line.configuration);
    if (configuration == nullptr) {
        throw std::logic_error("contactLineMobility requires DynamicRenE");
    }
    return configuration->mobility;
}

[[nodiscard]] inline const IncompressibleNavierStokesVMSOptions::ScalarValue&
contactLineSlipLength(const FreeSurfaceContactLine& contact_line)
{
    return std::visit(
        [](const auto& configuration)
            -> const IncompressibleNavierStokesVMSOptions::ScalarValue& {
            using Configuration = std::decay_t<decltype(configuration)>;
            if constexpr (std::is_same_v<
                              Configuration,
                              FreeSurfaceContactLine::PrescribedAngle>) {
                if (!configuration.slip_length.has_value()) {
                    throw std::logic_error(
                        "contactLineSlipLength requires configured Navier slip");
                }
                return *configuration.slip_length;
            } else if constexpr (std::is_same_v<
                                     Configuration,
                                     FreeSurfaceContactLine::DynamicRenE>) {
                return configuration.slip_length;
            } else {
                throw std::logic_error(
                    "contactLineSlipLength requires configured Navier slip");
            }
        },
        contact_line.configuration);
}

[[nodiscard]] inline bool contactLineHasNavierSlip(
    const FreeSurfaceContactLine& contact_line) noexcept
{
    return std::visit(
        [](const auto& configuration) noexcept {
            using Configuration = std::decay_t<decltype(configuration)>;
            if constexpr (std::is_same_v<
                              Configuration,
                              FreeSurfaceContactLine::PrescribedAngle>) {
                return configuration.slip_length.has_value();
            } else {
                return std::is_same_v<Configuration,
                                      FreeSurfaceContactLine::DynamicRenE>;
            }
        },
        contact_line.configuration);
}

[[nodiscard]] inline int contactLineConstraintMarker(
    const IncompressibleNavierStokesVMSOptions::FreeSurfaceContactLine& contact_line)
{
    return contactLineMarker(contact_line) >= 0
               ? contactLineMarker(contact_line)
               : contactLineWallBoundaryMarker(contact_line);
}

[[nodiscard]] inline FE::Real constantScalarValueOrThrow(
    const IncompressibleNavierStokesVMSOptions::ScalarValue& value,
    std::string_view context)
{
    return FE::forms::bc::requireScalarLiteral(
        value,
        "IncompressibleNavierStokesVMSModule: " + std::string(context) +
            " currently requires a literal scalar value");
}

[[nodiscard]] inline const std::array<IncompressibleNavierStokesVMSOptions::ScalarValue, 3>&
contactLineWallNormal(const FreeSurfaceContactLine& contact_line)
{
    return std::visit(
        [](const auto& configuration)
            -> const std::array<
                IncompressibleNavierStokesVMSOptions::ScalarValue, 3>& {
            using Configuration = std::decay_t<decltype(configuration)>;
            if constexpr (std::is_same_v<
                              Configuration,
                              FreeSurfaceContactLine::PrescribedAngle> ||
                          std::is_same_v<
                              Configuration,
                              FreeSurfaceContactLine::DynamicRenE>) {
                return configuration.wall_normal;
            } else {
                throw std::logic_error(
                    "contactLineWallNormal requires an angle-bearing contact configuration");
            }
        },
        contact_line.configuration);
}

[[nodiscard]] inline std::array<FE::Real, 3> normalizedWallNormal(
    const IncompressibleNavierStokesVMSOptions::FreeSurfaceContactLine& contact_line)
{
    std::array<FE::Real, 3> normal{
        constantScalarValueOrThrow(contactLineWallNormal(contact_line)[0], "contact-line wall_normal"),
        constantScalarValueOrThrow(contactLineWallNormal(contact_line)[1], "contact-line wall_normal"),
        constantScalarValueOrThrow(contactLineWallNormal(contact_line)[2], "contact-line wall_normal")};
    if (!std::all_of(normal.begin(), normal.end(), [](FE::Real component) {
            return FE::numeric::isFinite(component);
        })) {
        throw std::invalid_argument(
            "IncompressibleNavierStokesVMSModule: prescribed contact angle requires finite wall_normal components");
    }
    const auto norm = std::sqrt(normal[0] * normal[0] +
                                normal[1] * normal[1] +
                                normal[2] * normal[2]);
    if (!FE::numeric::isPositive(norm) || !FE::numeric::isFinite(norm)) {
        throw std::invalid_argument(
            "IncompressibleNavierStokesVMSModule: prescribed contact angle requires a finite, nonzero wall_normal");
    }
    for (auto& component : normal) {
        component /= norm;
    }
    return normal;
}

/// The geometry check of an unfitted contact line on its wall
/// (FE/Interfaces/ContactLineGeometryCertificate).
[[nodiscard]] inline FE::interfaces::ContactLineGeometryCheck contactLineCheck(
    const IncompressibleNavierStokesVMSOptions::FreeSurfaceContactLine& contact_line,
    int contact_marker)
{
    return FE::interfaces::ContactLineGeometryCheck{
        .contact_marker = contact_marker,
        .wall_marker = contactLineWallBoundaryMarker(contact_line),
        .wall_normal = normalizedWallNormal(contact_line),
        .owner = std::string("IncompressibleNavierStokesVMSModule"),
    };
}

[[nodiscard]] inline bool isRefreshedFrozenGeometryTangent(
    const FreeSurfaceBoundary& bc)
{
    return bc.geometry_tangent_policy ==
           LevelSetGeometryTangentPolicy::RefreshedFrozenQuadrature;
}

[[nodiscard]] inline bool pressureStabilizationActive(const FreeSurfaceBoundary& bc)
{
    return !FE::forms::bc::isZeroConstantScalarValue(
        bc.cut_cell_stabilization.pressure_gradient_penalty);
}

[[nodiscard]] inline FE::forms::CutVolumeSide activeDomainSide(
    FreeSurfaceActiveDomain domain) noexcept
{
    switch (domain) {
    case FreeSurfaceActiveDomain::None:
    case FreeSurfaceActiveDomain::LevelSetNegative:
        return FE::forms::CutVolumeSide::Negative;
    case FreeSurfaceActiveDomain::LevelSetPositive:
        return FE::forms::CutVolumeSide::Positive;
    }
    return FE::forms::CutVolumeSide::Negative;
}

// ---------------------------------------------------------------------------
// Record layouts of the free-surface energy participant (map entries R2.131,
// R2.132, R2.133, R2.145, R2.146), printed from
// FE::systems::energyBalanceRecordValues and the participant's own values
// ---------------------------------------------------------------------------

/// R2.132's temporal_scheme: the record name of the level the attempt's residual work was evaluated at.
[[nodiscard]] inline FE::RecordEntry temporalSchemeLabel()
{
    return FE::recordLabel("temporal_scheme",
                           {{"BackwardEuler", "backward_euler"},
                            {"GeneralizedAlphaFirstOrder", "generalized_alpha_first_order"},
                            {"BDF2", "bdf2"}},
                           "unlabelled_integrator", "level_record_name");
}

/// R2.132 of an accepted balance.
[[nodiscard]] inline const FE::RecordLayout& energyBalanceAcceptedRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetEnergyParticipant",
        .message = "complete energy record",
        .diagnostic = "free_surface_complete_energy_record",
        .entries = {
            FE::recordLiteral("status", "accepted"), FE::recordField("transaction_id"), FE::recordField("step"),
            FE::recordField("attempt"), FE::recordField("time_before"), FE::recordField("time_after"),
            FE::recordField("dt"), temporalSchemeLabel(),
            FE::recordField("physical_evaluation_time"), FE::recordField("physical_evaluation_stage_fraction"),
            FE::recordField("algebraic_state_revision_before"),
            FE::recordField("physical_endpoint_algebraic_state_revision"),
            FE::recordField("algebraic_state_revision_after"), FE::recordField("snapshot_set_revision_before"),
            FE::recordField("physical_endpoint_snapshot_set_revision"), FE::recordField("snapshot_set_revision_after"),
            FE::recordField("mesh_topology_set_revision_before"),
            FE::recordField("physical_endpoint_mesh_topology_set_revision"),
            FE::recordField("mesh_topology_set_revision_after"), FE::recordField("cut_topology_set_revision_before"),
            FE::recordField("physical_endpoint_cut_topology_set_revision"),
            FE::recordField("cut_topology_set_revision_after"),
            FE::recordLiteral("extension_map_revision_present", "false"),
            FE::recordLiteral("geometry_pruning_occurred", "false"),
            FE::recordListInstances(
                "stored", {FE::recordField("{}_energy_before", FE::RecordFormat::ByType, "stored.{}.before"),
                           FE::recordField("{}_energy_physical_endpoint", FE::RecordFormat::ByType,
                                           "stored.{}.physical_endpoint"),
                           FE::recordField("{}_energy_after", FE::RecordFormat::ByType, "stored.{}.after")}),
            FE::recordLiteral("gas_energy_applicability", "not_applicable"),
            FE::recordListInstances(
                "dissipation",
                {FE::recordField("{}_dissipation_rate", FE::RecordFormat::ByType, "dissipation.{}.rate")}),
            FE::recordListInstances(
                "external", {FE::recordField("external_{}_work", FE::RecordFormat::ByType, "external.{}.work")}),
            FE::recordListInstances(
                "numerical", {FE::recordField("numerical_{}_work", FE::RecordFormat::ByType, "numerical.{}.work")}),
            FE::recordField("stored_energy_change", FE::RecordFormat::ByType, "accepted_stored_energy_change"),
            FE::recordField("physical_stored_energy_change", FE::RecordFormat::ByType,
                            "accepted_physical_stored_energy_change"),
            FE::recordField("maintenance_stored_energy_change", FE::RecordFormat::ByType,
                            "accepted_maintenance_stored_energy_change"),
            FE::recordField("integrated_physical_dissipation", FE::RecordFormat::ByType,
                            "accepted_integrated_physical_dissipation"),
            FE::recordField("external_work", FE::RecordFormat::ByType, "accepted_external_work"),
            FE::recordField("numerical_work", FE::RecordFormat::ByType, "accepted_numerical_work"),
            FE::recordField("accepted_balance_residual"), FE::recordField("aggregation_present"),
            FE::recordField("aggregation_neutral"), FE::recordField("aggregation_rooted_row_count"),
            FE::recordField("aggregation_installed_pin_count"),
            FE::recordField("aggregation_maximum_constraint_residual"),
            FE::recordLiteral("accepted_history_contiguous", "true"),
            FE::recordLiteral("complete_energy_record_connected", "true")}};
    return layout;
}

/// R2.131: the channel sources of an accepted balance.
[[nodiscard]] inline const FE::RecordLayout& energyBalanceChannelSourcesRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetEnergyParticipant",
        .message = "complete energy channel sources",
        .diagnostic = "free_surface_complete_energy_channel_sources",
        .entries = {
            FE::recordLiteral("status", "accepted"), FE::recordField("transaction_id"), FE::recordField("step"),
            FE::recordField("attempt"),
            FE::recordListInstances(
                "stored",
                {FE::recordField("stored_{}_applicability", FE::RecordFormat::Text, "stored.{}.applicability"),
                 FE::recordField("stored_{}_owner", FE::RecordFormat::DoubleQuoted, "stored.{}.owner")}),
            FE::recordListInstances(
                "dissipation",
                {FE::recordField("dissipation_{}_applicability", FE::RecordFormat::Text,
                                 "dissipation.{}.applicability"),
                 FE::recordField("dissipation_{}_owner", FE::RecordFormat::DoubleQuoted, "dissipation.{}.owner")}),
            FE::recordListInstances(
                "external",
                {FE::recordField("external_{}_applicability", FE::RecordFormat::Text, "external.{}.applicability"),
                 FE::recordField("external_{}_owner", FE::RecordFormat::DoubleQuoted, "external.{}.owner")}),
            FE::recordListInstances(
                "numerical",
                {FE::recordField("numerical_{}_applicability", FE::RecordFormat::Text, "numerical.{}.applicability"),
                 FE::recordField("numerical_{}_owner", FE::RecordFormat::DoubleQuoted, "numerical.{}.owner")}),
            FE::recordLiteral("complete_energy_record_connected", "true")}};
    return layout;
}

/// R2.132 of an attempt rejected before its balance was staged.
[[nodiscard]] inline const FE::RecordLayout& energyBalanceRejectedRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetEnergyParticipant",
        .message = "complete energy record",
        .diagnostic = "free_surface_complete_energy_record",
        .entries = {
            FE::recordLiteral("status", "rejected"), FE::recordField("transaction_id"), FE::recordField("step"),
            FE::recordField("attempt"), FE::recordField("time_before"), FE::recordField("time_after"),
            FE::recordField("dt"), temporalSchemeLabel(),
            FE::recordField("time_loop_rejection_reason"),
            FE::recordField("ledger_rejection_reason", FE::RecordFormat::ByType, "rejection_reason"),
            FE::recordField("algebraic_state_revision_before"), FE::recordField("snapshot_set_revision_before"),
            FE::recordField("mesh_topology_set_revision_before"),
            FE::recordField("cut_topology_set_revision_before"),
            FE::recordPresence("extension_map_revision_before_available", "extension_map_revision_before"),
            FE::recordFieldOr("extension_map_revision_before", std::uint64_t{0}),
            FE::recordLiteral("physical_endpoint_metadata_available", "false"),
            FE::recordLiteral("topology_event_endpoint_metadata_available", "false"),
            FE::recordField("topology_change_mapped_to_preaccept"), FE::recordLiteral("balance_staged", "false"),
            FE::recordLiteral("trial_balance_values_available", "false"),
            FE::recordField("accepted_stored_energy_change"),
            FE::recordField("accepted_physical_stored_energy_change"),
            FE::recordField("accepted_maintenance_stored_energy_change"),
            FE::recordField("accepted_integrated_physical_dissipation"), FE::recordField("accepted_external_work"),
            FE::recordField("accepted_numerical_work"), FE::recordField("accepted_balance_residual"),
            FE::recordLiteral("accepted_history_contiguous", "true"),
            FE::recordLiteral("complete_energy_attempt_connected", "true")}};
    return layout;
}

/// R2.132 of a step whose balance is not published: its missing requirements.
[[nodiscard]] inline const FE::RecordLayout& energyBalanceUnpublishedRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetEnergyParticipant",
        .message = "complete energy record",
        .diagnostic = "free_surface_complete_energy_record",
        .entries = {
            FE::recordLiteral("status", "not_published"), FE::recordField("step"), FE::recordField("attempt"),
            FE::recordField("preceding_history_complete"), FE::recordLiteral("accepted_history_contiguous", "false"),
            FE::recordField("missing_requirement_count"), FE::recordField("missing_requirements"),
            FE::recordField("aggregation_present"), FE::recordField("aggregation_neutral"),
            FE::recordField("aggregation_rootless"), FE::recordField("aggregation_rooted_row_count"),
            FE::recordField("aggregation_installed_pin_count"),
            FE::recordField("aggregation_maximum_constraint_residual"),
            FE::recordLiteral("complete_energy_record_connected", "false")}};
    return layout;
}

/// R2.132 of a rejected attempt that follows no complete history.
[[nodiscard]] inline const FE::RecordLayout& energyBalanceUnpublishedRejectionRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetEnergyParticipant",
        .message = "complete energy record",
        .diagnostic = "free_surface_complete_energy_record",
        .entries = {
            FE::recordLiteral("status", "not_published"), FE::recordField("step"), FE::recordField("attempt"),
            FE::recordField("time_loop_rejection_reason"), FE::recordLiteral("accepted_history_contiguous", "false"),
            FE::recordLiteral("missing_requirements", "preceding_complete_energy_history"),
            FE::recordLiteral("complete_energy_attempt_connected", "false")}};
    return layout;
}

/// R2.133 of a run that evaluates no residual work.
[[nodiscard]] inline const FE::RecordLayout& residualWorkStageNotEvaluatedRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetEnergyParticipant",
        .message = "residual work stage",
        .diagnostic = "free_surface_residual_work_stage",
        .entries = {FE::recordLiteral("status", "not_evaluated"), FE::recordField("scheme"),
                    FE::recordField("temporal_order"),
                    FE::recordLabel("reason", {{"sample_geometry", "energy_law_sample_geometry_unavailable"}},
                                    "energy_law_or_observation_unavailable", "unevaluated_run")}};
    return layout;
}

/// R2.133 of an attempt that is not evaluated: the run's integrator issues no energy law for it.
[[nodiscard]] inline const FE::RecordLayout& residualWorkStageNotEvaluatedAttemptRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetEnergyParticipant",
        .message = "residual work stage",
        .diagnostic = "free_surface_residual_work_stage",
        .entries = {FE::recordLiteral("status", "not_evaluated_attempt"), FE::recordField("step"),
                    FE::recordField("attempt"),
                    FE::recordLabel("reason", {{"step_change", "energy_law_step_change"},
                                               {"invalid_step", "energy_law_invalid_step"}},
                                    "energy_law_not_issued", "energy_law_absence")}};
    return layout;
}

/// R2.133 of a staged residual work: each work of the list "residual_work" ("<channel>_work").
[[nodiscard]] inline const FE::RecordLayout& residualWorkStageStagedRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetEnergyParticipant",
        .message = "residual work stage",
        .diagnostic = "free_surface_residual_work_stage",
        .entries = {FE::recordLiteral("status", "staged"), FE::recordField("step"), FE::recordField("attempt_index"),
                    FE::recordField("time"), FE::recordField("dt"), FE::recordField("algebraic_state_revision"),
                    FE::recordListInstances("residual_work", {FE::recordField("{}")}),
                    FE::recordLiteral("accepted_state_contribution", "staged_not_published")}};
    return layout;
}

/// R2.133 of a discarded residual work: no accepted-state work.
[[nodiscard]] inline const FE::RecordLayout& residualWorkStageDiscardedRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetEnergyParticipant",
        .message = "residual work stage",
        .diagnostic = "free_surface_residual_work_stage",
        .entries = {FE::recordLiteral("status", "discarded"), FE::recordField("step"),
                    FE::recordField("attempt_index"),
                    FE::recordListInstances("residual_work", {FE::recordLiteral("accepted_state_{}", "0")})}};
    return layout;
}

/// R2.133 of an accepted residual work.
[[nodiscard]] inline const FE::RecordLayout& residualWorkStageAcceptedRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetEnergyParticipant",
        .message = "residual work stage",
        .diagnostic = "free_surface_residual_work_stage",
        .entries = {FE::recordLiteral("status", "accepted"), FE::recordField("step"), FE::recordField("attempt_index"),
                    FE::recordField("time"), FE::recordField("dt"), FE::recordField("algebraic_state_revision"),
                    FE::recordField("maintenance_chain_start_available"),
                    FE::recordField("maintenance_chain_start_matches"),
                    FE::recordField("physical_channel_connection_complete"),
                    FE::recordListInstances("residual_work",
                                            {FE::recordField("accepted_state_{}", FE::RecordFormat::ByType, "{}")}),
                    FE::recordField("complete_energy_record_connected")}};
    return layout;
}

/// R2.145: the maintenance end against the accepted endpoint's algebraic state revision.
[[nodiscard]] inline const FE::RecordLayout& maintenanceAcceptedEndpointConnectionRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetEnergyParticipant",
        .message = "maintenance-to-accepted endpoint connection",
        .diagnostic = "level_set_maintenance_accepted_endpoint_connection",
        .entries = {FE::recordField("step"), FE::recordField("attempt"),
                    FE::recordField("maintenance_endpoint_available"),
                    FE::recordField("maintenance_endpoint_algebraic_state_revision"),
                    FE::recordField("accepted_endpoint_algebraic_state_revision"),
                    FE::recordField("accepted_endpoint_matches_maintenance_end"),
                    FE::recordLiteral("accepted_endpoint_match_scope", "algebraic_state_revision_only"),
                    FE::recordField("subsequent_state_change_requires_separate_work"),
                    FE::recordLiteral("complete_energy_record_connected", "false")}};
    return layout;
}

/// R2.146: the maintenance end against the current accepted group, each energy change with its presence.
[[nodiscard]] inline const FE::RecordLayout& maintenanceCurrentFunctionalEndpointRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetEnergyParticipant",
        .message = "maintenance-to-current functional endpoint",
        .diagnostic = "level_set_maintenance_current_functional_endpoint",
        .entries = {
            FE::recordField("step"), FE::recordField("attempt"), FE::recordField("maintenance_algebraic_state_revision"),
            FE::recordField("current_algebraic_state_revision"), FE::recordField("algebraic_revision_matches"),
            FE::recordField("maintenance_snapshot_set_revision"), FE::recordField("current_snapshot_set_revision"),
            FE::recordField("snapshot_revision_matches"), FE::recordField("maintenance_mesh_topology_set_revision"),
            FE::recordField("current_mesh_topology_set_revision"), FE::recordField("mesh_topology_revision_matches"),
            FE::recordField("maintenance_cut_topology_set_revision"),
            FE::recordField("current_cut_topology_set_revision"), FE::recordField("cut_topology_revision_matches"),
            FE::recordLiteral("cut_topology_source", "accepted_functional_state"),
            FE::recordPresence("maintenance_extension_map_revision_available", "maintenance_extension_map_revision"),
            FE::recordPresence("current_extension_map_revision_available", "current_extension_map_revision"),
            FE::recordFieldOr("maintenance_extension_map_revision", std::uint64_t{0}),
            FE::recordFieldOr("current_extension_map_revision", std::uint64_t{0}),
            FE::recordField("extension_revision_matches"), FE::recordField("kinetic_energy_change_available"),
            FE::recordField("kinetic_energy_change"), FE::recordField("gravitational_energy_change_available"),
            FE::recordField("gravitational_energy_change"), FE::recordField("liquid_gas_surface_energy_change"),
            FE::recordField("solid_liquid_wall_energy_change"),
            FE::recordField("modeled_stored_energy_change_available"), FE::recordField("modeled_stored_energy_change"),
            FE::recordField("unclassified_post_maintenance_work_required"),
            FE::recordField("stored_energy_endpoint_match_available"), FE::recordField("stored_energy_endpoint_match"),
            FE::recordLiteral("complete_energy_record_connected", "false")}};
    return layout;
}

// ---------------------------------------------------------------------------
// Record layouts of the level-set maintenance work ledger (map entries R2.143,
// R2.144, R2.135), printed from the ledger's values by member name
// ---------------------------------------------------------------------------

/// R2.144: a maintenance work row, then one child line per interface with its values before and after the substage.
[[nodiscard]] inline const FE::RecordLayout& levelSetMaintenanceWorkRowRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetMaintenanceWorkLedger",
        .message = "work row",
        .diagnostic = "level_set_maintenance_work",
        .entries = {
            FE::recordField("transaction_id"), FE::recordField("status"), FE::recordField("substage"),
            FE::recordField("step"), FE::recordField("attempt"), FE::recordField("time"), FE::recordField("dt"),
            FE::recordField("declared_stage"), FE::recordField("algebraic_state_revision_before"),
            FE::recordField("algebraic_state_revision_after"), FE::recordField("snapshot_set_revision_before"),
            FE::recordField("snapshot_set_revision_after"), FE::recordField("mesh_topology_set_revision_before"),
            FE::recordField("mesh_topology_set_revision_after"), FE::recordField("cut_topology_set_revision_before"),
            FE::recordField("cut_topology_set_revision_after"),
            FE::recordFieldOr("extension_map_revision_before", std::uint64_t{0}),
            FE::recordFieldOr("extension_map_revision_after", std::uint64_t{0}),
            FE::recordCount("authoritative_functional_count", "interfaces"),
            FE::recordLiteral("numerical_work_sign", "potential_after_minus_before"),
            FE::recordField("numerical_work"), FE::recordField("accepted_numerical_work"),
            FE::recordPresence("modeled_energy_work_available", "modeled_energy_numerical_work"),
            FE::recordFieldOr("modeled_energy_numerical_work", FE::Real{0.0}),
            FE::recordFieldOr("accepted_modeled_energy_numerical_work", FE::Real{0.0}),
            FE::recordLabel("modeled_energy_classification", {{"transport", "physical_transport_change"}},
                            "numerical_maintenance_change", "substage"),
            FE::recordLiteral("legacy_account_scope", "maintenance_surface_wall_volume_potential"),
            FE::recordLiteral("modeled_account_scope", "kinetic_gravitational_surface_young_wall"),
            FE::recordLiteral("complete_time_discrete_energy_identity", "false"),
            FE::recordChildren(
                "interfaces", "level_set_maintenance_work_interface", {"transaction_id", "substage", "step", "attempt"},
                {FE::recordField("interface_marker", FE::RecordFormat::ByType, "before.interface_marker"),
                 FE::recordField("before_snapshot_revision", FE::RecordFormat::ByType, "before.snapshot_revision"),
                 FE::recordField("after_snapshot_revision", FE::RecordFormat::ByType, "after.snapshot_revision"),
                 FE::recordField("before_mesh_topology_revision", FE::RecordFormat::ByType,
                                 "before.mesh_topology_revision"),
                 FE::recordField("after_mesh_topology_revision", FE::RecordFormat::ByType,
                                 "after.mesh_topology_revision"),
                 FE::recordField("before_cut_topology_revision", FE::RecordFormat::ByType,
                                 "before.cut_topology_revision"),
                 FE::recordField("after_cut_topology_revision", FE::RecordFormat::ByType,
                                 "after.cut_topology_revision"),
                 FE::recordField("before_liquid_volume", FE::RecordFormat::ByType, "before.active_measure"),
                 FE::recordField("after_liquid_volume", FE::RecordFormat::ByType, "after.active_measure"),
                 FE::recordField("before_liquid_gas_area", FE::RecordFormat::ByType, "before.liquid_gas_area"),
                 FE::recordField("after_liquid_gas_area", FE::RecordFormat::ByType, "after.liquid_gas_area"),
                 FE::recordField("before_wetted_wall_area", FE::RecordFormat::ByType, "before.wetted_wall_area"),
                 FE::recordField("after_wetted_wall_area", FE::RecordFormat::ByType, "after.wetted_wall_area"),
                 FE::recordField("before_contact_measure", FE::RecordFormat::ByType, "before.contact_measure"),
                 FE::recordField("after_contact_measure", FE::RecordFormat::ByType, "after.contact_measure"),
                 FE::recordField("before_surface_energy", FE::RecordFormat::ByType, "before.surface_energy"),
                 FE::recordField("after_surface_energy", FE::RecordFormat::ByType, "after.surface_energy"),
                 FE::recordField("before_young_wall_energy", FE::RecordFormat::ByType, "before.young_wall_energy"),
                 FE::recordField("after_young_wall_energy", FE::RecordFormat::ByType, "after.young_wall_energy"),
                 FE::recordField("before_volume_constraint_potential", FE::RecordFormat::ByType,
                                 "before.volume_constraint_potential"),
                 FE::recordField("after_volume_constraint_potential", FE::RecordFormat::ByType,
                                 "after.volume_constraint_potential"),
                 FE::recordField("before_total_potential", FE::RecordFormat::ByType, "before.total_potential"),
                 FE::recordField("after_total_potential", FE::RecordFormat::ByType, "after.total_potential"),
                 FE::recordGroup(
                     FE::recordAllPresent({"before.modeled_stored_energy", "after.modeled_stored_energy"}),
                     {FE::recordField("before_kinetic_energy", FE::RecordFormat::ByType, "before.kinetic_energy"),
                      FE::recordField("after_kinetic_energy", FE::RecordFormat::ByType, "after.kinetic_energy"),
                      FE::recordField("before_gravitational_energy", FE::RecordFormat::ByType,
                                      "before.gravitational_energy"),
                      FE::recordField("after_gravitational_energy", FE::RecordFormat::ByType,
                                      "after.gravitational_energy"),
                      FE::recordField("before_gravitational_potential_power", FE::RecordFormat::ByType,
                                      "before.gravitational_potential_power"),
                      FE::recordField("after_gravitational_potential_power", FE::RecordFormat::ByType,
                                      "after.gravitational_potential_power"),
                      FE::recordField("before_modeled_stored_energy", FE::RecordFormat::ByType,
                                      "before.modeled_stored_energy"),
                      FE::recordField("after_modeled_stored_energy", FE::RecordFormat::ByType,
                                      "after.modeled_stored_energy")}),
                 FE::recordGroup(
                     FE::recordAllPresent(
                         {"before.surface_wall_potential_power", "after.surface_wall_potential_power"}),
                     {FE::recordField("before_surface_wall_potential_power", FE::RecordFormat::ByType,
                                      "before.surface_wall_potential_power"),
                      FE::recordField("after_surface_wall_potential_power", FE::RecordFormat::ByType,
                                      "after.surface_wall_potential_power"),
                      FE::recordField("before_volume_constraint_potential_power", FE::RecordFormat::ByType,
                                      "before.volume_constraint_potential_power"),
                      FE::recordField("after_volume_constraint_potential_power", FE::RecordFormat::ByType,
                                      "after.volume_constraint_potential_power")}),
                 FE::recordGroup(
                     FE::recordAllPresent(
                         {"before.bulk_viscous_dissipation_rate", "after.bulk_viscous_dissipation_rate"}),
                     {FE::recordField("before_bulk_viscous_dissipation_rate", FE::RecordFormat::ByType,
                                      "before.bulk_viscous_dissipation_rate"),
                      FE::recordField("after_bulk_viscous_dissipation_rate", FE::RecordFormat::ByType,
                                      "after.bulk_viscous_dissipation_rate")}),
                 FE::recordGroup(
                     FE::recordAllPresent({"before.external_pressure_power", "after.external_pressure_power"}),
                     {FE::recordField("before_external_pressure_power", FE::RecordFormat::ByType,
                                      "before.external_pressure_power"),
                      FE::recordField("after_external_pressure_power", FE::RecordFormat::ByType,
                                      "after.external_pressure_power")})})}};
    return layout;
}

/// R2.143: a maintenance work attempt, with its modeled-energy change per substage.
[[nodiscard]] inline const FE::RecordLayout& levelSetMaintenanceWorkAttemptRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetMaintenanceWorkLedger",
        .message = "work attempt",
        .diagnostic = "level_set_maintenance_work_attempt",
        .entries = {
            FE::recordField("transaction_id"), FE::recordField("status"), FE::recordField("step"),
            FE::recordField("attempt"), FE::recordField("time"), FE::recordField("dt"),
            FE::recordField("declared_stage"), FE::recordFieldOr("extension_map_revision", std::uint64_t{0}),
            FE::recordField("row_count"), FE::recordField("numerical_work"), FE::recordField("accepted_numerical_work"),
            FE::recordPresence("modeled_energy_work_available", "modeled_energy_numerical_work"),
            FE::recordFieldOr("modeled_energy_numerical_work", FE::Real{0.0}),
            FE::recordFieldOr("accepted_modeled_energy_numerical_work", FE::Real{0.0}),
            FE::recordLabel("accepted_account_publication", {{"accepted", "accepted_rows"}}, "zero_for_rejection",
                            "status"),
            FE::recordLiteral("physical_transport_excluded_from_numerical_maintenance", "true"),
            FE::recordInstances(
                {"transport", "limiting", "reinitialization", "geometry_reconciliation", "global_correction",
                 "numerical_maintenance_total"},
                {FE::recordField("{}_row_count", FE::RecordFormat::ByType, "{}.row_count"),
                 FE::recordPresence("{}_modeled_energy_available", "{}.modeled_energy_change"),
                 FE::recordFieldOr("{}_modeled_energy_change", FE::Real{0.0}, FE::RecordFormat::ByType,
                                   "{}.modeled_energy_change"),
                 FE::recordFieldOr("accepted_{}_modeled_energy_change", FE::Real{0.0}, FE::RecordFormat::ByType,
                                   "{}.accepted_modeled_energy_change")}),
            FE::recordLiteral("complete_time_discrete_energy_identity", "false")}};
    return layout;
}

/// R2.135: the accepted-step maintenance energy account, with its substages, its three endpoints (each printed in
/// full only when present) and its two endpoint residuals.
[[nodiscard]] inline const FE::RecordLayout& levelSetMaintenanceAcceptedStepEnergyRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "LevelSetMaintenanceWorkLedger",
        .message = "accepted-step energy account",
        .diagnostic = "level_set_maintenance_accepted_step_energy",
        .entries = {
            FE::recordField("step"), FE::recordField("attempt"), FE::recordField("time"), FE::recordField("dt"),
            FE::recordField("transaction_count"), FE::recordField("row_count"),
            FE::recordLiteral("physical_transport_excluded_from_numerical_maintenance", "true"),
            FE::recordInstances(
                {"transport", "limiting", "reinitialization", "geometry_reconciliation", "global_correction",
                 "numerical_maintenance_total"},
                {FE::recordField("{}_row_count", FE::RecordFormat::ByType, "{}.row_count"),
                 FE::recordPresence("{}_modeled_energy_available", "{}.accepted_modeled_energy_change"),
                 FE::recordFieldOr("accepted_{}_modeled_energy_change", FE::Real{0.0}, FE::RecordFormat::ByType,
                                   "{}.accepted_modeled_energy_change")}),
            FE::recordInstances(
                {"maintenance_start", "post_transport", "maintenance_end"},
                {FE::recordPresence("{}_available", "{}.algebraic_state_revision"),
                 FE::recordGroup(
                     FE::recordPresent("{}.algebraic_state_revision"),
                     {FE::recordField("{}_algebraic_state_revision", FE::RecordFormat::ByType,
                                      "{}.algebraic_state_revision"),
                      FE::recordField("{}_snapshot_set_revision", FE::RecordFormat::ByType, "{}.snapshot_set_revision"),
                      FE::recordField("{}_mesh_topology_set_revision", FE::RecordFormat::ByType,
                                      "{}.mesh_topology_set_revision"),
                      FE::recordField("{}_cut_topology_set_revision", FE::RecordFormat::ByType,
                                      "{}.cut_topology_set_revision"),
                      FE::recordFieldOr("{}_extension_map_revision", std::uint64_t{0}, FE::RecordFormat::ByType,
                                        "{}.extension_map_revision"),
                      FE::recordPresence("{}_modeled_energy_available", "{}.modeled_stored_energy"),
                      FE::recordPresence("{}_gravitational_potential_power_available",
                                         "{}.gravitational_potential_power"),
                      FE::recordPresence("{}_surface_wall_potential_power_available",
                                         "{}.surface_wall_potential_power"),
                      FE::recordPresence("{}_bulk_viscous_dissipation_available", "{}.bulk_viscous_dissipation_rate"),
                      FE::recordPresence("{}_external_pressure_power_available", "{}.external_pressure_power"),
                      FE::recordFieldOr("{}_kinetic_energy", FE::Real{0.0}, FE::RecordFormat::ByType,
                                        "{}.kinetic_energy"),
                      FE::recordFieldOr("{}_gravitational_energy", FE::Real{0.0}, FE::RecordFormat::ByType,
                                        "{}.gravitational_energy"),
                      FE::recordFieldOr("{}_gravitational_potential_power", FE::Real{0.0}, FE::RecordFormat::ByType,
                                        "{}.gravitational_potential_power"),
                      FE::recordField("{}_liquid_gas_surface_energy", FE::RecordFormat::ByType,
                                      "{}.liquid_gas_surface_energy"),
                      FE::recordField("{}_solid_liquid_wall_energy", FE::RecordFormat::ByType,
                                      "{}.solid_liquid_wall_energy"),
                      FE::recordFieldOr("{}_surface_wall_potential_power", FE::Real{0.0}, FE::RecordFormat::ByType,
                                        "{}.surface_wall_potential_power"),
                      FE::recordFieldOr("{}_volume_constraint_potential_power", FE::Real{0.0},
                                        FE::RecordFormat::ByType, "{}.volume_constraint_potential_power"),
                      FE::recordFieldOr("{}_bulk_viscous_dissipation_rate", FE::Real{0.0}, FE::RecordFormat::ByType,
                                        "{}.bulk_viscous_dissipation_rate"),
                      FE::recordFieldOr("{}_external_pressure_power", FE::Real{0.0}, FE::RecordFormat::ByType,
                                        "{}.external_pressure_power"),
                      FE::recordFieldOr("{}_modeled_stored_energy", FE::Real{0.0}, FE::RecordFormat::ByType,
                                        "{}.modeled_stored_energy")})}),
            FE::recordPresence("physical_transport_endpoint_residual_available",
                               "physical_transport_endpoint_residual"),
            FE::recordFieldOr("physical_transport_endpoint_residual", FE::Real{0.0}),
            FE::recordPresence("numerical_maintenance_endpoint_residual_available",
                               "numerical_maintenance_endpoint_residual"),
            FE::recordFieldOr("numerical_maintenance_endpoint_residual", FE::Real{0.0}),
            FE::recordLiteral("complete_time_discrete_energy_identity", "false")}};
    return layout;
}

// ---------------------------------------------------------------------------
// Record layout of the physical endpoint channels of the accepted-step
// maintenance account (map entry R2.139), printed from the channels' values
// (post::maintenancePhysicalEndpointChannels) and the preceding accepted group
// ---------------------------------------------------------------------------

/// R2.139: the account's step and post-transport endpoint after the preceding accepted group, then each channel and
/// each residual work ("residual_work") with its presence, an absent one printing 0.
[[nodiscard]] inline const FE::RecordLayout& levelSetMaintenancePhysicalEndpointChannelsRecordLayout()
{
    static const std::vector<FE::RecordEntry> channel{FE::recordPresence("{}_available", "{}"),
                                                      FE::recordFieldOr("{}", FE::Real{0.0})};
    static const FE::RecordLayout layout{
        .owner = "LevelSetEnergyBalance",
        .message = "maintenance physical endpoint channels",
        .diagnostic = "level_set_maintenance_physical_endpoint_channels",
        .entries = {
            FE::recordField("step"), FE::recordField("attempt"), FE::recordField("time"), FE::recordField("dt"),
            FE::recordField("preceding_accepted_step"), FE::recordField("preceding_accepted_time"),
            FE::recordField("preceding_state_revision"), FE::recordField("preceding_snapshot_set_revision"),
            FE::recordField("preceding_mesh_topology_set_revision"),
            FE::recordField("preceding_cut_topology_set_revision"),
            FE::recordPresence("preceding_extension_map_revision_available", "preceding_extension_map_revision"),
            FE::recordFieldOr("preceding_extension_map_revision", std::uint64_t{0}),
            FE::recordField("preceding_functional_count"), FE::recordField("preceding_surface_wall_energy"),
            FE::recordField("post_transport_algebraic_state_revision", FE::RecordFormat::ByType,
                            "post_transport.algebraic_state_revision"),
            FE::recordField("post_transport_snapshot_set_revision", FE::RecordFormat::ByType,
                            "post_transport.snapshot_set_revision"),
            FE::recordField("post_transport_mesh_topology_set_revision", FE::RecordFormat::ByType,
                            "post_transport.mesh_topology_set_revision"),
            FE::recordField("post_transport_cut_topology_set_revision", FE::RecordFormat::ByType,
                            "post_transport.cut_topology_set_revision"),
            FE::recordFieldOr("post_transport_extension_map_revision", std::uint64_t{0}, FE::RecordFormat::ByType,
                              "post_transport.extension_map_revision"),
            FE::recordPresence("active_volume_owner_available", "owner_interface_marker"),
            FE::recordFieldOr("active_volume_owner_interface_marker", std::int64_t{-1}, FE::RecordFormat::ByType,
                              "owner_interface_marker"),
            FE::recordInstances({"preceding_gravitational_energy", "surface_wall_energy_change",
                                 "surface_transport_coupling_work", "gravitational_energy_change",
                                 "gravitational_transport_coupling_work", "bulk_viscous_dissipation_rate",
                                 "external_pressure_work"},
                                channel),
            FE::recordListInstances("residual_work", channel),
            FE::recordLiteral("complete_energy_record_connected", "false")}};
    return layout;
}

// ---------------------------------------------------------------------------
// Record layout of the accepted two-fluid interface record (map entry R1.9),
// printed from the two-fluid stage records' interface state values
// ---------------------------------------------------------------------------

/// The two phases of a two-fluid interface, in print and check order.
inline constexpr std::array<std::string_view, 2> kTwoFluidPhaseNames{"negative", "positive"};

/// R1.9: one accepted two-fluid interface, its two phases, the prescribed
/// jumps, the momentum reconciliation and the solve numerics, each group
/// printed in full only when present (the values of
/// FE::level_set::twoSidedStageRecordValues).
[[nodiscard]] inline const FE::RecordLayout& twoFluidInterfaceRecordLayout()
{
    constexpr auto B = FE::RecordFormat::ByType;
    static const FE::RecordLayout layout{
        .owner = "TwoFluidStageRecords",
        .message = "accepted two-fluid interface diagnostics",
        .diagnostic = "two_fluid_interface_history",
        .entries = {
            FE::recordLiteral("semantics", "operator_stage"), FE::recordField("scheme", FE::RecordFormat::Quoted),
            FE::recordField("accepted_step"), FE::recordField("attempt"), FE::recordField("state_time"),
            FE::recordField("interface_marker"), FE::recordField("snapshot_revision"),
            FE::recordFieldOrText("transient_penalty_effective_dt", "not_applicable"),
            FE::recordField("interface_quadrature_points"), FE::recordField("interface_measure"),
            FE::recordComponents(3, {FE::recordField("interface_normal_integral")}),
            FE::recordField("velocity_jump_sq"), FE::recordField("velocity_jump_normal_sq"),
            FE::recordField("velocity_jump_tangential_sq"), FE::recordField("negative_normal_flux"),
            FE::recordField("positive_normal_flux"), FE::recordField("normal_flux_jump"),
            FE::recordField("negative_mass_flux"), FE::recordField("positive_mass_flux"),
            FE::recordField("mean_pressure_jump"), FE::recordField("pressure_jump_sq"),
            FE::recordField("pressure_jump_integral"), FE::recordField("traction_jump_sq"),
            FE::recordField("traction_jump_normal_integral"),
            FE::recordComponents(3, {FE::recordField("negative_traction_integral")}),
            FE::recordComponents(3, {FE::recordField("positive_traction_integral")}),
            FE::recordComponents(3, {FE::recordField("traction_jump_integral")}),
            FE::recordField("viscous_traction_jump_sq"),
            FE::recordComponents(3, {FE::recordField("negative_viscous_traction_integral")}),
            FE::recordComponents(3, {FE::recordField("positive_viscous_traction_integral")}),
            FE::recordComponents(3, {FE::recordField("viscous_traction_jump_integral")}),
            FE::recordField("surface_energy_work"), FE::recordField("nitsche_consistency_work"),
            FE::recordField("nitsche_adjoint_work"), FE::recordField("nitsche_penalty_work"),
            FE::recordInstances(
                {kTwoFluidPhaseNames.begin(), kTwoFluidPhaseNames.end()},
                {FE::recordField("{}_phase_quadrature_points", FE::RecordFormat::ByType, "{}.quadrature_point_count"),
                 FE::recordField("{}_density", FE::RecordFormat::ByType, "{}.density"),
                 FE::recordField("{}_volume", FE::RecordFormat::ByType, "{}.volume"),
                 FE::recordField("{}_mass", FE::RecordFormat::ByType, "{}.mass"),
                 FE::recordComponents(3, {FE::recordField("{}_momentum", FE::RecordFormat::ByType, "{}.momentum")}),
                 FE::recordComponents(
                     3, {FE::recordField("{}_mean_velocity", FE::RecordFormat::ByType, "{}.mean_velocity")}),
                 FE::recordField("{}_maximum_quadrature_speed", FE::RecordFormat::ByType,
                                 "{}.maximum_quadrature_speed"),
                 FE::recordField("{}_kinetic_energy", FE::RecordFormat::ByType, "{}.kinetic_energy"),
                 FE::recordField("{}_pressure_integral", FE::RecordFormat::ByType, "{}.pressure_integral"),
                 FE::recordField("{}_mean_pressure", FE::RecordFormat::ByType, "{}.mean_pressure"),
                 FE::recordField("{}_pressure_squared_integral", FE::RecordFormat::ByType,
                                 "{}.pressure_squared_integral"),
                 FE::recordComponents(3, {FE::recordField("{}_pressure_gradient_integral", FE::RecordFormat::ByType,
                                                          "{}.pressure_gradient_integral")}),
                 FE::recordComponents(3, {FE::recordField("{}_body_force_density_integral", FE::RecordFormat::ByType,
                                                          "{}.body_force_density_integral")}),
                 FE::recordComponents(3, {FE::recordField("{}_hydrostatic_residual_integral",
                                                          FE::RecordFormat::ByType,
                                                          "{}.hydrostatic_residual_integral")}),
                 FE::recordField("{}_hydrostatic_residual_sq", FE::RecordFormat::ByType,
                                 "{}.hydrostatic_residual_squared")}),
            FE::recordPresence("prescribed_pressure_jump_applicable", "prescribed_pressure_jump_error_sq"),
            FE::recordGroup(FE::recordPresent("prescribed_pressure_jump_error_sq"),
                            {FE::recordField("prescribed_pressure_jump_target"),
                             FE::recordField("prescribed_pressure_jump_error_sq")}),
            FE::recordPresence("prescribed_viscous_traction_jump_applicable",
                               "prescribed_viscous_traction_jump_error_sq"),
            FE::recordGroup(FE::recordPresent("prescribed_viscous_traction_jump_error_sq"),
                            {FE::recordComponents(3, {FE::recordField("prescribed_viscous_traction_jump_target")}),
                             FE::recordField("prescribed_viscous_traction_jump_error_sq")}),
            FE::recordPresence("prescribed_stress_jump_residual_applicable", "prescribed_stress_jump_residual_sq"),
            FE::recordGroup(FE::recordPresent("prescribed_stress_jump_residual_sq"),
                            {FE::recordField("prescribed_stress_jump_residual_sq")}),
            FE::recordPresence("momentum_reconciliation_applicable", "audit.corrected_snapshot_revision"),
            FE::recordGroup(
                FE::recordPresent("audit.corrected_snapshot_revision"),
                {FE::recordField("corrected_snapshot_revision", B, "audit.corrected_snapshot_revision"),
                 FE::recordField("raw_algebraic_revision", B, "audit.raw_algebraic_revision"),
                 FE::recordField("corrected_algebraic_revision", B, "audit.corrected_algebraic_revision"),
                 FE::recordField("momentum_relative_tolerance", B, "audit.relative_tolerance"),
                 FE::recordLiteral("velocity_update_applied", "false"),
                 FE::recordField("negative_momentum_delta_norm", B, "audit.negative.delta_norm"),
                 FE::recordField("negative_allowed_momentum_delta", B, "audit.negative.allowed_delta"),
                 FE::recordField("positive_momentum_delta_norm", B, "audit.positive.delta_norm"),
                 FE::recordField("positive_allowed_momentum_delta", B, "audit.positive.allowed_delta"),
                 FE::recordLiteral("momentum_reconciliation_satisfied", "true")}),
            FE::recordPresence("accepted_stage_numerics_applicable", "solve.nonlinear.converged"),
            FE::recordGroup(
                FE::recordPresent("solve.nonlinear.converged"),
                {FE::recordField("nonlinear_converged", B, "solve.nonlinear.converged"),
                 FE::recordField("nonlinear_iterations", B, "solve.nonlinear.iterations"),
                 FE::recordField("nonlinear_initial_residual_norm", B, "solve.nonlinear.initial_residual_norm"),
                 FE::recordField("nonlinear_final_residual_norm", B, "solve.nonlinear.final_residual_norm"),
                 FE::recordField("nonlinear_reason", FE::RecordFormat::Quoted, "solve.nonlinear.reason"),
                 FE::recordField("linear_converged", B, "solve.linear.converged"),
                 FE::recordField("linear_iterations", B, "solve.linear.iterations"),
                 FE::recordField("linear_relative_residual", B, "solve.linear.relative_residual"),
                 FE::recordField("linear_reason", FE::RecordFormat::Quoted, "solve.linear.reason"),
                 FE::recordField("blockschur_outer_iterations", B, "solve.linear.outer_iterations"),
                 FE::recordField("negative_velocity_aggregate_dofs", B, "negative_velocity.aggregate_dofs"),
                 FE::recordField("negative_pressure_aggregate_dofs", B, "negative_pressure.aggregate_dofs"),
                 FE::recordField("positive_velocity_aggregate_dofs", B, "positive_velocity.aggregate_dofs"),
                 FE::recordField("positive_pressure_aggregate_dofs", B, "positive_pressure.aggregate_dofs"),
                 // Fixed fields of the shared coupled solve (the WP-10 capability-boundary contract reads them).
                 FE::recordLiteral("pressure_stabilization_work", "unavailable"),
                 FE::recordLiteral("phase_iteration_scope", "shared_coupled_solve")})}};
    return layout;
}

/// The refusal texts of the two-fluid momentum reconciliation, the FE
/// phase-integral audit of each phase's momentum across conservative-phase
/// maintenance (FE level_set::auditPhaseIntegral).
inline constexpr FE::level_set::PhaseIntegralAuditTexts twoFluidPhaseIntegralAuditTexts{
    .invalid_side_states = "incompressible two-fluid momentum reconciliation received invalid phase states",
    .side_invalid = "incompressible two-fluid momentum reconciliation phase record is invalid",
    .delta_inconsistent = "incompressible two-fluid momentum reconciliation delta is inconsistent",
    .side_gate_inconsistent = "incompressible two-fluid momentum reconciliation phase gate is inconsistent",
    .provenance_invalid = "incompressible two-fluid momentum reconciliation provenance is invalid",
    .metadata_invalid = "incompressible two-fluid momentum reconciliation metadata is invalid",
    .verdict_inconsistent = "incompressible two-fluid momentum reconciliation aggregate gate is inconsistent"};

// ---------------------------------------------------------------------------
// The owner's texts of the two-fluid accepted-stage group (FE level_set
// TwoSidedStageTexts, TwoSidedStageParticipantTexts, PhaseIntegralBatchTexts)
// ---------------------------------------------------------------------------

/// FE::level_set::TwoSidedStageDeclaration::fields of the group, in order:
/// each phase's velocity and pressure, the negative phase first.
struct TwoFluidStageSlot {
    enum : std::size_t { negative_velocity, negative_pressure, positive_velocity, positive_pressure, count };
};
/// The names of the group's field slots, in TwoFluidStageSlot order.
inline constexpr std::array<std::string_view, 4> kTwoFluidStageSlotNames{
    "negative_velocity", "negative_pressure", "positive_velocity", "positive_pressure"};

/// The unknown fields of a two-fluid system in solver order (the builder's
/// solver-layout contract): the level set, the phase indicator, the two
/// velocities and the two pressures.
struct TwoFluidUnknownField {
    enum : FE::FieldId {
        level_set, phase_indicator, negative_velocity, positive_velocity, negative_pressure, positive_pressure, count
    };
};
/// The components and solver role of each unknown field, in
/// TwoFluidUnknownField order (0 components: the spatial dimension).
inline constexpr std::array<FE::systems::UnknownFieldOrderEntry, TwoFluidUnknownField::count>
    kTwoFluidUnknownFieldOrder{{{1}, {1}, {0}, {0},
                                {1, FE::systems::SolverRole::Constraint}, {1, FE::systems::SolverRole::Constraint}}};

/// The staging texts of a supplied interface state and of its phases and
/// prescribed-target errors (the record's provenance check and the record
/// catalogue's check steps share them).
inline constexpr const char* kTwoFluidSuppliedInterfaceStateText =
    "FESystem::stageTwoFluidAcceptedStageDiagnostics: supplied interface state violates its declaration, snapshot, "
    "raw identity, or applicability contract";
inline constexpr const char* kTwoFluidSuppliedPhaseStateText =
    "FESystem::stageTwoFluidAcceptedStageDiagnostics: supplied phase state or prescribed-target error is invalid";

/// The install, staging, binding, commit and evaluation texts of the group,
/// its record layout (R1.9) and the shared-solve reasons of its evidence.
[[nodiscard]] inline const FE::level_set::TwoSidedStageTexts& twoFluidStageTexts()
{
    using Remote = FE::systems::RemoteRankFailure::Kind;
    using FE::systems::record_support::wordConsensusTexts;
    static const FE::level_set::TwoSidedStageTexts texts{
        .declarations_closed = "FESystem::declareTwoFluidAcceptedStageDiagnostics: declarations must be complete "
                               "before setup or any stage/history transaction",
        .declaration_invalid = "FESystem::declareTwoFluidAcceptedStageDiagnostics: declaration metadata and "
                               "material/interface coefficients are invalid",
        .field_unknown = "FESystem::declareTwoFluidAcceptedStageDiagnostics: every declared field must already exist",
        .fields_not_distinct =
            "FESystem::declareTwoFluidAcceptedStageDiagnostics: phase and level-set fields must be distinct",
        .field_shapes = "FESystem::declareTwoFluidAcceptedStageDiagnostics: field roles and dimensions do not "
                        "describe two unknown velocity/pressure pairs and one scalar level set",
        .conflicting_owner =
            "FESystem::declareTwoFluidAcceptedStageDiagnostics: interface marker already has a conflicting owner",
        .stage_invalid = "FESystem::stageTwoFluidAcceptedStageDiagnostics: setup, operator-stage metadata, pending "
                         "state, or declaration coverage is invalid",
        .stage_end_time = "FESystem::stageTwoFluidAcceptedStageDiagnostics: step end does not match start plus dt",
        .stage_endpoint_times =
            "FESystem::stageTwoFluidAcceptedStageDiagnostics: endpoint schemes require endpoint state/rate times",
        .stage_capture_times =
            "FESystem::stageTwoFluidAcceptedStageDiagnostics: generalized-alpha times do not match their coordinates",
        .stage_derivative_unknown =
            "FESystem::stageTwoFluidAcceptedStageDiagnostics: derivative metadata names an unknown field",
        .stage_geometry = "FESystem::stageTwoFluidAcceptedStageDiagnostics: live geometry does not match the "
                          "operator-stage observation",
        .stage_supplied_state = kTwoFluidSuppliedInterfaceStateText,
        .stage_words = {.phase = "FESystem::stageTwoFluidAcceptedStageDiagnostics/preflight",
                        .remote_failure = "FESystem::stageTwoFluidAcceptedStageDiagnostics: another active "
                                          "communicator rank rejected the stage",
                        .remote_kind = Remote::InvalidArgument,
                        .opaque_words = "FESystem::stageTwoFluidAcceptedStageDiagnostics: distributed "
                                        "declarations may not contain opaque callbacks",
                        .word_count = "FESystem::stageTwoFluidAcceptedStageDiagnostics: consensus token "
                                      "sequence exceeds the MPI count range",
                        .consensus = wordConsensusTexts("FESystem::stageTwoFluidAcceptedStageDiagnostics/consensus")},
        .stage_reserve_phase = "FESystem::stageTwoFluidAcceptedStageDiagnostics/reserve",
        .stage_reserve_remote = "FESystem::stageTwoFluidAcceptedStageDiagnostics: another active communicator rank "
                                "could not stage the complete group",
        .stage_reserve_overflow =
            "FESystem::stageTwoFluidAcceptedStageDiagnostics: accepted history size would overflow",
        .audit_coverage = "FESystem::bindPendingTwoFluidMomentumReconciliations: pending group or required "
                          "reconciliation coverage is invalid",
        .audit_bound = "FESystem::bindPendingTwoFluidMomentumReconciliations: pending group is already bound",
        .audit_prefix = "FESystem::bindPendingTwoFluidMomentumReconciliations: ",
        .audit_mismatch = "FESystem::bindPendingTwoFluidMomentumReconciliations: reconciliation does not match the "
                          "pending raw stage or failed its phasewise gate",
        .audit_words = {.phase = "FESystem::bindPendingTwoFluidMomentumReconciliations/preflight",
                        .remote_failure = "FESystem::bindPendingTwoFluidMomentumReconciliations: another active "
                                          "communicator rank rejected the binding",
                        .remote_kind = Remote::InvalidArgument,
                        .opaque_words = "FESystem::bindPendingTwoFluidMomentumReconciliations: distributed "
                                        "bindings may not contain opaque callbacks",
                        .word_count = "FESystem::bindPendingTwoFluidMomentumReconciliations: consensus token "
                                      "sequence exceeds the MPI count range",
                        .consensus =
                            wordConsensusTexts("FESystem::bindPendingTwoFluidMomentumReconciliations/consensus")},
        .audit_texts = twoFluidPhaseIntegralAuditTexts,
        .evidence_coverage = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: pending group or required "
                             "numerical-evidence coverage is invalid",
        .evidence_bound = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: pending group is already bound",
        .evidence_unexpected_field = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: unexpected aggregation "
                                     "field for a required interface marker",
        .evidence_duplicate = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: duplicate or wrong-side "
                              "aggregation evidence for a required phase field",
        .evidence_incomplete = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: required velocity/pressure "
                               "aggregation evidence is incomplete",
        .evidence_geometry = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: phase aggregation reports do not "
                             "share one canonical geometry identity",
        .aggregation_texts = {.geometry_mismatch = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: aggregation "
                                                   "geometry identity does not certify the pending interface source "
                                                   "state",
                              .transition_invalid = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: aggregation "
                                                    "topology-transition volumes are invalid",
                              .guards_invalid = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: aggregation "
                                                "guards or canonical counts are invalid",
                              .transition_end_mismatch = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: "
                                                         "aggregation topology transition does not end at the "
                                                         "report geometry identity"},
        .telemetry_texts = {.nonlinear_invalid = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: nonlinear "
                                                 "solve evidence is invalid or unconverged",
                            .linear_invalid = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: linear solve "
                                              "evidence is invalid, unjustifiably unattempted, unconverged, or "
                                              "numerically broken down"},
        .evidence_words = {.phase = "FESystem::bindPendingTwoFluidAcceptedStageNumerics/preflight",
                           .remote_failure = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: another active "
                                             "communicator rank rejected the numerical-evidence binding",
                           .remote_kind = Remote::InvalidArgument,
                           .opaque_words = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: distributed "
                                           "bindings may not contain opaque callbacks",
                           .word_count = "FESystem::bindPendingTwoFluidAcceptedStageNumerics: consensus token "
                                         "sequence exceeds the MPI count range",
                           .consensus =
                               wordConsensusTexts("FESystem::bindPendingTwoFluidAcceptedStageNumerics/consensus")},
        .stabilization_coefficient = "pressure_stabilization_coefficient",
        .stabilization_reason = "not_separately_resolved_by_coupled_operator",
        .iteration_reason = "not_individually_resolved_by_shared_coupled_backend",
        .commit_admissible =
            "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: accepted metadata or setup is invalid",
        .commit_pending = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: pending group no longer matches "
                          "its declaration or shared stage, or required momentum/numerical evidence is missing",
        .commit_audit_prefix = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: ",
        .commit_audit = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: momentum reconciliation does not "
                        "certify the pending raw stage",
        .commit_evidence = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: phase numerical evidence no "
                           "longer matches its declaration or shared-solve scope",
        .commit = {.busy = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: pending group or transaction "
                           "state is incomplete",
                   .incomplete_group = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: pending group or "
                                       "transaction state is incomplete",
                   .stamp_mismatch = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: accepted "
                                     "step/time/dt do not match the pending stage",
                   .incomplete_history = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: accepted history "
                                         "contains an incomplete group",
                   .step_order =
                       "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: accepted history step must be monotone",
                   .time_order =
                       "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: accepted history time must be monotone",
                   .replay_differs = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: an accepted step "
                                     "cannot be replayed with different diagnostics or provenance",
                   .unreserved = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: staging did not reserve "
                                 "allocation-free publication",
                   .preflight = {.phase = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics/preflight",
                                 .remote_failure = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: another "
                                                   "active communicator rank rejected publication",
                                 .remote_kind = Remote::InvalidArgument,
                                 .opaque_words = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: "
                                                 "distributed history may not contain opaque callbacks",
                                 .word_count = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: consensus "
                                               "token sequence exceeds the MPI count range",
                                 .consensus = wordConsensusTexts(
                                     "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics/consensus")},
                   .publish_phase = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics/publish",
                   .publish_remote = "FESystem::commitPendingTwoFluidAcceptedStageDiagnostics: another active "
                                     "communicator rank failed publication"},
        .record_layout = twoFluidInterfaceRecordLayout(),
        .evaluation = {
            .coverage_differs = "[svMultiPhysics::Application] Two-fluid diagnostic declaration coverage differs "
                                "across the FE communicator.",
            .inputs_differ = "[svMultiPhysics::Application] Two-fluid stage diagnostics require an authoritative cut "
                             "context and a communicator-consistent stage solution.",
            .coefficient_words_differ = "[svMultiPhysics::Application] Two-fluid diagnostic coefficients differ "
                                        "across the FE communicator.",
            .snapshot = {.missing = "[svMultiPhysics::Application] Two-fluid stage diagnostics cannot resolve the "
                                    "declared authoritative snapshot for marker {}.",
                         .revision_differs = "[svMultiPhysics::Application] Two-fluid snapshot revision differs "
                                             "across the FE communicator.",
                         .stale = "[svMultiPhysics::Application] Two-fluid geometry snapshot is stale or incomplete "
                                  "on at least one rank for marker {}."},
            .evaluation_failed = "[svMultiPhysics::Application] Two-fluid stage diagnostics evaluation failed on at "
                                 "least one rank for marker {}.",
            .presence_differs = "[svMultiPhysics::Application] Two-fluid prescribed diagnostic applicability differs "
                                "across the FE communicator.",
            .local_inputs = "incompressible two-fluid diagnostics require a matching revision-complete snapshot, "
                            "parent-cell measure evaluator, and valid effective step",
            .samples = {
                .incomplete_revision = "incompressible two-fluid diagnostics require a matching revision-complete "
                                       "snapshot, parent-cell measure evaluator, and valid effective step",
                .missing_slot_data = "incompressible two-fluid diagnostics require velocity value/physical-gradient "
                                     "and pressure value/reference-gradient evaluators for each phase",
                .invalid_volume_rule =
                    "incompressible two-fluid diagnostics encountered an inconsistent phase-volume rule",
                .classification_only_volume = "incompressible two-fluid diagnostics require phase-volume points "
                                              "that the snapshot stores classification-only",
                .invalid_volume_point =
                    "incompressible two-fluid diagnostics encountered invalid phase-volume quadrature",
                .nonfinite_volume_point =
                    "incompressible two-fluid phase field evaluator returned a non-finite value or gradient",
                .invalid_trace_rule = "incompressible two-fluid diagnostics encountered an inconsistent interface rule",
                .invalid_normal_length = "incompressible two-fluid diagnostics require a positive finite parent-cell "
                                         "measure and normal length scale",
                .invalid_trace_point = "incompressible two-fluid diagnostics encountered invalid interface quadrature",
                .nonfinite_trace_slot = "incompressible two-fluid diagnostics field evaluator returned a non-finite "
                                        "interface value",
                .trace_projection = "incompressible two-fluid diagnostics velocity-jump projection identity failed"}}};
    return texts;
}

/// The texts of the group's step participant.
inline constexpr FE::level_set::TwoSidedStageParticipantTexts kTwoFluidStageParticipantTexts{
    .coverage_differs = "[svMultiPhysics::Application] Two-fluid accepted-stage declaration coverage differs across "
                        "the active FE communicator.",
    .support_differs = "[svMultiPhysics::Application] Two-fluid accepted-stage scheme support differs across the "
                       "active FE communicator.",
    .unsupported = "[svMultiPhysics::Application] Two-fluid accepted-stage diagnostics require temporal-order-one "
                   "Backward Euler, DG0, or first-order generalized-alpha.",
    .readiness = {.local = "[svMultiPhysics::Application] Two-fluid accepted-stage diagnostics require matching "
                           "temporal-order-one state/rate vectors, scheme coordinates, and a complete mesh revision.",
                  .remote = "[svMultiPhysics::Application] Another active FE communicator rank rejected two-fluid "
                            "stage readiness."},
    .preparation_phase = "two_fluid_operator_stage_preparation",
    .capture_phase = "two_fluid_operator_stage_aggregation_capture",
    .capture_not_one_shot = "Two-fluid operator-stage aggregation evidence is not one-shot for the active candidate.",
    .evidence_missing = "[svMultiPhysics::Application] Two-fluid candidate reached its final gate without solved "
                        "operator-stage aggregation evidence."};

/// The texts of the group's phase-integral audit at the candidate gate.
inline constexpr FE::level_set::PhaseIntegralBatchTexts kTwoFluidPhaseIntegralBatchTexts{
    .pending_incomplete = "Two-fluid momentum reconciliation requires one complete pending diagnostic group and a "
                          "valid corrected endpoint revision.",
    .no_unique_request = "Two-fluid momentum reconciliation requires exactly one matching conservative "
                         "material-interface maintenance request.",
    .tolerance_invalid = "Two-fluid momentum reconciliation tolerance must be positive and finite.",
    .preparation_phase = "two_fluid_momentum_reconciliation_preparation",
    .evaluation_phase = "two_fluid_momentum_reconciliation_evaluation"};


// ---------------------------------------------------------------------------
// The free-surface functional groups' selectors, boundary tags, contact law and
// residual-work channels (data of the declared functional group, FE level_set
// AcceptedInterfaceRecords)
// ---------------------------------------------------------------------------

namespace free_surface {

/** Static one-phase capillary-balance construction selected by the owner. */
enum class FreeSurfaceCapillaryBalanceMethod : std::uint8_t {
    Unselected,
    /** Snapshot energy variation plus a fixed-volume stationary geometry. */
    DiscreteEnergyVolumeStationarity
    // KinematicAreaGradientEnergyTraction, the total energy gradient as a
    // traction on a projected curvature field, was retired with its
    // traction (decision D48).
};

/** Evidence boundary for the selected capillary-balance construction. */
enum class FreeSurfaceCapillaryBalanceQualification : std::uint8_t {
    Unselected,
    /** Low-level identities only; static-cap qualification is still open. */
    PrerequisiteOnly,
    Qualified
};

/// The tag bits of a declared wall: evaluated at the accepted contact stage, and
/// constrained by a dynamic contact law there.
enum FreeSurfaceBoundaryTag : std::uint32_t { StageEvaluated = 1u << 0, StageConstrained = 1u << 1 };

/// The contact law of a contact-stage wall; each law's value is its wall's tag word.
enum class FreeSurfaceContactLaw : std::uint32_t {
    PrescribedAngle = StageEvaluated,
    DynamicRenE = StageEvaluated | StageConstrained
};

/**
 * Residual components whose accepted operator-stage pairing contributes to
 * the free-surface work account.
 *
 * These channels contain only assembled residual work.  Stored-energy,
 * physical-dissipation, maintenance, aggregation-projection, extension, and
 * pruning contributions have separate owners and must not be folded into one
 * of these declarations.
 */
enum class FreeSurfaceResidualWorkChannel : std::uint8_t {
    Convection,
    PressureContinuity,
    NonconservativeBodyForce,
    WeakBoundary,
    VmsPspg,
    CutStabilization,
    GhostPenalty
};

/// The name of each residual-work channel, at its enumerator's value (a declared channel is
/// FE::systems::ResidualWorkDeclaration with this name).
inline constexpr std::array<std::string_view, 7> residualWorkChannelNames{
    "convection", "pressure_continuity", "nonconservative_body_force", "weak_boundary", "vms_pspg",
    "cut_stabilization", "ghost_penalty"};

} // namespace free_surface

// ---------------------------------------------------------------------------
// Record layouts of the free-surface functional records (map entries R2.11,
// R2.6), printed from the functional groups' named values by key
// (FE::level_set::functionalGroupDeclarationValues, functionalGroupRecordValues)
// ---------------------------------------------------------------------------

/// R2.11: a declared functional, then one child line per Young wall and one per contact-stage wall.
[[nodiscard]] inline const FE::RecordLayout& freeSurfaceFunctionalDeclarationRecordLayout()
{
    using free_surface::StageEvaluated;
    // The printed word of a declared switch bit.
    const std::vector<std::pair<std::string, std::string>> switch_words{{"true", "enabled"}};
    static const FE::RecordLayout layout{
        .owner = "FunctionalRecords",
        .message = "declared free-surface functional",
        .diagnostic = "free_surface_discrete_functional_declaration",
        .entries = {
            FE::recordField("interface_marker"), FE::recordField("level_set_field"), FE::recordField("velocity_field"),
            FE::recordField("geometry_domain_id", FE::RecordFormat::Quoted),
            FE::recordLabel("liquid_side", {{"0", "Negative"}}, "Positive", "active_side"),
            FE::recordField("surface_tension", FE::RecordFormat::ByType, "declared.surface_tension"),
            FE::recordField("volume_multiplier", FE::RecordFormat::ByType, "declared.volume_multiplier"),
            FE::recordCount("young_wall_count", "boundaries"),
            FE::recordCount("contact_stage_count", "boundaries", FE::recordBitsSet("tags", StageEvaluated)),
            FE::recordLabel("active_volume_energy", switch_words, "disabled", "declared.active_volume_energy"),
            FE::recordField("static_conservative_body_force_complete", FE::RecordFormat::Integer,
                            "declared.static_conservative_body_force_complete"),
            FE::recordLabel("active_volume_dissipation", switch_words, "disabled",
                            "declared.active_volume_dissipation"),
            FE::recordLabel("external_pressure_power", switch_words, "disabled",
                            "declared.external_pressure_power"),
            FE::recordLabel("endpoint_functional_power", switch_words, "disabled",
                            "declared.endpoint_functional_power"),
            FE::recordLabel("capillary_balance_method", {{"1", "discrete_energy_volume_stationarity"}}, "unselected"),
            FE::recordLabel("capillary_balance_qualification", {{"1", "prerequisite_only"}, {"2", "qualified"}},
                            "unselected"),
            FE::recordField("owner", FE::RecordFormat::Quoted),
            FE::recordGroup(FE::recordPresent("declared.density"),
                            {FE::recordField("active_volume_density", FE::RecordFormat::ByType, "declared.density"),
                             FE::recordTuple("gravitational_acceleration", "declared.gravitational_acceleration"),
                             FE::recordTuple("gravitational_reference_point", "declared.gravitational_reference_point")}),
            FE::recordChildren("boundaries", "free_surface_wall_declaration", {"interface_marker"},
                               {FE::recordField("young_wall_marker", FE::RecordFormat::ByType, "marker"),
                                FE::recordField("equilibrium_contact_angle_radians", FE::RecordFormat::ByType,
                                                "declared.equilibrium_contact_angle_radians")}),
            FE::recordChildren(
                "boundaries", "free_surface_contact_stage_wall_declaration", {"interface_marker"},
                {FE::recordField("contact_stage_marker", FE::RecordFormat::ByType, "marker"),
                 FE::recordLabel("contact_stage_law", {{"3", "DynamicRenE"}}, "PrescribedAngle", "tags"),
                 FE::recordField("contact_stage_equilibrium_angle_radians", FE::RecordFormat::ByType,
                                 "declared.equilibrium_contact_angle_radians"),
                 FE::recordField("contact_stage_mobility", FE::RecordFormat::ByType, "declared.mobility"),
                 FE::recordField("contact_stage_slip_length", FE::RecordFormat::ByType, "declared.slip_length"),
                 FE::recordField("contact_stage_viscosity", FE::RecordFormat::ByType, "declared.dynamic_viscosity")},
                FE::recordBitsSet("tags", StageEvaluated))}};
    return layout;
}

/// R2.6: one interface's accepted functional state, each optional channel's values when present and one child line
/// per wall; then, for a contact stage, its values (after the wall child lines) and one child line per contact-stage
/// wall with the wall's kinematics when present; then one child line per other evaluation sample of the stage, with
/// its values and its own contact-stage wall child lines.
[[nodiscard]] inline const FE::RecordLayout& freeSurfaceFunctionalHistoryRecordLayout()
{
    // A contact stage block's values and the entries of each of its walls (the own stage's and every other sample's).
    static const std::vector<FE::RecordEntry> stage_entries{
        FE::recordField("contact_stage_time", FE::RecordFormat::ByType, "stage_time"),
        FE::recordField("contact_stage_alpha_f", FE::RecordFormat::ByType, "stage_fraction"),
        FE::recordGroup(FE::recordPresent("stage_sample_weight"),
                        {FE::recordField("contact_stage_sample_weight", FE::RecordFormat::ByType,
                                         "stage_sample_weight")}),
        FE::recordField("contact_stage_previous_state_revision", FE::RecordFormat::ByType,
                        "stage_previous_state_revision"),
        FE::recordField("contact_stage_endpoint_state_revision", FE::RecordFormat::ByType,
                        "stage_endpoint_state_revision"),
        FE::recordField("contact_stage_state_revision", FE::RecordFormat::ByType, "stage_state_revision"),
        FE::recordField("contact_stage_snapshot_revision", FE::RecordFormat::ByType,
                        "stage_snapshot_revision"),
        FE::recordField("contact_stage_source_value_revision", FE::RecordFormat::ByType,
                        "stage_source_value_revision"),
        FE::recordField("contact_stage_measure"),
        FE::recordField("contact_stage_wetted_wall_measure"),
        FE::recordField("contact_stage_line_friction_dissipation"),
        FE::recordField("contact_stage_wall_slip_dissipation"),
        FE::recordField("contact_stage_total_dissipation"),
        FE::recordNamedReals("contact_stage_generalized_alpha", "stage_integrator_parameters")};
    static const std::vector<FE::RecordEntry> stage_wall_entries{
        FE::recordField("contact_wall_marker", FE::RecordFormat::ByType, "marker"),
        FE::recordLabel("contact_law", {{"3", "DynamicRenE"}}, "PrescribedAngle", "tags"),
        FE::recordField("contact_equilibrium_angle_radians", FE::RecordFormat::ByType,
                        "declared.equilibrium_contact_angle_radians"),
        FE::recordField("contact_mobility", FE::RecordFormat::ByType, "declared.mobility"),
        FE::recordField("contact_slip_length", FE::RecordFormat::ByType, "declared.slip_length"),
        FE::recordField("contact_dynamic_viscosity", FE::RecordFormat::ByType,
                        "declared.dynamic_viscosity"),
        FE::recordField("contact_qpoints"), FE::recordField("contact_advancing_qpoints"),
        FE::recordField("contact_receding_qpoints"), FE::recordField("contact_stationary_qpoints"),
        FE::recordField("contact_measure"),
        FE::recordLabel("contact_motion",
                        {{"1", "Stationary"}, {"2", "Advancing"}, {"3", "Receding"}, {"4", "Mixed"}},
                        "Absent"),
        FE::recordField("contact_line_friction_dissipation"),
        FE::recordField("contact_speed_squared_integral"), FE::recordField("contact_wetted_wall_qpoints"),
        FE::recordField("contact_wetted_wall_measure"),
        FE::recordField("contact_wall_slip_speed_integral"),
        FE::recordField("contact_wall_slip_speed_squared_integral"),
        FE::recordField("contact_wall_slip_dissipation"),
        FE::recordPresence("contact_geometric_kinematics_available", "secant.previous_accepted_step"),
        FE::recordGroup(
            FE::recordPresent("secant.previous_accepted_step"),
            {FE::recordField("contact_geometric_previous_accepted_step", FE::RecordFormat::ByType,
                             "secant.previous_accepted_step"),
             FE::recordField("contact_geometric_previous_accepted_time", FE::RecordFormat::ByType,
                             "secant.previous_accepted_time"),
             FE::recordField("contact_geometric_previous_stage_time", FE::RecordFormat::ByType,
                             "secant.previous_stage_time"),
             FE::recordField("contact_geometric_previous_stage_state_revision", FE::RecordFormat::ByType,
                             "secant.previous_stage_state_revision"),
             FE::recordField("contact_geometric_previous_snapshot_revision", FE::RecordFormat::ByType,
                             "secant.previous_snapshot_revision"),
             FE::recordField("contact_geometric_stage_time_interval", FE::RecordFormat::ByType,
                             "secant.stage_time_interval"),
             FE::recordField("contact_projected_centroid_speed", FE::RecordFormat::ByType,
                             "secant.projected_centroid_speed"),
             FE::recordField("contact_geometric_mean_fluid_speed", FE::RecordFormat::ByType,
                             "secant.mean_field_speed"),
             FE::recordField("contact_fluid_minus_geometric_speed", FE::RecordFormat::ByType,
                             "secant.field_minus_geometric_speed")}),
        FE::recordFieldOrText("contact_mean_dynamic_angle_radians", "none"),
        FE::recordFieldOrText("contact_mean_dynamic_cosine", "none"),
        FE::recordFieldOrText("contact_mean_speed", "none"),
        FE::recordFieldOrText("contact_mean_constitutive_residual", "none"),
        FE::recordFieldOrText("contact_mean_absolute_constitutive_residual", "none"),
        FE::recordFieldOrText("contact_mean_wall_slip_speed", "none"),
        FE::recordComponents(
            3, {FE::recordField("contact_mean_position"), FE::recordField("contact_mean_wall_normal"),
                FE::recordField("contact_mean_footprint_direction"),
                FE::recordField("contact_mean_contact_line_tangent"),
                FE::recordField("contact_mean_wall_tangential_velocity"),
                FE::recordGroup(FE::recordPresent("secant.previous_accepted_step"),
                                {FE::recordField("contact_geometric_previous_mean_position",
                                                 FE::RecordFormat::ByType,
                                                 "secant.previous_mean_position"),
                                 FE::recordField("contact_geometric_projection_direction",
                                                 FE::RecordFormat::ByType,
                                                 "secant.projection_direction")})})};
    static const FE::RecordLayout layout{
        .owner = "FunctionalRecords",
        .message = "accepted free-surface functionals",
        .diagnostic = "free_surface_discrete_functional_history",
        .entries = {
            FE::recordField("accepted_step"), FE::recordField("accepted_time"),
            FE::recordField("dt", FE::RecordFormat::ByType, "step_length"),
            FE::recordField("pre_maintenance_endpoint_state_revision", FE::RecordFormat::ByType,
                            "pre_maintenance_state_revision"),
            FE::recordField("state_revision"),
            FE::recordPresence("extension_map_revision_available", "extension_map_revision"),
            FE::recordFieldOr("extension_map_revision", std::uint64_t{0}), FE::recordField("interface_marker"),
            FE::recordField("level_set_field"), FE::recordField("velocity_field"),
            FE::recordLabel("capillary_balance_method", {{"1", "discrete_energy_volume_stationarity"}}, "unselected"),
            FE::recordLabel("capillary_balance_qualification", {{"1", "prerequisite_only"}, {"2", "qualified"}},
                            "unselected"),
            FE::recordField("geometry_source_id", FE::RecordFormat::Quoted),
            FE::recordField("geometry_domain_id", FE::RecordFormat::Quoted), FE::recordField("geometry_isovalue"),
            FE::recordField("source_layout_revision"), FE::recordField("source_value_revision"),
            FE::recordField("mesh_geometry_revision"), FE::recordField("mesh_topology_revision"),
            FE::recordField("ownership_revision"), FE::recordField("numbering_revision"),
            FE::recordField("quadrature_policy_key"), FE::recordField("snapshot_revision"),
            FE::recordField("cut_topology_revision"), FE::recordField("geometry_pruning_occurred"),
            FE::recordLabel("liquid_side", {{"0", "Negative"}}, "Positive", "active_side"),
            FE::recordField("surface_tension", FE::RecordFormat::ByType, "declared.surface_tension"),
            FE::recordField("volume_multiplier", FE::RecordFormat::ByType, "declared.volume_multiplier"),
            FE::recordField("liquid_volume"), FE::recordField("liquid_gas_area"), FE::recordField("wetted_wall_area"),
            FE::recordField("contact_measure"), FE::recordField("liquid_gas_surface_energy"),
            FE::recordField("young_wall_energy"), FE::recordField("volume_constraint_potential"),
            FE::recordField("total_potential"), FE::recordCount("wall_count", "walls"),
            FE::recordField("owner", FE::RecordFormat::Quoted),
            FE::recordGroup(FE::recordPresent("endpoint_liquid_volume_power"),
                            {FE::recordField("endpoint_liquid_volume_power"),
                             FE::recordField("endpoint_liquid_gas_area_power"),
                             FE::recordField("endpoint_wetted_wall_area_power"),
                             FE::recordField("endpoint_liquid_gas_surface_energy_power"),
                             FE::recordField("endpoint_young_wall_energy_power"),
                             FE::recordField("endpoint_volume_constraint_power"),
                             FE::recordField("endpoint_total_functional_power")}),
            FE::recordGroup(FE::recordPresent("active_volume_qpoints"),
                            {FE::recordField("active_volume_qpoints"), FE::recordField("active_volume_liquid_measure"),
                             FE::recordField("kinetic_energy"), FE::recordField("gravitational_energy"),
                             FE::recordField("gravitational_potential_power"),
                             FE::recordField("active_volume_total_energy")}),
            FE::recordGroup(FE::recordPresent("active_volume_dissipation_qpoints"),
                            {FE::recordField("active_volume_dissipation_qpoints"),
                             FE::recordField("active_volume_dissipation_liquid_measure"),
                             FE::recordField("bulk_viscous_dissipation_rate")}),
            FE::recordGroup(FE::recordPresent("exterior_pressure_surface_qpoints"),
                            {FE::recordField("exterior_pressure_surface_qpoints"),
                             FE::recordField("exterior_pressure_surface_area"),
                             FE::recordField("exterior_pressure_outward_liquid_flux_rate"),
                             FE::recordField("exterior_pressure", FE::RecordFormat::ByType,
                                             "declared.external_pressure"),
                             FE::recordField("exterior_pressure_power")}),
            FE::recordGroup(FE::recordPresent("energy_law_previous_velocity_revision"),
                            {FE::recordField("energy_law_previous_velocity_revision"),
                             FE::recordField("energy_law_endpoint_velocity_revision"),
                             FE::recordField("energy_law_kinetic_before_on_sample_domain"),
                             FE::recordField("energy_law_kinetic_after"),
                             FE::recordField("energy_law_kinetic_change_on_sample_domain"),
                             FE::recordField("energy_law_step_integrated_inertia_work"),
                             FE::recordField("energy_law_time_discretization_loss"),
                             FE::recordField("energy_law_kinetic_identity_residual"),
                             FE::recordGroup(FE::recordPresent("energy_law_sample_qpoints"),
                                             {FE::recordField("energy_law_kinetic_after_on_sample_domain"),
                                              FE::recordField("energy_law_energy_after"),
                                              FE::recordField("energy_law_energy_before"),
                                              FE::recordField("energy_law_remainder"),
                                              FE::recordField("energy_law_pairing_sum_square"),
                                              FE::recordField("energy_law_pairing_difference_square"),
                                              FE::recordField("energy_law_identity_left"),
                                              FE::recordField("energy_law_kinetic_transport_input"),
                                              FE::recordField("energy_law_sample_qpoints")})}),
            FE::recordChildren("walls", "free_surface_wall_history", {"accepted_step", "interface_marker"},
                               {FE::recordField("wall_marker", FE::RecordFormat::ByType, "marker"),
                                FE::recordFieldOrText("wall_equilibrium_contact_angle_radians", "none",
                                                      FE::RecordFormat::ByType,
                                                      "declared.equilibrium_contact_angle_radians"),
                                FE::recordField("wall_wetted_area"), FE::recordField("wall_contact_measure"),
                                FE::recordField("wall_young_energy")}),
            FE::recordGroup(
                FE::recordPresent("stage_time"),
                {FE::recordGroup({}, stage_entries),
                 FE::recordChildren("contact_walls", "free_surface_contact_stage_wall_history",
                                    {"accepted_step", "interface_marker"}, stage_wall_entries),
                 FE::recordChildren(
                     "stage_samples", "free_surface_contact_stage_sample_history",
                     {"accepted_step", "interface_marker"},
                     {FE::recordField("sample_index"), FE::recordGroup({}, stage_entries),
                      FE::recordChildren("contact_walls", "free_surface_contact_stage_sample_wall_history",
                                         {"accepted_step", "interface_marker", "sample_index"},
                                         stage_wall_entries)})})}};
    return layout;
}

/// R2.12: the absolute mass of each declared functional of one interface by quantity, then one child line per wall
/// with the masses of that wall's functionals (in the order the walls first appear).
[[nodiscard]] inline const FE::RecordLayout& freeSurfaceFunctionalMassRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "AcceptedFunctionalRecorder",
        .message = "declared functional absolute masses",
        .diagnostic = "functional_absolute_mass",
        .entries = {FE::recordField("accepted_step"), FE::recordField("interface_marker"),
                    FE::recordListInstances("quantities", {FE::recordField("{}", FE::RecordFormat::ByType, "mass.{}")}),
                    FE::recordChildren("boundaries", "functional_absolute_mass_wall",
                                       {"accepted_step", "interface_marker"},
                                       {FE::recordField("wall_marker", FE::RecordFormat::ByType, "boundary"),
                                        FE::recordListInstances("quantities", {FE::recordField(
                                                                                  "{}", FE::RecordFormat::ByType,
                                                                                  "mass.{}")})})}};
    return layout;
}

/// R2.113 (printed by the root): a kinetic-work binding that some rank could not establish, with this rank's reason.
[[nodiscard]] inline const FE::RecordLayout& freeSurfaceKineticWorkBindingRecordLayout()
{
    static const FE::RecordLayout layout{
        .owner = "AcceptedFunctionalRecorder",
        .message = "energy-law kinetic work binding",
        .diagnostic = "energy_law_kinetic_work_binding",
        .entries = {FE::recordLiteral("status", "unavailable"), FE::recordField("accepted_step"),
                    FE::recordFieldOrText("reason", "failure_on_another_rank"),
                    FE::recordLiteral("action", "record_unbound_and_continue")}};
    return layout;
}

// ---------------------------------------------------------------------------
// Two-fluid options (the two-fluid mode of IncompressibleNavierStokesVMSModule)
// ---------------------------------------------------------------------------

struct IncompressibleTwoFluidPhaseOptions {
    std::string velocity_field_name{};
    std::string pressure_field_name{};
    FE::Real density{1.0};
    FE::Real viscosity{1.0};
    std::vector<IncompressibleNavierStokesVMSOptions::VelocityDirichletBC>
        velocity_dirichlet{};
};

struct IncompressibleTwoFluidSharedPressureGauge {
    FE::GlobalIndex vertex_gid{-1};
    FE::Real pressure{0.0};
};

/**
 * @brief Initial supported envelope for a sharp incompressible two-fluid pair
 *
 * The current owner intentionally admits only fixed-Eulerian affine C0 P1
 * Triangle3/Tetra4 spaces, constant phase materials, one shared generated
 * interface, CutVolume phase restriction, phasewise VMS/PSPG and ghost
 * stabilization, and phasewise small-cut aggregation. Compressible gas,
 * contact, phase change, turbulence, variable material laws, and moving-mesh
 * combinations remain outside this contract.
 */
struct IncompressibleTwoFluidOptions {
    IncompressibleTwoFluidPhaseOptions negative_phase{
        .velocity_field_name = "u_negative",
        .pressure_field_name = "p_negative",
        .density = 1000.0,
        .viscosity = 0.001,
    };
    IncompressibleTwoFluidPhaseOptions positive_phase{
        .velocity_field_name = "u_positive",
        .pressure_field_name = "p_positive",
        .density = 1.0,
        .viscosity = 0.00001,
    };

    /**
     * Physical exterior velocity data applied identically to both phase
     * restrictions. Phase-local velocity data remain homogeneous-only.
     */
    std::vector<IncompressibleNavierStokesVMSOptions::VelocityDirichletBC>
        shared_velocity_dirichlet{};

    /** Optional partition-invariant anchor for the shared pressure mode. */
    std::optional<IncompressibleTwoFluidSharedPressureGauge>
        shared_pressure_gauge{};

    std::string operator_tag{"equations"};
    std::string level_set_field_name{"level_set"};
    std::string generated_interface_domain_id{"two_fluid_interface"};
    FreeSurfaceGeneratedInterfaceGeometry generated_interface_geometry{
        FreeSurfaceGeneratedInterfaceGeometry::LinearCorner};
    LevelSetGeometryTangentPolicy geometry_tangent_policy{
        LevelSetGeometryTangentPolicy::RefreshedFrozenQuadrature};
    int interface_marker{-1};
    FE::Real level_set_isovalue{0.0};

    FE::Real surface_tension{0.0};
    /** Optional manufactured p_minus-p_plus load and diagnostic target. */
    std::optional<FE::Real> prescribed_pressure_jump{};
    /** Optional manufactured (tau_minus-tau_plus)n target in global axes. */
    std::optional<std::array<FE::Real, 3>>
        prescribed_viscous_traction_jump{};
    FE::Real interface_nitsche_gamma{20.0};
    bool include_transient_interface_penalty{true};
    bool require_conservative_phase_momentum_reconciliation{false};

    std::array<FE::Real, 3> body_force{0.0, 0.0, 0.0};
    bool enable_convection{true};
    bool enable_vms{true};
    FE::Real ct_m{1.0};
    FE::Real ct_c{36.0};
    FE::Real stabilization_epsilon{1.0e-12}; // Inverse time squared.

    FE::Real pressure_gradient_penalty{1.0};
    IncompressibleNavierStokesVMSOptions::FreeSurfaceSmallCutAggregationGuards
        small_cut_aggregation_guards{};
    core::PhysicsJITPolicy jit_policy{};

    // The two-fluid equation and domain keys of the input, with their
    // resolved values and sources, as members of the artifact's "resolved"
    // section (written by the input translation, decision D47; empty when the
    // options are built in code).
    std::string resolved_input_json{};
};

// ---------------------------------------------------------------------------
// The bulk residual of the incompressible Navier-Stokes VMS formulation
// ---------------------------------------------------------------------------
//   R_m = rho (dt u + (grad u) a + chi - f) - div(2 mu eps(u)) + grad p,   a = u - w,
//   u' = -tau_M R_m,   p' = -tau_C div u          (static subscales)
// The module integrates these integrands over the liquid (the mesh, or the
// cut side of a level-set geometry); the two-fluid module can integrate them
// over each phase.  The integrands are returned unintegrated so that the
// caller chooses the volume domain.

/// The unknowns, test functions and material data of one fluid.
struct NavierStokesTerms {
    FE::forms::FormExpr u, p;   // velocity, pressure
    FE::forms::FormExpr v, q;   // their test functions
    FE::forms::FormExpr rho;    // density
    FE::forms::FormExpr mu;     // dynamic viscosity, mu or mu(shear rate)
    FE::forms::FormExpr f;      // body acceleration
    int dim{3};
};

/// The subscale of the dynamic subgrid scales: z, a cell-wise discontinuous
/// copy of the velocity space, its test function and the damping constants.
struct NavierStokesDynamicSubscale {
    FE::forms::FormExpr z;   // StateField of the subscale
    FE::forms::FormExpr w;   // its TestField
    DynamicSubscaleDampingCoefficients damping{};
};

struct NavierStokesVMSSettings {
    bool convection{true};
    bool ale{false};
    bool moving_control_volume{false};      // chi = div(w) u (ALE only)
    bool conservative_transport{false};     // adds div(a) u to the transport (ALE only)
    bool vms{true};   // stabilization on (the method below)
    FE::Real ct_m{1.0};
    FE::Real ct_c{36.0};
    FE::Real epsilon{1.0e-12}; // Inverse time squared.
    NavierStokesStabilization stabilization{NavierStokesStabilization::ResidualVMS};
    ContinuousInteriorPenaltyCoefficients continuous_interior_penalty{};
    NavierStokesDynamicSubscale dynamic_subscale{};   // DynamicASGS only
};

/// Integrands of the bulk residual.
struct NavierStokesVMSIntegrands {
    FE::forms::FormExpr momentum;                // Galerkin + SUPG + LSIC + cross stress
    FE::forms::FormExpr continuity;              // q div u + PSPG without the pressure gradient
    FE::forms::FormExpr pspg_pressure_gradient;  // tau_M grad q . grad p (its own kernel group)
    FE::forms::FormExpr pspg_without_pressure_gradient;   // tau_M grad q . (R_m - grad p)
    FE::forms::FormExpr galerkin_momentum;
    FE::forms::FormExpr galerkin_continuity;
    // Galerkin parts named for the free-surface residual-work ledger.
    FE::forms::FormExpr convection;              // moving control volume + convection
    FE::forms::FormExpr pressure;                // -p div v
    FE::forms::FormExpr forcing;                 // -rho f . v
    // Continuous interior penalty: integrands over the interior facets (.dS()).
    FE::forms::FormExpr interior_facet_momentum;     // streamline and divergence jumps
    FE::forms::FormExpr interior_facet_continuity;   // pressure-gradient jumps
    // Dynamic subgrid scales: the subscale closure, each term integrated over
    // the whole mesh (fitted meshes only), to be added to the momentum and
    // continuity forms, which then hold the Galerkin rows alone.
    std::optional<FE::forms::DynamicSubscaleForms> dynamic_subscale;
};

/// Velocity and pressure fields and their tests identify the parent cell family.
/// Expressions without a unique volume family use the chart metric J^{-T} J^{-1}.
[[nodiscard]] NavierStokesVMSIntegrands navierStokesVMSIntegrands(
    const NavierStokesTerms& terms,
    const NavierStokesVMSSettings& settings);

/// The cell quadrature degree of the convective work (u . grad u) . v of a
/// velocity space on the mesh of @p system: 3p - 1 on an affine simplex and
/// 3p on other cells, where a transverse coordinate keeps degree 3p; zero for
/// a linear velocity.  The maximum over the cells of every rank of the
/// system's communicator, so the rule does not depend on the partition.
/// Collective.
[[nodiscard]] int convectionCellQuadratureDegree(const FE::systems::FESystem& system,
                                                 const FE::spaces::FunctionSpace& velocity_space);

class IncompressibleNavierStokesVMSModule final : public PhysicsModule {
public:
    IncompressibleNavierStokesVMSModule(std::shared_ptr<const FE::spaces::FunctionSpace> velocity_space,
                                        std::shared_ptr<const FE::spaces::FunctionSpace> pressure_space,
                                        IncompressibleNavierStokesVMSOptions options = {});

    /// The two-fluid mode: one incompressible fluid on each side of a
    /// generated material interface (the negative and the positive phase),
    /// coupled on the interface and through one shared pressure gauge.
    IncompressibleNavierStokesVMSModule(std::shared_ptr<const FE::spaces::FunctionSpace> negative_velocity_space,
                                        std::shared_ptr<const FE::spaces::FunctionSpace> negative_pressure_space,
                                        std::shared_ptr<const FE::spaces::FunctionSpace> positive_velocity_space,
                                        std::shared_ptr<const FE::spaces::FunctionSpace> positive_pressure_space,
                                        IncompressibleTwoFluidOptions options = {});

    void registerOn(FE::systems::FESystem& system) const override;
    void applyInitialConditions(const FE::systems::FESystem& system,
                                FE::backends::GenericVector& u0) const override;
    [[nodiscard]] std::optional<EffectiveConfigurationArtifact>
    effectiveConfigurationArtifact() const override;

private:
    void registerTwoFluidOn(FE::systems::FESystem& system) const;
    void applyTwoFluidInitialConditions(const FE::systems::FESystem& system,
                                        FE::backends::GenericVector& u0) const;

    std::shared_ptr<const FE::spaces::FunctionSpace> velocity_space_{};   ///< the negative phase's in the two-fluid mode
    std::shared_ptr<const FE::spaces::FunctionSpace> pressure_space_{};
    std::shared_ptr<const FE::spaces::FunctionSpace> positive_velocity_space_{};   ///< two-fluid mode only
    std::shared_ptr<const FE::spaces::FunctionSpace> positive_pressure_space_{};
    IncompressibleNavierStokesVMSOptions options_{};
    std::optional<IncompressibleTwoFluidOptions> two_fluid_options_{};   ///< set in the two-fluid mode
    mutable std::optional<EffectiveConfigurationArtifact>
        effective_configuration_artifact_{};
};

/**
 * The free-surface formulation's data for FE services: the level-set record
 * labels, the names it adds to the environment catalogue, the further
 * spellings of the FE analysis switches (FE::analysis::NewtonAnalysisEnvironmentAliases)
 * and the certificate's record vocabulary.
 */
namespace free_surface {

inline constexpr char activeBoundarySubsetLabel[] = "wetted";

inline constexpr FE::level_set::LevelSetRecordLabels levelSetRecordLabels{
    .snapshot_heading = "authoritative free-surface geometry",
    .snapshot_diagnostic = "free_surface_geometry_snapshot",
    .nonempty_active_cells = "active_wet_cells",
    .full_active_cells = "active_full_wet_cells",
    .inactive_cells = "active_full_dry_cells",
    .active_side = "liquid_side",
    .inactive_vertices = "dry_vertices",
    .inactive_trace_support_vertices = "dry_trace_support_vertices",
    .max_inactive_extended_speed = "max_dry_extended_speed",
    .active_to_inactive_amplification = "wet_to_dry_amplification",
    .active_to_inactive_amplification_guard = "wet_to_dry_amplification_guard",
    .snapshot_revision = "free_surface_snapshot_revision",
    .active_volume = "active_wet_volume",
    .cut_cell_active_volume = "cut_cell_active_wet_volume",
    .full_cell_active_volume = "full_cell_active_wet_volume",
    .support_refresh_heading = "active pressure support constraint refresh",
    .support_refresh_diagnostic = "active_pressure_constraint_refresh",
    .extension_factorization_source = "DryRegionMumps",
    .snapshot = "free-surface snapshot",
    .snapshot_validation = "free_surface_snapshot_validation",
    .aggregation_rootless_hint =
        "setting "
        "<Small_cut_aggregation_rootless_fallback>true</Small_cut_aggregation_rootless_fallback> "
        "on the free-surface boundary condition enables the rootless-island policy. "
        "It pins velocity and pressure at the affected candidates, which degrades the "
        "solution in connected liquid. The run summary records accepted pins"};

inline constexpr FE::level_set::LevelSetMinimizerRecordLabels staticCapillaryMinimizerRecords{
    .method = "static capillary equilibrium minimization",
    .equilibrium = "static_capillary_equilibrium",
    .merit = "capillary_merit",
    .converged = "fixed_volume_discrete_capillary_equilibrium_converged"};

inline constexpr FE::level_set::ConservativePhaseRecordSchema conservativePhaseRecordSchema{
    .version = 3,
    .active_side = "liquid_side",
    .measure = "liquid_measure",
    .indicator = "liquid_indicator",
    .nonprimary_component = "resolved_satellite"};

/// The texts of the carried material's interval balance (FE::systems::measurePlanarMaterialFieldBalance).
inline constexpr FE::systems::PlanarMaterialFieldBalanceTexts planarMaterialBalanceTexts{
    .agreement = "material flow measurement parameters",
    .inconsistent = "inconsistent material flow measurement parameters"};

/// The texts of the carried material's history snapshot (FE::systems::capturePlanarMaterialSlots).
inline constexpr FE::systems::PlanarMaterialSlotTexts planarMaterialSlotTexts{
    .rows_label = "identify material flow history rows",
    .rows_system = "planar flow history requires a prepared system and two fields",
    .rows_endpoint = "planar flow history requires pressure declared as an endpoint field",
    .rows_support = "planar flow history fields do not share the required material support",
    .rows_parent = "planar flow history region does not match its owned parent",
    .rows_cell_map = "planar flow history region has an invalid P1 cell map",
    .rows_gather_label = "material flow history rows",
    .rows_check_label = "validate material flow history rows",
    .rows_record = "incomplete material flow history row record",
    .rows_owner = "invalid or repeated material flow history owner row",
    .rows_missing = "missing or inconsistent material flow history owner row",
    .background_label = "identify unchanged flow history rows",
    .background_edge = "planar flow history requires a fixed edge interface",
    .background_gather_label = "unchanged flow history rows",
    .background_check_label = "validate unchanged flow history rows",
    .background_record = "incomplete unchanged flow history row record",
    .background_slot = "two unchanged flow history rows use the same basis slot",
    .background_incidence = "an unchanged flow history row has no owned cell incidence",
    .support_label = "identify accepted flow system and geometry",
    .support_mesh = "material flow restart requires native mesh support",
    .capture_size_label = "validate native flow history vector sizes",
    .capture_size = "invalid native flow history vector sizes",
    .capture_clock_label = "capture native flow history metadata",
    .capture_clock = "invalid planar flow TimeHistory clock",
    .capture_words_label = "capture native flow history",
    .capture_layout_label = "capture source flow layout",
    .capture_disagreement = "native flow history fields, source layout or clocks differ across ranks",
    .capture_values_label = "capture accepted material flow coefficients",
    .capture_values = "accepted material flow coefficients must be finite",
    .slot_index = "invalid material velocity row or component",
    .restore_label = "select accepted flow history",
    .restore_layout = "source flow layout differs from the captured layout",
    .restore_fields = "receiving flow history changed the registered flow fields",
    .restore_words_label = "restore selected flow history",
    .restore_disagreement = "the selected accepted flow history differs across ranks",
    .restore_prepare_label = "prepare receiving flow TimeHistory",
    .restore_communicator = "receiving flow vectors and FE system require the same communicator",
    .restore_background = "receiving flow history changed an unrelated FE field",
    .restore_allocate_label = "allocate receiving flow TimeHistory"};

/// The texts of the carried material's step (FE::level_set::PlanarMaterialStepParticipant).
inline constexpr FE::systems::PlanarMaterialStepTexts planarMaterialStepTexts{
    .preparation_label = "prepare material fluid time step",
    .invalid_step = "invalid first-order planar material fluid step",
    .policy_label = "material fluid step policy",
    .policy_disagreement = "ranks selected different material fluid step policies",
    .unresolved_clock = "unresolved native flow clock from ",
    .prediction_label = "predict material motion from accepted velocity",
    .missing_algebra = "material fluid step requires a receiving backend and linear solver",
    .unshared_trace = ": no positive shared wet trace in [",
    .unmapped_correction = "material velocity correction lacks a complete admissible map"};

/// The texts of the carried material region (FE::systems::PlanarMaterialRegion).
inline constexpr FE::systems::PlanarMaterialRegionTexts planarMaterialRegionTexts{
    .balance = planarMaterialBalanceTexts,
    .stage_refusal = "material flow stage requires its registered liquid and frozen cut",
    .region_agreement = "material flow domain",
    .layout_agreement = "material flow layout",
    .stage_agreement = "material flow stage",
    .field_family = "planar flow history requires component-wise Triangle3 P1 unknowns",
    .slots = planarMaterialSlotTexts,
    .step = planarMaterialStepTexts};

/// The texts of the carried material's restart packet (FE::timestepping::writeTimeHistoryPacket).
inline constexpr FE::timestepping::TimeHistoryPacketTexts planarMaterialHistoryPacketTexts{
    .rows_label = "identify physical rows of the native flow packet",
    .rows_fields = "material restart requires differential velocity and endpoint pressure",
    .rows_space = "material restart field has no function space",
    .rows_repeated = "material restart has a repeated or out-of-range native row",
    .rows_missing = "material restart does not identify every native vector row",
    .clock = "invalid native flow restart clock",
    .write_label = "prepare native flow restart slots",
    .write_slots = "invalid native flow restart history depth or rate allocation",
    .write_slot_size = "native flow restart slot has the wrong vector size",
    .write_size = "native flow restart packet is too large",
    .write_agreement_label = "pack native flow restart",
    .write_disagreement = "native flow restart fields, support or clocks differ across ranks",
    .read_agreement_label = "read native flow restart",
    .read_disagreement = "native flow restart packets differ across ranks",
    .read_check_label = "check native flow restart packet",
    .read_check = "invalid native flow restart version or checksum",
    .read_validate_label = "validate native flow restart layout and slots",
    .read_identity = "native flow restart belongs to a different geometry, field schema or basis",
    .read_clock_header = "invalid native flow restart clock header",
    .read_count = "native flow restart coefficient count differs from the receiving layout",
    .read_allocate_label = "allocate native flow restart vectors",
    .receiving_label = "check receiving native flow vector layouts",
    .receiving_rows = "native flow restart requires ordered, unique, in-range owned rows",
    .receiving_layouts = "native flow restart vectors have incompatible local layouts",
    .receiving_view = "native flow restart requires a receiving assembly view or a complete local span",
    .receiving_communication_label = "receiving native flow vector communication",
    .receiving_communication = "native flow restart vectors disagree on backend communication",
    .receiving_owners = "native flow restart requires exactly one backend owner for every FE row",
    .receiving_ownership_label = "receiving native flow vector ownership",
    .receiving_coverage_label = "check receiving native flow row coverage",
    .receiving_multiple_owners = "native flow restart FE row has multiple backend owners"};

/// The texts of the carried liquid's pressure-constant certificate (FE::analysis::addConstantModeWorkCertificate).
inline constexpr FE::analysis::ConstantModeWorkTexts constantModeWorkTexts{
    .kernel_name = "PlanarMaterialPressureWork",
    // The type label the kernel manifest has always shown for this certificate.
    .manifest_type_name =
        "svmp::Physics::formulations::navier_stokes::free_surface::(anonymous namespace)::PlanarMaterialPressureWork",
    .component = "carried wet component at pressure support row ",
    .unbound_stage = "carried pressure solve requires a frozen material stage",
    .missing_trajectory = "missing trajectory quadrature for carried pressure work",
    .invalid_rule = "invalid positive-area rule for carried pressure work",
    .basis_rows = "carried pressure work requires P1 basis rows on each wet region",
    .preparation_phase = "carried pressure support",
    .support_gather = "carried pressure supports",
    .no_component = "carried pressure solve has no positive-area wet component",
    .primary_line = "a velocity constraint couples different wet supports",
    .nonfinite_action = "nonfinite volume pressure work",
    .constraint_line = "a pressure constraint couples different wet supports",
    .action_phase = "carried pressure work",
    .datum_union = "carried pressure data",
    .action_gather = "carried reduced pressure work",
    .nonfinite_reduced = "nonfinite reduced pressure work",
    .zero_action = "constant pressure has zero work on all admissible test directions"};

/// The texts of the carried liquid's field-read audit (FE::systems::requireFieldNotReadTransitively); each
/// caller names the coefficient it audits as the subject.
inline const FE::systems::FieldReadAuditTexts carriedPressureReadAuditTexts{
    .prefix = "IncompressibleNavierStokesVMSModule: carried ",
    .field_read = " reads the current liquid pressure",
    .field_read_reason = "; absolute pressure certification requires independent coefficients",
    .independence = " cannot establish pressure independence of "};

inline constexpr char wetVolumeDriftWarningControl[] = "SVMP_WET_VOLUME_DRIFT_WARNING";
/// Second spelling of SVMP_KEEP_FULL_CELL_POINTS (FE::level_set::fullCellPointsRequested).
inline constexpr char keepDryCellPointsControl[] = "SVMP_KEEP_DRY_CELL_POINTS";

/// The owners are stored in existing effective_configuration.json records as
/// the numerical service to which the formulation sends the resolved method.
struct FreeSurfaceEnvironmentNames {
    using enum FE::environment::NameKind;
    using enum FE::environment::ValueType;
    using enum FE::environment::RunStatus;
    static constexpr char kCertificate[] = "FE/Analysis/ConstraintRangeCertificate";
    static constexpr char kRowObserver[] = "FE/Analysis/RowContributionObserver";
    static constexpr FE::environment::NameDeclaration declarations[] = {
        {wetVolumeDriftWarningControl, Diagnostic, "Application/Core/ApplicationDriver", Real, "1e-3", Reference,
         "relative wet-volume drift above which a warning is logged"},
        {"SVMP_NS_PRESSURE_ROW_CONTRIBUTION_DIAGNOSTIC", Diagnostic, kRowObserver, Flag, "off", Reference,
         "logs the declared row-contribution operators per assembly, and the field-residual log"},
        {"SVMP_NS_PRESSURE_ROW_CONTRIBUTION_MATRIX_DIAGNOSTIC", Diagnostic, kRowObserver, Flag, "off",
         Reference, "adds the matrix support of the sampled rows to the row-contribution log"},
        {"SVMP_NS_PRESSURE_ROW_CONTRIBUTION_MATRIX_SUMMARY_DIAGNOSTIC", Diagnostic, kRowObserver, Flag, "off",
         Reference, "adds matrix summaries of the row-contribution operators"},
        {"SVMP_NS_PRESSURE_ROW_CONTRIBUTION_MATRIX_SUMMARY_OPS", Diagnostic, kRowObserver, List,
         "every operator", Reference, "operators of the matrix summaries"},
        {"SVMP_PRESSURE_ROW_CONTRIBUTION_DIAGNOSTIC", Diagnostic, kRowObserver, Flag, "off", Reference,
         "second spelling of SVMP_NS_PRESSURE_ROW_CONTRIBUTION_DIAGNOSTIC"},
        {"SVMP_PRESSURE_ROW_CONTRIBUTION_MATRIX_DIAGNOSTIC", Diagnostic, kRowObserver, Flag, "off", Reference,
         "second spelling of SVMP_NS_PRESSURE_ROW_CONTRIBUTION_MATRIX_DIAGNOSTIC"},
        {"SVMP_PRESSURE_ROW_CONTRIBUTION_MATRIX_SUMMARY_DIAGNOSTIC", Diagnostic, kRowObserver, Flag, "off",
         Reference, "second spelling of SVMP_NS_PRESSURE_ROW_CONTRIBUTION_MATRIX_SUMMARY_DIAGNOSTIC"},
        {"SVMP_PRESSURE_ROW_CONTRIBUTION_MATRIX_SUMMARY_OPS", Diagnostic, kRowObserver, List,
         "every operator", Reference, "second spelling of SVMP_NS_PRESSURE_ROW_CONTRIBUTION_MATRIX_SUMMARY_OPS"},
        {"SVMP_PRESSURE_ROW_CONTRIBUTION_SAMPLE_DOFS", Diagnostic, kRowObserver, List, "none", Reference,
         "second spelling of SVMP_NEWTON_FIELD_RESIDUAL_SAMPLE_DOFS; setting it also adds the matrix "
         "support log"},
        {keepDryCellPointsControl, Performance, "FE/LevelSet/LevelSetGeometryService", Flag, "off", Reference,
         "keeps every quadrature point of full cells in the cut snapshot"},
        {"SVMP_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC", Diagnostic, kCertificate, Flag, "off", Reference,
         "second spelling of SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC"},
        {"SVMP_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC_EVERY_ASSEMBLY", Performance, kCertificate, Flag,
         "off", Reference,
         "second spelling of SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC_EVERY_ASSEMBLY"},
        {"SVMP_FREE_SURFACE_CONSTANT_PRESSURE_KKT_MAX_RELATIVE_DISTANCE", NumericalOverride, kCertificate, Real,
         "no gate", NonReference,
         "second spelling of SVMP_NS_FREE_SURFACE_CONSTANT_PRESSURE_KKT_MAX_RELATIVE_DISTANCE"},
        {"SVMP_FREE_SURFACE_EQUILIBRIUM_DIAGNOSTIC", Diagnostic, kCertificate, Flag, "off", Reference,
         "fourth spelling of SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC"},
        {"SVMP_FREE_SURFACE_PRESSURE_REPRESENTABILITY_MAX_RELATIVE_DISTANCE", NumericalOverride, kCertificate,
         Real, "no gate", NonReference,
         "second spelling of SVMP_NS_FREE_SURFACE_PRESSURE_REPRESENTABILITY_MAX_RELATIVE_DISTANCE"},
        {"SVMP_FREE_SURFACE_STATIC_COMPATIBLE_PRESSURE_INITIALIZER", NumericalOverride, kCertificate, Flag,
         "off", NonReference,
         "second spelling of SVMP_NS_FREE_SURFACE_STATIC_COMPATIBLE_PRESSURE_INITIALIZER"},
        {"SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC", Diagnostic, kCertificate, Flag, "off",
         Reference,
         "logs the constraint-range certificate (representability and constant-field KKT distances); "
         "the first set spelling of the four decides"},
        {"SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC_EVERY_ASSEMBLY", Performance, kCertificate, Flag,
         "off", Reference, "recomputes the certificate's pair matrix and least-squares solve for every sample"},
        {"SVMP_NS_FREE_SURFACE_CONSTANT_PRESSURE_KKT_MAX_RELATIVE_DISTANCE", NumericalOverride, kCertificate,
         Real, "no gate", NonReference,
         "accepts a converged step only if the constant-field KKT distance is at most this value"},
        {"SVMP_NS_FREE_SURFACE_EQUILIBRIUM_DIAGNOSTIC", Diagnostic, kCertificate, Flag, "off", Reference,
         "third spelling of SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC"},
        {"SVMP_NS_FREE_SURFACE_PRESSURE_REPRESENTABILITY_MAX_RELATIVE_DISTANCE", NumericalOverride, kCertificate,
         Real, "no gate", NonReference,
         "accepts a converged step only if the representability distance is at most this value"},
        {"SVMP_NS_FREE_SURFACE_STATIC_COMPATIBLE_PRESSURE_INITIALIZER", NumericalOverride, kCertificate, Flag,
         "off", NonReference, "replaces the initial guess by the static-compatible least-squares correction"},
    };
};

/// The solver catalogue extended by the free-surface formulation.
inline const FE::environment::EnvironmentNameRegistry environmentRegistry{
    FE::environment::EnvironmentNameRegistry::solver(), FreeSurfaceEnvironmentNames::declarations};

inline constexpr std::pair<std::string_view, std::string_view> certificateReasonNames[] = {
    {"constant_field_action_nonfinite", "constant_pressure_action_nonfinite"},
    {"constant_field_action_outside_primary_trace", "constant_pressure_action_outside_velocity_trace"},
    {"constant_field_direction_zero_or_nonfinite", "constant_pressure_direction_zero_or_nonfinite"},
    {"constant_field_kkt_unavailable", "constant_pressure_kkt_unavailable"},
    {"constant_field_metrics_nonfinite", "constant_pressure_metrics_nonfinite"},
    {"constant_field_multiplier_nonfinite", "constant_pressure_multiplier_nonfinite"},
    {"constant_field_projection_nonfinite", "constant_pressure_projection_nonfinite"},
    {"constant_field_residual_nonfinite", "constant_pressure_residual_nonfinite"},
    {"invalid_primary_or_constraint_range", "invalid_velocity_or_pressure_range"},
    {"mixed_primary_constraint_fields_not_identifiable", "mixed_velocity_pressure_fields_not_identifiable"},
    {"nonzero_constraint_field_inhomogeneity", "nonzero_pressure_constraint_inhomogeneity"},
    {"field_constraints_do_not_preserve_constants", "pressure_constraints_do_not_preserve_constants"},
    {"constraint_correction_breakdown", "pressure_correction_breakdown"},
    {"constraint_correction_increased_residual", "pressure_correction_increased_residual"},
    {"constraint_correction_nonfinite", "pressure_correction_nonfinite"},
    {"constraint_correction_not_stationary", "pressure_correction_not_stationary"},
    {"constraint_pair_or_load_unavailable", "pressure_pair_or_load_unavailable"},
    {"constraint_solution_storage_unavailable", "pressure_solution_storage_unavailable"},
    {"constraint_space_unit_coefficients_do_not_represent_constant", "pressure_space_unit_coefficients_do_not_represent_constant"},
    {"solution_outside_constraint_subspace", "solution_outside_pressure_subspace"},
    {"unit_constraint_field_nonfinite", "unit_pressure_field_nonfinite"},
};

inline constexpr FE::analysis::ConstraintRangeRecordVocabulary certificateRecords{
    .sample_heading = "NewtonSolver: free-surface conservative balance diagnostic=free_surface_conservative_balance",
    .range_gate_heading = "NewtonSolver: accepted static pressure-representability distance gate diagnostic=free_surface_pressure_representability_distance_gate",
    .constant_gate_heading = "NewtonSolver: accepted static constant-pressure KKT distance gate diagnostic=free_surface_constant_pressure_kkt_distance_gate",
    .initializer_heading = "NewtonSolver: static compatible free-surface pressure initializer diagnostic=free_surface_static_compatible_pressure_initializer",
    .assembly_source = "free_surface_conservative_balance",
    .initializer_phase = "static_compatible_pressure_initializer",
    .range = "pressure_representability",
    .constant = "constant_pressure",
    .field = "pressure",
    .multiplier = "volume_multiplier",
    .normalization = "pressure_plus_physical_potential_norms",
    .constant_fit = "closed_form_one_dimensional_pressure_trace",
    .load = "prescribed_external_pressure_plus_surface_area_variation_plus_young_wall_energy_plus_gravitational_potential",
    .scope = " scope=pressure_and_physical_potential_first_variations_only contract=instantaneous_constrained_velocity_test_virtual_work",
    .exclusions = " excludes=line_friction_and_wetted_wall_navier_dissipation",
    .sample_claims = " total_momentum_equilibrium_claimed=0 discrete_energy_theorem_claimed=0",
    .initializer_scope = " force_projection_applied=0 balanced_force_evidence=0 total_momentum_equilibrium_claimed=0 production_capillary_operator_changed=0",
    .work_norms = {"pressure_virtual_work_norm", "surface_energy_virtual_work_norm",
                   "gravitational_potential_virtual_work_norm", "physical_potential_virtual_work_norm",
                   "pressure_representability_load_virtual_work_norm", "conservative_balance_norm"},
    .reason_names = certificateReasonNames};

inline constexpr std::string_view rowContributionAliases[] = {
    "SVMP_NS_PRESSURE_ROW_CONTRIBUTION_DIAGNOSTIC", "SVMP_PRESSURE_ROW_CONTRIBUTION_DIAGNOSTIC"};
inline constexpr std::string_view matrixSupportAliases[] = {
    "SVMP_NS_PRESSURE_ROW_CONTRIBUTION_MATRIX_DIAGNOSTIC", "SVMP_PRESSURE_ROW_CONTRIBUTION_MATRIX_DIAGNOSTIC",
    "SVMP_PRESSURE_ROW_CONTRIBUTION_SAMPLE_DOFS"};
inline constexpr std::string_view matrixSummaryAliases[] = {
    "SVMP_NS_PRESSURE_ROW_CONTRIBUTION_MATRIX_SUMMARY_DIAGNOSTIC",
    "SVMP_PRESSURE_ROW_CONTRIBUTION_MATRIX_SUMMARY_DIAGNOSTIC"};
inline constexpr std::string_view summaryOperatorAliases[] = {
    "SVMP_NS_PRESSURE_ROW_CONTRIBUTION_MATRIX_SUMMARY_OPS", "SVMP_PRESSURE_ROW_CONTRIBUTION_MATRIX_SUMMARY_OPS"};
inline constexpr std::string_view residualSampleAliases[] = {"SVMP_PRESSURE_ROW_CONTRIBUTION_SAMPLE_DOFS"};
inline constexpr std::string_view conservativeBalanceAliases[] = {
    "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC", "SVMP_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC",
    "SVMP_NS_FREE_SURFACE_EQUILIBRIUM_DIAGNOSTIC", "SVMP_FREE_SURFACE_EQUILIBRIUM_DIAGNOSTIC"};
inline constexpr std::string_view reassembleAliases[] = {
    "SVMP_NS_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC_EVERY_ASSEMBLY",
    "SVMP_FREE_SURFACE_CONSERVATIVE_BALANCE_DIAGNOSTIC_EVERY_ASSEMBLY"};
inline constexpr std::string_view rangeDistanceAliases[] = {
    "SVMP_NS_FREE_SURFACE_PRESSURE_REPRESENTABILITY_MAX_RELATIVE_DISTANCE",
    "SVMP_FREE_SURFACE_PRESSURE_REPRESENTABILITY_MAX_RELATIVE_DISTANCE"};
inline constexpr std::string_view constantKktDistanceAliases[] = {
    "SVMP_NS_FREE_SURFACE_CONSTANT_PRESSURE_KKT_MAX_RELATIVE_DISTANCE",
    "SVMP_FREE_SURFACE_CONSTANT_PRESSURE_KKT_MAX_RELATIVE_DISTANCE"};
inline constexpr std::string_view initializeAliases[] = {
    "SVMP_NS_FREE_SURFACE_STATIC_COMPATIBLE_PRESSURE_INITIALIZER",
    "SVMP_FREE_SURFACE_STATIC_COMPATIBLE_PRESSURE_INITIALIZER"};

inline constexpr FE::analysis::NewtonAnalysisEnvironmentAliases newtonAnalysisAliases{
    .names = &environmentRegistry,
    .rows = {.observe = rowContributionAliases,
             .matrix_support = matrixSupportAliases,
             .matrix_summary = matrixSummaryAliases,
             .summary_operators = summaryOperatorAliases,
             .residual_samples = residualSampleAliases,
             .residual_field = "Pressure",
             .subject = "pressure",
             .phase_prefix = "pressure_row_contribution"},
    .constraint_range = {.observe = conservativeBalanceAliases,
                         .reassemble = reassembleAliases,
                         .range_distance = rangeDistanceAliases,
                         .constant_kkt_distance = constantKktDistanceAliases,
                         .initialize = initializeAliases,
                         .record_vocabulary = &certificateRecords}};

/// The tag of the incidence fingerprint of the contact-stage boundaries ("DYNWALL1") and its texts.
inline constexpr std::uint64_t contactBoundaryFingerprintTag = 0x44594e57414c4c31ull;
inline constexpr FE::systems::record_support::BoundaryIncidenceTexts contactBoundaryFingerprintTexts{
    .invalid_marker = "Dynamic-contact wall provenance contains an invalid boundary marker.",
    .empty_set = "Dynamic-contact wall provenance requires at least one wall marker.",
    .invalid_incidence = "Dynamic-contact wall provenance encountered invalid boundary incidence.",
};

/// The texts of the capture, overlay and consensus of the contact stage's operator-stage slices.
inline constexpr FE::systems::FieldSliceTexts contactStageSliceTexts{
    .state_layout = "Dynamic-contact operator-stage retention requires the current full FE state layout.",
    .no_fields = "Dynamic-contact operator-stage retention requires at least one declared level-set/velocity field "
                 "pair.",
    .invalid_field = "Dynamic-contact operator-stage retention found an invalid field.",
    .slice_outside_state = "Dynamic-contact operator-stage field slice exceeds the current FE state layout.",
    .slices_overlap = "Dynamic-contact operator-stage field slices overlap in the current FE state layout.",
    .layout_phase = "dynamic_contact_operator_stage_layout",
    .layout_differs = "[svMultiPhysics::Application] Dynamic-contact operator-stage field layout differs across the "
                      "active FE communicator.",
    .layout_digest_differs = "[svMultiPhysics::Application] Dynamic-contact operator-stage field layout digest "
                             "differs after exact metadata consensus.",
    .unordered_rows = "Dynamic-contact operator-stage retention requires strictly ordered, unique, in-range "
                      "backend-owned rows.",
    .no_read_view = "Dynamic-contact operator-stage retention requires an owned-row read view.",
    .read_preparation_phase = "dynamic_contact_operator_stage_owned_read_preparation",
    .read_phase = "dynamic_contact_operator_stage_owned_read",
    .row_outside_chunk = "Dynamic-contact operator-stage owned read returned an out-of-range value.",
    .capture_requires_mpi = "[svMultiPhysics::Application] Distributed dynamic-contact operator-stage retention "
                            "requires MPI.",
    .one_owner = "[svMultiPhysics::Application] Dynamic-contact operator-stage retention requires every requested FE "
                 "row to have exactly one backend owner.",
    .non_finite = "[svMultiPhysics::Application] Dynamic-contact operator-stage retention reconstructed a non-finite "
                  "owned value.",
    .state_size_differs = "Dynamic-contact operator-stage snapshot does not match the current full FE state size.",
    .stale_coverage = "Dynamic-contact operator-stage snapshot has stale field coverage.",
    .stale_layout = "Dynamic-contact operator-stage snapshot has stale field layout or invalid retained values.",
    .metadata_differs = "[svMultiPhysics::Application] Dynamic-contact generalized-alpha operator-stage metadata "
                        "differs across the active FE communicator.",
    .values_differ = "[svMultiPhysics::Application] Dynamic-contact generalized-alpha operator-stage values differ "
                     "across the active FE communicator.",
    .consensus_requires_mpi = "[svMultiPhysics::Application] Distributed dynamic-contact operator-stage consensus "
                              "requires MPI.",
    .digest_differs = "[svMultiPhysics::Application] Dynamic-contact generalized-alpha operator-stage digest differs "
                      "after exact consensus.",
};

/// The texts of the contact stage's attempt-stage participant: the capture, the time level of an attempt's
/// contact stage, the stage state at that level and the one-shot checks.
inline constexpr FE::timestepping::AttemptStageTexts contactAttemptStageTexts{
    .not_one_shot = "Dynamic-contact generalized-alpha candidate-stage provenance is not one-shot.",
    .incomplete_level = "Dynamic-contact generalized-alpha provenance requires one complete temporal-order-one "
                        "candidate-stage observation.",
    .inconsistent_level = "Dynamic-contact generalized-alpha provenance has inconsistent scheme parameters or stage "
                          "times.",
    .stale_stamp = "Dynamic-contact generalized-alpha provenance has a stale candidate-stage mesh revision.",
    .other_attempt = "Dynamic-contact generalized-alpha provenance does not belong to the active solve/retry attempt.",
    .capture_phase = "dynamic_contact_generalized_alpha_observation_capture",
    .unavailable = "[svMultiPhysics::Application] Dynamic-contact generalized-alpha provenance remained unavailable "
                   "after collective capture validation.",
    .storage_phase = "dynamic_contact_generalized_alpha_observation_storage",
    .survived_attempt = "[svMultiPhysics::Application] Dynamic-contact generalized-alpha provenance survived into a "
                        "new solve/retry attempt.",
    .unexpected_capture = "Endpoint contact-stage construction received generalized-alpha provenance.",
    .stale_capture = "Dynamic-contact generalized-alpha stage provenance is stale for the current candidate step.",
    .missing_capture = "Dynamic-contact generalized-alpha stage construction is missing its authentic "
                       "candidate-stage provenance.",
    .stale_provenance = "Dynamic-contact generalized-alpha candidate-stage base-mesh or contact-wall provenance is "
                        "stale for the live FE mesh.",
    .level_unavailable = "[svMultiPhysics::Application] Contact-stage temporal coordinates remained unavailable after "
                         "collective validation.",
    .level_differs = "[svMultiPhysics::Application] Contact-stage temporal provenance differs across the active FE "
                     "communicator.",
    .state_sizes = "[svMultiPhysics::Application] Contact-stage reconstruction requires equal endpoint and previous "
                   "solution layouts.",
    .capture_presence = "[svMultiPhysics::Application] First-order generalized-alpha contact-stage construction "
                        "requires its exact operator-stage field snapshot.",
    .stale_level_capture = "[svMultiPhysics::Application] Exact generalized-alpha operator-stage base-mesh or "
                           "contact-wall snapshot is stale for contact-stage construction.",
    .capture_presence_differs = "[svMultiPhysics::Application] Exact generalized-alpha operator-stage snapshot "
                                "presence differs across the FE communicator.",
    .unconsumed_capture = "[svMultiPhysics::Application] Dynamic-contact generalized-alpha provenance reached "
                          "commit-ready without one-shot consumption.",
};

/// The texts of the accepted contact stages of an attempt: their staging at the final candidate, the check that
/// the finalized endpoint is the one they were built from, and their binding to the accepted endpoint revision.
inline constexpr FE::level_set::PendingStageTexts acceptedContactStageTexts{
    .staging_phase = "final_candidate_cut_context_refresh",
    .staging_remote = "[svMultiPhysics::Application] Accepted contact-stage storage failed on another rank of the FE "
                      "communicator.",
    .staging_overflow = "[svMultiPhysics::Application] Accepted contact-stage storage exceeds the functional history "
                        "capacity.",
    .endpoint_changed = "[svMultiPhysics::Application] The finalized endpoint state differs from the endpoint used to "
                        "reconstruct accepted contact-stage provenance.",
    .binding =
        {
            .endpoint_revision = "[svMultiPhysics::Application] The pre-maintenance endpoint state revision must be "
                                 "nonzero and identical across the FE communicator.",
            .coverage = "[svMultiPhysics::Application] Accepted contact-stage binding coverage differs across the FE "
                        "communicator.",
            .storage_phase = "accepted_contact_stage_bound_revision_storage",
            .stage_revision = "[svMultiPhysics::Application] Accepted contact-stage composite revision differs across "
                              "the FE communicator.",
        },
};

/// The tag bit of the walls whose accepted contact cells come from the accepted contact stage, and the texts of their
/// capture ("{}": the interface marker).
inline constexpr FE::level_set::StageBoundaryConstraintData acceptedContactStageConstraintData{
    .boundary_tags = StageConstrained,
    .context_missing = "[svMultiPhysics::Application] Accepted contact-stage constraint capture requires an "
                       "authoritative geometry snapshot on every rank.",
    .snapshot_stale = "[svMultiPhysics::Application] Accepted contact-stage constraint capture rejected a stale "
                      "authoritative geometry snapshot.",
    .stage_markers = "[svMultiPhysics::Application] Accepted contact-stage constraint capture requires unique "
                     "nonnegative interface markers.",
    .stage_missing = "[svMultiPhysics::Application] Accepted contact-stage constraint capture is missing interface "
                     "marker {}.",
    .stage_snapshot_missing = "[svMultiPhysics::Application] Accepted contact-stage constraint capture cannot retain "
                              "the stage geometry for interface marker {}.",
    .stage_snapshot_provenance = "[svMultiPhysics::Application] Accepted contact-stage constraint capture found "
                                 "mismatched stage geometry provenance.",
    .rules = {.parent_identity = "[svMultiPhysics::Application] Accepted contact-stage constraint capture found a rule "
                                 "without a partition-independent parent identity.",
              .stale_rule = "[svMultiPhysics::Application] Accepted contact-stage constraint capture rejected a "
                            "contact rule with incomplete or stale provenance",
              .canonical_source = "Accepted contact-stage constraint capture"},
};

/// The texts of the evaluation of the accepted contact stages ("{}": the interface marker): the collective refusals
/// and phase words, the velocity evaluator's context, the coefficient and sampler refusals and the finalisation's.
inline constexpr FE::level_set::InterfaceStageEvaluationTexts contactStageEvaluationTexts{
    .preparation_phase = "accepted_contact_stage_evaluation",
    .groups_differ = "[svMultiPhysics::Application] Dynamic contact-stage declarations differ across the FE "
                     "communicator.",
    .provenance_incomplete = "[svMultiPhysics::Application] Accepted contact-stage provenance is incomplete.",
    .clocks_differ = "Contact-stage evaluation clocks differ across the FE communicator.",
    .state_sizes_differ = "[svMultiPhysics::Application] Contact-stage solution layouts differ across the FE "
                          "communicator.",
    .context_missing = "[svMultiPhysics::Application] Accepted contact-stage recording requires an authoritative "
                       "geometry snapshot on every rank.",
    .group_words_differ = "[svMultiPhysics::Application] Dynamic contact-stage declaration ordering differs across "
                          "the FE communicator.",
    .boundary_words_differ = "[svMultiPhysics::Application] Dynamic contact-stage wall coefficients differ across the "
                             "FE communicator for marker {}.",
    .snapshot = {.missing = "[svMultiPhysics::Application] Accepted contact-stage marker {} is missing an "
                            "authoritative geometry snapshot on at least one rank.",
                 .revision_differs = "[svMultiPhysics::Application] Accepted contact-stage geometry revision differs "
                                     "across the FE communicator for marker {}.",
                 .storage_incomplete = "[svMultiPhysics::Application] Accepted contact-stage snapshot storage is "
                                       "incomplete across the FE communicator for marker {}.",
                 .stale = "[svMultiPhysics::Application] Accepted contact-stage snapshot is stale or incomplete on at "
                          "least one rank for marker {}."},
    .field_context = "[svMultiPhysics::Application] Accepted contact-stage",
    .field_name = "velocity",
    .evaluation_failed = "[svMultiPhysics::Application] Dynamic contact-stage evaluation failed on at least one rank "
                         "for marker {}.",
    .boundary_count_differs = "[svMultiPhysics::Application] Dynamic contact-stage wall ordering differs across the "
                              "FE communicator for marker {}.",
    .completion_phase = "accepted_contact_stage_evaluation_completion",
    .boundary_functionals_differ = "[svMultiPhysics::Application] The declared contact-stage wall functionals of "
                                   "interface {} differ across the FE communicator.",
    .group_coefficients = "free-surface dynamic-contact evaluation requires finite nonnegative surface tension",
    .boundary_coefficients = "free-surface contact coefficient requires a supported law, a nonnegative marker, an "
                             "angle strictly between zero and pi, law-consistent mobility, positive slip length, and "
                             "positive dynamic viscosity",
    .samples = {.incomplete_revision = "free-surface dynamic-contact evaluation requires a revision-complete snapshot",
                .inactive_side = "free-surface dynamic-contact evaluation requires a physical liquid side",
                .missing_field = "free-surface dynamic-contact evaluation requires a velocity evaluator",
                .mismatched_rule_points =
                    "free-surface dynamic-contact rule has inconsistent reference and physical point counts",
                .invalid_exterior_boundary_geometry =
                    "free-surface dynamic-contact wall rule has invalid physical geometry",
                .degenerate_exterior_boundary_normal = "free-surface dynamic-contact wall rule has a degenerate normal",
                .nonfinite_exterior_boundary_field =
                    "free-surface dynamic-contact wall velocity evaluator returned a non-finite value",
                .nonfinite_tangential_part = "free-surface dynamic-contact wall slip is non-finite",
                .invalid_boundary_subset_geometry = "free-surface dynamic-contact rule has invalid physical geometry",
                .degenerate_boundary_subset_normal = "free-surface dynamic-contact rule has a degenerate normal",
                .degenerate_conormal = "free-surface dynamic-contact rule has no wall-tangential footprint direction",
                .degenerate_tangent = "free-surface dynamic-contact rule has no oriented contact-line tangent",
                .nonfinite_boundary_subset_field =
                    "free-surface dynamic-contact velocity evaluator returned a non-finite value"},
    .invalid_values = "free-surface dynamic-contact state has invalid additive data",
    .nonfinite_totals = "free-surface dynamic-contact state produced a non-finite total",
};

// ---------------------------------------------------------------------------
// The texts of the declared free-surface functional groups (FE level_set
// FunctionalGroupHistory): install, record, the work-channel declarations and
// the communicator coverage, each in the order of its checks
// ---------------------------------------------------------------------------

/// How the records of a free-surface functional group are evaluated (FE level_set FunctionalGroupEvaluation): the
/// four optional channel groups in attach order (endpoint power, active-volume energy, dissipation, exterior-pressure
/// power) and the endpoint-difference work, the channels each declared quantity fills, the wall measures and then the
/// wall rates, the quantities a record needs, the two dissipations the contact stage evaluates, the totals as derive
/// rows, the refusal texts, the binding reasons and the R2.12/R2.113 layouts.
[[nodiscard]] inline const FE::level_set::FunctionalGroupEvaluation& freeSurfaceFunctionalGroupEvaluation()
{
    using FE::systems::ChannelDeclaration;
    using Rule = FE::systems::ChannelIdentity::Rule;
    static const FE::level_set::FunctionalGroupEvaluation evaluation{
        .channel_groups = {
            {.switch_name = "endpoint_functional_power",
             .channels = {"endpoint_liquid_volume_power", "endpoint_liquid_gas_area_power",
                          "endpoint_wetted_wall_area_power", "endpoint_liquid_gas_surface_energy_power",
                          "endpoint_young_wall_energy_power", "endpoint_volume_constraint_power",
                          "endpoint_total_functional_power"},
             .boundary_channels = {"{}wall_wetted_area_power", "{}wall_young_energy_power"},
             .derives = {
                 ChannelDeclaration{.name = "endpoint_wetted_wall_area_power",
                                    .identity = {.rule = Rule::SumOverInstances, .input = "boundary_rows",
                                                 .terms = {{.factors = {{"{}wall_wetted_area_power"}}}},
                                                 .replaces = true}},
                 ChannelDeclaration{.name = "endpoint_young_wall_energy_power",
                                    .identity = {.rule = Rule::SumOverInstances, .input = "boundary_rows",
                                                 .terms = {{.factors = {{"{}wall_young_energy_power"}}}},
                                                 .replaces = true}},
                 ChannelDeclaration{.name = "endpoint_liquid_gas_surface_energy_power",
                                    .identity = {.rule = Rule::LinearCombination,
                                                 .terms = {{.factors = {{"declared.surface_tension"},
                                                                        {"endpoint_liquid_gas_area_power"}}}},
                                                 .replaces = true}},
                 ChannelDeclaration{.name = "endpoint_volume_constraint_power",
                                    .identity = {.rule = Rule::LinearCombination,
                                                 .terms = {{.factors = {{"declared.volume_multiplier"},
                                                                        {"endpoint_liquid_volume_power"}}}},
                                                 .replaces = true}},
                 ChannelDeclaration{.name = "endpoint_total_functional_power",
                                    .identity = {.rule = Rule::LinearCombination,
                                                 .terms = {{.factors = {{"endpoint_liquid_gas_surface_energy_power"}}},
                                                           {.factors = {{"endpoint_young_wall_energy_power"}}},
                                                           {.factors = {{"endpoint_volume_constraint_power"}}}},
                                                 .replaces = true}}},
             .texts = {.state_incomplete = "[svMultiPhysics::Application] Endpoint functional power requires a "
                                           "communicator-consistent endpoint solution and complete accepted-state "
                                           "coverage.",
                       .context_missing = "[svMultiPhysics::Application] Endpoint functional power requires an "
                                          "authoritative geometry snapshot on every rank.",
                       .snapshot_storage = "[svMultiPhysics::Application] Endpoint functional-power snapshot storage "
                                           "is incomplete across the FE communicator for marker {}.",
                       .evaluation_failed = "[svMultiPhysics::Application] Endpoint functional-power evaluation failed "
                                            "on another FE communicator rank for marker {}."}},
            {.switch_name = "active_volume_energy",
             .channels = {"active_volume_liquid_measure", "kinetic_energy", "gravitational_energy",
                          "gravitational_potential_power", "active_volume_total_energy"},
             .point_count = "active_volume_qpoints",
             .point_rule = FE::level_set::GroupPointRule::ActiveVolume,
             .derives = {
                 ChannelDeclaration{.name = "active_volume_total_energy",
                                    .identity = {.rule = Rule::LinearCombination,
                                                 .terms = {{.factors = {{"kinetic_energy"}}},
                                                           {.factors = {{"gravitational_energy"}}}},
                                                 .replaces = true}}},
             .texts = {.state_incomplete = "[svMultiPhysics::Application] Active-volume energy evaluation requires a "
                                           "nonempty communicator-consistent accepted solution.",
                       .context_missing = "[svMultiPhysics::Application] Active-volume energy evaluation requires an "
                                          "authoritative geometry snapshot on every rank.",
                       .snapshot_storage = "[svMultiPhysics::Application] Active-volume energy snapshot storage is "
                                           "incomplete across the FE communicator for marker {}.",
                       .evaluation_failed = "[svMultiPhysics::Application] Active-volume energy evaluation failed on "
                                            "another FE communicator rank for marker {}."}},
            {.switch_name = "active_volume_dissipation",
             .channels = {"active_volume_dissipation_liquid_measure", "bulk_viscous_dissipation_rate"},
             .point_count = "active_volume_dissipation_qpoints",
             .point_rule = FE::level_set::GroupPointRule::ActiveVolume,
             .texts = {.state_incomplete = "[svMultiPhysics::Application] Active-volume dissipation requires a "
                                           "communicator-consistent endpoint solution and complete accepted-state "
                                           "coverage.",
                       .context_missing = "[svMultiPhysics::Application] Active-volume dissipation requires an "
                                          "authoritative geometry snapshot on every rank.",
                       .snapshot_storage = "[svMultiPhysics::Application] Active-volume dissipation snapshot storage "
                                           "is incomplete across the FE communicator for marker {}.",
                       .evaluation_failed = "[svMultiPhysics::Application] Active-volume dissipation evaluation failed "
                                            "on another FE communicator rank for marker {}."}},
            {.switch_name = "external_pressure_power",
             .channels = {"exterior_pressure_surface_area", "exterior_pressure_outward_liquid_flux_rate",
                          "exterior_pressure_power"},
             .point_count = "exterior_pressure_surface_qpoints",
             .point_rule = FE::level_set::GroupPointRule::Interface,
             .texts = {.state_incomplete = "[svMultiPhysics::Application] Exterior-pressure power requires a "
                                           "communicator-consistent endpoint solution and complete accepted-state "
                                           "coverage.",
                       .context_missing = "[svMultiPhysics::Application] Exterior-pressure power requires an "
                                          "authoritative geometry snapshot on every rank.",
                       .snapshot_storage = "[svMultiPhysics::Application] Exterior-pressure-power snapshot storage is "
                                           "incomplete across the FE communicator for marker {}.",
                       .evaluation_failed = "[svMultiPhysics::Application] Exterior-pressure-power evaluation failed "
                                            "on another FE communicator rank for marker {}."}}},
        .endpoint_difference = {
            .group = 1u,
            .field_slot = "velocity_field",
            .previous_revision = "energy_law_previous_velocity_revision",
            .endpoint_revision = "energy_law_endpoint_velocity_revision",
            .point_count = "energy_law_qpoints",
            .channels = {"energy_law_liquid_measure", "energy_law_kinetic_before_on_sample_domain",
                         "energy_law_kinetic_after", "energy_law_kinetic_change_on_sample_domain",
                         "energy_law_step_integrated_inertia_work", "energy_law_time_discretization_loss",
                         "energy_law_kinetic_identity_residual", "energy_law_kinetic_after_on_sample_domain",
                         "energy_law_energy_after", "energy_law_energy_before", "energy_law_remainder",
                         "energy_law_pairing_sum_square", "energy_law_pairing_difference_square",
                         "energy_law_identity_left", "energy_law_kinetic_transport_input"},
            .quantity = "kinetic_energy",
            .previous_value = "energy_law_kinetic_before_on_sample_domain",
            .difference_value = "energy_law_time_discretization_loss",
            .previous_mass = "kinetic_energy_before_on_sample_domain",
            .difference_mass = "time_discretization_loss",
            .after_value = "energy_law_kinetic_after_on_sample_domain",
            .energy_after = "energy_law_energy_after",
            .energy_before = "energy_law_energy_before",
            .remainder = "energy_law_remainder",
            .pairing_sum_square = "energy_law_pairing_sum_square",
            .pairing_difference_square = "energy_law_pairing_difference_square",
            .sample_point_count = "energy_law_sample_qpoints",
            // On a step of nonzero length; zeros on a zero-duration baseline.
            .derives = {
                ChannelDeclaration{
                    .name = "energy_law_kinetic_change_on_sample_domain",
                    .identity = {.rule = Rule::LinearCombination,
                                 .terms = {{.factors = {{"energy_law_kinetic_after_on_sample_domain"}}},
                                           {.factors = {{"energy_law_kinetic_before_on_sample_domain"}}}},
                                 .signs = {1, -1}, .when = "step_length", .replaces = true}},
                ChannelDeclaration{
                    .name = "energy_law_step_integrated_inertia_work",
                    .identity = {.rule = Rule::LinearCombination,
                                 .terms = {{.factors = {{"energy_law_pairing_sum_square"}}},
                                           {.factors = {{"energy_law_pairing_difference_square"}}}},
                                 .signs = {1, -1}, .when = "step_length", .replaces = true}},
                ChannelDeclaration{
                    .name = "energy_law_time_discretization_loss",
                    .identity = {.rule = Rule::LinearCombination,
                                 .terms = {{.factors = {{"energy_law_step_integrated_inertia_work"}}},
                                           {.factors = {{"energy_law_kinetic_change_on_sample_domain"}}}},
                                 .signs = {1, -1}, .when = "step_length", .replaces = true}},
                ChannelDeclaration{
                    .name = "energy_law_kinetic_identity_residual",
                    .identity = {.rule = Rule::LinearCombination,
                                 .terms = {{.factors = {{"energy_law_step_integrated_inertia_work"}}},
                                           {.factors = {{"energy_law_energy_after"}}},
                                           {.factors = {{"energy_law_energy_before"}}},
                                           {.factors = {{"energy_law_remainder"}}}},
                                 .signs = {1, -1, 1, -1}, .when = "step_length", .replaces = true}},
                ChannelDeclaration{
                    .name = "energy_law_identity_left",
                    .identity = {.rule = Rule::LinearCombination,
                                 .terms = {{.factors = {{"energy_law_pairing_sum_square"}}},
                                           {.factors = {{"energy_law_energy_before"}}}},
                                 .when = "step_length", .replaces = true}},
                ChannelDeclaration{
                    .name = "energy_law_kinetic_transport_input",
                    .identity = {.rule = Rule::LinearCombination,
                                 .terms = {{.factors = {{"energy_law_kinetic_after"}}},
                                           {.factors = {{"energy_law_kinetic_after_on_sample_domain"}}},
                                           {.factors = {{"energy_law_kinetic_before_on_sample_domain"}}}},
                                 .signs = {1, -1, 1}, .when = "step_length", .replaces = true}}},
            .texts = {.previous_presence_differs = "[svMultiPhysics::Application] Energy-law kinetic-work endpoint "
                                                   "coverage differs across the FE communicator.",
                      .state_incomplete = "[svMultiPhysics::Application] Energy-law kinetic work requires "
                                          "communicator-consistent previous and endpoint solutions with complete "
                                          "accepted-state coverage.",
                      .context_missing = "[svMultiPhysics::Application] Energy-law kinetic work requires an "
                                         "authoritative endpoint geometry snapshot on every rank.",
                      .previous_revision = {.slice_outside_state = "[svMultiPhysics::Application] Energy-law "
                                                                   "previous velocity revision field slice is outside "
                                                                   "the FE-ordered solution.",
                                            .divergence = FE::level_set::kMaintenanceAlgebraicRevisionDivergenceText},
                      .endpoint_revision = {.slice_outside_state = "[svMultiPhysics::Application] Energy-law "
                                                                   "endpoint velocity revision field slice is outside "
                                                                   "the FE-ordered solution.",
                                            .divergence = FE::level_set::kMaintenanceAlgebraicRevisionDivergenceText},
                      .snapshot_storage = "[svMultiPhysics::Application] Energy-law kinetic-work endpoint snapshot "
                                          "storage is incomplete across the FE communicator for marker {}.",
                      .evaluation_failed = "[svMultiPhysics::Application] Energy-law kinetic-work evaluation "
                                           "failed on another FE communicator rank for marker {}.",
                      .point_count_differs = "[svMultiPhysics::Application] Energy-law kinetic work and the "
                                             "accepted stored energy cover different liquid quadrature for marker "
                                             "{}."}},
        .quantities = {
            {"liquid_volume", {"liquid_volume", "active_volume_liquid_measure",
                               "active_volume_dissipation_liquid_measure", "energy_law_liquid_measure"}},
            {"liquid_gas_area", {"liquid_gas_area", "exterior_pressure_surface_area"}},
            {"liquid_gas_surface_energy", {"liquid_gas_surface_energy"}},
            {"kinetic_energy", {"kinetic_energy", "energy_law_kinetic_after"}},
            {"gravitational_energy", {"gravitational_energy"}},
            {"gravitational_potential_power", {"gravitational_potential_power"}},
            {"bulk_viscous_dissipation_rate", {"bulk_viscous_dissipation_rate"}},
            {"liquid_volume_flux", {"exterior_pressure_outward_liquid_flux_rate"}},
            {"external_pressure_power", {"exterior_pressure_power"}},
            {"liquid_volume_rate", {"endpoint_liquid_volume_power"}},
            {"liquid_gas_area_rate", {"endpoint_liquid_gas_area_power"}}},
        .boundary_passes = {
            {{"wetted_area", {"{}wall_wetted_area"}}, {"young_energy", {"{}wall_young_energy"}},
             {"contact_measure", {"{}wall_contact_measure"}}},
            {{"wetted_area_rate", {"{}wall_wetted_area_power"}}, {"young_energy_rate", {"{}wall_young_energy_power"}}}},
        .required_quantities = {
            {"liquid_volume", ""}, {"liquid_gas_area", ""}, {"liquid_gas_surface_energy", ""},
            {"kinetic_energy", "active_volume_qpoints"}, {"gravitational_energy", "active_volume_qpoints"},
            {"gravitational_potential_power", "active_volume_qpoints"},
            {"bulk_viscous_dissipation_rate", "active_volume_dissipation_qpoints"},
            {"external_pressure_power", "exterior_pressure_surface_qpoints"},
            {"liquid_volume_flux", "exterior_pressure_surface_qpoints"},
            {"liquid_volume_rate", "endpoint_liquid_volume_power"},
            {"liquid_gas_area_rate", "endpoint_liquid_volume_power"}},
        .required_boundary_quantities = {{"wetted_area_rate", false}, {"young_energy_rate", true}},
        .stage_quantity_suffixes = {"contact_line_friction_dissipation", "wall_slip_dissipation"},
        .derives = {
            ChannelDeclaration{.name = "wetted_wall_area",
                               .identity = {.rule = Rule::SumOverInstances, .input = "boundary_rows",
                                            .terms = {{.factors = {{"{}wall_wetted_area"}}}},
                                            .replaces = true}},
            ChannelDeclaration{.name = "contact_measure",
                               .identity = {.rule = Rule::SumOverInstances, .input = "boundary_rows",
                                            .terms = {{.factors = {{"{}wall_contact_measure"}}}},
                                            .replaces = true}},
            ChannelDeclaration{.name = "young_wall_energy",
                               .identity = {.rule = Rule::SumOverInstances, .input = "boundary_rows",
                                            .terms = {{.factors = {{"{}wall_young_energy"}}}},
                                            .replaces = true}},
            ChannelDeclaration{.name = "volume_constraint_potential",
                               .identity = {.rule = Rule::LinearCombination,
                                            .terms = {{.factors = {{"declared.volume_multiplier"}, {"liquid_volume"}}}},
                                            .replaces = true}},
            ChannelDeclaration{.name = "total_potential",
                               .identity = {.rule = Rule::LinearCombination,
                                            .terms = {{.factors = {{"liquid_gas_surface_energy"}}},
                                                      {.factors = {{"young_wall_energy"}}},
                                                      {.factors = {{"volume_constraint_potential"}}}},
                                            .replaces = true}}},
        .texts = {
            .declarations_differ = "[svMultiPhysics::Application] Free-surface functional declarations differ across "
                                   "the FE communicator.",
            .context_missing = "[svMultiPhysics::Application] Free-surface functional evaluation requires an "
                               "authoritative cut-integration context on every rank.",
            .declaration_content_differs = "[svMultiPhysics::Application] Free-surface functional declaration content "
                                           "differs across the FE communicator.",
            .declaration_words_differ = "[svMultiPhysics::Application] Free-surface functional declaration ordering or "
                                        "scalar parameters differ across the FE communicator.",
            .snapshot = {.missing = "[svMultiPhysics::Application] Free-surface functional marker {} is missing an "
                                    "authoritative geometry snapshot on at least one rank.",
                         .revision_differs = "[svMultiPhysics::Application] Free-surface geometry revision differs "
                                             "across the FE communicator for marker {}",
                         .revision_detail = true,
                         .storage_incomplete = "[svMultiPhysics::Application] Free-surface geometry snapshot storage "
                                               "is incomplete across the FE communicator for marker {}.",
                         .stale = "[svMultiPhysics::Application] Free-surface geometry snapshot is stale or incomplete "
                                  "on at least one rank for marker {}."},
            .snapshot_incomplete = "free-surface functional requires a revision-complete snapshot",
            .boundary_markers = {.exterior_boundary_rule_without_marker = "free-surface functional encountered "
                                                                          "exterior-boundary geometry without a "
                                                                          "physical marker",
                                 .contact_rule_without_marker = "free-surface functional encountered contact geometry "
                                                                "without a physical marker"},
            .boundary_count_differs = "[svMultiPhysics::Application] Free-surface functional wall sets differ across "
                                      "the FE communicator for marker {}.",
            .boundary_order_differs = "[svMultiPhysics::Application] Free-surface functional wall ordering differs "
                                      "across the FE communicator for marker {}.",
            .boundary_declared_differs = "[svMultiPhysics::Application] Free-surface functional wall coefficient "
                                         "presence differs across the FE communicator for marker {}.",
            .boundary_coefficients_differ = "[svMultiPhysics::Application] Free-surface functional wall angles differ "
                                            "across the FE communicator for marker {}.",
            .quantity_missing = "[svMultiPhysics::Application] The free-surface record of interface {} needs the "
                                "declared functional {}; the formulation states its energies, powers and measures as "
                                "measured 0-forms (D49).",
            .boundary_quantity_missing = "[svMultiPhysics::Application] The free-surface record of interface {} needs "
                                         "the declared wall functional {}wall.{}.{}; the contact-line part of the wall "
                                         "power is a measured 0-form (D49).",
            .forms_differ = "[svMultiPhysics::Application] The declared free-surface functionals of interface {} "
                            "differ across the FE communicator.",
            .pre_maintenance_revision = "[svMultiPhysics::Application] The pre-maintenance endpoint state revision "
                                        "must be nonzero and identical across the FE communicator.",
            .state_revision = "[svMultiPhysics::Application] The accepted state revision must be nonzero and identical "
                              "across the FE communicator.",
            .stage_coverage_differs = "[svMultiPhysics::Application] Accepted contact-stage coverage differs across "
                                      "the FE communicator.",
            .stage_markers = "[svMultiPhysics::Application] Accepted contact-stage states must have "
                             "communicator-consistent unique nonnegative interface markers and must bind to the "
                             "pre-maintenance endpoint revision.",
            .record_context_missing = "[svMultiPhysics::Application] Accepted free-surface functional history requires "
                                      "the authoritative cut-integration context.",
            .record_snapshot_missing = "[svMultiPhysics::Application] Accepted free-surface functional history cannot "
                                       "resolve its authoritative geometry snapshot.",
            .stage_coverage_mismatch = "[svMultiPhysics::Application] Accepted contact-stage coverage does not match "
                                       "the free-surface declaration for marker {}.",
            .undeclared_stage = "[svMultiPhysics::Application] Accepted contact-stage states include an undeclared "
                                "interface marker.",
            .latest_group = "[svMultiPhysics::Application] Latest accepted free-surface history is not one complete "
                            "declaration-aligned provenance group on every rank.",
            .latest_provenance = "[svMultiPhysics::Application] Latest accepted free-surface history provenance "
                                 "differs across the FE communicator.",
            .maintenance_order_differs = "[svMultiPhysics::Application] Level-set maintenance functional ordering "
                                         "differs across the FE communicator.",
            .maintenance_snapshot_missing = "[svMultiPhysics::Application] Level-set maintenance work could not "
                                            "resolve its authoritative geometry snapshot."},
        .binding = {.zero_duration_revisions_differ = "zero_duration_baseline_with_distinct_velocity_endpoints",
                    .no_previous_group = "no_previously_accepted_endpoint",
                    .incomplete_history = "incomplete_accepted_functional_history",
                    .latest_group_misaligned = "latest_accepted_group_not_declaration_aligned",
                    .previous_without_group = "previous_endpoint_without_kinetic_work",
                    .previous_revision_differs = "previous_velocity_differs_from_recorded_endpoint"},
        .mass_layout = freeSurfaceFunctionalMassRecordLayout(),
        .binding_layout = freeSurfaceKineticWorkBindingRecordLayout(),
    };
    return evaluation;
}

/// The install and record texts, the stage channels a centroid secant reads, the R2.11/R2.6 layouts, the contact
/// stages' staging, binding, capture and constraint data, and how the records are evaluated.
[[nodiscard]] inline const FE::level_set::FunctionalGroupTexts& freeSurfaceFunctionalGroupTexts()
{
    static const FE::level_set::FunctionalGroupTexts texts{
        .declarations_closed = "FESystem::declareFreeSurfaceDiscreteFunctional: "
                               "declarations cannot change after accepted history has begun",
        .interface_marker = "FESystem::declareFreeSurfaceDiscreteFunctional: interface marker must be nonnegative",
        .level_set_field_unknown = "FESystem::declareFreeSurfaceDiscreteFunctional: unknown level-set field",
        .level_set_field_shape =
            "FESystem::declareFreeSurfaceDiscreteFunctional: level-set field must be a scalar volume field",
        .domain_id_empty =
            "FESystem::declareFreeSurfaceDiscreteFunctional: geometry domain identifier must be nonempty",
        .owner_empty = "FESystem::declareFreeSurfaceDiscreteFunctional: owner component must be nonempty",
        .selector_value = {"FESystem::declareFreeSurfaceDiscreteFunctional: unknown capillary balance method",
                           "FESystem::declareFreeSurfaceDiscreteFunctional: unknown capillary balance qualification"},
        .selectors_together = "FESystem::declareFreeSurfaceDiscreteFunctional: "
                              "capillary balance method and qualification must be selected together",
        .selection_inadmissible = "FESystem::declareFreeSurfaceDiscreteFunctional: "
                                  "no capillary balance method is qualified in the current implementation",
        .selector_dependency = "FESystem::declareFreeSurfaceDiscreteFunctional: "
                               "endpoint functional power requires the discrete-energy capillary method",
        .active_side = "FESystem::declareFreeSurfaceDiscreteFunctional: liquid side must be Negative or Positive",
        .coefficient = {"FESystem::declareFreeSurfaceDiscreteFunctional: "
                        "surface tension must be finite and nonnegative",
                        "FESystem::declareFreeSurfaceDiscreteFunctional: volume multiplier must be finite",
                        "FESystem::declareFreeSurfaceDiscreteFunctional: active-volume energy requires the declared "
                        "liquid side, positive finite density, and finite gravitational data",
                        "FESystem::declareFreeSurfaceDiscreteFunctional: active-volume energy requires the declared "
                        "liquid side, positive finite density, and finite gravitational data",
                        "FESystem::declareFreeSurfaceDiscreteFunctional: active-volume energy requires the declared "
                        "liquid side, positive finite density, and finite gravitational data",
                        "FESystem::declareFreeSurfaceDiscreteFunctional: active-volume dissipation requires the "
                        "declared liquid side and positive finite dynamic viscosity",
                        "FESystem::declareFreeSurfaceDiscreteFunctional: exterior-pressure power requires the "
                        "declared liquid side and finite pressure"},
        .switch_dependency = "FESystem::declareFreeSurfaceDiscreteFunctional: a complete static conservative "
                             "body-force declaration requires active-volume energy parameters",
        .boundary = "FESystem::declareFreeSurfaceDiscreteFunctional: every Young wall coefficient requires a "
                    "nonnegative marker and a finite angle strictly in (0, pi)",
        .boundary_duplicate = "FESystem::declareFreeSurfaceDiscreteFunctional: duplicate Young wall coefficient marker",
        .boundary_tags = "FESystem::declareFreeSurfaceDiscreteFunctional: every contact coefficient requires a "
                         "supported law, a nonnegative marker, a finite angle strictly in (0, pi), law-consistent "
                         "mobility, finite positive slip length, and finite positive dynamic viscosity",
        .slot_unregistered = "FESystem::declareFreeSurfaceDiscreteFunctional: active-volume energy/dissipation, "
                             "exterior-pressure/endpoint functional power, and dynamic-contact telemetry require a "
                             "registered velocity field",
        .slot_shape = "FESystem::declareFreeSurfaceDiscreteFunctional: active-volume energy/dissipation, "
                      "exterior-pressure/endpoint functional power, and dynamic-contact telemetry require an unknown "
                      "vector volume field",
        .interface_owned =
            "FESystem::declareFreeSurfaceDiscreteFunctional: interface marker {} already has functional owner '{}'",
        .single_owner = "FESystem::declareFreeSurfaceDiscreteFunctional: active-volume energy/dissipation owner is "
                        "already assigned to interface marker {} by '{}'; the current one-phase accounting contract "
                        "permits exactly one bulk owner",
        .endpoint_incomplete = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: accepted time and dt must be "
                               "finite, dt must be nonnegative, and the pre-maintenance endpoint, accepted-state, and "
                               "any present extension-map revisions must be nonzero",
        .setup_incomplete = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: system setup must be complete",
        .record_count =
            "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: expected exactly one state for every declaration",
        .record_order = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                        "states must be unique and sorted by declared interface marker",
        .geometry_revision_incomplete =
            "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: geometry revision is incomplete",
        .geometry_provenance = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                               "geometry provenance does not match the declaration and state",
        .stage_presence = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                          "contact-stage state presence does not match the declaration",
        .stage_provenance_incomplete =
            "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: contact-stage provenance is incomplete",
        .stage_endpoint_revision = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                                   "contact-stage endpoint revision does not match the pre-maintenance endpoint "
                                   "revision",
        .stage_time = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: contact-stage time is inconsistent",
        .stage_shape = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                       "a non-endpoint contact stage requires authentic first-order generalized-alpha provenance",
        .stage_parameter_family = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: contact-stage first-order "
                                  "generalized-alpha provenance is outside the supported rho-infinity family",
        .stage_fraction = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                          "contact-stage generalized-alpha alpha_f is inconsistent",
        .stage_step = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                      "contact-stage generalized-alpha dt is inconsistent",
        .stage_geometry = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                          "contact-stage geometry provenance does not match the declaration and state",
        .secants_without_stage = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                                 "contact-line kinematics require an accepted contact stage",
        .secant_incomplete = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                             "contact-line geometric kinematics are incomplete or non-finite",
        .secant_check = {"FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                         "contact-line kinematics projection direction is inconsistent",
                         "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                         "contact-line kinematics stage interval is inconsistent",
                         "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                         "projected contact-centroid speed is inconsistent",
                         "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                         "contact-line kinematics fluid speed is inconsistent",
                         "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                         "fluid/geometric contact-speed mismatch is inconsistent"},
        .initial_secants = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: initial accepted contact history "
                           "cannot contain geometric kinematics without a previous accepted stage",
        .history_incomplete = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                              "accepted history is not a complete declaration-aligned group",
        .history_alignment = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                             "latest accepted history rows do not share one provenance and declaration ordering",
        .history_order = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: accepted history must be monotone",
        .secant_binding = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: contact-line kinematics do not "
                          "bind to the latest accepted stage and contact-position history",
        .replay_provenance = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                             "an accepted step cannot be recorded with conflicting provenance",
        .replay_differs = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: "
                          "an accepted step cannot be replayed with different functional state",
        .secant_channels = {.measure = "contact_measure",
                            .mean_position = "contact_mean_position",
                            .mean_direction = "contact_mean_footprint_direction",
                            .mean_field_speed = "contact_mean_speed"},
        .declaration_layout = freeSurfaceFunctionalDeclarationRecordLayout(),
        .record_layout = freeSurfaceFunctionalHistoryRecordLayout(),
        .pending_stages = acceptedContactStageTexts,
        .stage_capture = {.boundary_fingerprint_tag = contactBoundaryFingerprintTag,
                          .boundary_fingerprint_texts = contactBoundaryFingerprintTexts,
                          .identity_factor = 512.0,
                          .texts = contactAttemptStageTexts,
                          .slice_texts = contactStageSliceTexts},
        .stage_constraints = acceptedContactStageConstraintData,
        .evaluation = freeSurfaceFunctionalGroupEvaluation(),
    };
    return texts;
}

/// The texts of a residual-work channel declaration ("{}": the operator, then the channel).
[[nodiscard]] inline const FE::level_set::WorkChannelTexts& freeSurfaceResidualWorkTexts()
{
    static const FE::level_set::WorkChannelTexts texts{
        .after_setup = "FESystem::declareFreeSurfaceResidualWork: declarations cannot change after setup",
        .channel_invalid = "FESystem::declareFreeSurfaceResidualWork: channel is invalid",
        .owner_empty = "FESystem::declareFreeSurfaceResidualWork: owner component must be nonempty",
        .applicability_invalid = "FESystem::declareFreeSurfaceResidualWork: applicability is invalid",
        .operator_missing = "FESystem::declareFreeSurfaceResidualWork: a produced channel requires an operator tag",
        .operator_not_installed = "FESystem::declareFreeSurfaceResidualWork: produced operator '{}' is not installed",
        .operator_named = "FESystem::declareFreeSurfaceResidualWork: an inapplicable channel cannot name an operator",
        .duplicate = "FESystem::declareFreeSurfaceResidualWork: channel '{}' already has an owner",
    };
    return texts;
}

/// The texts of the system's external boundary-energy coverage.
[[nodiscard]] inline const FE::level_set::WorkChannelTexts& freeSurfaceExternalBoundaryEnergyTexts()
{
    static const FE::level_set::WorkChannelTexts texts{
        .after_setup = "FESystem::declareFreeSurfaceExternalBoundaryEnergy: declaration cannot change after setup",
        .owner_empty = "FESystem::declareFreeSurfaceExternalBoundaryEnergy: owner component must be nonempty",
        .applicability_invalid = "FESystem::declareFreeSurfaceExternalBoundaryEnergy: channel applicability is invalid",
        .duplicate = "FESystem::declareFreeSurfaceExternalBoundaryEnergy: the system already has an "
                     "external-boundary energy owner",
    };
    return texts;
}

/// The texts of the communicator coverage of the declared functional groups.
inline constexpr FE::systems::DeclarationCoverageTexts functionalGroupCoverageTexts{
    .count = "[svMultiPhysics::Application] Free-surface functional declaration coverage differs across the FE "
             "communicator.",
    .content = "[svMultiPhysics::Application] Free-surface functional declaration content differs across the FE "
               "communicator.",
    .coefficients = "[svMultiPhysics::Application] Free-surface capillary-balance method declarations differ across "
                    "the FE communicator.",
    .selected_count = "[svMultiPhysics::Application] Dynamic contact-stage declaration coverage differs across the FE "
                      "communicator.",
};

} // namespace free_surface

} // namespace navier_stokes
} // namespace formulations
} // namespace Physics
} // namespace svmp

#endif // SVMP_PHYSICS_FORMULATIONS_NAVIERSTOKES_INCOMPRESSIBLE_NAVIER_STOKES_VMS_MODULE_H
