/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

/**
 * @file IncompressibleNavierStokesVMSModule.cpp
 * @brief Incompressible Navier-Stokes (residual-based VMS) with free surfaces
 *
 * Find (u, p) on the liquid Omega (the mesh, or the cut side Omega_h of a
 * level-set geometry) such that for all (v, q)
 *
 *   int_Omega rho (dt u + (grad u) a - f) . v + 2 mu eps(u) : eps(v) - p div v + q div u
 *     + SUPG/PSPG/LSIC and cross-stress terms of the static subscales u', p'
 *     + boundary and free-surface terms                                         = 0,
 *
 * with a = u - w the velocity relative to the mesh.  The boundary and
 * free-surface terms are stated in NavierStokesBCFactories.h. Options
 * prepares the model requirements and domain identities; shared FE services
 * execute field, initialization, constraint and installation declarations.
 * The physical laws and the Forms consuming those declarations stay here.
 */

#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Formulations/NavierStokes/NavierStokesBCFactories.h"
#include "FE/Basis/BasisTraits.h"
#include "FE/Spaces/ProductSpace.h"

// Model requirements and the authoritative energy/work declarations.
#include "Physics/Options/NavierStokesOptionRules.h"
#include "Physics/Options/NavierStokesOptionSchema.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

#include "FE/TimeStepping/ConstantStepRequirement.h"
#include "FE/Systems/StageEndpointMap.h"
#include "FE/TimeStepping/OverlappingFieldInitialization.h"

#include "FE/Analysis/ConstitutiveLawMetadata.h"
#include "FE/Constitutive/MetadataTaggedModel.h"
#include "FE/Constraints/ConstraintPlan.h"
#include "FE/Constraints/CoupledFieldGaugeConstraint.h"
#include "FE/Constraints/GaugeRegistry.h"
#include "FE/Constraints/VertexDirichletConstraint.h"
#include "FE/Forms/CellMetric.h"
#include "FE/Forms/CutCellForms.h"
#include "FE/Forms/IntegrationDomain.h"
#include "FE/Forms/Vocabulary.h"
#include "FE/Interfaces/LevelSetInterfaceDomain.h"
#include "FE/LevelSet/LevelSetGeometry.h"
#include "FE/LevelSet/LevelSetSideSupport.h"
#include "FE/Systems/ALEBinding.h"
#include "FE/Systems/BoundaryConditionManager.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/FieldBinding.h"
#include "FE/Systems/FormsInstaller.h"
#include "FE/Systems/FormulationBuilder.h"
#include "FE/Systems/MeshBoundaryKinematics.h"
#include "FE/Systems/SystemCollectives.h"
#include "FE/Systems/VertexFieldInitialization.h"
#include "FE/Assembly/Assembler.h"
#include "FE/Backends/Interfaces/GenericVector.h"
#include "FE/Core/Logger.h"
#include "FE/Dofs/EntityDofMap.h"
#include "FE/Geometry/FrameGeometry.h"
#include "Interfaces/GeneratedActiveBoundaryDomain.h"
#include "Interfaces/GeneratedInterfaceBoundaryIntersectionDomain.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace svmp {
namespace Physics {
namespace formulations {
namespace navier_stokes {

using namespace svmp::FE::forms;
namespace fs = svmp::FE::systems;
namespace cs = svmp::FE::constraints;
using FE::FieldId;
using FE::Real;
using Options = IncompressibleNavierStokesVMSOptions;

int convectionCellQuadratureDegree(const fs::FESystem& system, const FE::spaces::FunctionSpace& velocity_space)
{
    const auto* product = dynamic_cast<const FE::spaces::ProductSpace*>(&velocity_space);
    const auto& basis_space = product ? *product->base_space() : velocity_space;
    if (!basis_space.is_variable_order() && basis_space.polynomial_order() <= 1) {
        return 0;
    }
    int degree = 0;
    const auto& mesh = system.meshAccess();
    mesh.forEachCell([&](FE::GlobalIndex cell) {
        const int p = basis_space.polynomial_order(cell);
        if (p <= 1) return;
        // A derivative reduces total degree on a simplex. On a tensor
        // cell a transverse coordinate can still have degree 3p.
        const int cell_degree = 3 * p - (FE::basis::is_simplex(mesh.getCellType(cell)) ? 1 : 0);
        degree = std::max(degree, cell_degree);
    });
#if FE_HAS_MPI
    // A rank holding only simplices would otherwise integrate its cells
    // differently from one that also holds a tensor cell.
    degree = static_cast<int>(
        fs::collectiveMaxDouble(degree, fs::CollectiveCommunicator(system.activeMpiCommunicator())));
#endif
    return degree;
}

IncompressibleNavierStokesVMSModule::IncompressibleNavierStokesVMSModule(
    std::shared_ptr<const FE::spaces::FunctionSpace> velocity_space,
    std::shared_ptr<const FE::spaces::FunctionSpace> pressure_space,
    IncompressibleNavierStokesVMSOptions options)
    : velocity_space_(std::move(velocity_space))
    , pressure_space_(std::move(pressure_space))
    , options_(std::move(options))
{
}

IncompressibleNavierStokesVMSModule::IncompressibleNavierStokesVMSModule(
    std::shared_ptr<const FE::spaces::FunctionSpace> negative_velocity_space,
    std::shared_ptr<const FE::spaces::FunctionSpace> negative_pressure_space,
    std::shared_ptr<const FE::spaces::FunctionSpace> positive_velocity_space,
    std::shared_ptr<const FE::spaces::FunctionSpace> positive_pressure_space,
    IncompressibleTwoFluidOptions options)
    : velocity_space_(std::move(negative_velocity_space))
    , pressure_space_(std::move(negative_pressure_space))
    , positive_velocity_space_(std::move(positive_velocity_space))
    , positive_pressure_space_(std::move(positive_pressure_space))
    , two_fluid_options_(std::move(options))
{
}

// ---------------------------------------------------------------------------
// Bulk residual
// ---------------------------------------------------------------------------

namespace {

struct BulkCellScales {
    FormExpr metric;
    FormExpr inverse_divergence_length_squared;
};

// The same scales on a fitted cell and on a cell integrated on one side of a
// level set, so that an uncut phase restriction is the fitted operator.
BulkCellScales bulkCellScales(const NavierStokesTerms& terms)
{
    auto cell = FE::ElementType::Unknown;
    bool mixed_families = false;
    const auto read_space = [&](const FormExprNode& node, const FormExprNode*) {
        const auto* space = node.spaceSignature();
        if (!space || element_dimension(space->element_type) != terms.dim) {
            return;
        }
        if (cell != FE::ElementType::Unknown && to_mesh_family(cell) != to_mesh_family(space->element_type)) {
            mixed_families = true;
        }
        cell = space->element_type;
    };
    for (const auto* field : {&terms.v, &terms.q, &terms.u, &terms.p}) {
        fs::forEachNodeThroughLawBodies(*field, read_space);
    }
    if (cell != FE::ElementType::Unknown && !mixed_families) {
        auto metric = cellMetric(cell);
        auto inverse_length_squared = trace(metric);
        return {metric, inverse_length_squared};
    }
    // A form written without a unique parent cell uses the original chart metric.
    const auto inverse = Jinv();
    auto metric = transpose(inverse) * inverse;
    return {metric, trace(metric)};
}

} // namespace

// The damping constants of the dynamic subgrid scales.
//
// c_nu.  Testing the three rows with (u, p, z) gives the dissipation
// A(u, u) + |beta^1/2 z|^2 - 2 (D u, z)_h with A(u, u) = 2 mu |eps(u)|^2 and
// D u = div(2 mu eps(u)).  It is bounded below by (1 - theta)(A(u, u) +
// |beta^1/2 z|^2) when |beta^-1/2 D v| <= theta A(v, v)^1/2, theta < 1, for
// every velocity v (report eq. (6)).  With the cell inverse inequality
//   |D v|_K^2 <= C_I (mu / h_K^2) A_K(v, v)
// and beta >= c_nu mu / h_K^2 this holds with theta = sqrt(C_I / c_nu), a
// condition on the space alone, independent of the step.  C_I is the largest
// generalized eigenvalue h_K^2 |div(2 eps v)|_K^2 / (2 |eps v|_K^2) over the
// cell's vector Lagrange space (rigid motions excluded), with h_K = h(), the
// cell diameter (exact values, unit cells):
//   Quad4 Q1: square 8 (4 with h = side, report section 6), rectangle 2:1 10,
//             skewed: parallelogram of shear 0.1 / 0.3 / 0.5: 14.5 / 35.5 / 69;
//   Hex8 Q1:  cube 24, box 2:1:1 36, sheared 0.3 66.5;
//   Tri6 P2:  equilateral 72, right isosceles 168, obtuse 120 deg 456;
//   Quad9 Q2: square 98.2;  Tet10 P2: regular 160, Kuhn (cube / 6) 565;
//   Hex27 Q2: cube 240;
//   Tri3, Tet4 (affine P1): 0, D v = 0.
// Where the condition binds, c_nu = 4 C_I of the family's reference cell (the
// square, the cube, the right isosceles triangle of a split square, the Kuhn
// tetrahedron of a split cube), rounded up: theta = 1/2 there, and theta < 1
// on every cell with C_I(K) < c_nu, four times the reference value:
//   Quad4 Q1 32, Hex8 Q1 96, Quad4 Q2 393, Hex8 Q2 960, Tri3 P2 672,
//   Tet4 P2 2260.
// On the square this reproduces the steady checkerboard ratio 3/2 of report
// section 6 (24 / c_nu with h = side is 48 / c_nu with the diameter).  Cells
// outside these classes (strong skew: a parallelogram of shear 0.3 already
// has C_I = 35.5 > 32) keep exact consistency but lose the energy guarantee.
// On affine P1 simplices the condition holds for every c_nu > 0 (D v = 0),
// so stability does not fix the constant there.  They take the value of the
// tensor cell of the same dimension, 32 in 2D and 96 in 3D: the spatial
// damping is family-consistent (cells of equal diameter get equal viscous
// time scales, simplex or tensor).  Accuracy decides it.  With D u_h = 0 on
// these cells the subscale row lacks -mu Lap u, and the stabilization
// carries a consistency defect tau mu Lap u (tau = 1/beta).  While the
// advective part of beta dominates, up to N* = sqrt(2) c_a rho |u| / (c_nu mu)
// cells per unit length (h = sqrt(2)/N), tau is proportional to h and the
// velocity L2 rate falls toward one; beyond N* tau ~ h^2/(c_nu mu) and the
// defect is O(h^2).  On the fitted manufactured case (rho = 1, |u| ~ 1,
// mu = 0.01, c_a = 2) the published c_1 = 4 (Codina 2002, h = diameter) puts
// N* near 71 and gave consecutive velocity L2 rates 1.75, 1.36, 1.27 over
// N = 8 ... 64; c_nu = 32 puts N* near 9 and gave 2.05, 2.01, 2.00.  The
// value was chosen after that measurement (phase 3 gate (c) and its
// diagnostic), not before it.
//
// c_a.  The advective part does not enter the condition (it only increases
// beta; any c_a > 0 serves the pressure estimate, report section 5).  It is
// the published advective constant with h the cell diameter, c_2 = 2 p for
// degree p (Codina 2002; Gravenkamp, Codina and Principe 2024, section 4.3).
//
// The derivations hold for the affine or multilinear geometry of the linear
// cells; a velocity space on another reference cell (curved geometry, wedges,
// pyramids) or of another degree has no constant and is refused.
std::optional<DynamicSubscaleDampingCoefficients> dynamicSubscaleDampingCoefficients(FE::ElementType cell, int order)
{
    using FE::ElementType;
    const bool two_d = cell == ElementType::Triangle3 || cell == ElementType::Quad4;
    const bool three_d = cell == ElementType::Tetra4 || cell == ElementType::Hex8;
    if (!two_d && !three_d) {
        return std::nullopt;
    }
    const bool simplex = cell == ElementType::Triangle3 || cell == ElementType::Tetra4;
    if (order == 1) {
        const FE::Real viscous = two_d ? 32.0 : 96.0;   // simplex or tensor cell
        return DynamicSubscaleDampingCoefficients{.viscous = viscous, .advective = 2.0};
    }
    if (order == 2) {
        const FE::Real viscous = simplex ? (two_d ? 672.0 : 2260.0) : (two_d ? 393.0 : 960.0);
        return DynamicSubscaleDampingCoefficients{.viscous = viscous, .advective = 4.0};
    }
    return std::nullopt;
}

NavierStokesVMSIntegrands navierStokesVMSIntegrands(const NavierStokesTerms& t,
                                                    const NavierStokesVMSSettings& s)
{
    const auto& [u, p, v, q, rho, mu, f, dim] = t;
    const auto zero = zeroVector(dim);
    const auto w_mesh = meshVelocity();
    const auto w = s.ale ? w_mesh : zero;                                 // mesh velocity
    // Velocity relative to the mesh. Without convection the ALE rate still
    // needs the mesh transport, so a = -w.
    const auto a = s.convection ? (s.ale ? (u - w_mesh) : u) : (s.ale ? -w_mesh : zero);
    const auto chi = s.moving_control_volume ? (div(w) * u) : zero;       // moving control volume
    // (a.grad) u, plus div(a) u for the conservative transport (div(a) taken
    // term by term, as divergences of the fields).
    const auto div_a = [&] {
        if (!s.convection) return s.ale ? -div(w_mesh) : FormExpr::constant(0.);
        return s.ale ? div(u) - div(w_mesh) : div(u);
    };
    const auto transport = [&] { return s.conservative_transport ? advect(a, u) + div_a() * u : advect(a, u); };

    // Strong momentum residual without and with the pressure gradient.
    const auto R_np = rho * (dt(u) + transport() + chi - f) - div(FormExpr::constant(2.0) * mu * symgrad(u));
    const auto R_m = R_np + grad(p);

    const auto inertia = rho * inner(dt(u), v);
    const auto mcv = s.moving_control_volume ? rho * div(w_mesh) * inner(u, v) : FormExpr::constant(0.0);
    const auto convection = rho * inner(transport(), v);
    const auto viscous = FormExpr::constant(2.0) * mu * inner(symgrad(u), symgrad(v));
    const auto pressure = -p * div(v);
    const auto forcing = -rho * inner(f, v);

    NavierStokesVMSIntegrands r;
    r.galerkin_momentum = inertia + mcv + convection + viscous + pressure + forcing;
    r.galerkin_continuity = q * div(u);
    r.momentum = r.galerkin_momentum;
    r.continuity = r.galerkin_continuity;
    r.convection = mcv + convection;
    r.pressure = pressure;
    r.forcing = forcing;
    if (!s.vms) {
        return r;
    }

    if (s.stabilization == NavierStokesStabilization::ContinuousInteriorPenalty) {
        // Continuous interior penalty on each interior facet F, counted once
        // (Burman, Fernandez and Hansbo 2006, SINUM 44; Burman and Fernandez
        // 2007, Numer. Math. 107; Burman, Ern and Fernandez 2017, M2AN 51):
        //   s_b = g_b rho h^2 xi N [grad u]n . [grad v]n
        //   s_d = g_d rho h^2 xi U [div u][div v]
        //   s_p = g_p h^3 / D [grad p] . [grad q]
        // with h = avg(2|K|/|F|), U = |beta|, N = |beta . n| of the advector
        // beta of the Galerkin transport, Pe = rho U h / mu, xi = min(1, Pe)
        // and D = max(mu, rho U h).  At rest the pressure weight is h^3 / mu,
        // at high Peclet number h^2 / (rho U); no weight holds the time step.
        // The weights read the current iterate and are held fixed in the
        // tangent (Picard weights, Newton jumps).
        const auto& g = s.continuous_interior_penalty;
        const auto uf = frozen(u);
        const auto beta = s.convection ? (s.ale ? (uf - w_mesh) : uf) : (s.ale ? -w_mesh : zero);
        const auto n = FormExpr::normal().minus();
        const auto beta_f = avg(beta);
        const auto h = avg(hNormal());
        const auto mu_f = avg(frozen(mu));
        const auto speed = sqrt(inner(beta_f, beta_f));
        const auto normal_speed = abs(inner(beta_f, n));
        const auto convective_viscosity = rho * speed * h;
        const auto xi = min(FormExpr::constant(1.0), convective_viscosity / mu_f);
        const auto diffusivity = max(mu_f, convective_viscosity);
        const auto h2 = h * h;
        r.interior_facet_momentum =
            FormExpr::constant(g.streamline) * rho * h2 * xi * normal_speed *
                inner(jump(grad(u)) * n, jump(grad(v)) * n) +
            FormExpr::constant(g.divergence) * rho * h2 * xi * speed * jump(div(u)) * jump(div(v));
        r.interior_facet_continuity =
            FormExpr::constant(g.pressure) * (h2 * h / diffusivity) * inner(jump(grad(p)), jump(grad(q)));
        return r;
    }

    if (s.stabilization == NavierStokesStabilization::DynamicASGS) {
        // Dynamic algebraic subgrid scales on a fixed fitted mesh (the design
        // report "Dynamic algebraic subgrid scales for incompressible
        // Navier-Stokes without bubbles", 2026-12-01, eqs. (1)-(2); Codina,
        // Principe, Guasch and Badia 2007; Badia and Codina 2009).  The
        // subscale z is a field of its own,
        // a cell-wise discontinuous copy of the velocity space, and U = u + z
        // carries the rate.  With the advector a = u, the transport
        // T_a x = rho ((a.grad) x + 1/2 div(a) x), the stress divergence
        // D x = div(2 mu eps(x)) and the skew convection
        // c(a; u, v) = rho/2 (((a.grad) u, v) - ((a.grad) v, u)), for all v, q, w:
        //   (rho dt(U), v) + c(a; u, v) + (2 mu eps(u), eps(v)) - (p, div v)
        //       - (z, T_a v + D v)_h                                       = (rho f, v)
        //   (q, div u) - (grad q, z)_h                                     = 0
        //   (rho dt(U), w)_h + (T_a u - D u + grad p, w)_h + (beta z, w)_h = (rho f, w)_h
        // The coarse rows hold the Galerkin forms (momentum, continuity), the
        // momentum rate on the total U; the dynamic-subscale builder writes
        // the coarse correction and the subscale row, its rate on U as well,
        // each rate term its own integral.  The subscale is driven by the full
        // strong residual, so an exact solution with z = 0 meets every row;
        // the damping
        //   beta = sqrt((c_nu mu / h^2)^2 + (c_a rho |a| / h)^2)
        // holds no time step, and every term enters the Newton tangent.
        // There are no static subscales, no PSPG group and no cross stress.
        const auto& subscale = s.dynamic_subscale;
        if (!subscale.z.isValid() || !subscale.w.isValid()) {
            throw std::invalid_argument(
                "navierStokesVMSIntegrands: the dynamic subgrid scales need the subscale field and its test function");
        }
        if (s.ale || s.moving_control_volume || s.conservative_transport) {
            throw std::invalid_argument(
                "navierStokesVMSIntegrands: the dynamic subgrid scales are stated on a fixed domain (no ALE terms)");
        }
        const auto half = FormExpr::constant(0.5);
        const auto two = FormExpr::constant(2.0);
        const auto transport_of = [&](const FormExpr& x) {
            return s.convection ? rho * (advect(u, x) + half * div(u) * x) : zero;
        };
        const auto stress_divergence = [&](const FormExpr& x) { return div(two * mu * symgrad(x)); };
        const auto skew_convection =
            s.convection ? half * rho * (inner(advect(u, u), v) - inner(advect(u, v), u)) : FormExpr::constant(0.0);
        r.convection = skew_convection;
        const auto total_inertia = rho * inner(dt(u + subscale.z), v);
        r.galerkin_momentum = total_inertia + skew_convection + viscous + pressure + forcing;
        r.momentum = r.galerkin_momentum;

        const auto h = FE::forms::h();
        const auto viscous_rate = FormExpr::constant(subscale.damping.viscous) * mu / (h * h);
        const auto beta = s.convection
            ? sqrt(viscous_rate * viscous_rate +
                   (FormExpr::constant(subscale.damping.advective) * rho / h) *
                       (FormExpr::constant(subscale.damping.advective) * rho / h) * inner(u, u))
            : viscous_rate;
        DynamicSubscaleInput closure;
        closure.resolved = u;
        closure.resolved_test = v;
        closure.subscale = subscale.z;
        closure.subscale_test = subscale.w;
        closure.rate_weight = rho;
        closure.spatial_residual = transport_of(u) - stress_divergence(u) + grad(p) - rho * f;
        closure.adjoint = {-transport_of(v) - stress_divergence(v), -grad(q)};
        closure.damping = beta;
        r.dynamic_subscale = dynamicSubscaleForms(closure);
        return r;
    }

    // Static subscales use the physical step between endpoints and the parent cell's inverse-length metric.
    //   tau_M = 1 / (rho sqrt(4 ct_m^2/dt^2 + a.K a + ct_c (K:K) nu^2 + eps)),
    //   tau_C = 1 / (tau_M h_div^-2). The frequency-squared floor belongs in tau_M.
    const auto eps = FormExpr::constant(s.epsilon);
    const auto dts = FormExpr::timeStep();
    const auto ct_m = FormExpr::constant(s.ct_m);
    const auto ct_c = FormExpr::constant(s.ct_c);
    const auto [K, inverse_divergence_length_squared] = bulkCellScales(t);
    const auto nu = mu / rho;
    const auto kT = FormExpr::constant(4.0) * (ct_m * ct_m) / (dts * dts);
    const auto tau_m = FormExpr::constant(1.0) /
                       (rho * sqrt(kT + inner(a, K * a) + ct_c * doubleContraction(K, K) * (nu * nu) + eps));
    const auto tau_c = FormExpr::constant(1.0) / (tau_m * inverse_divergence_length_squared);
    const auto u_s = -tau_m * R_m;                                         // u'
    const auto p_s = -tau_c * div(u);                                      // p'
    const auto u_adv = s.convection ? (u + u_s - w) : a;

    const auto convection_adv = s.conservative_transport ? rho * inner(advect(u_adv, u) + div_a() * u, v)
                                                         : rho * inner(advect(u_adv, u), v);
    const auto pressure_adv = -(p + p_s) * div(v);
    const auto supg = -rho * inner(advect(u_adv, v), u_s);
    // Cross stress (u'.grad v) . tau_B (u'.grad) u,  tau_B = rho / sqrt(u'.K u').
    const auto cross_stress = s.convection
        ? inner(advect(u_s, v), (rho / sqrt(inner(u_s, K * u_s) + eps)) * (advect(u_s, u)))
        : FormExpr::constant(0.0);
    r.momentum = inertia + mcv + convection_adv + viscous + pressure_adv + forcing + supg + cross_stress;

    // PSPG, split: the pressure-gradient part is its own kernel group.  The
    // unit factors keep the installed trees of the previous module.
    r.pspg_pressure_gradient = FormExpr::constant(1.0) * FormExpr::constant(1.0) * inner(grad(q), tau_m * grad(p));
    r.pspg_without_pressure_gradient = FormExpr::constant(1.0) * inner(grad(q), tau_m * R_np);
    r.continuity = r.galerkin_continuity + r.pspg_without_pressure_gradient;
    return r;
}

namespace {

// ---------------------------------------------------------------------------
// Material data
// ---------------------------------------------------------------------------

/// mu, or mu(shear rate) with shear rate = sqrt(2 eps(u):eps(u)); the model is
/// tagged so that the installer can publish the viscosity law.
[[nodiscard]] FormExpr viscosity(const Options& o, const FormExpr& u)
{
    const auto eps = symgrad(u);
    const auto shear_rate = sqrt(FormExpr::constant(2.0) * inner(eps, eps));
    if (!o.viscosity_model) {
        return FormExpr::constant(o.viscosity);
    }
    auto model = FE::constitutive::withConstitutiveLawMetadata(
        o.viscosity_model, 0u,
        FE::analysis::symmetricGradientCoefficientMetadata(FE::INVALID_FIELD_ID, o.viscosity, o.viscosity_model, "dynamic_viscosity"));
    return constitutive(std::move(model), shear_rate).out(0);
}

/// f = g + f(x, t) + f_table + f_h - 2 Omega x u   (constant, space-time, vertex-table, field and
/// Coriolis parts).
[[nodiscard]] FormExpr bodyForce(const Options& o, const FormExpr& g, int dim, const FormExpr& source_table,
                                 const fs::BoundPrescribed& source, const FormExpr& u)
{
    FormExpr f = g;
    if (o.has_body_force_spacetime) {
        f = f + FormExpr::asVector(bc::toVectorExpr(o.body_force_spacetime, dim, "ns_body_force_spacetime_"));
    }
    if (source_table.isValid()) {
        f = f + source_table;
    }
    if (source.id != FE::INVALID_FIELD_ID) {
        f = f + source.value;
    }
    if (o.rotating_frame_coriolis_enabled) {
        f = f + FormExpr::constant(-2.0) *
                    cross(FormExpr::asVector(bc::toVectorExpr(o.rotating_frame_angular_velocity, 3,
                                                              "ns_rotating_frame_angular_velocity_")),
                          u);
    }
    return f;
}

// ---------------------------------------------------------------------------
// Two-fluid composition
// ---------------------------------------------------------------------------

[[nodiscard]] int resolvedInterfaceMarker(
    const IncompressibleTwoFluidOptions& options,
    FE::FieldId level_set_field)
{
    FE::interfaces::GeneratedInterfaceMarkerKey key{};
    key.source =
        FE::interfaces::LevelSetInterfaceSource::fromField(level_set_field);
    key.domain_id = options.generated_interface_domain_id;
    key.isovalue = options.level_set_isovalue;
    key.requested_marker = options.interface_marker;
    return FE::interfaces::stableGeneratedInterfaceMarker(key);
}

void addSharedGaugeEvidence(FE::systems::FESystem& system,
                            FE::FieldId negative_pressure,
                            FE::FieldId positive_pressure)
{
    constexpr std::string_view source =
        "Coupled two-fluid shared pressure gauge constraint";
    for (const auto field : {negative_pressure, positive_pressure}) {
        system.gaugeRegistry().addAnchoring(FE::gauge::AnchoringEvidence{
            .field = field,
            .component = -1,
            .region = -1,
            .family = FE::gauge::NullspaceModeFamily::ScalarConstant,
            .verdict = FE::gauge::AnchoringVerdict::Anchored,
            .source = std::string(source),
        });
    }
}

[[nodiscard]] IncompressibleNavierStokesVMSOptions makePhaseOptions(
    const IncompressibleTwoFluidOptions& owner,
    const IncompressibleTwoFluidPhaseOptions& phase,
    FreeSurfaceActiveDomain active_domain,
    int interface_marker)
{
    IncompressibleNavierStokesVMSOptions options;
    options.velocity_field_name = phase.velocity_field_name;
    options.pressure_field_name = phase.pressure_field_name;
    options.operator_tag = owner.operator_tag;
    options.density = phase.density;
    options.viscosity = phase.viscosity;
    options.body_force = owner.body_force;
    options.enable_convection = owner.enable_convection;
    options.enable_vms = owner.enable_vms;
    options.ct_m = owner.ct_m;
    options.ct_c = owner.ct_c;
    options.stabilization_epsilon = owner.stabilization_epsilon;
    options.jit_policy = owner.jit_policy;
    options.velocity_dirichlet = phase.velocity_dirichlet;
    options.velocity_dirichlet.insert(
        options.velocity_dirichlet.end(),
        owner.shared_velocity_dirichlet.begin(),
        owner.shared_velocity_dirichlet.end());

    IncompressibleNavierStokesVMSOptions::FreeSurfaceBoundary interface;
    interface.role =
        FreeSurfaceBoundaryRole::InternalMaterialInterfaceVolume;
    interface.implementation =
        FreeSurfaceImplementation::UnfittedLevelSet;
    interface.boundary_marker = -1;
    interface.interface_marker = interface_marker;
    interface.level_set_field_name = owner.level_set_field_name;
    interface.generated_interface_domain_id =
        owner.generated_interface_domain_id;
    interface.generated_interface_geometry =
        owner.generated_interface_geometry;
    interface.geometry_tangent_policy = owner.geometry_tangent_policy;
    interface.level_set_isovalue = owner.level_set_isovalue;
    interface.active_domain = active_domain;
    interface.external_pressure = FE::Real{0.0};
    interface.surface_tension = FE::Real{0.0};
    interface.normal_kinematic_policy =
        FreeSurfaceNormalKinematicPolicy::None;
    interface.tangential_mesh_policy =
        FreeSurfaceTangentialMeshPolicy::Free;
    interface.kinematic_enforcement =
        FreeSurfaceKinematicEnforcement::None;
    interface.cut_cell_stabilization.enabled = true;
    interface.cut_cell_stabilization.pressure_gradient_penalty =
        owner.pressure_gradient_penalty;
    interface.contact_lines.clear();
    interface.small_cut_aggregation = true;
    interface.small_cut_aggregation_guards =
        owner.small_cut_aggregation_guards;
    options.free_surface.push_back(std::move(interface));
    return options;
}

} // namespace

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void IncompressibleNavierStokesVMSModule::registerOn(fs::FESystem& system) const
{
    if (two_fluid_options_) {
        registerTwoFluidOn(system);
        return;
    }
    const auto& o = options_;
    effective_configuration_artifact_.reset();
    auto preflight = preflightNavierStokes(system, o, velocity_space_, pressure_space_);   // no mutation before
    const int dim = preflight.dim;
    const auto& free_surfaces = preflight.effective_free_surfaces;
    fs::FieldBinding fields(system, "IncompressibleNavierStokesVMSModule::registerOn");
    const auto U = fields.unknownSymbols(std::move(preflight.u_spec), "velocity", o.velocity_field_name, "v");
    // The velocity subscale of the dynamic subgrid scales, registered after
    // the velocity so that a split solve keeps it in the velocity block.
    std::optional<fs::BoundUnknown> Z;
    if (preflight.subscale_spec) {
        const auto name = preflight.subscale_spec->name;
        Z = fields.unknownSymbols(std::move(*preflight.subscale_spec), "velocity subscale", name, "w");
    }
    const auto P = fields.unknownSymbols(std::move(preflight.p_spec), "pressure", o.pressure_field_name, "q");
    const auto& [u_id, u, v] = U;
    const auto& [p_id, p, q] = P;
    system.attachment<FE::systems::EndpointAlgebraicFields>().algebraic_fields.insert(p_id);
    const auto body_force = preflight.body_force_spec
        ? fields.prescribedSymbol(std::move(*preflight.body_force_spec),
                                  o.auto_register_body_force_field, "momentum source", o.body_force_field_name)
        : fs::BoundPrescribed{};
    const auto source_table = o.body_force_vertex_data
        ? FE::systems::meshVertexDataField(system, "Momentum_source_table", *o.body_force_vertex_data)
        : FormExpr{};
    // u at the last refresh of the generated geometry, for the semi-implicit capillary term.  The term
    // needs the outer fixed point to refresh it and the level sets of the free surfaces to move with u.
    const auto u_ref = preflight.semi_implicit_reference_spec
        ? fields.lagged(U, fs::Refresh::GeneratedState, preflight.semi_implicit_reference_spec->name,
                        "Surface_tension_semi_implicit=NormalIncrement")
        : FormExpr{};
    post::declareFreeSurfaceDiscreteFunctionals(free_surfaces, preflight.surface_identities, system, u_id, o.density, o.body_force,
                                          !o.has_body_force_spacetime && !source_table.isValid() &&
                                              body_force.id == FE::INVALID_FIELD_ID,
                                          o.viscosity, o.viscosity_model == nullptr, &Factories::ContactLaw::pointLaw);
    // Exterior conditions act on the wetted part of a boundary when the liquid is a cut side.
    const auto wetted = FE::level_set::generatedActiveBoundaryResolver(system, preflight.generated_active_boundary_for);

    // Constraints, in the plan's phase order: vertex values < essential < inactive side < aggregation
    // < contact-point law.  With a cut liquid L the traction on Gamma_h fixes the pressure constant, and u
    // and p live on L: the dry side is pinned (u = 0, p = 0) and small cut cells are aggregated.
    cs::ConstraintPlan plan(system);
    const auto* liquid = preflight.active_boundary_index
        ? &free_surfaces[*preflight.active_boundary_index] : nullptr;
    const bool cut_liquid = liquid != nullptr;
    const bool carried = cut_liquid && liquid->carry_material_interface;
    if (carried) {
        system.attachment<FE::systems::PlanarMaterialRegion>() = {
            system.findFieldByName(liquid->level_set_field_name), liquid->interface_marker,
            liquid->generated_interface_domain_id, {{u_id, 2}, {p_id, 1}}, u_id, o.density,
            liquid->material_interface_displacement_tolerance, free_surface::planarMaterialRegionTexts};
    }
    if (cut_liquid && !carried && isExteriorOnePhaseBoundary(*liquid)) {
        plan.anchorGauge(o.operator_tag, Factories::freeSurfacePressureAnchor(p_id, *liquid));
    }
    // The carried fields already contain exactly the connected wet supports.
    // Background dry pins and extrapolation to a neighboring root would
    // constrain independent physical values on a detached component.
    const bool liquid_constraints = cut_liquid && !carried && hasNativeMeshOrWarn(system);
    const bool aggregated = liquid_constraints && liquid->small_cut_aggregation;
    if ((liquid_constraints || carried) && !system.findAttachment<FE::level_set::LevelSetRecordLabels>())
        system.attachment<FE::level_set::LevelSetRecordLabels>() = free_surface::levelSetRecordLabels;
    if (liquid_constraints) {
        const auto L =
            preflight.surface_identities[*preflight.active_boundary_index].geometry.value()
                .side(activeDomainSide(liquid->active_domain));
        plan.activeOn({u_id, p_id}, L,
                      {.aggregate = aggregated, .guards = liquid->small_cut_aggregation_guards});
    }
    if (!o.node_pressure_constraints.values.empty()) {
        plan.vertexValues(p_id, std::move(preflight.node_pressure_values), nodePressureIdMode(o));
    }
    plan.commitThrough(cs::ConstraintPhase::VertexValues);

    // ALE: the domain moves with the mesh displacement (x = X + d, w = dd/dt), declared once on the system;
    // the installs of the mesh rows and of the fluid residual differentiate their geometry in d.
    const auto ale = o.enable_ale ? fs::movingDomain(system, preflight.ale_options).binding() : fs::ALEBinding{};
    std::vector<fs::MeshNormalKinematicDeclaration> fitted_normal_kinematics;
    if (ale.coupled()) {
        // The kinematic condition (w - u).n = 0 of each fitted free surface (MeshNitsche, validated): one
        // normal-rate relation; its row is installed with the free surface, its consistency term by the mesh motion.
        for (const auto& prepared : preflight.fitted_normal_boundaries) {
            const auto& b = free_surfaces[prepared.boundary_index];
            fitted_normal_kinematics.push_back({
                .constraint = fs::normalRateRelation(ale.mesh_displacement_field, b.boundary_marker, u_id, u,
                                                     b.kinematic_nitsche_gamma,
                                                     "IncompressibleNavierStokesVMSModule.FreeSurfaceBoundary"),
                .binding = prepared.binding});
        }
    }
    fs::FormulationBuilder F(system, o.operator_tag, {});

    // The liquid Omega: the mesh, or the cut side {phi_h < c} or {phi_h > c}; the bulk residual on it.
    if (preflight.active_domain_log) {
        FE::logRecord(*preflight.active_domain_log);
    }
    const auto Omega = preflight.bulk_volume;
    const auto rho = FormExpr::constant(o.density);
    const auto g = constantVector(o.body_force, dim);
    const NavierStokesTerms t{u, p, v, q, rho, viscosity(o, u),
                              bodyForce(o, g, dim, source_table, body_force, u), dim};
    const bool mcv = carried || (o.enable_ale &&
                     (o.ale_momentum_form == ALEMomentumForm::Conservative ||
                      (o.ale_momentum_form == ALEMomentumForm::Legacy && o.include_moving_control_volume_transient)));
    const bool conservative = carried || (o.enable_ale && o.enable_convection &&
                              o.ale_momentum_form == ALEMomentumForm::Conservative);
    NavierStokesDynamicSubscale dynamic_subscale;
    if (Z) {
        dynamic_subscale = {.z = Z->state, .w = Z->test, .damping = *preflight.subscale_damping};
    }
    const auto r = navierStokesVMSIntegrands(
        t, {.convection = o.enable_convection, .ale = o.enable_ale || carried, .moving_control_volume = mcv,
            .conservative_transport = conservative, .vms = preflight.enable_vms,
            .ct_m = o.ct_m, .ct_c = o.ct_c, .epsilon = o.stabilization_epsilon,
            .stabilization = o.stabilization, .continuous_interior_penalty = o.continuous_interior_penalty,
            .dynamic_subscale = dynamic_subscale});
    FormExpr M = r.momentum.dx(Omega);
    FormExpr C = r.continuity.dx(Omega);
    // Dynamic subgrid scales: the subscale closure over the whole (fitted)
    // mesh (the preflight refuses a cut active domain); its velocity
    // correction and subscale row join M, its continuity coupling (adjoint
    // entry 1) joins C.
    if (r.dynamic_subscale) {
        const auto& closure = *r.dynamic_subscale;
        M = M + closure.coarse_correction.at(0) + closure.subscale_rate + closure.subscale_residual +
            closure.subscale_damping;
        C = C + closure.coarse_correction.at(1);
    }
    // Continuous interior penalty: the facet terms over every interior facet
    // (fitted meshes; the preflight refuses a cut active domain).
    if (r.interior_facet_momentum.isValid()) {
        M = M + r.interior_facet_momentum.dS();
    }
    if (r.interior_facet_continuity.isValid()) {
        C = C + r.interior_facet_continuity.dS();
    }
    const auto pspg_grad_p = r.pspg_pressure_gradient.isValid() ? r.pspg_pressure_gradient.dx(Omega) : FormExpr{};

    // Bookkeeping of the opt-in diagnostics and of the free-surface work ledger (exact additive groups of
    // the residual), collected while the terms are stated.
    const auto active_continuity = pspg_grad_p.isValid() ? C + pspg_grad_p : C;
    const bool nonconservative_force = o.has_body_force_spacetime || source_table.isValid() ||
                                       body_force.id != FE::INVALID_FIELD_ID ||
                                       o.rotating_frame_coriolis_enabled;
    auto work = post::bulkResidualWork(r, M, C, pspg_grad_p, -rho * inner(g, v), nonconservative_force,
                                 preflight.enable_vms, Omega);
    auto& diagnostics = fs::diagnosticRegistry(system);   // shared with the other formulations of the system
    post::declareDiagnosticSets(diagnostics, u_id, p_id);
    std::optional<post::ConservativeBalanceForms> balance;
    if (post::conservativeBalanceDiagnosticSupported(diagnostics, free_surfaces, preflight.has_exterior_free_surface,
                                               o.conservative_balance_diagnostics)) {
        balance = post::ConservativeBalanceForms{.pressure = r.pressure.dx(Omega),
                                           .gravitational_potential = (-rho * inner(g, v)).dx(Omega)};
    }
    auto* const split = balance ? &*balance : nullptr;

    // Boundary conditions and free surfaces, in the order their terms enter M and C.
    if (!o.coupled_outflow_rcr.empty() || !o.coupled_outflow_rcrcr.empty()) {
        setBoundaryReductionCompilerOptions(system, u_id, o.jit_policy);
    }
    fs::BoundaryConditionManager bcs;
    bcs.install(o.velocity_dirichlet_weak, Factories::reserveMarker);   // Nitsche below; reserve the marker
    F.options() = physicsInstallOptions(o.jit_policy);
    if (o.enable_convection) {
        F.options().minimum_cell_quadrature_order = convectionCellQuadratureDegree(system, *velocity_space_);
    }
    F.symbolicTangent();
    // The energies, powers and measures of the free surfaces as forms (E3; NavierStokesPostProcessing.h).
    post::declareFreeSurfaceEnergyFunctionals(F, free_surfaces, *velocity_space_, dim);
    using WorkChannel = FreeSurfaceResidualWorkOperatorSuffixes;
    for (std::size_t index = 0; index < free_surfaces.size(); ++index) {
        const auto& b = free_surfaces[index];
        auto& identity = preflight.surface_identities[index];
        if (isExteriorOnePhaseBoundary(b) && isUnfittedLevelSet(b)) {
            Factories::addUnfittedFreeSurface(M, system, plan, F, o, b, identity, t, u_id, u_ref, split);
        } else if (isExteriorOnePhaseBoundary(b)) {
            Factories::addFittedFreeSurface(M, system, plan, bcs, o, b, identity, ale, t, u_id, F, split);
        }
        const auto J = Factories::cutFacetPressurePenalty(b, identity, t, o, velocity_space_->polynomial_order(),
                                                          pressure_space_->polynomial_order(), F);
        if (J.isValid()) {
            C = sumOf(C, F.tag(WorkChannel::ghost_penalty, J));
        }
    }
    work.ghost_penalty = F.tagged(WorkChannel::ghost_penalty, p_id);
    const auto on = [&](const auto& bc) {
        return FE::forms::bc::Boundary::of(bc.boundary_marker, wetted(bc.boundary_marker));
    };
    bcs.install(o.traction_neumann, [&](const auto& bc) { return Factories::toTractionBC(bc, dim, on(bc)); });
    bcs.install(o.traction_robin, [&](const auto& bc) { return Factories::toTractionRobinBC(bc, dim, on(bc)); });
    bcs.install(o.pressure_outflow, [&](const auto& bc) { return Factories::toOutflowBC(bc, u, rho, on(bc)); });
    const auto rcr = [&](const auto& bc) { return Factories::toCoupledOutflowBC(bc, system, u, rho, on(bc)); };
    bcs.install(o.coupled_outflow_rcr, rcr);
    bcs.install(o.coupled_outflow_rcrcr, rcr);
    // Strong velocity conditions act on the wetted part of their boundary: no form integrates over it, so
    // the generated marker is resolved without registering it.
    Factories::declareVelocityDirichletTimeFunctions(system, o.velocity_dirichlet);
    bcs.install(o.velocity_dirichlet, [&](const auto& bc) {
        return Factories::toVelocityEssentialBC(
            bc, dim, o.velocity_field_name,
            FE::forms::bc::Boundary::of(bc.boundary_marker,
                                        preflight.generated_active_boundary_for(bc.boundary_marker)));
    });
    plan.essentials(bcs, M, u, v, u_id);   // weak terms into M
    fs::BoundaryConditionManager pressure_bcs;
    pressure_bcs.install(o.pressure_dirichlet,
                         [&](const auto& bc) { return Factories::toPressureEssentialBC(bc, o.pressure_field_name); });
    plan.essentials(pressure_bcs, p_id);
    F.log(Factories::activeDomainConstraintLogs(liquid_constraints ? liquid : nullptr, aggregated));
    plan.commit();

    // Weak velocity Dirichlet (Nitsche), certified on generated wetted boundaries.
    auto nitsche_traces = Factories::appendVelocityNitscheBCs(
        [&](const FormExpr& term) { M = sumOf(M, F.tag(WorkChannel::weak_boundary, term)); },
        [&](const FormExpr& term) { C = sumOf(C, F.tag(WorkChannel::weak_boundary, term)); },
        o, preflight.prepared_weak_velocity_boundaries, U, P, t.mu,
        aggregated ? Factories::GeneratedTraceCertification::Required : Factories::GeneratedTraceCertification::None);
    work.weak_boundary_momentum = F.tagged(WorkChannel::weak_boundary, u_id);
    work.weak_boundary_continuity = F.tagged(WorkChannel::weak_boundary, p_id);
    fs::requireGeneratedBoundaryNitscheTraceBindings(
        preflight.required_nitsche_routes, nitsche_traces,
        "IncompressibleNavierStokesVMSModule::registerOn: generated-boundary Nitsche form binding count differs from the certified production routes");

    // Install: the residual, the residual-work channels, then the PSPG pressure-gradient group.
    if (!o.viscosity_model) {
        F.recordConstitutiveLaw(FE::analysis::symmetricGradientCoefficientMetadata(u_id, o.viscosity, {}, "dynamic_viscosity"));
    }
    if (aggregated) {
        F.certifyGeneratedBoundaryNitscheTraces(nitsche_traces, liquid->interface_marker,
                                                o.generated_boundary_nitsche_minimum_energy_ratio);
    }
    F.configure(ale);
    const auto residual = M + C;
    if (carried) {
        // The analytic check accounts for uses of this formulation's own
        // pressure symbol in its volume, stabilization and Nitsche forms.
        // Any separate current-pressure read in the finished operator changes
        // the physical work and lies outside that check's assumptions.
        fs::requireFieldNotReadTransitively(system, sumOf(residual, pspg_grad_p), q, p_id, p.node(),
                                            free_surface::carriedPressureReadAuditTexts, "residual coefficient");
        std::vector<FE::forms::ExteriorBoundaryMeasure> weak_walls;
        for (const auto& boundary : preflight.prepared_weak_velocity_boundaries)
            weak_walls.push_back(boundary.target.exteriorMeasure().value_or(
                FE::forms::ExteriorBoundaryMeasure::fullPhysical(boundary.target.marker())));
        FE::analysis::addConstantModeWorkCertificate(system, o.operator_tag, {p_id, u_id, liquid->interface_marker,
            FE::geometry::CutIntegrationSide::Negative, std::move(weak_walls)}, free_surface::constantModeWorkTexts);
    }
    std::vector<FieldId> install_fields{u_id, p_id};
    if (Z) {
        install_fields.push_back(Z->id);
    }
    (void)F.install(std::span<const FieldId>(install_fields), residual);
    if (preflight.has_exterior_free_surface) {
        post::declareFreeSurfaceExternalBoundaryEnergy(system, o);
        post::installResidualWork(F, o, u_id, p_id, work,
                                  {.include_mcv = mcv,
                                   .has_nonconservative_body_force = nonconservative_force,
                                   .enable_vms = preflight.enable_vms});
    }
    if (pspg_grad_p.isValid()) {
        (void)F.installGroup({p_id}, pspg_grad_p,
                             {.source_component_tag = "navier_stokes_vms_pspg_pressure_gradient",
                              .extra_trial_fields = {u_id},
                              .drop_generated_boundary_nitsche_trace_requests = true});
    }

    post::installDiagnosticOperators(F, u_id, p_id, r, split, active_continuity, work.ghost_penalty, u, q, Omega);
    for (std::size_t index = 0; index < fitted_normal_kinematics.size(); ++index) {
        auto& declaration = fitted_normal_kinematics[index];
        const auto& boundary = free_surfaces[preflight.fitted_normal_boundaries[index].boundary_index];
        declaration.binding.prescribed_tangential_mesh_velocity = fittedTangentialMeasurementVelocity(boundary);
        fs::declareMeshNormalKinematics(system, o.operator_tag, {std::move(declaration)});
    }
    if (Z) {
        // The subscale copies the velocity space on every cell and the rate rows
        // act on u + z: the combined mass is singular and the split of u + z is
        // an algebraic equation.  Declared after the last install on the
        // operator; the driver initializes it before the first step.
        FE::timestepping::declareOverlappingFields(system, o.operator_tag, u_id, Z->id, F.options());
        // The subscale is cell-local: the Newton solves eliminate it cell by
        // cell and recover it (FE/Systems/CellLocalCondensation.h).
        system.condenseCellLocalFields(o.operator_tag, {Z->id});
        // The energy statement of the method holds for constant steps.
        FE::timestepping::requireConstantSteps(
            system, "IncompressibleNavierStokesVMSModule (Stabilization_method = DynamicASGS)");
    }
    effective_configuration_artifact_ = makeEffectiveConfigurationArtifact(
        o, free_surfaces, system, dim, preflight.enable_vms);
}

// ---------------------------------------------------------------------------
// Initial state
// ---------------------------------------------------------------------------

namespace {

// With zero velocity and body force, the resting fluid pressure can equal
// the common prescribed pressure. Capillarity or an internal pressure jump
// requires information about the interface geometry or the other phase.
std::optional<Real> restingPressureDatum(const Options& o, int dimension)
{
    if (!o.traction_neumann.empty() || !o.traction_robin.empty() ||
        o.body_force_vertex_data || !o.body_force_field_name.empty()) {
        return std::nullopt;
    }
    for (int d = 0; d < dimension; ++d) {
        if (o.body_force[d] != 0 ||
            (o.has_body_force_spacetime && !bc::isZeroConstantScalarValue(o.body_force_spacetime[d]))) {
            return std::nullopt;
        }
    }
    std::optional<Real> datum;
    const auto agrees = [&](const Options::ScalarValue& value) {
        const auto* constant = std::get_if<Real>(&value);
        if (!constant || (datum && *datum != *constant)) return false;
        datum = *constant;
        return true;
    };
    for (const auto& boundary : o.free_surface) {
        if (!isExteriorOnePhaseBoundary(boundary) || surfaceStressActive(boundary) ||
            !agrees(boundary.external_pressure)) return std::nullopt;
    }
    for (const auto& bc : o.coupled_outflow_rcr) {
        if (!agrees(bc.C == 0 ? bc.Pd : bc.X0)) return std::nullopt;
    }
    for (const auto& bc : o.coupled_outflow_rcrcr) {
        if (!agrees(bc.P10)) return std::nullopt;
    }
    for (const auto& bc : o.pressure_outflow) {
        if (!agrees(bc.pressure)) return std::nullopt;
    }
    for (const auto& bc : o.pressure_dirichlet) {
        if (!agrees(bc.value)) return std::nullopt;
    }
    for (const auto& gauge : o.node_pressure_constraints.values) {
        if (!agrees(gauge.pressure)) return std::nullopt;
    }
    return datum;
}

bool hasInitialFluidState(const fs::FESystem& system, FE::backends::GenericVector& state,
                          FieldId velocity, FieldId pressure)
{
    const auto rows = state.ownedGlobalRows();
    const auto view = state.createAssemblyView();
    if (!view) throw std::runtime_error("Navier-Stokes initial fluid state requires a vector read view");
    bool supplied = false;
    for (const auto field : {velocity, pressure}) {
        const auto first = system.fieldDofOffset(field);
        const auto end = first + system.fieldDofHandler(field).getNumDofs();
        const auto begin_row = std::lower_bound(rows.begin(), rows.end(), first);
        const auto end_row = std::lower_bound(begin_row, rows.end(), end);
        supplied |= std::any_of(begin_row, end_row, [&](auto row) { return view->getVectorEntry(row) != 0; });
    }
#if FE_HAS_MPI
    return fs::collectiveAnyTrue(supplied, fs::CollectiveCommunicator(system.activeMpiCommunicator()));
#else
    return supplied;
#endif
}

} // namespace

void IncompressibleNavierStokesVMSModule::applyInitialConditions(const fs::FESystem& system,
                                                                 FE::backends::GenericVector& u0) const
{
    if (two_fluid_options_) {
        applyTwoFluidInitialConditions(system, u0);
        return;
    }
    const auto& o = options_;
    const auto& init = o.hydrostatic_pressure_initialization;
    const auto velocity = system.findFieldByName(o.velocity_field_name);
    auto initialized_dofs = fs::initializeFieldFromMeshVertexField(
        system, u0, velocity,
        "IncompressibleNavierStokesVMSModule: mesh-field velocity initialization");
    if (!init.enabled) {
        const auto pressure = system.findFieldByName(o.pressure_field_name);
        std::optional<Real> datum;
        if (velocity != FE::INVALID_FIELD_ID && pressure != FE::INVALID_FIELD_ID) {
            datum = restingPressureDatum(o, system.meshAccess().dimension());
            if (datum && (*datum == 0 || hasInitialFluidState(system, u0, velocity, pressure))) datum.reset();
        }
        initialized_dofs += fs::initializeFieldFromMeshVertexField(
            system, u0, pressure,
            "IncompressibleNavierStokesVMSModule: mesh-field pressure initialization", datum);
        if (initialized_dofs > 0u) {
            FE::logRecord(post::navierStokesLog("fluid field initialization")
                              .diagnostic("mesh_field_initialization")
                              .integer("initialized_dofs", initialized_dofs)
                              .quoted("velocity_field", o.velocity_field_name)
                              .quoted("pressure_field", o.pressure_field_name));
        }
        return;
    }
    if (initialized_dofs > 0u) {
        FE::logRecord(post::navierStokesLog("mesh-field initialization")
                          .diagnostic("mesh_field_initialization")
                          .integer("initialized_dofs", initialized_dofs)
                          .quoted("velocity_field", o.velocity_field_name));
    }

    const auto pressure = fs::requireVertexField(
        system, o.pressure_field_name,
        "IncompressibleNavierStokesVMSModule: hydrostatic pressure initialization could not find pressure field '",
        "IncompressibleNavierStokesVMSModule: hydrostatic pressure initialization requires vertex DOF metadata");
    // p0(x) = p_ref + rho g . (x - x_ref) on liquid support, p_ref elsewhere.
    // A selected mesh vertex field supplies the supported values when given.
    const auto hydrostatic = [&o, &init](const std::array<Real, 3>& x) {
        Real p0 = init.reference_pressure;
        for (std::size_t d = 0; d < o.body_force.size(); ++d) {
            p0 += o.density * o.body_force[d] * (x[d] - init.reference_point[d]);
        }
        return p0;
    };
    const auto gauges = nodePressureValues(o);
    const auto prepared = hydrostaticPressureInitialization(o, hydrostatic, gauges);
    const auto initialized = FE::level_set::initializeVertexFieldOnLevelSetSide(
        system, u0, pressure, prepared.field);
    if (prepared.active_domain) {
        const auto finite = [](Real value) {
            return std::isfinite(value) ? value : Real{0.0};
        };
        const auto& statistics = initialized.statistics;
        const auto& comparison = initialized.comparisons;
        auto record =
            post::navierStokesLog("hydrostatic pressure initialization")
                .diagnostic("hydrostatic_initialization")
                .text("active_domain", activeDomainName(prepared.active_domain->active_domain))
                .integer("wet_pressure_vertices", statistics.on_side_vertices)
                .integer("dry_pressure_vertices", statistics.off_side_vertices)
                .integer("active_support_pressure_vertices", statistics.supported_vertices)
                .integer("dry_sign_active_support_pressure_vertices", statistics.off_side_supported_vertices)
                .real("reference_pressure", init.reference_pressure)
                .real("initialized_pressure_min", finite(statistics.value_min))
                .real("initialized_pressure_max", finite(statistics.value_max))
                .real("wet_pressure_min", finite(statistics.supported_value_min))
                .real("wet_pressure_max", finite(statistics.supported_value_max))
                .integer("gauge_constraints", gauges.size())
                .integer("checked_gauge_constraints", comparison.checked)
                .integer("skipped_gauge_constraints", comparison.skipped)
                .real("gauge_pressure_min", finite(comparison.prescribed_min))
                .real("gauge_pressure_max", finite(comparison.prescribed_max))
                .real("gauge_initialized_pressure_min", finite(comparison.sampled_min))
                .real("gauge_initialized_pressure_max", finite(comparison.sampled_max))
                .real("gauge_pressure_max_abs_error", comparison.maximum_absolute_error);
        if (!init.field_name.empty()) {
            record.quoted("pressure_field", init.field_name);
        }
        FE::logRecord(record);
    }
}

// ---------------------------------------------------------------------------
// The two-fluid mode: the statement above on each side of a generated
// material interface (the negative phase, then the positive phase), coupled
// on the interface (NavierStokesBCFactories.h) and through one shared
// pressure gauge.  velocity_space_ and pressure_space_ are the negative
// phase's.  The messages keep the two-fluid module's texts.
// ---------------------------------------------------------------------------

void IncompressibleNavierStokesVMSModule::registerTwoFluidOn(fs::FESystem& system) const
{
    const auto& o = *two_fluid_options_;
    effective_configuration_artifact_.reset();
    const auto preflight = preflightIncompressibleTwoFluid(system, o, velocity_space_, pressure_space_,
                                                           positive_velocity_space_, positive_pressure_space_);
    const auto dimension = preflight.dimension;
    const auto level_set = preflight.level_set;

    const int interface_marker =
        resolvedInterfaceMarker(o, level_set);
    const Factories::IncompressibleTwoFluidInterfaceParameters interface_parameters{
        .dimension = dimension,
        .interface_marker = interface_marker,
        .negative_density = o.negative_phase.density,
        .positive_density = o.positive_phase.density,
        .negative_viscosity = o.negative_phase.viscosity,
        .positive_viscosity = o.positive_phase.viscosity,
        .nitsche_gamma = o.interface_nitsche_gamma,
        .surface_tension = o.surface_tension,
        .include_transient_penalty =
            o.include_transient_interface_penalty,
        .prescribed_pressure_jump = o.prescribed_pressure_jump,
        .prescribed_viscous_traction_jump =
            o.prescribed_viscous_traction_jump,
    };
    const auto interface_weights =
        Factories::incompressibleTwoFluidInterfaceWeights(interface_parameters);

    auto negative_options = makePhaseOptions(
        o,
        o.negative_phase,
        FreeSurfaceActiveDomain::LevelSetNegative,
        interface_marker);
    auto positive_options = makePhaseOptions(
        o,
        o.positive_phase,
        FreeSurfaceActiveDomain::LevelSetPositive,
        interface_marker);

    IncompressibleNavierStokesVMSModule negative_module(
        velocity_space_,
        pressure_space_,
        std::move(negative_options));
    IncompressibleNavierStokesVMSModule positive_module(
        positive_velocity_space_,
        positive_pressure_space_,
        std::move(positive_options));
    negative_module.registerOn(system);
    positive_module.registerOn(system);

    const auto u_negative = system.findFieldByName(
        o.negative_phase.velocity_field_name);
    const auto p_negative = system.findFieldByName(
        o.negative_phase.pressure_field_name);
    const auto u_positive = system.findFieldByName(
        o.positive_phase.velocity_field_name);
    const auto p_positive = system.findFieldByName(
        o.positive_phase.pressure_field_name);
    if (u_negative == FE::INVALID_FIELD_ID ||
        p_negative == FE::INVALID_FIELD_ID ||
        u_positive == FE::INVALID_FIELD_ID ||
        p_positive == FE::INVALID_FIELD_ID) {
        throw std::logic_error(
            "IncompressibleTwoFluidModule: phase registration did not create all four unknown fields");
    }

    using namespace FE::forms;
    const Factories::IncompressiblePhaseSymbols negative{
        .velocity = StateField(u_negative, *velocity_space_, o.negative_phase.velocity_field_name),
        .pressure = StateField(p_negative, *pressure_space_, o.negative_phase.pressure_field_name),
        .velocity_test = TestField(u_negative, *velocity_space_, "v_negative"),
        .pressure_test = TestField(p_negative, *pressure_space_, "q_negative")};
    const Factories::IncompressiblePhaseSymbols positive{
        .velocity = StateField(u_positive, *positive_velocity_space_, o.positive_phase.velocity_field_name),
        .pressure = StateField(p_positive, *positive_pressure_space_, o.positive_phase.pressure_field_name),
        .velocity_test = TestField(u_positive, *positive_velocity_space_, "v_positive"),
        .pressure_test = TestField(p_positive, *positive_pressure_space_, "q_positive")};
    const auto forms = Factories::buildIncompressibleTwoFluidInterfaceForms(
        negative, positive, interface_parameters);

    auto install = physicsInstallOptions(o.jit_policy);
    install.compiler_options.use_symbolic_tangent = true;
    install.source_component_tag =
        o.operator_tag + "_two_fluid_material_interface";
    install.recordConstitutiveLaw(FE::analysis::symmetricGradientCoefficientMetadata(
        u_negative, o.negative_phase.viscosity, {}, "negative_dynamic_viscosity"));
    install.recordConstitutiveLaw(FE::analysis::symmetricGradientCoefficientMetadata(
        u_positive, o.positive_phase.viscosity, {}, "positive_dynamic_viscosity"));
    const std::array<FE::FieldId, 4> fields{
        u_negative, p_negative, u_positive, p_positive};
    (void)FE::systems::installFormulation(
        system,
        o.operator_tag,
        std::span<const FE::FieldId>(fields),
        forms.residual,
        install);

    if (o.shared_pressure_gauge.has_value()) {
        const auto& gauge = *o.shared_pressure_gauge;
        std::vector<FE::constraints::VertexDirichletValue> values{
            FE::constraints::VertexDirichletValue{
                .vertex_id = gauge.vertex_gid,
                .value = gauge.pressure,
            }};
        system.addSystemConstraint(
            std::make_unique<FE::constraints::VertexDirichletConstraint>(
                p_negative,
                std::move(values),
                FE::constraints::VertexIdMode::GlobalVertexGid));
    } else {
        system.addSystemConstraint(
            std::make_unique<FE::constraints::CoupledFieldGaugeConstraint>(
                p_negative, p_positive));
    }
    addSharedGaugeEvidence(system, p_negative, p_positive);

    system.declareMaterialInterfaceTransportVelocity(
        FE::interfaces::MaterialInterfaceTransportVelocityDeclaration{
            .dimension = dimension,
            .interface_marker = interface_marker,
            .level_set_field = level_set,
            .negative_velocity_field = u_negative,
            .positive_velocity_field = u_positive,
            .level_set_isovalue = o.level_set_isovalue,
            .negative_trace_weight =
                interface_weights.negative_complement,
            .positive_trace_weight =
                interface_weights.positive_complement,
            .geometry_domain_id = o.generated_interface_domain_id,
            .owner_component = "incompressible_two_fluid",
        });

    using Coefficient = post::TwoFluidStageCoefficient;
    constexpr auto values_and_gradients =
        FE::assembly::RequiredData::SolutionValues | FE::assembly::RequiredData::SolutionGradients;
    FE::level_set::TwoSidedStageDeclaration declaration{
        .interface = {.level_set_field = level_set, .domain_id = o.generated_interface_domain_id,
                      .isovalue = o.level_set_isovalue, .interface_marker = interface_marker},
        .fields = {{.name = std::string(kTwoFluidStageSlotNames[TwoFluidStageSlot::negative_velocity]),
                    .requirement = {.field = u_negative, .required = values_and_gradients,
                                    .interface_side = FE::assembly::FieldEvaluationSide::Minus},
                    .shape = FE::systems::FieldShapeKind::VectorField, .scope = FE::systems::FieldScope::VolumeCell,
                    .in_unknown_vector = true},
                   {.name = std::string(kTwoFluidStageSlotNames[TwoFluidStageSlot::negative_pressure]),
                    .requirement = {.field = p_negative, .required = values_and_gradients,
                                    .interface_side = FE::assembly::FieldEvaluationSide::Minus},
                    .shape = FE::systems::FieldShapeKind::ScalarField, .scope = FE::systems::FieldScope::VolumeCell,
                    .in_unknown_vector = true},
                   {.name = std::string(kTwoFluidStageSlotNames[TwoFluidStageSlot::positive_velocity]),
                    .requirement = {.field = u_positive, .required = values_and_gradients,
                                    .interface_side = FE::assembly::FieldEvaluationSide::Plus},
                    .shape = FE::systems::FieldShapeKind::VectorField, .scope = FE::systems::FieldScope::VolumeCell,
                    .in_unknown_vector = true},
                   {.name = std::string(kTwoFluidStageSlotNames[TwoFluidStageSlot::positive_pressure]),
                    .requirement = {.field = p_positive, .required = values_and_gradients,
                                    .interface_side = FE::assembly::FieldEvaluationSide::Plus},
                    .shape = FE::systems::FieldShapeKind::ScalarField, .scope = FE::systems::FieldScope::VolumeCell,
                    .in_unknown_vector = true}},
        .operator_tag = o.operator_tag,
        .switches = static_cast<std::uint32_t>(FE::level_set::TwoSidedStageSwitch::SolveEvidence) |
                    (o.require_conservative_phase_momentum_reconciliation
                         ? static_cast<std::uint32_t>(FE::level_set::TwoSidedStageSwitch::PhaseIntegralAudit)
                         : 0u),
        .coefficients = std::vector<std::optional<FE::params::Value>>(Coefficient::count),
        .prefix = twoFluidStageFunctionalPrefix(interface_marker),
        .functionals = Factories::incompressibleTwoFluidStageFunctionals(negative, positive, interface_parameters, o.body_force),
        .owner = "incompressible_two_fluid",
        .catalogue = post::twoFluidStageCatalogue(),
        .evaluation_catalogue = post::twoFluidStageEvaluationCatalogue(),
        .evaluation = post::twoFluidStageEvaluation()};
    auto& coefficients = declaration.coefficients;
    coefficients[Coefficient::dimension] = dimension;
    coefficients[Coefficient::negative_density] = o.negative_phase.density;
    coefficients[Coefficient::positive_density] = o.positive_phase.density;
    coefficients[Coefficient::negative_viscosity] = o.negative_phase.viscosity;
    coefficients[Coefficient::positive_viscosity] = o.positive_phase.viscosity;
    coefficients[Coefficient::nitsche_gamma] = o.interface_nitsche_gamma;
    coefficients[Coefficient::surface_tension] = o.surface_tension;
    coefficients[Coefficient::include_transient_penalty] = o.include_transient_interface_penalty;
    coefficients[Coefficient::pressure_stabilization_coefficient] = o.pressure_gradient_penalty;
    coefficients[Coefficient::prescribed_pressure_jump] = o.prescribed_pressure_jump;
    coefficients[Coefficient::prescribed_viscous_traction_jump] = o.prescribed_viscous_traction_jump;
    coefficients[Coefficient::body_force] = o.body_force;
    FE::level_set::twoSidedStageHistory(system).declare(std::move(declaration), twoFluidStageTexts());

    effective_configuration_artifact_ = makeIncompressibleTwoFluidConfigurationArtifact(
        o, dimension, interface_marker, interface_weights);
}

void IncompressibleNavierStokesVMSModule::applyTwoFluidInitialConditions(const fs::FESystem& system,
                                                                         FE::backends::GenericVector& u0) const
{
    const auto& o = *two_fluid_options_;
    const auto level_set =
        system.findFieldByName(o.level_set_field_name);
    if (level_set == FE::INVALID_FIELD_ID) {
        throw std::invalid_argument(
            "IncompressibleTwoFluidModule: initial conditions require the registered level-set field '" +
            o.level_set_field_name + "'");
    }
    const auto interface_marker =
        resolvedInterfaceMarker(o, level_set);
    auto negative_options = makePhaseOptions(
        o,
        o.negative_phase,
        FreeSurfaceActiveDomain::LevelSetNegative,
        interface_marker);
    auto positive_options = makePhaseOptions(
        o,
        o.positive_phase,
        FreeSurfaceActiveDomain::LevelSetPositive,
        interface_marker);

    IncompressibleNavierStokesVMSModule negative_module(
        velocity_space_,
        pressure_space_,
        std::move(negative_options));
    IncompressibleNavierStokesVMSModule positive_module(
        positive_velocity_space_,
        positive_pressure_space_,
        std::move(positive_options));
    negative_module.applyInitialConditions(system, u0);
    positive_module.applyInitialConditions(system, u0);
}

std::optional<EffectiveConfigurationArtifact>
IncompressibleNavierStokesVMSModule::effectiveConfigurationArtifact() const
{
    return effective_configuration_artifact_;
}

} // namespace navier_stokes
} // namespace formulations
} // namespace Physics
} // namespace svmp
