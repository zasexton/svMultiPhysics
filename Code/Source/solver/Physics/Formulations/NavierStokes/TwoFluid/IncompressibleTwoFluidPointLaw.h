/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_PHYSICS_TWO_FLUID_INCOMPRESSIBLETWOFLUIDPOINTLAW_H
#define SVMP_PHYSICS_TWO_FLUID_INCOMPRESSIBLETWOFLUIDPOINTLAW_H

/**
 * @file IncompressibleTwoFluidPointLaw.h
 * @brief The pointwise law of the accepted-stage record of a sharp
 *        incompressible two-fluid interface (FE::interfaces::SnapshotPointLaw).
 *
 * At a point of a phase's volume it gives the phase's hydrostatic residual
 * grad p - rho b; at a point of the interface each phase's traction
 * sigma(u, p) n and viscous traction, their jumps, the surface-energy density
 * gamma (I - n n) : grad u_w, the Nitsche consistency, adjoint and penalty
 * densities of the interface form and the squared errors against the
 * prescribed jumps, with the interface weights of
 * Factories::incompressibleTwoFluidInterfaceWeights.  Its coefficients and
 * outputs are post::TwoFluidLawCoefficient and post::TwoFluidLawOutput, its
 * field slots TwoFluidStageSlot.
 */

#include "FE/Interfaces/SnapshotFieldEvaluator.h"
#include "Physics/Formulations/NavierStokes/NavierStokesBCFactories.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

#include <array>
#include <cstddef>
#include <span>

namespace svmp::Physics::formulations::navier_stokes::two_fluid {

namespace point_law_detail {

using Vector = std::array<FE::Real, 3>;
using Matrix = FE::interfaces::SnapshotVectorGradient;

[[nodiscard]] inline FE::Real dot(const Vector& lhs, const Vector& rhs) noexcept
{
    FE::Real value{0.0};
    for (std::size_t component = 0u; component < 3u; ++component) {
        value += lhs[component] * rhs[component];
    }
    return value;
}

[[nodiscard]] inline Vector subtract(const Vector& lhs, const Vector& rhs) noexcept
{
    Vector value{};
    for (std::size_t component = 0u; component < 3u; ++component) {
        value[component] = lhs[component] - rhs[component];
    }
    return value;
}

/// The traction (-p I + mu (grad u + grad u^T)) n over the first @p dimension components.
[[nodiscard]] inline Vector traction(const Matrix& gradient, FE::Real pressure, FE::Real viscosity,
                                     const Vector& normal, int dimension) noexcept
{
    Vector value{};
    for (int row = 0; row < dimension; ++row) {
        FE::Real component = -pressure * normal[static_cast<std::size_t>(row)];
        for (int column = 0; column < dimension; ++column) {
            component += viscosity *
                         (gradient[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)] +
                          gradient[static_cast<std::size_t>(column)][static_cast<std::size_t>(row)]) *
                         normal[static_cast<std::size_t>(column)];
        }
        value[static_cast<std::size_t>(row)] = component;
    }
    return value;
}

} // namespace point_law_detail

/**
 * @brief The law at one point of @p frame from the coefficients @p inputs.
 *
 * Volume: the hydrostatic residual of the frame's phase over the first
 * dimension components.  Two-sided trace: the tractions, viscous tractions
 * and jumps; the weighted traction {sigma}_w n and complementary gradient of
 * the interface weights; the surface-energy density; the consistency density
 * -{sigma}_w n . [u], the adjoint density, whose pressure part -{p}_w [u] . n
 * has the opposite sign of the consistency term, and the penalty density
 * ((mu_h / h_n + (rho_h h_n) / dt) gamma_N) |[u]|^2, the transient term only
 * with include_transient_penalty; the squared prescribed-jump errors of the
 * targets the declaration holds.
 */
inline void incompressibleTwoFluidPointLaw(const FE::interfaces::SnapshotPointFrame& frame,
                                           const FE::interfaces::SnapshotLawInputs& inputs,
                                           std::span<FE::Real> outputs)
{
    using point_law_detail::Matrix;
    using point_law_detail::Vector;
    using point_law_detail::dot;
    using point_law_detail::subtract;
    using point_law_detail::traction;
    using C = post::TwoFluidLawCoefficient;
    using O = post::TwoFluidLawOutput;
    using S = TwoFluidStageSlot;
    using FE::Real;
    const auto& c = inputs.coefficients;
    const int dimension = static_cast<int>(c[C::dimension]);
    const auto vector = [&](std::size_t first) { return Vector{c[first], c[first + 1u], c[first + 2u]}; };
    const auto write = [&](std::size_t first, const Vector& value) {
        for (std::size_t component = 0u; component < 3u; ++component) {
            outputs[first + component] = value[component];
        }
    };

    if (frame.kind == FE::interfaces::SnapshotFrameKind::Volume) {
        const auto& point = *frame.volume;
        const bool negative = point.side == FE::geometry::CutIntegrationSide::Negative;
        const Real density = negative ? c[C::negative_density] : c[C::positive_density];
        const auto& pressure_gradient =
            point.slots[negative ? S::negative_pressure : S::positive_pressure].gradient[0];
        Vector hydrostatic_residual{};
        for (int component = 0; component < dimension; ++component) {
            const auto index = static_cast<std::size_t>(component);
            hydrostatic_residual[index] = pressure_gradient[index] - density * c[C::body_force + index];
        }
        write(O::hydrostatic_residual, hydrostatic_residual);
        return;
    }
    if (frame.kind != FE::interfaces::SnapshotFrameKind::TwoSidedTrace) {
        return;
    }

    const auto& point = *frame.two_sided_trace;
    const Vector& normal = point.normal;
    const Vector& u_negative = point.slots[S::negative_velocity].value;
    const Vector& u_positive = point.slots[S::positive_velocity].value;
    const Matrix& grad_negative = point.slots[S::negative_velocity].gradient;
    const Matrix& grad_positive = point.slots[S::positive_velocity].gradient;
    const Real p_negative = point.slots[S::negative_pressure].value[0];
    const Real p_positive = point.slots[S::positive_pressure].value[0];
    const Real negative_viscosity = c[C::negative_viscosity];
    const Real positive_viscosity = c[C::positive_viscosity];

    // The interface weights of the interface forms (Factories::incompressibleTwoFluidInterfaceWeights).
    const auto weights = Factories::detail::twoFluidInterfaceWeightsOf(negative_viscosity, positive_viscosity,
                                                                       c[C::negative_density], c[C::positive_density]);
    Real penalty_scale = weights.harmonic_viscosity / point.normal_length;
    if (c[C::include_transient_penalty] != Real{0.0}) {
        penalty_scale += weights.harmonic_density * point.normal_length / c[C::effective_dt];
    }
    penalty_scale *= c[C::nitsche_gamma];

    const auto jump = subtract(u_negative, u_positive);
    const Real normal_jump = dot(jump, normal);
    const Real jump_squared = dot(jump, jump);
    const auto viscous_t_negative = traction(grad_negative, Real{0.0}, negative_viscosity, normal, dimension);
    const auto viscous_t_positive = traction(grad_positive, Real{0.0}, positive_viscosity, normal, dimension);
    const auto viscous_traction_jump = subtract(viscous_t_negative, viscous_t_positive);
    const auto t_negative = traction(grad_negative, p_negative, negative_viscosity, normal, dimension);
    const auto t_positive = traction(grad_positive, p_positive, positive_viscosity, normal, dimension);
    const auto traction_jump = subtract(t_negative, t_positive);
    Vector weighted_traction{};
    Matrix complementary_gradient{};
    for (int row = 0; row < dimension; ++row) {
        const auto r = static_cast<std::size_t>(row);
        weighted_traction[r] = weights.negative_traction * t_negative[r] + weights.positive_traction * t_positive[r];
        for (int column = 0; column < dimension; ++column) {
            const auto k = static_cast<std::size_t>(column);
            complementary_gradient[r][k] =
                weights.negative_complement * grad_negative[r][k] + weights.positive_complement * grad_positive[r][k];
        }
    }
    Real projector_gradient_contraction{0.0};
    for (int row = 0; row < dimension; ++row) {
        for (int column = 0; column < dimension; ++column) {
            const auto r = static_cast<std::size_t>(row);
            const auto k = static_cast<std::size_t>(column);
            const Real projector = (row == column ? Real{1.0} : Real{0.0}) - normal[r] * normal[k];
            projector_gradient_contraction += projector * complementary_gradient[r][k];
        }
    }
    const Real pressure_jump = p_negative - p_positive;
    const Real consistency_density = -dot(weighted_traction, jump);
    const Real weighted_pressure = weights.negative_traction * p_negative + weights.positive_traction * p_positive;
    const Real adjoint_density = consistency_density - Real{2.0} * weighted_pressure * normal_jump;

    write(O::negative_traction, t_negative);
    write(O::positive_traction, t_positive);
    write(O::traction_jump, traction_jump);
    write(O::negative_viscous_traction, viscous_t_negative);
    write(O::positive_viscous_traction, viscous_t_positive);
    write(O::viscous_traction_jump, viscous_traction_jump);
    outputs[O::surface_energy_density] = c[C::surface_tension] * projector_gradient_contraction;
    outputs[O::nitsche_consistency_density] = consistency_density;
    outputs[O::nitsche_adjoint_density] = adjoint_density;
    outputs[O::nitsche_penalty_density] = penalty_scale * jump_squared;

    const bool pressure_target = inputs.present[C::prescribed_pressure_jump] != 0u;
    const bool viscous_target = inputs.present[C::prescribed_viscous_traction_jump] != 0u;
    if (pressure_target) {
        const Real pressure_error = pressure_jump - c[C::prescribed_pressure_jump];
        outputs[O::prescribed_pressure_jump_error_squared] = pressure_error * pressure_error;
    }
    if (viscous_target) {
        const auto viscous_residual = subtract(viscous_traction_jump, vector(C::prescribed_viscous_traction_jump));
        outputs[O::prescribed_viscous_traction_jump_error_squared] = dot(viscous_residual, viscous_residual);
    }
    if (pressure_target || viscous_target) {
        Vector stress_residual = traction_jump;
        for (int component = 0; component < dimension; ++component) {
            const auto k = static_cast<std::size_t>(component);
            if (viscous_target) {
                stress_residual[k] -= c[C::prescribed_viscous_traction_jump + k];
            }
            if (pressure_target) {
                stress_residual[k] += c[C::prescribed_pressure_jump] * normal[k];
            }
        }
        outputs[O::prescribed_stress_jump_residual_squared] = dot(stress_residual, stress_residual);
    }
}

} // namespace svmp::Physics::formulations::navier_stokes::two_fluid

#endif // SVMP_PHYSICS_TWO_FLUID_INCOMPRESSIBLETWOFLUIDPOINTLAW_H
