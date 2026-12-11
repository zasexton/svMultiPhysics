/* Copyright (c) Stanford University, The Regents of the
 * University of California, and others.
 *
 * All Rights Reserved.
 *
 * See License file.
 */

// Free-surface record tests that were FE system tests before the records
// moved to the Navier-Stokes free-surface physics.

#include "Physics/Formulations/NavierStokes/FreeSurface/SnapshotFunctionals.h"

#include <gtest/gtest.h>

#include "Physics/Formulations/NavierStokes/FreeSurface/FunctionalRecords.h"

#include "FE/Core/FEException.h"
#include "FE/Core/RankLog.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FESystem.h"
#include "FE/Systems/SummationRounding.h"
#include "FE/Systems/SystemCollectives.h"
#include "FE/Tests/Support/CapturedLogLines.h"
#include "FE/Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "FE/TimeStepping/TimeSteppingUtils.h"
#include "Mesh/Core/MeshBase.h"
#include "Mesh/Mesh.h"
#include "Mesh/Topology/CellShape.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using svmp::Physics::formulations::navier_stokes::free_surface::functionalRecords;

using svmp::CellFamily;
using svmp::CellShape;
using svmp::Mesh;
using svmp::MeshBase;

using svmp::FE::ElementType;
using svmp::FE::Real;

using svmp::FE::spaces::H1Space;
using svmp::FE::spaces::ProductSpace;

using svmp::FE::systems::FESystem;
using svmp::FE::systems::FieldSourceKind;
using svmp::FE::systems::FieldSpec;

namespace {

std::shared_ptr<Mesh> build_single_quad_mesh()
{
    auto base = std::make_shared<MeshBase>();

    const std::vector<svmp::real_t> X_ref = {
        0.0, 0.0,
        1.0, 0.0,
        1.0, 1.0,
        0.0, 1.0
    };
    const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 4};
    const std::vector<svmp::index_t> cell2vertex = {0, 1, 2, 3};

    CellShape shape{};
    shape.family = CellFamily::Quad;
    shape.num_corners = 4;
    shape.order = 1;
    base->build_from_arrays(/*spatial_dim=*/2, X_ref, cell2vertex_offsets, cell2vertex, {shape});
    base->finalize();

    return svmp::create_mesh(std::move(base));
}

std::shared_ptr<Mesh> build_single_tetra_mesh()
{
    auto base = std::make_shared<MeshBase>();

    const std::vector<svmp::real_t> X_ref = {
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };
    const std::vector<svmp::offset_t> cell2vertex_offsets = {0, 4};
    const std::vector<svmp::index_t> cell2vertex = {0, 1, 2, 3};

    CellShape shape{};
    shape.family = CellFamily::Tetra;
    shape.num_corners = 4;
    shape.order = 1;
    base->build_from_arrays(/*spatial_dim=*/3, X_ref, cell2vertex_offsets, cell2vertex, {shape});
    base->finalize();

    return svmp::create_mesh(std::move(base));
}

Real recursiveSum(const std::vector<Real>& terms)
{
    Real sum{0.0};
    for (const auto term : terms) {
        sum += term;
    }
    return sum;
}

std::shared_ptr<svmp::Mesh> buildRoundingSingleQuadMesh()
{
    auto base = std::make_shared<svmp::MeshBase>();
    const std::vector<svmp::real_t> coordinates = {
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0};
    const std::vector<svmp::offset_t> offsets = {0, 4};
    const std::vector<svmp::index_t> vertices = {0, 1, 2, 3};
    svmp::CellShape shape{};
    shape.family = svmp::CellFamily::Quad;
    shape.num_corners = 4;
    shape.order = 1;
    base->build_from_arrays(
        /*spatial_dim=*/2, coordinates, offsets, vertices, {shape});
    base->finalize();
    return svmp::create_mesh(std::move(base));
}

bool fixedFiveHundredTwelveUlpNear(Real a, Real b)
{
    const Real scale = std::max({Real{1.0}, std::abs(a), std::abs(b)});
    return std::abs(a - b) <=
           Real{512.0} * std::numeric_limits<Real>::epsilon() * scale;
}

} // namespace

TEST(FunctionalRecords,
     CompleteStaticConservativeBodyForceRequiresActiveVolumeEnergy)
{
    auto mesh = build_single_quad_mesh();
    auto scalar_space =
        std::make_shared<H1Space>(ElementType::Quad4, /*order=*/1);
    auto velocity_space =
        std::make_shared<ProductSpace>(scalar_space, /*components=*/2);

    FESystem sys(mesh);
    const auto phi = sys.addField(
        FieldSpec{.name = "phi_static_body_force_contract",
                  .space = scalar_space,
                  .components = 1});
    const auto velocity = sys.addField(
        FieldSpec{.name = "u_static_body_force_contract",
                  .space = velocity_space,
                  .components = 2});

    svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceDiscreteFunctionalDeclaration declaration{
        .interface_marker = 91,
        .level_set_field = phi,
        .velocity_field = velocity,
        .geometry_domain_id = "static_body_force_contract",
        .parameters =
            svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceDiscreteFunctionalParameters{
                .active_side =
                    svmp::FE::geometry::CutIntegrationSide::Negative,
                .surface_tension = 1.0,
            },
        .static_conservative_body_force_complete = true,
        .owner_component = "FESystemTest.StaticBodyForceContract",
    };

    EXPECT_THROW(
        functionalRecords(sys).declareFunctional(declaration),
        svmp::FE::InvalidArgumentException);
    EXPECT_TRUE(functionalRecords(sys).functionalDeclarations().empty());

    declaration.active_volume_energy_parameters =
        svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceActiveVolumeEnergyParameters{
            .active_side =
                svmp::FE::geometry::CutIntegrationSide::Negative,
            .density = 1.0,
        };
    EXPECT_NO_THROW(functionalRecords(sys).declareFunctional(declaration));
    ASSERT_EQ(functionalRecords(sys).functionalDeclarations().size(), 1u);
    EXPECT_TRUE(functionalRecords(sys).functionalDeclarations()
                    .front()
                    .static_conservative_body_force_complete);
}

TEST(FunctionalRecords,
     AcceptedRecordAcceptsRegroupedLiquidVolumeAndRejectsInconsistency)
{
    using svmp::FE::ElementType;
    using svmp::FE::geometry::CutIntegrationSide;
    namespace interfaces = svmp::FE::interfaces;
    namespace systems = svmp::FE::systems;

    auto mesh = buildRoundingSingleQuadMesh();
    auto scalar_space = std::make_shared<svmp::FE::spaces::H1Space>(
        ElementType::Quad4, /*order=*/1);
    auto velocity_space = std::make_shared<svmp::FE::spaces::ProductSpace>(
        scalar_space, /*components=*/2);
    systems::FESystem system(mesh);
    const auto phi = system.addField(systems::FieldSpec{
        .name = "phi_rounding_bound", .space = scalar_space, .components = 1});
    const auto velocity = system.addField(systems::FieldSpec{
        .name = "u_rounding_bound", .space = velocity_space, .components = 2});
    ASSERT_NO_THROW(functionalRecords(system).declareFunctional(
        svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceDiscreteFunctionalDeclaration{
            .interface_marker = 91,
            .level_set_field = phi,
            .velocity_field = velocity,
            .geometry_domain_id = "rounding_bound",
            .parameters =
                svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceDiscreteFunctionalParameters{
                    .active_side = CutIntegrationSide::Negative,
                    .surface_tension = 1.0,
                },
            .active_volume_energy_parameters =
                svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceActiveVolumeEnergyParameters{
                    .active_side = CutIntegrationSide::Negative,
                    .density = 1.0,
                },
            .owner_component = "FreeSurfaceFunctionalRounding.Record",
        }));
    ASSERT_NO_THROW(system.setup({}));

    // 300000 equal weights, as on a uniform 3D mesh: the state sums them per
    // four-point rule, the energy point by point.  The two sums differ by
    // about 6.5e-12 relative, far above 512 ulp and below the derived bound.
    constexpr std::size_t point_count = 300000u;
    constexpr std::size_t points_per_rule = 4u;
    const std::vector<Real> weights(point_count, Real{0.1});
    const Real pointwise_volume = recursiveSum(weights);
    Real rulewise_volume{0.0};
    for (std::size_t begin = 0u; begin < point_count;
         begin += points_per_rule) {
        Real rule{0.0};
        for (std::size_t i = begin; i < begin + points_per_rule; ++i) {
            rule += weights[i];
        }
        rulewise_volume += rule;
    }
    ASSERT_FALSE(fixedFiveHundredTwelveUlpNear(pointwise_volume, rulewise_volume));

    const interfaces::LevelSetGeometryRevision revision{
        .source_id = "field:" + std::to_string(phi),
        .domain_id = "rounding_bound",
        .interface_marker = 91,
        .isovalue = 0.0,
        .source_layout_revision = 3u,
        .source_value_revision = 9u,
        .mesh_geometry_revision = 4u,
        .mesh_topology_revision = 5u,
        .ownership_revision = 6u,
        .numbering_revision = 7u,
        .quadrature_policy_key = 8u,
        .snapshot_revision_key = 101u,
    };
    const Real liquid_gas_area = 0.4;
    const auto make_states = [&](Real energy_volume) {
        svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceDiscreteFunctionalState state{
            .snapshot_revision_key = 101u,
            .active_side = CutIntegrationSide::Negative,
            .surface_tension = 1.0,
            .volume_multiplier = 0.0,
            .owned_liquid_volume = rulewise_volume,
            .owned_liquid_gas_area = liquid_gas_area,
            .liquid_gas_surface_energy = Real{1.0} * liquid_gas_area,
            .volume_constraint_potential = Real{0.0} * rulewise_volume,
        };
        state.total_potential = state.liquid_gas_surface_energy +
                                state.young_wall_energy +
                                state.volume_constraint_potential;
        svmp::Physics::formulations::navier_stokes::free_surface::FreeSurfaceActiveVolumeEnergyState energy{
            .snapshot_revision_key = 101u,
            .active_side = CutIntegrationSide::Negative,
            .density = 1.0,
            .owned_quadrature_point_count = point_count,
            .owned_liquid_volume = energy_volume,
        };
        return std::vector<svmp::Physics::formulations::navier_stokes::free_surface::AcceptedFreeSurfaceDiscreteFunctionalState>{
            svmp::Physics::formulations::navier_stokes::free_surface::AcceptedFreeSurfaceDiscreteFunctionalState{
                .interface_marker = 91,
                .geometry_revision = revision,
                .cut_topology_revision = 102u,
                .state = state,
                .active_volume_energy = energy,
            }};
    };

    EXPECT_NO_THROW(functionalRecords(system).recordAcceptedFunctionals(
        1u, 0.1, 0.1, 13u, 13u, make_states(pointwise_volume)));
    ASSERT_EQ(functionalRecords(system).acceptedFunctionalHistory().size(), 1u);
    EXPECT_EQ(functionalRecords(system).acceptedFunctionalHistory()
                  .front()
                  .active_volume_energy->owned_liquid_volume,
              pointwise_volume);

    for (const Real relative : {Real{1.0e-10}, Real{-1.0e-10}}) {
        try {
            functionalRecords(system).recordAcceptedFunctionals(
                2u,
                0.2,
                0.1,
                14u,
                14u,
                make_states(pointwise_volume * (Real{1.0} + relative)));
            ADD_FAILURE() << "a 1e-10 relative volume inconsistency was accepted";
        } catch (const svmp::FE::InvalidArgumentException& error) {
            EXPECT_NE(std::string(error.what()).find(
                          "active-volume energy liquid measure is inconsistent"),
                      std::string::npos)
                << error.what();
        }
    }
    EXPECT_EQ(functionalRecords(system).acceptedFunctionalHistory().size(), 1u);
}

namespace {

namespace fs = svmp::Physics::formulations::navier_stokes::free_surface;
using svmp::FE::geometry::CutIntegrationSide;
using svmp::FE::test::kConsoleLineAfterPrecisionChange;

constexpr int kOwnerMarker = 41;
constexpr int kPlainMarker = 43;
constexpr Real kOwnerTension = 0.07;
constexpr Real kOwnerMultiplier = 0.5;
constexpr Real kAngleA = 1.0471975511965976;
constexpr Real kAngleB = 2.0943951023931953;

/// Two declared interfaces on one quadrilateral: interface 41 (negative
/// active side) owns the active volume, every optional channel, a
/// Ren-E contact wall 3 and a prescribed-angle contact wall 7; interface 43
/// (positive active side) declares nothing optional and no velocity field.
struct GoldenFunctionalSystem {
    std::shared_ptr<svmp::Mesh> mesh{build_single_quad_mesh()};
    std::shared_ptr<H1Space> scalar_space{std::make_shared<H1Space>(ElementType::Quad4, 1)};
    std::shared_ptr<ProductSpace> velocity_space{std::make_shared<ProductSpace>(scalar_space, 2)};
    FESystem system{mesh};
    svmp::FE::FieldId phi{system.addField(
        FieldSpec{.name = "phi_record_golden", .space = scalar_space, .components = 1})};
    svmp::FE::FieldId velocity{system.addField(
        FieldSpec{.name = "u_record_golden", .space = velocity_space, .components = 2})};

    [[nodiscard]] fs::FreeSurfaceDiscreteFunctionalDeclaration ownerDeclaration() const
    {
        fs::FreeSurfaceDiscreteFunctionalParameters parameters;
        parameters.active_side = CutIntegrationSide::Negative;
        parameters.surface_tension = kOwnerTension;
        parameters.volume_multiplier = kOwnerMultiplier;
        parameters.young_wall_coefficients = {{.boundary_marker = 3, .equilibrium_contact_angle_radians = kAngleA},
                                              {.boundary_marker = 7, .equilibrium_contact_angle_radians = kAngleB}};
        parameters.dynamic_contact_coefficients = {
            {.boundary_marker = 3,
             .equilibrium_contact_angle_radians = kAngleA,
             .law = fs::FreeSurfaceContactLaw::DynamicRenE,
             .mobility = 0.5,
             .slip_length = 0.2,
             .dynamic_viscosity = 0.01},
            {.boundary_marker = 7,
             .equilibrium_contact_angle_radians = kAngleB,
             .law = fs::FreeSurfaceContactLaw::PrescribedAngle,
             .mobility = 0.0,
             .slip_length = 0.1,
             .dynamic_viscosity = 0.02}};
        return fs::FreeSurfaceDiscreteFunctionalDeclaration{
            .interface_marker = kOwnerMarker,
            .level_set_field = phi,
            .velocity_field = velocity,
            .geometry_domain_id = "golden_owner",
            .parameters = parameters,
            .active_volume_energy_parameters =
                fs::FreeSurfaceActiveVolumeEnergyParameters{
                    .active_side = CutIntegrationSide::Negative,
                    .density = 2.0,
                    .gravitational_acceleration = {{0.0, -9.81, 0.0}},
                    .gravitational_reference_point = {{0.0, 0.25, 0.0}},
                },
            .static_conservative_body_force_complete = true,
            .active_volume_dissipation_parameters =
                fs::FreeSurfaceActiveVolumeDissipationParameters{
                    .active_side = CutIntegrationSide::Negative, .dynamic_viscosity = 0.5},
            .external_pressure_power_parameters =
                fs::FreeSurfaceExternalPressurePowerParameters{
                    .active_side = CutIntegrationSide::Negative, .external_pressure = 2.5},
            .endpoint_functional_power_enabled = true,
            .capillary_balance_method = fs::FreeSurfaceCapillaryBalanceMethod::DiscreteEnergyVolumeStationarity,
            .capillary_balance_qualification = fs::FreeSurfaceCapillaryBalanceQualification::PrerequisiteOnly,
            .owner_component = "FunctionalRecordsGolden.Owner",
        };
    }

    [[nodiscard]] fs::FreeSurfaceDiscreteFunctionalDeclaration plainDeclaration() const
    {
        fs::FreeSurfaceDiscreteFunctionalParameters parameters;
        parameters.active_side = CutIntegrationSide::Positive;
        parameters.surface_tension = 1.0;
        return fs::FreeSurfaceDiscreteFunctionalDeclaration{
            .interface_marker = kPlainMarker,
            .level_set_field = phi,
            .geometry_domain_id = "golden_plain",
            .parameters = parameters,
            .owner_component = "FunctionalRecordsGolden.Plain",
        };
    }

    [[nodiscard]] svmp::FE::interfaces::LevelSetGeometryRevision revision(
        int marker, std::uint64_t source_value_revision, std::uint64_t snapshot) const
    {
        return svmp::FE::interfaces::LevelSetGeometryRevision{
            .source_id = "field:" + std::to_string(phi),
            .domain_id = marker == kOwnerMarker ? "golden_owner" : "golden_plain",
            .interface_marker = marker,
            .isovalue = 0.0,
            .source_layout_revision = 3u,
            .source_value_revision = source_value_revision,
            .mesh_geometry_revision = 4u,
            .mesh_topology_revision = 5u,
            .ownership_revision = 6u,
            .numbering_revision = 7u,
            .quadrature_policy_key = 8u,
            .snapshot_revision_key = snapshot,
        };
    }
};

/// The functional state of the owner interface; the per-wall and total
/// identities hold with the operands in the recorder's order.
fs::FreeSurfaceDiscreteFunctionalState ownerState(std::uint64_t snapshot, Real liquid_gas_area)
{
    fs::FreeSurfaceDiscreteFunctionalState state{
        .snapshot_revision_key = snapshot,
        .active_side = CutIntegrationSide::Negative,
        .surface_tension = kOwnerTension,
        .volume_multiplier = kOwnerMultiplier,
        .walls = {{.boundary_marker = 3,
                   .equilibrium_contact_angle_radians = kAngleA,
                   .owned_wetted_wall_area = 0.3,
                   .owned_contact_measure = 0.1,
                   .young_wall_energy = -kOwnerTension * std::cos(kAngleA) * 0.3},
                  {.boundary_marker = 7,
                   .equilibrium_contact_angle_radians = kAngleB,
                   .owned_wetted_wall_area = 0.2,
                   .owned_contact_measure = 0.05,
                   .young_wall_energy = -kOwnerTension * std::cos(kAngleB) * 0.2}},
        .owned_liquid_volume = 0.25,
        .owned_liquid_gas_area = liquid_gas_area,
    };
    state.owned_wetted_wall_area = state.walls[0].owned_wetted_wall_area + state.walls[1].owned_wetted_wall_area;
    state.owned_contact_measure = state.walls[0].owned_contact_measure + state.walls[1].owned_contact_measure;
    state.liquid_gas_surface_energy = state.surface_tension * state.owned_liquid_gas_area;
    state.young_wall_energy = state.walls[0].young_wall_energy + state.walls[1].young_wall_energy;
    state.volume_constraint_potential = state.volume_multiplier * state.owned_liquid_volume;
    state.total_potential =
        state.liquid_gas_surface_energy + state.young_wall_energy + state.volume_constraint_potential;
    return state;
}

fs::FreeSurfaceDiscreteFunctionalState plainState(std::uint64_t snapshot, Real liquid_gas_area)
{
    return fs::FreeSurfaceDiscreteFunctionalState{
        .snapshot_revision_key = snapshot,
        .active_side = CutIntegrationSide::Positive,
        .surface_tension = 1.0,
        .owned_liquid_volume = 0.6,
        .owned_liquid_gas_area = liquid_gas_area,
        .liquid_gas_surface_energy = 1.0 * liquid_gas_area,
        .total_potential = 1.0 * liquid_gas_area,
    };
}

/// The two contact walls of the owner interface at one stage.  Wall 3
/// (Ren-E) is wetted and stationary at the first stage and recedes at the
/// second; wall 7 (prescribed angle) advances at the first stage and has no
/// contact at the second, so its means are absent.
fs::FreeSurfaceDynamicContactState contactState(std::uint64_t snapshot, bool second_stage)
{
    fs::FreeSurfaceDynamicContactState state;
    state.snapshot_revision_key = snapshot;
    state.active_side = CutIntegrationSide::Negative;
    state.surface_tension = kOwnerTension;
    fs::FreeSurfaceDynamicContactWallState ren_e{
        .boundary_marker = 3,
        .equilibrium_contact_angle_radians = kAngleA,
        .law = fs::FreeSurfaceContactLaw::DynamicRenE,
        .mobility = 0.5,
        .slip_length = 0.2,
        .dynamic_viscosity = 0.01,
        .owned_quadrature_point_count = 1u,
        .owned_contact_measure = 0.1,
        .owned_wetted_wall_quadrature_point_count = 1u,
        .owned_wetted_wall_measure = 0.3,
        .wall_normal_integral = {{0.0, -0.1, 0.0}},
        .footprint_direction_integral = {{0.1, 0.0, 0.0}},
        .contact_line_tangent_integral = {{0.0, 0.0, 0.1}},
    };
    const Real ren_e_angle = second_stage ? kAngleA + 0.05 : kAngleA;
    ren_e.dynamic_angle_integral = ren_e_angle * 0.1;
    ren_e.dynamic_cosine_integral = std::cos(ren_e_angle) * 0.1;
    if (second_stage) {
        ren_e.owned_receding_point_count = 1u;
        ren_e.contact_speed_integral = -0.001;
        ren_e.contact_speed_squared_integral = 0.00001;
        ren_e.wall_slip_speed_integral = 0.03;
        ren_e.wall_slip_speed_squared_integral = 0.003;
        ren_e.wall_tangential_velocity_integral = {{0.03, 0.0, 0.0}};
        ren_e.contact_position_integral = {{0.025, 0.03, 0.0}};
    } else {
        ren_e.owned_stationary_point_count = 1u;
        ren_e.wall_slip_speed_integral = 0.06;
        ren_e.wall_slip_speed_squared_integral = 0.012;
        ren_e.wall_tangential_velocity_integral = {{0.06, 0.0, 0.0}};
        ren_e.contact_position_integral = {{0.02, 0.03, 0.0}};
    }
    ren_e.constitutive_residual_integral =
        ren_e.contact_speed_integral / ren_e.mobility -
        kOwnerTension * (std::cos(kAngleA) * ren_e.owned_contact_measure - ren_e.dynamic_cosine_integral);
    ren_e.absolute_constitutive_residual_integral = std::abs(ren_e.constitutive_residual_integral);
    ren_e.line_friction_dissipation = ren_e.contact_speed_squared_integral / ren_e.mobility;
    ren_e.wall_slip_dissipation =
        ren_e.dynamic_viscosity / ren_e.slip_length * ren_e.wall_slip_speed_squared_integral;

    fs::FreeSurfaceDynamicContactWallState prescribed{
        .boundary_marker = 7,
        .equilibrium_contact_angle_radians = kAngleB,
        .law = fs::FreeSurfaceContactLaw::PrescribedAngle,
        .mobility = 0.0,
        .slip_length = 0.1,
        .dynamic_viscosity = 0.02,
    };
    if (!second_stage) {
        prescribed.owned_quadrature_point_count = 1u;
        prescribed.owned_advancing_point_count = 1u;
        prescribed.owned_contact_measure = 0.05;
        prescribed.dynamic_angle_integral = (kAngleB - 0.1) * 0.05;
        prescribed.dynamic_cosine_integral = std::cos(kAngleB - 0.1) * 0.05;
        prescribed.contact_speed_integral = 0.002;
        prescribed.contact_speed_squared_integral = 0.00008;
        prescribed.constitutive_residual_integral =
            -kOwnerTension * (std::cos(kAngleB) * 0.05 - prescribed.dynamic_cosine_integral);
        prescribed.absolute_constitutive_residual_integral = std::abs(prescribed.constitutive_residual_integral);
        prescribed.contact_position_integral = {{0.04, 0.01, 0.0}};
        prescribed.wall_normal_integral = {{0.0, -0.05, 0.0}};
        prescribed.footprint_direction_integral = {{-0.05, 0.0, 0.0}};
        prescribed.contact_line_tangent_integral = {{0.0, 0.0, -0.05}};
    }
    state.walls = {ren_e, prescribed};
    fs::finalizeFreeSurfaceDynamicContactState(state);
    return state;
}

/// The accepted states of one step: the owner interface with every channel
/// it declares, and the plain interface.  The first step has a
/// generalized-alpha contact stage and no backward-Euler work; the second an
/// endpoint contact stage, the backward-Euler work and the contact-line
/// kinematics bound to the first step.
std::vector<fs::AcceptedFreeSurfaceDiscreteFunctionalState> goldenStates(
    const GoldenFunctionalSystem& golden,
    bool second_step,
    const fs::FreeSurfaceDiscreteFunctionalHistoryRecord* previous_owner_record)
{
    const std::uint64_t snapshot = second_step ? 102u : 101u;
    const Real accepted_time = second_step ? 0.4 : 0.35;
    const Real dt = 0.05;
    fs::AcceptedFreeSurfaceDiscreteFunctionalState owner{
        .interface_marker = kOwnerMarker,
        .geometry_revision = golden.revision(kOwnerMarker, second_step ? 10u : 9u, snapshot),
        .cut_topology_revision = second_step ? 103u : 102u,
        .geometry_pruning_occurred = !second_step,
        .state = ownerState(snapshot, 0.4),
    };
    fs::FreeSurfaceDiscreteFunctionalVariationState power{
        .snapshot_revision_key = snapshot,
        .active_side = CutIntegrationSide::Negative,
        .surface_tension = kOwnerTension,
        .volume_multiplier = kOwnerMultiplier,
        .walls = {{.boundary_marker = 3,
                   .equilibrium_contact_angle_radians = kAngleA,
                   .owned_wetted_wall_area_variation = 0.01,
                   .young_wall_energy_variation = -kOwnerTension * std::cos(kAngleA) * 0.01},
                  {.boundary_marker = 7,
                   .equilibrium_contact_angle_radians = kAngleB,
                   .owned_wetted_wall_area_variation = -0.02,
                   .young_wall_energy_variation = -kOwnerTension * std::cos(kAngleB) * -0.02}},
        .owned_liquid_volume_variation = 0.02,
        .owned_liquid_gas_area_variation = 0.03,
    };
    power.owned_wetted_wall_area_variation =
        power.walls[0].owned_wetted_wall_area_variation + power.walls[1].owned_wetted_wall_area_variation;
    power.liquid_gas_surface_energy_variation = power.surface_tension * power.owned_liquid_gas_area_variation;
    power.young_wall_energy_variation =
        power.walls[0].young_wall_energy_variation + power.walls[1].young_wall_energy_variation;
    power.volume_constraint_potential_variation = power.volume_multiplier * power.owned_liquid_volume_variation;
    power.total_potential_variation = power.liquid_gas_surface_energy_variation + power.young_wall_energy_variation +
                                      power.volume_constraint_potential_variation;
    owner.endpoint_functional_power = power;
    owner.active_volume_energy = fs::FreeSurfaceActiveVolumeEnergyState{
        .snapshot_revision_key = snapshot,
        .active_side = CutIntegrationSide::Negative,
        .density = 2.0,
        .gravitational_acceleration = {{0.0, -9.81, 0.0}},
        .gravitational_reference_point = {{0.0, 0.25, 0.0}},
        .owned_quadrature_point_count = 4u,
        .owned_liquid_volume = 0.25,
        .kinetic_energy = 0.5,
        .gravitational_energy = -1.2,
        .gravitational_potential_power = 0.3,
        .total_energy = 0.5 + -1.2,
    };
    owner.active_volume_dissipation = fs::FreeSurfaceActiveVolumeDissipationState{
        .snapshot_revision_key = snapshot,
        .active_side = CutIntegrationSide::Negative,
        .dynamic_viscosity = 0.5,
        .owned_quadrature_point_count = 4u,
        .owned_liquid_volume = 0.25,
        .bulk_viscous_dissipation_rate = 0.04,
    };
    owner.external_pressure_power = fs::FreeSurfaceExternalPressurePowerState{
        .snapshot_revision_key = snapshot,
        .active_side = CutIntegrationSide::Negative,
        .external_pressure = 2.5,
        .owned_quadrature_point_count = 2u,
        .owned_liquid_gas_area = 0.4,
        .outward_liquid_volume_flux_rate = 0.1,
        .external_pressure_power = -2.5 * 0.1,
    };
    fs::FreeSurfaceAcceptedContactStageState stage{
        .previous_state_revision = second_step ? 13u : 12u,
        .endpoint_state_revision = second_step ? 14u : 13u,
        .stage_state_revision = second_step ? 202u : 201u,
        .geometry_revision = owner.geometry_revision,
        .state = contactState(snapshot, second_step),
    };
    if (second_step) {
        fs::FreeSurfaceBackwardEulerKineticWorkState work{
            .snapshot_revision_key = snapshot,
            .previous_velocity_revision = 501u,
            .endpoint_velocity_revision = 502u,
            .active_side = CutIntegrationSide::Negative,
            .density = 2.0,
            .owned_quadrature_point_count = 4u,
            .owned_liquid_volume = 0.25,
            .kinetic_energy_before_on_endpoint_domain = 0.3,
            .kinetic_energy_after = 0.5,
            .time_discretization_loss = 0.05,
        };
        work.kinetic_energy_change_on_endpoint_domain =
            work.kinetic_energy_after - work.kinetic_energy_before_on_endpoint_domain;
        work.step_integrated_inertia_work =
            work.kinetic_energy_change_on_endpoint_domain + work.time_discretization_loss;
        work.identity_residual = work.step_integrated_inertia_work - work.kinetic_energy_change_on_endpoint_domain -
                                 work.time_discretization_loss;
        owner.backward_euler_kinetic_work = work;
        // An endpoint stage: the stage is the accepted endpoint.
        stage.stage_time = accepted_time - (1.0 - 1.0) * dt;
        stage.stage_alpha_f = 1.0;
    } else {
        // A first-order generalized-alpha stage, rho_inf = 0.5.
        const auto alpha = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
        stage.stage_alpha_f = alpha.alpha_f;
        stage.stage_time = accepted_time - (1.0 - alpha.alpha_f) * dt;
        stage.first_order_generalized_alpha = fs::FreeSurfaceFirstOrderGeneralizedAlphaProvenance{
            .alpha_m = alpha.alpha_m, .alpha_f = alpha.alpha_f, .gamma = alpha.gamma, .dt = dt};
    }
    owner.contact_stage = stage;
    if (previous_owner_record != nullptr) {
        owner.contact_line_kinematics =
            fs::deriveAcceptedContactLineKinematics(*previous_owner_record, second_step ? 2u : 1u, stage);
    }
    fs::AcceptedFreeSurfaceDiscreteFunctionalState plain{
        .interface_marker = kPlainMarker,
        .geometry_revision = golden.revision(kPlainMarker, second_step ? 10u : 9u, second_step ? 112u : 111u),
        .cut_topology_revision = second_step ? 113u : 112u,
        .state = plainState(second_step ? 112u : 111u, second_step ? 0.81 : 0.8),
    };
    return {owner, plain};
}

/// The declaration lines (map entry R2.11) of the owner interface 41, with
/// its two Young-wall and two contact-stage child lines, then of the plain
/// interface 43.
std::vector<std::string> declarationGoldenLines()
{
    return {
        "[INFO] FunctionalRecords: declared free-surface functional "
            "diagnostic=free_surface_discrete_functional_declaration interface_marker=41 level_set_field=0 "
            "velocity_field=1 geometry_domain_id='golden_owner' liquid_side=Negative surface_tension=0.07 "
            "volume_multiplier=0.5 young_wall_count=2 contact_stage_count=2 active_volume_energy=enabled "
            "static_conservative_body_force_complete=1 active_volume_dissipation=enabled "
            "external_pressure_power=enabled endpoint_functional_power=enabled "
            "capillary_balance_method=discrete_energy_volume_stationarity "
            "capillary_balance_qualification=prerequisite_only owner='FunctionalRecordsGolden.Owner' "
            "active_volume_density=2 gravitational_acceleration=(0,-9.81,0) "
            "gravitational_reference_point=(0,0.25,0)",
        "[INFO] FunctionalRecords: declared free-surface functional diagnostic=free_surface_wall_declaration "
            "interface_marker=41 young_wall_marker=3 equilibrium_contact_angle_radians=1.0471975511965976",
        "[INFO] FunctionalRecords: declared free-surface functional diagnostic=free_surface_wall_declaration "
            "interface_marker=41 young_wall_marker=7 equilibrium_contact_angle_radians=2.0943951023931953",
        "[INFO] FunctionalRecords: declared free-surface functional "
            "diagnostic=free_surface_contact_stage_wall_declaration interface_marker=41 contact_stage_marker=3 "
            "contact_stage_law=DynamicRenE contact_stage_equilibrium_angle_radians=1.0471975511965976 "
            "contact_stage_mobility=0.5 contact_stage_slip_length=0.2 contact_stage_viscosity=0.01",
        "[INFO] FunctionalRecords: declared free-surface functional "
            "diagnostic=free_surface_contact_stage_wall_declaration interface_marker=41 contact_stage_marker=7 "
            "contact_stage_law=PrescribedAngle contact_stage_equilibrium_angle_radians=2.0943951023931953 "
            "contact_stage_mobility=0 contact_stage_slip_length=0.1 contact_stage_viscosity=0.02",
        "[INFO] FunctionalRecords: declared free-surface functional "
            "diagnostic=free_surface_discrete_functional_declaration interface_marker=43 level_set_field=0 "
            "velocity_field=65535 geometry_domain_id='golden_plain' liquid_side=Positive surface_tension=1 "
            "volume_multiplier=0 young_wall_count=0 contact_stage_count=0 active_volume_energy=disabled "
            "static_conservative_body_force_complete=0 active_volume_dissipation=disabled "
            "external_pressure_power=disabled endpoint_functional_power=disabled "
            "capillary_balance_method=unselected capillary_balance_qualification=unselected "
            "owner='FunctionalRecordsGolden.Plain'",
    };
}

/// The history lines (map entry R2.6) of step 1: the owner interface with
/// its two wall and two contact-stage child lines (generalized-alpha stage),
/// then the plain interface.
std::vector<std::string> historyStepOneGoldenLines()
{
    return {
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_discrete_functional_history accepted_step=1 accepted_time=0.35 dt=0.05 "
            "pre_maintenance_endpoint_state_revision=13 state_revision=13 extension_map_revision_available=false "
            "extension_map_revision=0 interface_marker=41 level_set_field=0 velocity_field=1 "
            "capillary_balance_method=discrete_energy_volume_stationarity "
            "capillary_balance_qualification=prerequisite_only geometry_source_id='field:0' "
            "geometry_domain_id='golden_owner' geometry_isovalue=0 source_layout_revision=3 "
            "source_value_revision=9 mesh_geometry_revision=4 mesh_topology_revision=5 ownership_revision=6 "
            "numbering_revision=7 quadrature_policy_key=8 snapshot_revision=101 cut_topology_revision=102 "
            "geometry_pruning_occurred=true liquid_side=Negative surface_tension=0.07 volume_multiplier=0.5 "
            "liquid_volume=0.25 liquid_gas_area=0.4 wetted_wall_area=0.5 contact_measure=0.15000000000000002 "
            "liquid_gas_surface_energy=0.028000000000000004 young_wall_energy=-0.003500000000000004 "
            "volume_constraint_potential=0.125 total_potential=0.1495 wall_count=2 "
            "owner='FunctionalRecordsGolden.Owner' endpoint_liquid_volume_power=0.02 "
            "endpoint_liquid_gas_area_power=0.03 endpoint_wetted_wall_area_power=-0.01 "
            "endpoint_liquid_gas_surface_energy_power=0.0021000000000000003 "
            "endpoint_young_wall_energy_power=-0.00105 endpoint_volume_constraint_power=0.01 "
            "endpoint_total_functional_power=0.01105 active_volume_qpoints=4 active_volume_liquid_measure=0.25 "
            "kinetic_energy=0.5 gravitational_energy=-1.2 gravitational_potential_power=0.3 "
            "active_volume_total_energy=-0.7 active_volume_dissipation_qpoints=4 "
            "active_volume_dissipation_liquid_measure=0.25 bulk_viscous_dissipation_rate=0.04 "
            "exterior_pressure_surface_qpoints=2 exterior_pressure_surface_area=0.4 "
            "exterior_pressure_outward_liquid_flux_rate=0.1 exterior_pressure=2.5 exterior_pressure_power=-0.25 "
            "contact_stage_time=0.3333333333333333 contact_stage_alpha_f=0.6666666666666666 "
            "contact_stage_previous_state_revision=12 contact_stage_endpoint_state_revision=13 "
            "contact_stage_state_revision=201 contact_stage_snapshot_revision=101 "
            "contact_stage_source_value_revision=9 contact_stage_measure=0.15000000000000002 "
            "contact_stage_wetted_wall_measure=0.3 contact_stage_line_friction_dissipation=0 "
            "contact_stage_wall_slip_dissipation=6e-04 contact_stage_total_dissipation=6e-04 "
            "contact_stage_generalized_alpha_alpha_m=0.8333333333333334 "
            "contact_stage_generalized_alpha_alpha_f=0.6666666666666666 "
            "contact_stage_generalized_alpha_gamma=0.6666666666666669 contact_stage_generalized_alpha_dt=0.05",
        "[INFO] FunctionalRecords: accepted free-surface functionals diagnostic=free_surface_wall_history "
            "accepted_step=1 interface_marker=41 wall_marker=3 "
            "wall_equilibrium_contact_angle_radians=1.0471975511965976 wall_wetted_area=0.3 "
            "wall_contact_measure=0.1 wall_young_energy=-0.010500000000000002",
        "[INFO] FunctionalRecords: accepted free-surface functionals diagnostic=free_surface_wall_history "
            "accepted_step=1 interface_marker=41 wall_marker=7 "
            "wall_equilibrium_contact_angle_radians=2.0943951023931953 wall_wetted_area=0.2 "
            "wall_contact_measure=0.05 wall_young_energy=0.006999999999999998",
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_contact_stage_wall_history accepted_step=1 interface_marker=41 "
            "contact_wall_marker=3 contact_law=DynamicRenE contact_equilibrium_angle_radians=1.0471975511965976 "
            "contact_mobility=0.5 contact_slip_length=0.2 contact_dynamic_viscosity=0.01 contact_qpoints=1 "
            "contact_advancing_qpoints=0 contact_receding_qpoints=0 contact_stationary_qpoints=1 "
            "contact_measure=0.1 contact_motion=Stationary contact_line_friction_dissipation=0 "
            "contact_speed_squared_integral=0 contact_wetted_wall_qpoints=1 contact_wetted_wall_measure=0.3 "
            "contact_wall_slip_speed_integral=0.06 contact_wall_slip_speed_squared_integral=0.012 "
            "contact_wall_slip_dissipation=6e-04 contact_geometric_kinematics_available=false "
            "contact_mean_dynamic_angle_radians=1.0471975511965976 "
            "contact_mean_dynamic_cosine=0.5000000000000002 contact_mean_speed=0 "
            "contact_mean_constitutive_residual=0 contact_mean_absolute_constitutive_residual=0 "
            "contact_mean_wall_slip_speed=0.2 contact_mean_position_0=0.2 contact_mean_wall_normal_0=0 "
            "contact_mean_footprint_direction_0=1 contact_mean_contact_line_tangent_0=0 "
            "contact_mean_wall_tangential_velocity_0=0.2 contact_mean_position_1=0.3 "
            "contact_mean_wall_normal_1=-1 contact_mean_footprint_direction_1=0 "
            "contact_mean_contact_line_tangent_1=0 contact_mean_wall_tangential_velocity_1=0 "
            "contact_mean_position_2=0 contact_mean_wall_normal_2=0 contact_mean_footprint_direction_2=0 "
            "contact_mean_contact_line_tangent_2=1 contact_mean_wall_tangential_velocity_2=0",
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_contact_stage_wall_history accepted_step=1 interface_marker=41 "
            "contact_wall_marker=7 contact_law=PrescribedAngle "
            "contact_equilibrium_angle_radians=2.0943951023931953 contact_mobility=0 contact_slip_length=0.1 "
            "contact_dynamic_viscosity=0.02 contact_qpoints=1 contact_advancing_qpoints=1 "
            "contact_receding_qpoints=0 contact_stationary_qpoints=0 contact_measure=0.05 "
            "contact_motion=Advancing contact_line_friction_dissipation=0 contact_speed_squared_integral=8e-05 "
            "contact_wetted_wall_qpoints=0 contact_wetted_wall_measure=0 contact_wall_slip_speed_integral=0 "
            "contact_wall_slip_speed_squared_integral=0 contact_wall_slip_dissipation=0 "
            "contact_geometric_kinematics_available=false contact_mean_dynamic_angle_radians=1.9943951023931952 "
            "contact_mean_dynamic_cosine=-0.4110438076762632 contact_mean_speed=0.04 "
            "contact_mean_constitutive_residual=0.006226933462661564 "
            "contact_mean_absolute_constitutive_residual=0.006226933462661564 contact_mean_wall_slip_speed=none "
            "contact_mean_position_0=0.8 contact_mean_wall_normal_0=0 contact_mean_footprint_direction_0=-1 "
            "contact_mean_contact_line_tangent_0=0 contact_mean_wall_tangential_velocity_0=0 "
            "contact_mean_position_1=0.2 contact_mean_wall_normal_1=-1 contact_mean_footprint_direction_1=0 "
            "contact_mean_contact_line_tangent_1=0 contact_mean_wall_tangential_velocity_1=0 "
            "contact_mean_position_2=0 contact_mean_wall_normal_2=0 contact_mean_footprint_direction_2=0 "
            "contact_mean_contact_line_tangent_2=-1 contact_mean_wall_tangential_velocity_2=0",
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_discrete_functional_history accepted_step=1 accepted_time=0.35 dt=0.05 "
            "pre_maintenance_endpoint_state_revision=13 state_revision=13 extension_map_revision_available=false "
            "extension_map_revision=0 interface_marker=43 level_set_field=0 velocity_field=65535 "
            "capillary_balance_method=unselected capillary_balance_qualification=unselected "
            "geometry_source_id='field:0' geometry_domain_id='golden_plain' geometry_isovalue=0 "
            "source_layout_revision=3 source_value_revision=9 mesh_geometry_revision=4 mesh_topology_revision=5 "
            "ownership_revision=6 numbering_revision=7 quadrature_policy_key=8 snapshot_revision=111 "
            "cut_topology_revision=112 geometry_pruning_occurred=false liquid_side=Positive surface_tension=1 "
            "volume_multiplier=0 liquid_volume=0.6 liquid_gas_area=0.8 wetted_wall_area=0 contact_measure=0 "
            "liquid_gas_surface_energy=0.8 young_wall_energy=0 volume_constraint_potential=0 total_potential=0.8 "
            "wall_count=0 owner='FunctionalRecordsGolden.Plain'",
    };
}

/// The history lines of step 2: an endpoint stage, the backward-Euler work,
/// the extension map and the Ren-E wall's kinematics.
std::vector<std::string> historyStepTwoGoldenLines()
{
    return {
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_discrete_functional_history accepted_step=2 accepted_time=0.4 dt=0.05 "
            "pre_maintenance_endpoint_state_revision=14 state_revision=15 extension_map_revision_available=true "
            "extension_map_revision=103 interface_marker=41 level_set_field=0 velocity_field=1 "
            "capillary_balance_method=discrete_energy_volume_stationarity "
            "capillary_balance_qualification=prerequisite_only geometry_source_id='field:0' "
            "geometry_domain_id='golden_owner' geometry_isovalue=0 source_layout_revision=3 "
            "source_value_revision=10 mesh_geometry_revision=4 mesh_topology_revision=5 ownership_revision=6 "
            "numbering_revision=7 quadrature_policy_key=8 snapshot_revision=102 cut_topology_revision=103 "
            "geometry_pruning_occurred=false liquid_side=Negative surface_tension=0.07 volume_multiplier=0.5 "
            "liquid_volume=0.25 liquid_gas_area=0.4 wetted_wall_area=0.5 contact_measure=0.15000000000000002 "
            "liquid_gas_surface_energy=0.028000000000000004 young_wall_energy=-0.003500000000000004 "
            "volume_constraint_potential=0.125 total_potential=0.1495 wall_count=2 "
            "owner='FunctionalRecordsGolden.Owner' endpoint_liquid_volume_power=0.02 "
            "endpoint_liquid_gas_area_power=0.03 endpoint_wetted_wall_area_power=-0.01 "
            "endpoint_liquid_gas_surface_energy_power=0.0021000000000000003 "
            "endpoint_young_wall_energy_power=-0.00105 endpoint_volume_constraint_power=0.01 "
            "endpoint_total_functional_power=0.01105 active_volume_qpoints=4 active_volume_liquid_measure=0.25 "
            "kinetic_energy=0.5 gravitational_energy=-1.2 gravitational_potential_power=0.3 "
            "active_volume_total_energy=-0.7 active_volume_dissipation_qpoints=4 "
            "active_volume_dissipation_liquid_measure=0.25 bulk_viscous_dissipation_rate=0.04 "
            "exterior_pressure_surface_qpoints=2 exterior_pressure_surface_area=0.4 "
            "exterior_pressure_outward_liquid_flux_rate=0.1 exterior_pressure=2.5 exterior_pressure_power=-0.25 "
            "backward_euler_previous_velocity_revision=501 backward_euler_endpoint_velocity_revision=502 "
            "backward_euler_kinetic_before_on_endpoint_domain=0.3 backward_euler_kinetic_after=0.5 "
            "backward_euler_kinetic_change_on_endpoint_domain=0.2 "
            "backward_euler_step_integrated_inertia_work=0.25 backward_euler_time_discretization_loss=0.05 "
            "backward_euler_kinetic_identity_residual=-1.3877787807814457e-17 contact_stage_time=0.4 "
            "contact_stage_alpha_f=1 contact_stage_previous_state_revision=13 "
            "contact_stage_endpoint_state_revision=14 contact_stage_state_revision=202 "
            "contact_stage_snapshot_revision=102 contact_stage_source_value_revision=10 "
            "contact_stage_measure=0.1 contact_stage_wetted_wall_measure=0.3 "
            "contact_stage_line_friction_dissipation=2e-05 contact_stage_wall_slip_dissipation=0.00015 "
            "contact_stage_total_dissipation=0.00016999999999999999 contact_stage_generalized_alpha=none",
        "[INFO] FunctionalRecords: accepted free-surface functionals diagnostic=free_surface_wall_history "
            "accepted_step=2 interface_marker=41 wall_marker=3 "
            "wall_equilibrium_contact_angle_radians=1.0471975511965976 wall_wetted_area=0.3 "
            "wall_contact_measure=0.1 wall_young_energy=-0.010500000000000002",
        "[INFO] FunctionalRecords: accepted free-surface functionals diagnostic=free_surface_wall_history "
            "accepted_step=2 interface_marker=41 wall_marker=7 "
            "wall_equilibrium_contact_angle_radians=2.0943951023931953 wall_wetted_area=0.2 "
            "wall_contact_measure=0.05 wall_young_energy=0.006999999999999998",
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_contact_stage_wall_history accepted_step=2 interface_marker=41 "
            "contact_wall_marker=3 contact_law=DynamicRenE contact_equilibrium_angle_radians=1.0471975511965976 "
            "contact_mobility=0.5 contact_slip_length=0.2 contact_dynamic_viscosity=0.01 contact_qpoints=1 "
            "contact_advancing_qpoints=0 contact_receding_qpoints=1 contact_stationary_qpoints=0 "
            "contact_measure=0.1 contact_motion=Receding contact_line_friction_dissipation=2e-05 "
            "contact_speed_squared_integral=1e-05 contact_wetted_wall_qpoints=1 contact_wetted_wall_measure=0.3 "
            "contact_wall_slip_speed_integral=0.03 contact_wall_slip_speed_squared_integral=0.003 "
            "contact_wall_slip_dissipation=0.00015 contact_geometric_kinematics_available=true "
            "contact_geometric_previous_accepted_step=1 contact_geometric_previous_accepted_time=0.35 "
            "contact_geometric_previous_stage_time=0.3333333333333333 "
            "contact_geometric_previous_stage_state_revision=201 "
            "contact_geometric_previous_snapshot_revision=101 "
            "contact_geometric_stage_time_interval=0.06666666666666671 "
            "contact_projected_centroid_speed=0.7499999999999993 contact_geometric_mean_fluid_speed=-0.01 "
            "contact_fluid_minus_geometric_speed=-0.7599999999999993 "
            "contact_mean_dynamic_angle_radians=1.0971975511965977 "
            "contact_mean_dynamic_cosine=0.4560918999490332 contact_mean_speed=-0.01 "
            "contact_mean_constitutive_residual=-0.023073567003567688 "
            "contact_mean_absolute_constitutive_residual=0.023073567003567688 contact_mean_wall_slip_speed=0.1 "
            "contact_mean_position_0=0.25 contact_mean_wall_normal_0=0 contact_mean_footprint_direction_0=1 "
            "contact_mean_contact_line_tangent_0=0 contact_mean_wall_tangential_velocity_0=0.1 "
            "contact_geometric_previous_mean_position_0=0.2 contact_geometric_projection_direction_0=1 "
            "contact_mean_position_1=0.3 contact_mean_wall_normal_1=-1 contact_mean_footprint_direction_1=0 "
            "contact_mean_contact_line_tangent_1=0 contact_mean_wall_tangential_velocity_1=0 "
            "contact_geometric_previous_mean_position_1=0.3 contact_geometric_projection_direction_1=0 "
            "contact_mean_position_2=0 contact_mean_wall_normal_2=0 contact_mean_footprint_direction_2=0 "
            "contact_mean_contact_line_tangent_2=1 contact_mean_wall_tangential_velocity_2=0 "
            "contact_geometric_previous_mean_position_2=0 contact_geometric_projection_direction_2=0",
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_contact_stage_wall_history accepted_step=2 interface_marker=41 "
            "contact_wall_marker=7 contact_law=PrescribedAngle "
            "contact_equilibrium_angle_radians=2.0943951023931953 contact_mobility=0 contact_slip_length=0.1 "
            "contact_dynamic_viscosity=0.02 contact_qpoints=0 contact_advancing_qpoints=0 "
            "contact_receding_qpoints=0 contact_stationary_qpoints=0 contact_measure=0 contact_motion=Absent "
            "contact_line_friction_dissipation=0 contact_speed_squared_integral=0 contact_wetted_wall_qpoints=0 "
            "contact_wetted_wall_measure=0 contact_wall_slip_speed_integral=0 "
            "contact_wall_slip_speed_squared_integral=0 contact_wall_slip_dissipation=0 "
            "contact_geometric_kinematics_available=false contact_mean_dynamic_angle_radians=none "
            "contact_mean_dynamic_cosine=none contact_mean_speed=none contact_mean_constitutive_residual=none "
            "contact_mean_absolute_constitutive_residual=none contact_mean_wall_slip_speed=none "
            "contact_mean_position_0=0 contact_mean_wall_normal_0=0 contact_mean_footprint_direction_0=0 "
            "contact_mean_contact_line_tangent_0=0 contact_mean_wall_tangential_velocity_0=0 "
            "contact_mean_position_1=0 contact_mean_wall_normal_1=0 contact_mean_footprint_direction_1=0 "
            "contact_mean_contact_line_tangent_1=0 contact_mean_wall_tangential_velocity_1=0 "
            "contact_mean_position_2=0 contact_mean_wall_normal_2=0 contact_mean_footprint_direction_2=0 "
            "contact_mean_contact_line_tangent_2=0 contact_mean_wall_tangential_velocity_2=0",
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_discrete_functional_history accepted_step=2 accepted_time=0.4 dt=0.05 "
            "pre_maintenance_endpoint_state_revision=14 state_revision=15 extension_map_revision_available=true "
            "extension_map_revision=103 interface_marker=43 level_set_field=0 velocity_field=65535 "
            "capillary_balance_method=unselected capillary_balance_qualification=unselected "
            "geometry_source_id='field:0' geometry_domain_id='golden_plain' geometry_isovalue=0 "
            "source_layout_revision=3 source_value_revision=10 mesh_geometry_revision=4 mesh_topology_revision=5 "
            "ownership_revision=6 numbering_revision=7 quadrature_policy_key=8 snapshot_revision=112 "
            "cut_topology_revision=113 geometry_pruning_occurred=false liquid_side=Positive surface_tension=1 "
            "volume_multiplier=0 liquid_volume=0.6 liquid_gas_area=0.81 wetted_wall_area=0 contact_measure=0 "
            "liquid_gas_surface_energy=0.81 young_wall_energy=0 volume_constraint_potential=0 "
            "total_potential=0.81 wall_count=0 owner='FunctionalRecordsGolden.Plain'",
    };
}

} // namespace

// Byte golden of map entry R2.11 (declared functional), whole lines as
// printed (F0.4).  The owner interface (negative active side) prints its
// line, one Young-wall child line per wall and one contact-stage child line
// per contact wall, both laws; the plain interface (positive active side,
// nothing optional, no velocity field) prints its line alone.  A refused
// declaration prints nothing.  The console line after the records keeps the
// precision set before them.
TEST(FunctionalRecords, DeclarationRecordKeepsItsBytes)
{
    GoldenFunctionalSystem golden;
    const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        functionalRecords(golden.system).declareFunctional(golden.ownerDeclaration());
        functionalRecords(golden.system).declareFunctional(golden.plainDeclaration());
        EXPECT_THROW(functionalRecords(golden.system).declareFunctional(golden.plainDeclaration()),
                     svmp::FE::InvalidArgumentException);
    });
    if (!svmp::FE::rank_log::oopShouldLog()) {
        EXPECT_EQ(lines, declarationGoldenLines());
        return;
    }
    auto expected = declarationGoldenLines();
    expected.emplace_back(kConsoleLineAfterPrecisionChange);
    EXPECT_EQ(lines, expected);
}

// Byte golden of map entry R2.6 (accepted functional history), whole lines
// as printed (F0.4).  Each accepted step prints one line per interface in
// marker order, each with its wall and contact-stage child lines.
// - Step 1: a generalized-alpha contact stage (its four coordinates); the
//   Ren-E wall is stationary, the prescribed-angle wall advances without a
//   wetted wall (no wall-slip mean); no backward-Euler work, no extension
//   map, no previous stage (geometric kinematics unavailable).
// - Step 2: an endpoint contact stage (contact_stage_generalized_alpha=none),
//   the backward-Euler work, an extension map, and kinematics on the Ren-E
//   wall only; the prescribed-angle wall has no contact (means none).
// - The plain interface (positive active side) has no child lines.
// - Replaying step 2 with the same state prints nothing; a conflicting
//   replay is refused and prints nothing.
TEST(FunctionalRecords, HistoryRecordKeepsItsBytes)
{
    GoldenFunctionalSystem golden;
    functionalRecords(golden.system).declareFunctional(golden.ownerDeclaration());
    functionalRecords(golden.system).declareFunctional(golden.plainDeclaration());
    ASSERT_NO_THROW(golden.system.setup({}));
    const auto first = goldenStates(golden, false, nullptr);
    std::vector<fs::AcceptedFreeSurfaceDiscreteFunctionalState> second;
    const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        ASSERT_NO_THROW(functionalRecords(golden.system).recordAcceptedFunctionals(1u, 0.35, 0.05, 13u, 13u, first));
        const auto history = functionalRecords(golden.system).acceptedFunctionalHistory();
        ASSERT_EQ(history.size(), 2u);
        second = goldenStates(golden, true, &history.front());
        ASSERT_NO_THROW(
            functionalRecords(golden.system).recordAcceptedFunctionals(2u, 0.4, 0.05, 14u, 15u, second, 103u));
        ASSERT_NO_THROW(
            functionalRecords(golden.system).recordAcceptedFunctionals(2u, 0.4, 0.05, 14u, 15u, second, 103u));
        EXPECT_THROW(functionalRecords(golden.system).recordAcceptedFunctionals(2u, 0.4, 0.05, 14u, 16u, second, 103u),
                     svmp::FE::InvalidArgumentException);
    });
    ASSERT_EQ(functionalRecords(golden.system).acceptedFunctionalHistory().size(), 4u);
    ASSERT_EQ(second.size(), 2u);
    ASSERT_EQ(second.front().contact_line_kinematics.size(), 1u);
    auto expected = historyStepOneGoldenLines();
    for (auto& line : historyStepTwoGoldenLines()) {
        expected.push_back(std::move(line));
    }
    if (svmp::FE::rank_log::oopShouldLog()) {
        expected.emplace_back(kConsoleLineAfterPrecisionChange);
    }
    EXPECT_EQ(lines, expected);
}

// A non-finite identity operand, pinned before any change to the record's
// value comparison (F0.4; PRINCIPLE_MAP G10 notes).  The comparison of a
// recorded value with its identity accepts a finite value against an
// expected value that overflowed: here the volume-constraint potential
// DBL_MAX against volume_multiplier * liquid_volume = 2 * DBL_MAX = inf.  The
// record is accepted and its line prints the finite recorded values.
TEST(FunctionalRecords, HistoryRecordAcceptsAnOverflowedIdentityOperand)
{
    GoldenFunctionalSystem golden;
    auto declaration = golden.plainDeclaration();
    declaration.parameters.volume_multiplier = 2.0;
    functionalRecords(golden.system).declareFunctional(declaration);
    ASSERT_NO_THROW(golden.system.setup({}));
    constexpr Real largest = std::numeric_limits<Real>::max();
    auto state = plainState(111u, 0.8);
    state.volume_multiplier = 2.0;
    state.owned_liquid_volume = largest;
    state.volume_constraint_potential = largest;
    state.total_potential = state.liquid_gas_surface_energy + state.young_wall_energy + largest;
    ASSERT_TRUE(std::isinf(state.volume_multiplier * state.owned_liquid_volume));
    const std::vector<fs::AcceptedFreeSurfaceDiscreteFunctionalState> states{{
        .interface_marker = kPlainMarker,
        .geometry_revision = golden.revision(kPlainMarker, 9u, 111u),
        .cut_topology_revision = 112u,
        .state = state,
    }};
    const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        ASSERT_NO_THROW(functionalRecords(golden.system).recordAcceptedFunctionals(1u, 0.35, 0.05, 13u, 13u, states));
    });
    ASSERT_EQ(functionalRecords(golden.system).acceptedFunctionalHistory().size(), 1u);
    std::vector<std::string> expected{
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_discrete_functional_history accepted_step=1 accepted_time=0.35 dt=0.05 "
            "pre_maintenance_endpoint_state_revision=13 state_revision=13 extension_map_revision_available=false "
            "extension_map_revision=0 interface_marker=43 level_set_field=0 velocity_field=65535 "
            "capillary_balance_method=unselected capillary_balance_qualification=unselected "
            "geometry_source_id='field:0' geometry_domain_id='golden_plain' geometry_isovalue=0 "
            "source_layout_revision=3 source_value_revision=9 mesh_geometry_revision=4 mesh_topology_revision=5 "
            "ownership_revision=6 numbering_revision=7 quadrature_policy_key=8 snapshot_revision=111 "
            "cut_topology_revision=112 geometry_pruning_occurred=false liquid_side=Positive surface_tension=1 "
            "volume_multiplier=2 liquid_volume=1.7976931348623157e+308 liquid_gas_area=0.8 wetted_wall_area=0 "
            "contact_measure=0 liquid_gas_surface_energy=0.8 young_wall_energy=0 "
            "volume_constraint_potential=1.7976931348623157e+308 total_potential=1.7976931348623157e+308 "
            "wall_count=0 owner='FunctionalRecordsGolden.Plain'",
    };
    if (svmp::FE::rank_log::oopShouldLog()) {
        expected.emplace_back(kConsoleLineAfterPrecisionChange);
    }
    EXPECT_EQ(lines, expected);
}

// The record's check of a contact stage against the accepted step it is
// recorded for (accepted time 0.35, dt = 0.05), pinned on the stage's time
// level before the stage holds that level (F1.7).  Each failing part raises
// its own text, in the record's order: an incomplete stage, a stale endpoint
// revision, a stage time other than end - (1 - theta) dt within 512 machine
// epsilons of scale, a non-endpoint stage without integrator parameters,
// parameters outside the integrator's family, and a stage fraction or a step
// that disagrees with them.  The endpoint level of the attempt and the level
// of a state no attempt produced are accepted, and so is a replay whose level
// differs only in its attempt.
TEST(FunctionalRecords, ContactStageRecordCheckRaisesEachTextInOrder)
{
    namespace ts = svmp::FE::timestepping;
    using Level = svmp::FE::systems::OperatorStageMeasurementMetadata;
    constexpr Real accepted_time = 0.35;
    constexpr Real dt = 0.05;
    const ts::test::IssuedAttempt attempt{.step = 1u, .attempt = 0u, .start = 0.30, .end = accepted_time, .dt = dt};
    const auto rho_half = ts::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
    const auto parameter_level = ts::test::issuedParameterLevel(
        rho_half, attempt, accepted_time - (1.0 - rho_half.alpha_f) * dt, accepted_time - (1.0 - rho_half.alpha_m) * dt);
    const auto endpoint_level = ts::test::issuedEndpointLevel(ts::SchemeKind::BackwardEuler, attempt);
    // The owner interface's contact stage at @p level.
    const auto with_level = [](fs::AcceptedFreeSurfaceDiscreteFunctionalState& owner, const Level& level) {
        auto& stage = *owner.contact_stage;
        stage.stage_time = level.state_time;
        stage.stage_alpha_f = level.stage_fraction;
        stage.first_order_generalized_alpha.reset();
        if (!level.integrator_parameters.empty()) {
            const auto& p = level.integrator_parameters;
            stage.first_order_generalized_alpha = fs::FreeSurfaceFirstOrderGeneralizedAlphaProvenance{
                .alpha_m = p.at(0).second, .alpha_f = p.at(1).second, .gamma = p.at(2).second, .dt = p.at(3).second};
        }
    };
    // The text the record raises for the golden states with the owner's stage
    // at @p level, then edited by @p edit_stage, on a fresh system; "accepted"
    // when it records them.
    const auto outcome = [&](const Level& level, const auto& edit_stage) -> std::string {
        GoldenFunctionalSystem golden;
        functionalRecords(golden.system).declareFunctional(golden.ownerDeclaration());
        functionalRecords(golden.system).declareFunctional(golden.plainDeclaration());
        EXPECT_NO_THROW(golden.system.setup({}));
        auto states = goldenStates(golden, false, nullptr);
        with_level(states.front(), level);
        edit_stage(*states.front().contact_stage);
        try {
            functionalRecords(golden.system).recordAcceptedFunctionals(1u, accepted_time, dt, 13u, 13u, states);
        } catch (const svmp::FE::InvalidArgumentException& e) {
            return e.message();
        }
        return "accepted";
    };
    const auto keep = [](fs::FreeSurfaceAcceptedContactStageState&) {};
    const auto at = [&](Level level, const auto& edit_level) {
        edit_level(level);
        return outcome(level, keep);
    };
    const std::string prefix = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: ";
    const std::string incomplete = prefix + "contact-stage provenance is incomplete";
    const std::string stale_endpoint =
        prefix + "contact-stage endpoint revision does not match the pre-maintenance endpoint revision";
    const std::string stage_time = prefix + "contact-stage time is inconsistent";
    const std::string no_parameters =
        prefix + "a non-endpoint contact stage requires authentic first-order generalized-alpha provenance";
    const std::string family =
        prefix + "contact-stage first-order generalized-alpha provenance is outside the supported rho-infinity family";
    const std::string stage_fraction = prefix + "contact-stage generalized-alpha alpha_f is inconsistent";
    const std::string step = prefix + "contact-stage generalized-alpha dt is inconsistent";
    const Real nan = std::numeric_limits<Real>::quiet_NaN();

    EXPECT_EQ(outcome(parameter_level, keep), "accepted");
    EXPECT_EQ(outcome(endpoint_level, keep), "accepted");
    EXPECT_EQ(outcome(ts::endpointTimeLevel(accepted_time), keep), "accepted");

    // An incomplete stage: theta outside (0, 1], a non-finite stage time, a
    // zero revision.
    for (const Real theta : {Real{0.0}, Real{1.5}, nan}) {
        SCOPED_TRACE(theta);
        EXPECT_EQ(at(parameter_level, [&](Level& l) { l.stage_fraction = theta; }), incomplete);
    }
    EXPECT_EQ(at(parameter_level, [&](Level& l) { l.state_time = nan; }), incomplete);
    EXPECT_EQ(outcome(parameter_level, [](auto& s) { s.stage_state_revision = 0u; }), incomplete);
    EXPECT_EQ(outcome(parameter_level, [](auto& s) { s.previous_state_revision = 0u; }), incomplete);
    // A stale endpoint revision.
    EXPECT_EQ(outcome(parameter_level, [](auto& s) { s.endpoint_state_revision = 99u; }), stale_endpoint);
    // The stage time: 300 machine epsilons of scale are inside the factor 512,
    // 600 are not.
    EXPECT_EQ(at(parameter_level, [](Level& l) { l.state_time = ts::test::movedByEpsilons(l.state_time, 300.0); }),
              "accepted");
    EXPECT_EQ(at(parameter_level, [](Level& l) { l.state_time = ts::test::movedByEpsilons(l.state_time, 600.0); }),
              stage_time);
    EXPECT_EQ(at(endpoint_level, [](Level& l) { l.state_time += 1.0e-3; }), stage_time);
    // A non-endpoint stage without parameters.
    EXPECT_EQ(at(parameter_level, [](Level& l) { l.integrator_parameters.clear(); }), no_parameters);
    // Parameters outside the family, a stage fraction other than the alpha_f
    // entry (with the stage time of that fraction), a dt entry other than the
    // recorded step.
    EXPECT_EQ(at(parameter_level, [](Level& l) { l.integrator_parameters.at(0).second += 0.01; }), family);
    EXPECT_EQ(at(parameter_level,
                 [&](Level& l) {
                     l.stage_fraction += 6.0e-13;
                     l.state_time = accepted_time - (1.0 - l.stage_fraction) * dt;
                 }),
              stage_fraction);
    EXPECT_EQ(at(parameter_level, [](Level& l) { l.integrator_parameters.at(3).second += 1.0e-10; }), step);
    // The order: each part is reported before the ones after it.
    EXPECT_EQ(outcome(parameter_level,
                      [](auto& s) {
                          s.stage_state_revision = 0u;
                          s.endpoint_state_revision = 99u;
                      }),
              incomplete);
    EXPECT_EQ(at(parameter_level,
                 [](Level& l) {
                     l.stage_fraction = 0.0;
                     l.integrator_parameters.clear();
                 }),
              incomplete);
    {
        auto stale_and_late = parameter_level;
        stale_and_late.state_time += 1.0e-3;
        EXPECT_EQ(outcome(stale_and_late, [](auto& s) { s.endpoint_state_revision = 99u; }), stale_endpoint);
    }
    EXPECT_EQ(at(parameter_level,
                 [](Level& l) {
                     l.state_time += 1.0e-3;
                     l.integrator_parameters.clear();
                 }),
              stage_time);
    EXPECT_EQ(at(parameter_level,
                 [](Level& l) {
                     l.state_time += 1.0e-3;
                     l.integrator_parameters.at(0).second += 0.01;
                 }),
              stage_time);
    EXPECT_EQ(at(parameter_level,
                 [](Level& l) {
                     l.integrator_parameters.at(0).second += 0.01;
                     l.integrator_parameters.at(3).second += 1.0e-10;
                 }),
              family);
    EXPECT_EQ(at(parameter_level,
                 [&](Level& l) {
                     l.stage_fraction += 6.0e-13;
                     l.state_time = accepted_time - (1.0 - l.stage_fraction) * dt;
                     l.integrator_parameters.at(3).second += 1.0e-10;
                 }),
              stage_fraction);

    // A replay compares the stage time, stage fraction and parameters of the
    // recorded level, not its attempt.
    GoldenFunctionalSystem golden;
    functionalRecords(golden.system).declareFunctional(golden.ownerDeclaration());
    functionalRecords(golden.system).declareFunctional(golden.plainDeclaration());
    ASSERT_NO_THROW(golden.system.setup({}));
    auto states = goldenStates(golden, false, nullptr);
    with_level(states.front(), parameter_level);
    ASSERT_NO_THROW(functionalRecords(golden.system).recordAcceptedFunctionals(1u, accepted_time, dt, 13u, 13u, states));
    auto retried = parameter_level;
    retried.prospective_attempt = 3u;
    with_level(states.front(), retried);
    EXPECT_NO_THROW(functionalRecords(golden.system).recordAcceptedFunctionals(1u, accepted_time, dt, 13u, 13u, states));
    EXPECT_EQ(functionalRecords(golden.system).acceptedFunctionalHistory().size(), 2u);
    auto other_step = parameter_level;
    other_step.integrator_parameters.at(3).second = std::nextafter(dt, Real{1.0});
    with_level(states.front(), other_step);
    EXPECT_THROW(functionalRecords(golden.system).recordAcceptedFunctionals(1u, accepted_time, dt, 13u, 13u, states),
                 svmp::FE::InvalidArgumentException);
    EXPECT_EQ(functionalRecords(golden.system).acceptedFunctionalHistory().size(), 2u);
}

// The functional records are printed by every rank (map scope "every"): at
// any rank count each rank prints the bytes of the serial goldens, and the
// console line follows only on the rank that prints the console.  A rank
// whose lines differ fails the test on every rank, so rank 0 reports it.
// Registered at 2 ranks in Physics_Tests_MPI_2.
TEST(FunctionalRecordsMPI, EveryRankPrintsTheDeclarationAndHistoryRecords)
{
    if (svmp::FE::rank_log::oopTraceEnabled()) {
        GTEST_SKIP() << "SVMP_OOP_SOLVER_TRACE makes every rank print the root's records.";
    }
    GoldenFunctionalSystem golden;
    const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        functionalRecords(golden.system).declareFunctional(golden.ownerDeclaration());
        functionalRecords(golden.system).declareFunctional(golden.plainDeclaration());
        ASSERT_NO_THROW(golden.system.setup({}));
        ASSERT_NO_THROW(functionalRecords(golden.system)
                            .recordAcceptedFunctionals(1u, 0.35, 0.05, 13u, 13u, goldenStates(golden, false, nullptr)));
    });
    auto expected = declarationGoldenLines();
    for (auto& line : historyStepOneGoldenLines()) {
        expected.push_back(std::move(line));
    }
    if (svmp::FE::rank_log::oopShouldLog()) {
        expected.emplace_back(kConsoleLineAfterPrecisionChange);
    }
    EXPECT_EQ(lines, expected);
#if FE_HAS_MPI
    const svmp::FE::systems::CollectiveCommunicator world(MPI_COMM_WORLD);
#else
    const svmp::FE::systems::CollectiveCommunicator world;
#endif
    EXPECT_FALSE(svmp::FE::systems::collectiveAnyTrue(lines != expected, world))
        << "a rank printed lines other than its golden";
}
