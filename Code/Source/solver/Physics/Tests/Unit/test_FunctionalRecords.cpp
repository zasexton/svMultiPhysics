/* Copyright (c) Stanford University, The Regents of the
 * University of California, and others.
 *
 * All Rights Reserved.
 *
 * See License file.
 */

// Free-surface record tests that were FE system tests before the records
// moved to the Navier-Stokes free-surface physics.

#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"

#include <gtest/gtest.h>

#include "Physics/Tests/Support/FunctionalGroupRecordBuilder.h"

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

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

using svmp::Physics::test::acceptedGroupHistory;
using svmp::Physics::test::declareFunctionalGroup;
using svmp::Physics::test::groupDeclarations;
using svmp::Physics::test::recordFunctionalGroups;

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

    svmp::Physics::test::FunctionalGroupDeclarationBuilder declaration(91, phi, "static_body_force_contract", "FESystemTest.StaticBodyForceContract");
    declaration.velocityField(velocity)
        .side(svmp::FE::geometry::CutIntegrationSide::Negative)
        .coefficient("surface_tension", Real{1.0})
        .enable("static_conservative_body_force_complete");

    EXPECT_THROW(
        declareFunctionalGroup(sys, declaration.build()),
        svmp::FE::InvalidArgumentException);
    EXPECT_TRUE(groupDeclarations(sys).empty());

    declaration.enable("active_volume_energy")
        .coefficient("density", Real{1.0})
        .coefficient("gravitational_acceleration", svmp::FE::params::Vector3{{0.0, 0.0, 0.0}})
        .coefficient("gravitational_reference_point", svmp::FE::params::Vector3{{0.0, 0.0, 0.0}});
    EXPECT_NO_THROW(declareFunctionalGroup(sys, declaration.build()));
    ASSERT_EQ(groupDeclarations(sys).size(), 1u);
    EXPECT_NE(groupDeclarations(sys).front().switches &
                  svmp::Physics::formulations::navier_stokes::post::static_conservative_body_force_switch,
              0u);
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
    ASSERT_NO_THROW(declareFunctionalGroup(system,
        svmp::Physics::test::FunctionalGroupDeclarationBuilder(91, phi, "rounding_bound", "FreeSurfaceFunctionalRounding.Record")
            .velocityField(velocity)
            .side(CutIntegrationSide::Negative)
            .coefficient("surface_tension", Real{1.0})
            .enable("active_volume_energy")
            .coefficient("density", Real{1.0})
            .coefficient("gravitational_acceleration", svmp::FE::params::Vector3{{0.0, 0.0, 0.0}})
            .coefficient("gravitational_reference_point", svmp::FE::params::Vector3{{0.0, 0.0, 0.0}})
            .build()));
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
        const Real liquid_gas_surface_energy = Real{1.0} * liquid_gas_area;
        const Real young_wall_energy = 0.0;
        const Real volume_constraint_potential = Real{0.0} * rulewise_volume;
        return std::vector<svmp::FE::level_set::FunctionalGroupRecord>{
            svmp::Physics::test::FunctionalGroupRecordBuilder(groupDeclarations(system).front(), revision,
                                                              /*cut_topology_revision=*/102u)
                .set("liquid_volume", rulewise_volume)
                .set("liquid_gas_area", liquid_gas_area)
                .set("liquid_gas_surface_energy", liquid_gas_surface_energy)
                .set("volume_constraint_potential", volume_constraint_potential)
                .set("total_potential", liquid_gas_surface_energy + young_wall_energy + volume_constraint_potential)
                .group("active_volume_energy")
                .set("active_volume_qpoints", point_count)
                .set("active_volume_liquid_measure", energy_volume)
                .build()};
    };

    EXPECT_NO_THROW(recordFunctionalGroups(system,
        1u, 0.1, 0.1, 13u, 13u, make_states(pointwise_volume)));
    ASSERT_EQ(acceptedGroupHistory(system).size(), 1u);
    EXPECT_EQ(std::get<Real>(acceptedGroupHistory(system).front().values
                                 [svmp::Physics::formulations::navier_stokes::post::FreeSurfaceFunctionalChannel::
                                      active_volume_liquid_measure]),
              pointwise_volume);

    for (const Real relative : {Real{1.0e-10}, Real{-1.0e-10}}) {
        try {
            recordFunctionalGroups(system,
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
    EXPECT_EQ(acceptedGroupHistory(system).size(), 1u);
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

    [[nodiscard]] svmp::FE::level_set::FunctionalGroupDeclaration ownerDeclaration() const
    {
        return svmp::Physics::test::FunctionalGroupDeclarationBuilder(kOwnerMarker, phi, "golden_owner", "FunctionalRecordsGolden.Owner")
            .velocityField(velocity)
            .side(CutIntegrationSide::Negative)
            .coefficient("surface_tension", kOwnerTension)
            .coefficient("volume_multiplier", kOwnerMultiplier)
            .wall(3, kAngleA)
            .wall(7, kAngleB)
            .contactWall(3, kAngleA, fs::FreeSurfaceContactLaw::DynamicRenE, 0.5, 0.2, 0.01)
            .contactWall(7, kAngleB, fs::FreeSurfaceContactLaw::PrescribedAngle, std::nullopt, 0.1, 0.02)
            .enable("active_volume_energy")
            .coefficient("density", Real{2.0})
            .coefficient("gravitational_acceleration", svmp::FE::params::Vector3{{0.0, -9.81, 0.0}})
            .coefficient("gravitational_reference_point", svmp::FE::params::Vector3{{0.0, 0.25, 0.0}})
            .enable("static_conservative_body_force_complete")
            .enable("active_volume_dissipation")
            .coefficient("dynamic_viscosity", Real{0.5})
            .enable("external_pressure_power")
            .coefficient("external_pressure", Real{2.5})
            .enable("endpoint_functional_power")
            .select(fs::FreeSurfaceCapillaryBalanceMethod::DiscreteEnergyVolumeStationarity,
                    fs::FreeSurfaceCapillaryBalanceQualification::PrerequisiteOnly)
            .build();
    }

    [[nodiscard]] svmp::FE::level_set::FunctionalGroupDeclaration plainDeclaration() const
    {
        return svmp::Physics::test::FunctionalGroupDeclarationBuilder(kPlainMarker, phi, "golden_plain", "FunctionalRecordsGolden.Plain")
            .side(CutIntegrationSide::Positive)
            .coefficient("surface_tension", Real{1.0})
            .build();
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

/// The functional values of the owner interface on @p record, with its walls
/// 3 and 7; the per-wall and total identities hold with the operands in the
/// recorder's order.
void ownerValues(svmp::Physics::test::FunctionalGroupRecordBuilder& record, Real liquid_gas_area)
{
    const std::array<Real, 2> wetted_wall_area{0.3, 0.2};
    const std::array<Real, 2> contact_measure{0.1, 0.05};
    const std::array<Real, 2> young_wall_energy{-kOwnerTension * std::cos(kAngleA) * 0.3,
                                                -kOwnerTension * std::cos(kAngleB) * 0.2};
    record.boundary(3)
        .set("wall_wetted_area", wetted_wall_area[0])
        .set("wall_contact_measure", contact_measure[0])
        .set("wall_young_energy", young_wall_energy[0]);
    record.boundary(7)
        .set("wall_wetted_area", wetted_wall_area[1])
        .set("wall_contact_measure", contact_measure[1])
        .set("wall_young_energy", young_wall_energy[1]);
    const Real liquid_volume = 0.25;
    const Real liquid_gas_surface_energy = kOwnerTension * liquid_gas_area;
    const Real young_total = young_wall_energy[0] + young_wall_energy[1];
    const Real volume_constraint_potential = kOwnerMultiplier * liquid_volume;
    record.set("liquid_volume", liquid_volume)
        .set("liquid_gas_area", liquid_gas_area)
        .set("wetted_wall_area", wetted_wall_area[0] + wetted_wall_area[1])
        .set("contact_measure", contact_measure[0] + contact_measure[1])
        .set("liquid_gas_surface_energy", liquid_gas_surface_energy)
        .set("young_wall_energy", young_total)
        .set("volume_constraint_potential", volume_constraint_potential)
        .set("total_potential", liquid_gas_surface_energy + young_total + volume_constraint_potential);
}

/// The functional values of the plain interface on @p record.
void plainValues(svmp::Physics::test::FunctionalGroupRecordBuilder& record, Real liquid_gas_area)
{
    record.set("liquid_volume", Real{0.6})
        .set("liquid_gas_area", liquid_gas_area)
        .set("liquid_gas_surface_energy", 1.0 * liquid_gas_area)
        .set("total_potential", 1.0 * liquid_gas_area);
}

/// The two contact walls of the owner interface at one stage, finalised as
/// a stage block of @p owner with @p provenance.  Wall 3 (Ren-E; mobility
/// 0.5, slip length 0.2, viscosity 0.01) is wetted and stationary at the
/// first stage and recedes at the second; wall 7 (prescribed angle) advances
/// at the first stage and has no contact at the second, so its means are
/// absent.
svmp::FE::level_set::AcceptedInterfaceStage contactStage(const svmp::FE::level_set::FunctionalGroupDeclaration& owner,
                                                         svmp::FE::systems::AcceptedStageProvenance provenance,
                                                         bool second_stage)
{
    svmp::Physics::test::InterfaceStageBuilder stage(std::move(provenance));
    const Real mobility = 0.5;
    const Real slip_length = 0.2;
    const Real dynamic_viscosity = 0.01;
    const Real contact_measure = 0.1;
    const Real ren_e_angle = second_stage ? kAngleA + 0.05 : kAngleA;
    const Real dynamic_cosine_integral = std::cos(ren_e_angle) * 0.1;
    const Real contact_speed_integral = second_stage ? -0.001 : 0.0;
    const Real contact_speed_squared_integral = second_stage ? 0.00001 : 0.0;
    const Real wall_slip_speed_squared_integral = second_stage ? 0.003 : 0.012;
    const Real constitutive_residual_integral =
        contact_speed_integral / mobility -
        kOwnerTension * (std::cos(kAngleA) * contact_measure - dynamic_cosine_integral);
    auto& ren_e = stage.boundary(3);
    ren_e.set("contact_qpoints", 1u)
        .set("contact_measure", contact_measure)
        .set("contact_wetted_wall_qpoints", 1u)
        .set("contact_wetted_wall_measure", 0.3)
        .set("contact_wall_normal_integral", std::array<Real, 3>{{0.0, -0.1, 0.0}})
        .set("contact_footprint_direction_integral", std::array<Real, 3>{{0.1, 0.0, 0.0}})
        .set("contact_line_tangent_integral", std::array<Real, 3>{{0.0, 0.0, 0.1}})
        .set("contact_dynamic_angle_integral", ren_e_angle * 0.1)
        .set("contact_dynamic_cosine_integral", dynamic_cosine_integral)
        .set("contact_speed_integral", contact_speed_integral)
        .set("contact_speed_squared_integral", contact_speed_squared_integral)
        .set("contact_wall_slip_speed_squared_integral", wall_slip_speed_squared_integral);
    if (second_stage) {
        ren_e.set("contact_receding_qpoints", 1u)
            .set("contact_wall_slip_speed_integral", 0.03)
            .set("contact_wall_tangential_velocity_integral", std::array<Real, 3>{{0.03, 0.0, 0.0}})
            .set("contact_position_integral", std::array<Real, 3>{{0.025, 0.03, 0.0}});
    } else {
        ren_e.set("contact_stationary_qpoints", 1u)
            .set("contact_wall_slip_speed_integral", 0.06)
            .set("contact_wall_tangential_velocity_integral", std::array<Real, 3>{{0.06, 0.0, 0.0}})
            .set("contact_position_integral", std::array<Real, 3>{{0.02, 0.03, 0.0}});
    }
    ren_e.set("contact_constitutive_residual_integral", constitutive_residual_integral)
        .set("contact_absolute_constitutive_residual_integral", std::abs(constitutive_residual_integral))
        .set("contact_line_friction_dissipation", contact_speed_squared_integral / mobility)
        .set("contact_wall_slip_dissipation", dynamic_viscosity / slip_length * wall_slip_speed_squared_integral);

    auto& prescribed = stage.boundary(7);
    if (!second_stage) {
        const Real prescribed_cosine_integral = std::cos(kAngleB - 0.1) * 0.05;
        const Real prescribed_residual_integral =
            -kOwnerTension * (std::cos(kAngleB) * 0.05 - prescribed_cosine_integral);
        prescribed.set("contact_qpoints", 1u)
            .set("contact_advancing_qpoints", 1u)
            .set("contact_measure", 0.05)
            .set("contact_dynamic_angle_integral", (kAngleB - 0.1) * 0.05)
            .set("contact_dynamic_cosine_integral", prescribed_cosine_integral)
            .set("contact_speed_integral", 0.002)
            .set("contact_speed_squared_integral", 0.00008)
            .set("contact_constitutive_residual_integral", prescribed_residual_integral)
            .set("contact_absolute_constitutive_residual_integral", std::abs(prescribed_residual_integral))
            .set("contact_position_integral", std::array<Real, 3>{{0.04, 0.01, 0.0}})
            .set("contact_wall_normal_integral", std::array<Real, 3>{{0.0, -0.05, 0.0}})
            .set("contact_footprint_direction_integral", std::array<Real, 3>{{-0.05, 0.0, 0.0}})
            .set("contact_line_tangent_integral", std::array<Real, 3>{{0.0, 0.0, -0.05}});
    }
    auto block = stage.build();
    svmp::FE::level_set::finalizeInterfaceStage(block, owner);
    return block;
}

/// The accepted records of one step: the owner interface with every channel
/// it declares, and the plain interface.  The first step has a
/// generalized-alpha contact stage and no backward-Euler work; the second an
/// endpoint contact stage, the backward-Euler work and the contact-line
/// kinematics bound to the first step.
std::vector<svmp::FE::level_set::FunctionalGroupRecord> goldenStates(
    const GoldenFunctionalSystem& golden,
    bool second_step,
    const svmp::FE::level_set::FunctionalGroupRecord* previous_owner_record)
{
    const std::uint64_t snapshot = second_step ? 102u : 101u;
    const Real accepted_time = second_step ? 0.4 : 0.35;
    const Real dt = 0.05;
    const auto owner_revision = golden.revision(kOwnerMarker, second_step ? 10u : 9u, snapshot);
    svmp::Physics::test::FunctionalGroupRecordBuilder owner(golden.ownerDeclaration(), owner_revision,
                                                            /*cut_topology_revision=*/second_step ? 103u : 102u);
    owner.pruned(!second_step);
    ownerValues(owner, 0.4);
    const std::array<Real, 2> wetted_wall_area_power{0.01, -0.02};
    const std::array<Real, 2> young_wall_energy_power{-kOwnerTension * std::cos(kAngleA) * 0.01,
                                                      -kOwnerTension * std::cos(kAngleB) * -0.02};
    owner.boundary(3)
        .set("wall_wetted_area_power", wetted_wall_area_power[0])
        .set("wall_young_energy_power", young_wall_energy_power[0]);
    owner.boundary(7)
        .set("wall_wetted_area_power", wetted_wall_area_power[1])
        .set("wall_young_energy_power", young_wall_energy_power[1]);
    const Real liquid_volume_power = 0.02;
    const Real liquid_gas_area_power = 0.03;
    const Real liquid_gas_surface_energy_power = kOwnerTension * liquid_gas_area_power;
    const Real young_power = young_wall_energy_power[0] + young_wall_energy_power[1];
    const Real volume_constraint_power = kOwnerMultiplier * liquid_volume_power;
    owner.group("endpoint_functional_power")
        .set("endpoint_liquid_volume_power", liquid_volume_power)
        .set("endpoint_liquid_gas_area_power", liquid_gas_area_power)
        .set("endpoint_wetted_wall_area_power", wetted_wall_area_power[0] + wetted_wall_area_power[1])
        .set("endpoint_liquid_gas_surface_energy_power", liquid_gas_surface_energy_power)
        .set("endpoint_young_wall_energy_power", young_power)
        .set("endpoint_volume_constraint_power", volume_constraint_power)
        .set("endpoint_total_functional_power",
             liquid_gas_surface_energy_power + young_power + volume_constraint_power);
    owner.group("active_volume_energy")
        .set("active_volume_qpoints", 4u)
        .set("active_volume_liquid_measure", 0.25)
        .set("kinetic_energy", 0.5)
        .set("gravitational_energy", -1.2)
        .set("gravitational_potential_power", 0.3)
        .set("active_volume_total_energy", 0.5 + -1.2);
    owner.group("active_volume_dissipation")
        .set("active_volume_dissipation_qpoints", 4u)
        .set("active_volume_dissipation_liquid_measure", 0.25)
        .set("bulk_viscous_dissipation_rate", 0.04);
    owner.group("external_pressure_power")
        .set("exterior_pressure_surface_qpoints", 2u)
        .set("exterior_pressure_surface_area", 0.4)
        .set("exterior_pressure_outward_liquid_flux_rate", 0.1)
        .set("exterior_pressure_power", -2.5 * 0.1);
    svmp::FE::systems::AcceptedStageProvenance provenance{
        .previous_state_revision = second_step ? 13u : 12u,
        .endpoint_state_revision = second_step ? 14u : 13u,
        .stage_state_revision = second_step ? 202u : 201u,
        .geometry_revision = owner_revision,
    };
    if (second_step) {
        const Real kinetic_before = 0.3;
        const Real kinetic_after = 0.5;
        const Real time_discretization_loss = 0.05;
        const Real kinetic_change = kinetic_after - kinetic_before;
        const Real inertia_work = kinetic_change + time_discretization_loss;
        owner.group("endpoint_difference")
            .set("backward_euler_previous_velocity_revision", 501u)
            .set("backward_euler_endpoint_velocity_revision", 502u)
            .set("endpoint_difference_qpoints", 4u)
            .set("endpoint_difference_liquid_measure", 0.25)
            .set("backward_euler_kinetic_before_on_endpoint_domain", kinetic_before)
            .set("backward_euler_kinetic_after", kinetic_after)
            .set("backward_euler_kinetic_change_on_endpoint_domain", kinetic_change)
            .set("backward_euler_step_integrated_inertia_work", inertia_work)
            .set("backward_euler_time_discretization_loss", time_discretization_loss)
            .set("backward_euler_kinetic_identity_residual", inertia_work - kinetic_change - time_discretization_loss)
            .set("energy_law_kinetic_after_on_sample_domain", kinetic_after)
            .set("energy_law_energy_after", kinetic_after)
            .set("energy_law_energy_before", kinetic_before)
            .set("energy_law_remainder", time_discretization_loss)
            .set("energy_law_pairing_sum_square", Real{0.0625} + inertia_work)
            .set("energy_law_pairing_difference_square", Real{0.0625})
            .set("energy_law_identity_left", Real{0.0625} + inertia_work + kinetic_before)
            .set("energy_law_kinetic_transport_input", kinetic_before)
            .set("energy_law_sample_qpoints", 4u);
        // An endpoint stage: the stage is the accepted endpoint, the level the
        // backward-Euler integrator issues for the step.
        provenance.stage_level = svmp::FE::timestepping::test::issuedEndpointLevel(
            svmp::FE::timestepping::SchemeKind::BackwardEuler,
            {.step = 2u, .attempt = 0u, .start = accepted_time - dt, .end = accepted_time - (1.0 - 1.0) * dt, .dt = dt});
    } else {
        // A first-order generalized-alpha stage, rho_inf = 0.5.
        const auto alpha = svmp::FE::timestepping::utils::generalizedAlphaFirstOrderFromRhoInf(0.5);
        provenance.stage_level = svmp::FE::timestepping::test::issuedParameterLevel(
            alpha, {.step = 1u, .attempt = 0u, .start = accepted_time - dt, .end = accepted_time, .dt = dt},
            accepted_time - (1.0 - alpha.alpha_f) * dt, accepted_time - (1.0 - alpha.alpha_m) * dt);
    }
    const auto stage = contactStage(golden.ownerDeclaration(), std::move(provenance), second_step);
    owner.stage(stage);
    if (previous_owner_record != nullptr) {
        owner.secants(svmp::Physics::test::centroidSecants(*previous_owner_record, second_step ? 2u : 1u, stage));
    }
    svmp::Physics::test::FunctionalGroupRecordBuilder plain(
        golden.plainDeclaration(),
        golden.revision(kPlainMarker, second_step ? 10u : 9u, second_step ? 112u : 111u),
        /*cut_topology_revision=*/second_step ? 113u : 112u);
    plainValues(plain, second_step ? 0.81 : 0.8);
    return {owner.build(), plain.build()};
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
            "backward_euler_kinetic_identity_residual=-1.3877787807814457e-17 "
            "energy_law_kinetic_after_on_sample_domain=0.5 energy_law_energy_after=0.5 energy_law_energy_before=0.3 "
            "energy_law_remainder=0.05 energy_law_pairing_sum_square=0.3125 "
            "energy_law_pairing_difference_square=0.0625 energy_law_identity_left=0.6125 "
            "energy_law_kinetic_transport_input=0.3 energy_law_sample_qpoints=4 contact_stage_time=0.4 "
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
        declareFunctionalGroup(golden.system, golden.ownerDeclaration());
        declareFunctionalGroup(golden.system, golden.plainDeclaration());
        EXPECT_THROW(declareFunctionalGroup(golden.system, golden.plainDeclaration()),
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
    declareFunctionalGroup(golden.system, golden.ownerDeclaration());
    declareFunctionalGroup(golden.system, golden.plainDeclaration());
    ASSERT_NO_THROW(golden.system.setup({}));
    const auto first = goldenStates(golden, false, nullptr);
    std::vector<svmp::FE::level_set::FunctionalGroupRecord> second;
    const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        ASSERT_NO_THROW(recordFunctionalGroups(golden.system, 1u, 0.35, 0.05, 13u, 13u, first));
        const auto history = acceptedGroupHistory(golden.system);
        ASSERT_EQ(history.size(), 2u);
        second = goldenStates(golden, true, &history.front());
        ASSERT_NO_THROW(
            recordFunctionalGroups(golden.system, 2u, 0.4, 0.05, 14u, 15u, second, 103u));
        ASSERT_NO_THROW(
            recordFunctionalGroups(golden.system, 2u, 0.4, 0.05, 14u, 15u, second, 103u));
        EXPECT_THROW(recordFunctionalGroups(golden.system, 2u, 0.4, 0.05, 14u, 16u, second, 103u),
                     svmp::FE::InvalidArgumentException);
    });
    ASSERT_EQ(acceptedGroupHistory(golden.system).size(), 4u);
    ASSERT_EQ(second.size(), 2u);
    ASSERT_EQ(second.front().centroid_secants.size(), 1u);
    auto expected = historyStepOneGoldenLines();
    for (auto& line : historyStepTwoGoldenLines()) {
        expected.push_back(std::move(line));
    }
    if (svmp::FE::rank_log::oopShouldLog()) {
        expected.emplace_back(kConsoleLineAfterPrecisionChange);
    }
    EXPECT_EQ(lines, expected);
}

// The maintenance ledger reads a record through its schema's record source
// (NavierStokesPostProcessing.h): the record's named values, the source's three
// derive rows, the source row, then the sixteen interface readouts.  A derive
// row's name is never a name the record's values hold (deriveChannels would
// refuse it), and the sixteen values are those the producer copied from the
// recorder's states, in its operand order.  The third derive row, each
// record's surface plus wall energy, is the per-record term the energy
// participant sums over the preceding accepted group.  The second golden
// step's owner has every optional group.
TEST(FunctionalRecords, MaintenanceRecordSourceDerivesNameNoRecordedValue)
{
    namespace post = svmp::Physics::formulations::navier_stokes::post;
    namespace systems = svmp::FE::systems;
    GoldenFunctionalSystem golden;
    declareFunctionalGroup(golden.system, golden.ownerDeclaration());
    declareFunctionalGroup(golden.system, golden.plainDeclaration());
    ASSERT_NO_THROW(golden.system.setup({}));
    ASSERT_NO_THROW(recordFunctionalGroups(golden.system, 1u, 0.35, 0.05, 13u, 13u, goldenStates(golden, false, nullptr)));
    const auto second = goldenStates(golden, true, &acceptedGroupHistory(golden.system).front());
    ASSERT_NO_THROW(recordFunctionalGroups(golden.system, 2u, 0.4, 0.05, 14u, 15u, second, 103u));
    const auto history = svmp::FE::level_set::functionalGroupHistory(std::as_const(golden.system));
    ASSERT_EQ(history.history().size(), 4u);
    const auto& record = history.history()[2];
    const auto& declaration = history.declarations()[0];
    using Group = post::FreeSurfaceFunctionalChannel;
    using svmp::Physics::test::rowHolds;
    using svmp::Physics::test::rowValue;
    const auto& owner = second.front().values;
    ASSERT_TRUE(rowHolds(owner, Group::active_volume_qpoints) && rowHolds(owner, Group::endpoint_liquid_volume_power) &&
                rowHolds(owner, Group::active_volume_dissipation_qpoints) &&
                rowHolds(owner, Group::exterior_pressure_surface_qpoints) &&
                rowHolds(owner, Group::endpoint_difference_previous_velocity_revision));

    const auto& schema = *post::maintenanceLedgerSchema();
    auto named = svmp::FE::level_set::functionalGroupRecordValues(record, declaration, *declaration.catalogue);
    std::size_t derives = 0;
    for (const auto& channel : schema.record_source.channels) {
        if (channel.identity.rule == systems::ChannelIdentity::Rule::LinearCombination) {
            ++derives;
            EXPECT_EQ(named.find(channel.name), nullptr) << channel.name;
        }
    }
    EXPECT_EQ(derives, 3u);
    systems::deriveChannels(schema.record_source.channels, named);
    const auto surface_wall = named.real("surface_wall_energy");
    ASSERT_TRUE(surface_wall.has_value());
    EXPECT_EQ(std::bit_cast<std::uint64_t>(*surface_wall),
              std::bit_cast<std::uint64_t>(static_cast<double>(rowValue<Real>(owner, Group::liquid_gas_surface_energy)) +
                                           static_cast<double>(rowValue<Real>(owner, Group::young_wall_energy))));
    std::vector<std::vector<std::optional<Real>>> rows;
    rows.push_back(systems::rowFromValues<std::optional<Real>>(schema.record_source, named));
    std::vector<std::optional<Real>> values(post::MaintenanceLedgerInterfaceChannel::count);
    systems::readChannels(schema.interface_channels, schema.record_source, rows, values);

    using C = post::MaintenanceLedgerInterfaceChannel;
    const auto value = [&owner](std::size_t position) { return rowValue<Real>(owner, position); };
    const std::vector<std::optional<Real>> expected{
        value(Group::liquid_volume),
        value(Group::liquid_gas_area),
        value(Group::wetted_wall_area),
        value(Group::contact_measure),
        value(Group::liquid_gas_surface_energy),
        value(Group::young_wall_energy),
        value(Group::volume_constraint_potential),
        value(Group::total_potential),
        static_cast<double>(value(Group::kinetic_energy)),
        static_cast<double>(value(Group::gravitational_energy)),
        static_cast<double>(value(Group::gravitational_potential_power)),
        static_cast<double>(value(Group::endpoint_liquid_gas_surface_energy_power) +
                            value(Group::endpoint_young_wall_energy_power)),
        static_cast<double>(value(Group::endpoint_volume_constraint_power)),
        static_cast<double>(value(Group::bulk_viscous_dissipation_rate)),
        static_cast<double>(value(Group::exterior_pressure_power)),
        static_cast<double>(value(Group::active_volume_total_energy)) +
            static_cast<double>(value(Group::liquid_gas_surface_energy)) +
            static_cast<double>(value(Group::young_wall_energy)),
    };
    ASSERT_EQ(values.size(), expected.size());
    EXPECT_EQ(values.size(), std::size_t{C::count});
    for (std::size_t i = 0; i < values.size(); ++i) {
        ASSERT_TRUE(values[i].has_value()) << schema.interface_channels.channels[i].name;
        EXPECT_EQ(std::bit_cast<std::uint64_t>(*values[i]), std::bit_cast<std::uint64_t>(*expected[i]))
            << schema.interface_channels.channels[i].name;
    }
}

// The coefficient defects that the deleted layout function re-checked on every
// record (a negative surface tension, an equilibrium angle of zero, a
// duplicated wall) are refused where a declaration is installed, each with its
// text, and leave no declaration.
TEST(FunctionalRecords, DeclarationRefusesANegativeTensionAZeroAngleAndADuplicateWall)
{
    using Coefficient = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceFunctionalCoefficient;
    GoldenFunctionalSystem golden;
    const auto refusal = [&](svmp::FE::level_set::FunctionalGroupDeclaration declaration) -> std::string {
        try {
            declareFunctionalGroup(golden.system, std::move(declaration));
        } catch (const svmp::FE::InvalidArgumentException& e) {
            return e.message();
        }
        return "accepted";
    };
    auto negative_tension = golden.plainDeclaration();
    negative_tension.coefficients[Coefficient::surface_tension] = Real{-1.0};
    EXPECT_EQ(refusal(negative_tension),
              "FESystem::declareFreeSurfaceDiscreteFunctional: surface tension must be finite and nonnegative");
    EXPECT_EQ(refusal(svmp::Physics::test::FunctionalGroupDeclarationBuilder(golden.plainDeclaration())
                          .wall(5, Real{0.0})
                          .build()),
              "FESystem::declareFreeSurfaceDiscreteFunctional: every Young wall coefficient requires a nonnegative "
              "marker and a finite angle strictly in (0, pi)");
    auto duplicate_wall =
        svmp::Physics::test::FunctionalGroupDeclarationBuilder(golden.plainDeclaration()).wall(5, kAngleA).build();
    duplicate_wall.boundaries.push_back(duplicate_wall.boundaries.front());
    EXPECT_EQ(refusal(duplicate_wall),
              "FESystem::declareFreeSurfaceDiscreteFunctional: duplicate Young wall coefficient marker");
    EXPECT_TRUE(groupDeclarations(golden.system).empty());
}

// A non-finite identity operand (F0.4; PRINCIPLE_MAP G10 notes), flipped by
// OD-F3-3 (b): the comparison of a recorded value with its identity is
// finiteValuesAgree(..., 512), which refuses an expected value that
// overflowed.  Here the volume-constraint potential DBL_MAX against
// volume_multiplier * liquid_volume = 2 * DBL_MAX = inf: the record is
// refused with the identity's text and adds no history row or line.
TEST(FunctionalRecords, HistoryRecordRefusesAnOverflowedIdentityOperand)
{
    GoldenFunctionalSystem golden;
    auto declaration = golden.plainDeclaration();
    declaration.coefficients[svmp::Physics::formulations::navier_stokes::post::FreeSurfaceFunctionalCoefficient::
                                 volume_multiplier] = Real{2.0};
    declareFunctionalGroup(golden.system, declaration);
    ASSERT_NO_THROW(golden.system.setup({}));
    constexpr Real largest = std::numeric_limits<Real>::max();
    svmp::Physics::test::FunctionalGroupRecordBuilder record(declaration, golden.revision(kPlainMarker, 9u, 111u),
                                                             /*cut_topology_revision=*/112u);
    plainValues(record, 0.8);
    const Real liquid_gas_surface_energy = 1.0 * Real{0.8};
    const Real young_wall_energy = 0.0;
    record.set("liquid_volume", largest)
        .set("volume_constraint_potential", largest)
        .set("total_potential", liquid_gas_surface_energy + young_wall_energy + largest);
    using Coefficient = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceFunctionalCoefficient;
    ASSERT_TRUE(std::isinf(svmp::Physics::test::declaredReal(declaration, Coefficient::volume_multiplier) * largest));
    const std::vector<svmp::FE::level_set::FunctionalGroupRecord> states{record.build()};
    std::string refusal;
    const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        try {
            recordFunctionalGroups(golden.system, 1u, 0.35, 0.05, 13u, 13u, states);
        } catch (const svmp::FE::InvalidArgumentException& e) {
            refusal = e.message();
        }
    });
    EXPECT_EQ(refusal,
              "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: volume-constraint potential is inconsistent");
    EXPECT_TRUE(acceptedGroupHistory(golden.system).empty());
    std::vector<std::string> expected;
    if (svmp::FE::rank_log::oopShouldLog()) {
        expected.emplace_back(kConsoleLineAfterPrecisionChange);
    }
    EXPECT_EQ(lines, expected);
}

// The catalogue position constants (NavierStokesPostProcessing.h) name their
// entries: each enumerator of a row form is the position of the channel of
// that name in the catalogue's table or instance selection (the
// endpoint-difference work group's eight printed entries keep their
// printed key names), each coefficient position the Spec of that key,
// each switch bit the switch of that name, each selector and slot position
// the selector and slot of that name.  A reordered or renamed entry fails
// here by name, before any golden.
TEST(FunctionalRecords, PositionsNameTheirCatalogueEntries)
{
    namespace post = svmp::Physics::formulations::navier_stokes::post;
    namespace systems = svmp::FE::systems;
    // The channel names of one row form of @p catalogue, in declared order.
    const auto row_names = [](const systems::RecordCatalogue& catalogue, bool instance_row) {
        std::vector<std::string> names;
        for (const auto& channel : catalogue.channels) {
            const bool instance = channel.name.find("{}") != std::string::npos;
            if (instance == instance_row) {
                names.push_back(instance ? channel.name.substr(2) : channel.name);
            }
        }
        return names;
    };
    const auto expect_row = [&](const systems::RecordCatalogue& catalogue, bool instance_row,
                                const std::vector<std::pair<std::size_t, std::string>>& entries, std::size_t count) {
        const auto names = row_names(catalogue, instance_row);
        EXPECT_EQ(count, names.size());
        EXPECT_EQ(count, systems::catalogueRowSize(catalogue, instance_row));
        EXPECT_EQ(entries.size(), count);
        for (const auto& [position, name] : entries) {
            ASSERT_LT(position, names.size()) << name;
            EXPECT_EQ(names[position], name) << position;
        }
    };
    const auto& group = *post::freeSurfaceFunctionalGroupCatalogue();
    const auto& stage = *post::freeSurfaceContactStageCatalogue();
    using C = post::FreeSurfaceFunctionalChannel;
    expect_row(group, false,
               {{C::liquid_volume, "liquid_volume"},
                {C::liquid_gas_area, "liquid_gas_area"},
                {C::wetted_wall_area, "wetted_wall_area"},
                {C::contact_measure, "contact_measure"},
                {C::liquid_gas_surface_energy, "liquid_gas_surface_energy"},
                {C::young_wall_energy, "young_wall_energy"},
                {C::volume_constraint_potential, "volume_constraint_potential"},
                {C::total_potential, "total_potential"},
                {C::endpoint_liquid_volume_power, "endpoint_liquid_volume_power"},
                {C::endpoint_liquid_gas_area_power, "endpoint_liquid_gas_area_power"},
                {C::endpoint_wetted_wall_area_power, "endpoint_wetted_wall_area_power"},
                {C::endpoint_liquid_gas_surface_energy_power, "endpoint_liquid_gas_surface_energy_power"},
                {C::endpoint_young_wall_energy_power, "endpoint_young_wall_energy_power"},
                {C::endpoint_volume_constraint_power, "endpoint_volume_constraint_power"},
                {C::endpoint_total_functional_power, "endpoint_total_functional_power"},
                {C::active_volume_qpoints, "active_volume_qpoints"},
                {C::active_volume_liquid_measure, "active_volume_liquid_measure"},
                {C::kinetic_energy, "kinetic_energy"},
                {C::gravitational_energy, "gravitational_energy"},
                {C::gravitational_potential_power, "gravitational_potential_power"},
                {C::active_volume_total_energy, "active_volume_total_energy"},
                {C::active_volume_dissipation_qpoints, "active_volume_dissipation_qpoints"},
                {C::active_volume_dissipation_liquid_measure, "active_volume_dissipation_liquid_measure"},
                {C::bulk_viscous_dissipation_rate, "bulk_viscous_dissipation_rate"},
                {C::exterior_pressure_surface_qpoints, "exterior_pressure_surface_qpoints"},
                {C::exterior_pressure_surface_area, "exterior_pressure_surface_area"},
                {C::exterior_pressure_outward_liquid_flux_rate, "exterior_pressure_outward_liquid_flux_rate"},
                {C::exterior_pressure_power, "exterior_pressure_power"},
                {C::endpoint_difference_previous_velocity_revision, "backward_euler_previous_velocity_revision"},
                {C::endpoint_difference_endpoint_velocity_revision, "backward_euler_endpoint_velocity_revision"},
                {C::endpoint_difference_qpoints, "endpoint_difference_qpoints"},
                {C::endpoint_difference_liquid_measure, "endpoint_difference_liquid_measure"},
                {C::endpoint_difference_kinetic_before_on_endpoint_domain,
                 "backward_euler_kinetic_before_on_endpoint_domain"},
                {C::endpoint_difference_kinetic_after, "backward_euler_kinetic_after"},
                {C::endpoint_difference_kinetic_change_on_endpoint_domain,
                 "backward_euler_kinetic_change_on_endpoint_domain"},
                {C::endpoint_difference_step_integrated_inertia_work, "backward_euler_step_integrated_inertia_work"},
                {C::endpoint_difference_time_discretization_loss, "backward_euler_time_discretization_loss"},
                {C::endpoint_difference_kinetic_identity_residual, "backward_euler_kinetic_identity_residual"},
                {C::energy_law_kinetic_after_on_sample_domain, "energy_law_kinetic_after_on_sample_domain"},
                {C::energy_law_energy_after, "energy_law_energy_after"},
                {C::energy_law_energy_before, "energy_law_energy_before"},
                {C::energy_law_remainder, "energy_law_remainder"},
                {C::energy_law_pairing_sum_square, "energy_law_pairing_sum_square"},
                {C::energy_law_pairing_difference_square, "energy_law_pairing_difference_square"},
                {C::energy_law_identity_left, "energy_law_identity_left"},
                {C::energy_law_kinetic_transport_input, "energy_law_kinetic_transport_input"},
                {C::energy_law_sample_qpoints, "energy_law_sample_qpoints"}},
               C::count);
    using B = post::FreeSurfaceFunctionalBoundaryChannel;
    expect_row(group, true,
               {{B::wall_wetted_area, "wall_wetted_area"},
                {B::wall_contact_measure, "wall_contact_measure"},
                {B::wall_young_energy, "wall_young_energy"},
                {B::wall_wetted_area_power, "wall_wetted_area_power"},
                {B::wall_young_energy_power, "wall_young_energy_power"}},
               B::count);
    using S = post::FreeSurfaceContactStageChannel;
    expect_row(stage, false,
               {{S::contact_stage_measure, "contact_stage_measure"},
                {S::contact_stage_wetted_wall_measure, "contact_stage_wetted_wall_measure"},
                {S::contact_stage_line_friction_dissipation, "contact_stage_line_friction_dissipation"},
                {S::contact_stage_wall_slip_dissipation, "contact_stage_wall_slip_dissipation"},
                {S::contact_stage_total_dissipation, "contact_stage_total_dissipation"}},
               S::count);
    using W = post::FreeSurfaceContactStageBoundaryChannel;
    expect_row(stage, true,
               {{W::contact_qpoints, "contact_qpoints"},
                {W::contact_advancing_qpoints, "contact_advancing_qpoints"},
                {W::contact_receding_qpoints, "contact_receding_qpoints"},
                {W::contact_stationary_qpoints, "contact_stationary_qpoints"},
                {W::contact_measure, "contact_measure"},
                {W::contact_dynamic_angle_integral, "contact_dynamic_angle_integral"},
                {W::contact_dynamic_cosine_integral, "contact_dynamic_cosine_integral"},
                {W::contact_speed_integral, "contact_speed_integral"},
                {W::contact_speed_squared_integral, "contact_speed_squared_integral"},
                {W::contact_constitutive_residual_integral, "contact_constitutive_residual_integral"},
                {W::contact_absolute_constitutive_residual_integral, "contact_absolute_constitutive_residual_integral"},
                {W::contact_line_friction_dissipation, "contact_line_friction_dissipation"},
                {W::contact_wetted_wall_qpoints, "contact_wetted_wall_qpoints"},
                {W::contact_wetted_wall_measure, "contact_wetted_wall_measure"},
                {W::contact_wall_slip_speed_integral, "contact_wall_slip_speed_integral"},
                {W::contact_wall_slip_speed_squared_integral, "contact_wall_slip_speed_squared_integral"},
                {W::contact_wall_slip_dissipation, "contact_wall_slip_dissipation"},
                {W::contact_wall_tangential_velocity_integral, "contact_wall_tangential_velocity_integral"},
                {W::contact_position_integral, "contact_position_integral"},
                {W::contact_wall_normal_integral, "contact_wall_normal_integral"},
                {W::contact_footprint_direction_integral, "contact_footprint_direction_integral"},
                {W::contact_line_tangent_integral, "contact_line_tangent_integral"},
                {W::contact_mean_dynamic_angle_radians, "contact_mean_dynamic_angle_radians"},
                {W::contact_mean_dynamic_cosine, "contact_mean_dynamic_cosine"},
                {W::contact_mean_speed, "contact_mean_speed"},
                {W::contact_mean_constitutive_residual, "contact_mean_constitutive_residual"},
                {W::contact_mean_absolute_constitutive_residual, "contact_mean_absolute_constitutive_residual"},
                {W::contact_mean_wall_slip_speed, "contact_mean_wall_slip_speed"},
                {W::contact_mean_wall_tangential_velocity, "contact_mean_wall_tangential_velocity"},
                {W::contact_mean_position, "contact_mean_position"},
                {W::contact_mean_wall_normal, "contact_mean_wall_normal"},
                {W::contact_mean_footprint_direction, "contact_mean_footprint_direction"},
                {W::contact_mean_contact_line_tangent, "contact_mean_contact_line_tangent"},
                {W::contact_motion, "contact_motion"}},
               W::count);
    // The rates a record holds as step means under the attempt's energy law: exactly these ten channels of the two
    // catalogues, by name.
    std::vector<std::string> step_means;
    for (const auto* catalogue : {&group, &stage}) {
        for (const auto& channel : catalogue->channels) {
            if (channel.step_mean) {
                step_means.push_back(channel.name);
            }
        }
    }
    EXPECT_EQ(step_means, (std::vector<std::string>{"endpoint_liquid_volume_power", "endpoint_liquid_gas_area_power",
                                                    "gravitational_potential_power", "bulk_viscous_dissipation_rate",
                                                    "exterior_pressure_outward_liquid_flux_rate",
                                                    "exterior_pressure_power", "{}wall_wetted_area_power",
                                                    "{}wall_young_energy_power",
                                                    "contact_stage_line_friction_dissipation",
                                                    "contact_stage_wall_slip_dissipation"}));
    const auto expect_keys = [](const std::vector<svmp::FE::params::Spec>& specs,
                                const std::vector<std::pair<std::size_t, std::string>>& entries, std::size_t count) {
        EXPECT_EQ(specs.size(), count);
        EXPECT_EQ(entries.size(), count);
        for (const auto& [position, key] : entries) {
            ASSERT_LT(position, specs.size()) << key;
            EXPECT_EQ(specs[position].key, key) << position;
        }
    };
    using K = post::FreeSurfaceFunctionalCoefficient;
    expect_keys(group.coefficient_specs,
                {{K::surface_tension, "surface_tension"},
                 {K::volume_multiplier, "volume_multiplier"},
                 {K::density, "density"},
                 {K::gravitational_acceleration, "gravitational_acceleration"},
                 {K::gravitational_reference_point, "gravitational_reference_point"},
                 {K::dynamic_viscosity, "dynamic_viscosity"},
                 {K::external_pressure, "external_pressure"}},
                K::count);
    using BK = post::FreeSurfaceBoundaryCoefficient;
    expect_keys(group.boundary_coefficient_specs,
                {{BK::equilibrium_contact_angle_radians, "equilibrium_contact_angle_radians"},
                 {BK::mobility, "mobility"},
                 {BK::slip_length, "slip_length"},
                 {BK::dynamic_viscosity, "dynamic_viscosity"}},
                BK::count);
    const std::vector<std::pair<std::uint32_t, std::string>> switches{
        {post::active_volume_energy_switch, "active_volume_energy"},
        {post::static_conservative_body_force_switch, "static_conservative_body_force_complete"},
        {post::active_volume_dissipation_switch, "active_volume_dissipation"},
        {post::external_pressure_power_switch, "external_pressure_power"},
        {post::endpoint_functional_power_switch, "endpoint_functional_power"}};
    ASSERT_EQ(group.switch_names.size(), switches.size());
    for (std::size_t bit = 0; bit < switches.size(); ++bit) {
        EXPECT_EQ(switches[bit].first, std::uint32_t{1u} << bit);
        EXPECT_EQ(group.switch_names[bit], switches[bit].second);
    }
    ASSERT_EQ(group.selectors.size(), post::FreeSurfaceFunctionalSelector::count);
    EXPECT_EQ(group.selectors[post::FreeSurfaceFunctionalSelector::capillary_balance_method].name,
              "capillary_balance_method");
    EXPECT_EQ(group.selectors[post::FreeSurfaceFunctionalSelector::capillary_balance_qualification].name,
              "capillary_balance_qualification");
    ASSERT_EQ(group.slot_needs.size(), post::FreeSurfaceFunctionalSlot::count);
    EXPECT_EQ(group.slot_needs[post::FreeSurfaceFunctionalSlot::velocity_field].slot, "velocity_field");
}

// The per-wall Young energy of a wall without a declared angle is checked
// against exactly zero: a wall the declaration does not configure, carrying a
// Young energy of 1, is refused with the per-wall text and adds no row; the
// same wall with +0 and with -0 is accepted.
TEST(FunctionalRecords, HistoryRecordRefusesYoungEnergyOnAWallWithoutAnAngle)
{
    GoldenFunctionalSystem golden;
    declareFunctionalGroup(golden.system, golden.plainDeclaration());
    ASSERT_NO_THROW(golden.system.setup({}));
    const auto states_with = [&](Real young_energy) {
        svmp::Physics::test::FunctionalGroupRecordBuilder record(
            golden.plainDeclaration(), golden.revision(kPlainMarker, 9u, 111u), /*cut_topology_revision=*/112u);
        plainValues(record, 0.8);
        record.boundary(5).set("wall_young_energy", young_energy);
        return std::vector<svmp::FE::level_set::FunctionalGroupRecord>{record.build()};
    };
    const auto refused = states_with(1.0);
    try {
        recordFunctionalGroups(golden.system, 1u, 0.35, 0.05, 13u, 13u, refused);
        ADD_FAILURE() << "a Young energy on a wall without an angle was accepted";
    } catch (const svmp::FE::InvalidArgumentException& e) {
        EXPECT_EQ(e.message(),
                  "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: per-wall Young energy is inconsistent");
    }
    EXPECT_TRUE(acceptedGroupHistory(golden.system).empty());
    (void)svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        EXPECT_NO_THROW(
            recordFunctionalGroups(golden.system, 1u, 0.35, 0.05, 13u, 13u, states_with(+0.0)));
        EXPECT_NO_THROW(
            recordFunctionalGroups(golden.system, 2u, 0.40, 0.05, 14u, 14u, states_with(-0.0)));
    });
    EXPECT_EQ(acceptedGroupHistory(golden.system).size(), 2u);
}

// One test per check row of the two record catalogues (M-OD2): the golden
// records of one step, recorded as the first group of a fresh history, are
// accepted; each case edits one value of them so that exactly its row fails
// first, and the record is refused with that row's text (its step's text for
// a row without its own) and adds no history row.
namespace row_cases {

using Records = std::vector<svmp::FE::level_set::FunctionalGroupRecord>;
using Group = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceFunctionalChannel;
using Wall = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceFunctionalBoundaryChannel;
using Stage = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceContactStageChannel;
using StageWall = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceContactStageBoundaryChannel;

struct RowCase {
    std::string row;
    bool second_step{false};
    std::function<void(Records&)> edit;
    std::string text;
    Real dt{0.05};
};

/// The text the record raises for the golden records of the first step (the
/// second step's when @p second_step, whose owner carries the endpoint-difference
/// work) recorded at step length @p dt after @p edit; "accepted" when it records
/// them, which the history then holds.
std::string outcome(bool second_step, const std::function<void(Records&)>& edit, Real dt)
{
    testing::internal::CaptureStdout();
    std::string result = "accepted";
    {
        GoldenFunctionalSystem golden;
        declareFunctionalGroup(golden.system, golden.ownerDeclaration());
        declareFunctionalGroup(golden.system, golden.plainDeclaration());
        golden.system.setup({});
        auto records = goldenStates(golden, second_step, nullptr);
        edit(records);
        try {
            svmp::FE::level_set::functionalGroupHistory(golden.system)
                .record({.stamp = {.step = second_step ? 2u : 1u, .time = second_step ? 0.4 : 0.35, .dt = dt},
                         .pre_maintenance_state_revision = second_step ? 14u : 13u,
                         .state_revision = second_step ? 15u : 13u},
                        records);
        } catch (const svmp::FE::InvalidArgumentException& e) {
            result = e.message();
        }
        const auto kept = acceptedGroupHistory(golden.system).size();
        if ((result == "accepted") != (kept == 2u)) {
            result = "history holds " + std::to_string(kept) + " rows after: " + result;
        }
    }
    (void)testing::internal::GetCapturedStdout();
    return result;
}

std::vector<svmp::FE::RecordValue>& owner(Records& records)
{
    return records[0].values;
}
std::vector<svmp::FE::RecordValue>& wall(Records& records, std::size_t i)
{
    return records[0].boundaries[i].values;
}
std::vector<svmp::FE::RecordValue>& stage(Records& records)
{
    return records[0].stages.back().values;
}
std::vector<svmp::FE::RecordValue>& stageWall(Records& records, std::size_t i)
{
    return records[0].stages.back().boundaries[i].values;
}

/// Adds @p delta to a real, or to the first component of a real array.
void add(svmp::FE::RecordValue& value, Real delta)
{
    if (auto* real = std::get_if<Real>(&value)) {
        *real += delta;
        return;
    }
    std::get<std::vector<Real>>(value)[0] += delta;
}

/// A value d with L - d and L + d each agreeing with L as a sum of @p terms
/// nonnegative terms, and not with each other.
Real straddle(Real L, std::uint64_t terms)
{
    using svmp::FE::systems::nonnegativeSummationsAgree;
    for (Real d = std::numeric_limits<Real>::epsilon() * L; d < L; d *= 1.125) {
        if (nonnegativeSummationsAgree(L + d, terms, L, terms) && nonnegativeSummationsAgree(L - d, terms, L, terms) &&
            !nonnegativeSummationsAgree(L - d, terms, L + d, terms)) {
            return d;
        }
    }
    ADD_FAILURE() << "no straddling pair around " << L;
    return 0.0;
}

constexpr std::string_view kPrefix = "FESystem::recordAcceptedFreeSurfaceDiscreteFunctionals: ";

std::string text(std::string_view rest)
{
    return std::string(kPrefix) + std::string(rest);
}

void expectEachRow(const std::vector<RowCase>& cases)
{
    for (const auto& c : cases) {
        SCOPED_TRACE(c.row);
        EXPECT_EQ(outcome(c.second_step, c.edit, c.dt), c.text);
    }
}

/// The energy endpoint of the golden group of the first step, recorded and then
/// read back from the history after @p edit, with the formulation's step
/// sources (FE::level_set::acceptedGroupBalanceEndpoint): "read", or the type
/// and text of the refusal.
std::pair<std::string, std::string> energyEndpointOutcome(const std::function<void(Records&)>& edit)
{
    namespace post = svmp::Physics::formulations::navier_stokes::post;
    testing::internal::CaptureStdout();
    std::pair<std::string, std::string> result{"read", ""};
    {
        GoldenFunctionalSystem golden;
        declareFunctionalGroup(golden.system, golden.ownerDeclaration());
        declareFunctionalGroup(golden.system, golden.plainDeclaration());
        golden.system.setup({});
        recordFunctionalGroups(golden.system, 1u, 0.35, 0.05, 13u, 13u, goldenStates(golden, false, nullptr));
        const auto history = acceptedGroupHistory(golden.system);
        Records records(history.begin(), history.end());
        edit(records);
        std::vector<std::optional<Real>> endpoint_row;
        std::vector<std::optional<Real>> endpoint_work_row;
        try {
            (void)svmp::FE::level_set::acceptedGroupBalanceEndpoint(records, post::freeSurfaceEnergyStepSources(),
                                                                    endpoint_row, endpoint_work_row);
        } catch (const std::invalid_argument& e) {
            result = {"invalid_argument", e.what()};
        } catch (const std::exception& e) {
            result = {"another type", e.what()};
        }
    }
    (void)testing::internal::GetCapturedStdout();
    return result;
}

} // namespace row_cases

TEST(FunctionalRecords, EachGroupCheckRowRaisesItsText)
{
    using namespace row_cases;
    using svmp::FE::RecordValue;
    const auto keep = [](Records&) {};
    ASSERT_EQ(outcome(false, keep, 0.05), "accepted");
    ASSERT_EQ(outcome(true, keep, 0.05), "accepted");
    const auto bump = [](std::size_t position) {
        return [position](Records& r) { add(owner(r)[position], 0.01); };
    };
    const auto drop = [](std::size_t position) {
        return [position](Records& r) { owner(r)[position] = RecordValue{}; };
    };
    const auto inconsistent = [](std::string_view quantity) { return text(std::string(quantity) + " is inconsistent"); };
    // The liquid volume L of the golden owner and a pair L -/+ d that each agree with L over its four points.
    constexpr Real L = 0.25;
    const Real d = straddle(L, 4u);
    // The second step's endpoint-difference work with equal endpoint revisions and kinetic energies (dt = 0).
    const auto zero_duration_baseline = [](Records& r) {
        owner(r)[Group::endpoint_difference_endpoint_velocity_revision] = RecordValue{std::uint64_t{501u}};
        owner(r)[Group::endpoint_difference_kinetic_before_on_endpoint_domain] = RecordValue{Real{0.5}};
        owner(r)[Group::endpoint_difference_kinetic_change_on_endpoint_domain] = RecordValue{Real{0.0}};
    };
    std::vector<RowCase> cases{
        // S1: the record's values.
        {"S1 flags", false, [](Records& r) { owner(r)[Group::liquid_volume] = RecordValue{Real{-1.0}}; },
         text("state contains a non-finite value or a negative measure")},
        // S2: each wall.
        {"S2 wall order", false, [](Records& r) { std::swap(r[0].boundaries[0], r[0].boundaries[1]); },
         text("wall states must be finite, nonnegative in measure, unique, and sorted by marker")},
        {"S2 per-wall Young energy", false, [](Records& r) { add(wall(r, 0)[Wall::wall_young_energy], 0.01); },
         inconsistent("per-wall Young energy")},
        // S3: the declared walls, the totals and the endpoint power's presence.
        {"S3 declared walls", false, [](Records& r) { r[0].boundaries.pop_back(); },
         text("a configured Young wall is absent from the state")},
        {"S3 wetted-wall area", false, bump(Group::wetted_wall_area), inconsistent("total wetted-wall area")},
        {"S3 contact measure", false, bump(Group::contact_measure), inconsistent("total contact measure")},
        {"S3 surface energy", false, bump(Group::liquid_gas_surface_energy), inconsistent("liquid-gas surface energy")},
        {"S3 Young energy", false, bump(Group::young_wall_energy), inconsistent("total Young wall energy")},
        {"S3 volume-constraint potential", false, bump(Group::volume_constraint_potential),
         inconsistent("volume-constraint potential")},
        {"S3 total potential", false, bump(Group::total_potential), inconsistent("total potential")},
        {"S3 endpoint power presence", false, drop(Group::endpoint_liquid_volume_power),
         text("endpoint functional-power presence does not match the capillary balance method")},
        // S6: the endpoint power's identities and the active-volume energy's presence.
        {"S6 wetted-wall area power", false, bump(Group::endpoint_wetted_wall_area_power),
         inconsistent("endpoint wetted-wall area power")},
        {"S6 surface-energy power", false, bump(Group::endpoint_liquid_gas_surface_energy_power),
         inconsistent("endpoint liquid-gas surface-energy power")},
        {"S6 Young energy power", false, bump(Group::endpoint_young_wall_energy_power),
         inconsistent("endpoint Young wall-energy power")},
        {"S6 volume-constraint power", false, bump(Group::endpoint_volume_constraint_power),
         inconsistent("endpoint volume-constraint power")},
        {"S6 total power", false, bump(Group::endpoint_total_functional_power),
         inconsistent("endpoint total functional power")},
        {"S6 energy presence", false, drop(Group::active_volume_qpoints),
         text("active-volume energy presence does not match the declaration")},
        // S8: the active-volume energy's identities and the dissipation's presence.
        {"S8 energy liquid measure", false, bump(Group::active_volume_liquid_measure),
         inconsistent("active-volume energy liquid measure")},
        {"S8 total energy", false, bump(Group::active_volume_total_energy), inconsistent("active-volume total energy")},
        {"S8 dissipation presence", false, drop(Group::active_volume_dissipation_qpoints),
         text("active-volume dissipation presence does not match the declaration")},
        // S10: the dissipation's identities and the exterior power's presence.
        {"S10 dissipation liquid measure", false, bump(Group::active_volume_dissipation_liquid_measure),
         inconsistent("active-volume dissipation liquid measure")},
        {"S10 point coverage", false,
         [](Records& r) { owner(r)[Group::active_volume_dissipation_qpoints] = RecordValue{std::uint64_t{5u}}; },
         text("active-volume energy and dissipation quadrature coverage differ")},
        {"S10 energy and dissipation measures", false,
         [=](Records& r) {
             owner(r)[Group::active_volume_liquid_measure] = RecordValue{L + d};
             owner(r)[Group::active_volume_dissipation_liquid_measure] = RecordValue{L - d};
         },
         inconsistent("active-volume energy/dissipation liquid measure")},
        {"S10 exterior power presence", false, drop(Group::exterior_pressure_surface_qpoints),
         text("exterior-pressure power presence does not match the declaration")},
        // S12: the exterior power's identities and the work's declaration.
        {"S12 exterior surface measure", false, bump(Group::exterior_pressure_surface_area),
         inconsistent("exterior-pressure surface measure")},
        {"S12 exterior power identity", false, bump(Group::exterior_pressure_power),
         inconsistent("exterior-pressure power identity")},
        {"S12 work without energy", false,
         [](Records& r) {
             r[1].values[Group::endpoint_difference_previous_velocity_revision] = RecordValue{std::uint64_t{1u}};
         },
         text("backward-Euler kinetic work requires a declared active-volume energy")},
        // S13: the endpoint-difference work.
        {"S13 work points", true,
         [](Records& r) { owner(r)[Group::endpoint_difference_qpoints] = RecordValue{std::uint64_t{5u}}; },
         text("backward-Euler kinetic work does not match its declaration or contains an invalid value")},
        // S14: its identities and, at dt = 0, its baseline.
        {"S14 work liquid measure", true, bump(Group::endpoint_difference_liquid_measure),
         inconsistent("backward-Euler kinetic-work liquid measure")},
        {"S14 work and energy measures", true,
         [=](Records& r) {
             owner(r)[Group::active_volume_liquid_measure] = RecordValue{L + d};
             owner(r)[Group::endpoint_difference_liquid_measure] = RecordValue{L - d};
         },
         inconsistent("backward-Euler and stored-energy liquid measures")},
        {"S14 endpoint kinetic energy", true, bump(Group::endpoint_difference_kinetic_after),
         inconsistent("backward-Euler endpoint kinetic energy")},
        {"S14 kinetic-energy change", true, bump(Group::endpoint_difference_kinetic_change_on_endpoint_domain),
         inconsistent("backward-Euler endpoint-domain kinetic-energy change")},
        {"S14 identity", true, bump(Group::energy_law_identity_left), inconsistent("backward-Euler kinetic identity")},
        {"S14 zero-duration revisions", true, keep, text("zero-duration kinetic baseline endpoint revisions differ"),
         0.0},
        {"S14 zero-duration baseline", true,
         [](Records& r) {
             owner(r)[Group::endpoint_difference_endpoint_velocity_revision] = RecordValue{std::uint64_t{501u}};
         },
         inconsistent("zero-duration kinetic baseline"), 0.0},
        {"S14 zero-duration inertia work", true,
         [=](Records& r) {
             zero_duration_baseline(r);
             owner(r)[Group::endpoint_difference_step_integrated_inertia_work] = RecordValue{Real{0.05}};
             owner(r)[Group::endpoint_difference_kinetic_identity_residual] = RecordValue{Real{0.0}};
         },
         inconsistent("zero-duration inertia work"), 0.0},
        {"S14 zero-duration loss", true,
         [=](Records& r) {
             zero_duration_baseline(r);
             owner(r)[Group::endpoint_difference_step_integrated_inertia_work] = RecordValue{Real{1.0e-13}};
             owner(r)[Group::endpoint_difference_time_discretization_loss] = RecordValue{Real{2.0e-13}};
             owner(r)[Group::endpoint_difference_kinetic_identity_residual] = RecordValue{Real{-1.0e-13}};
         },
         inconsistent("zero-duration time-discretization loss"), 0.0},
    };
    // The all-or-none rows of the optional groups (S4, S5, S7, S9, S11, S13): each further channel absent while
    // its group's first channel is present.
    const auto all_or_none = [&](const std::string& step, bool second_step, std::initializer_list<std::size_t> further,
                                 std::string_view failure) {
        for (const auto position : further) {
            cases.push_back({step + " all or none, position " + std::to_string(position), second_step, drop(position),
                             text(failure)});
        }
    };
    all_or_none("S4", false,
                {Group::endpoint_liquid_gas_area_power, Group::endpoint_wetted_wall_area_power,
                 Group::endpoint_liquid_gas_surface_energy_power, Group::endpoint_young_wall_energy_power,
                 Group::endpoint_volume_constraint_power, Group::endpoint_total_functional_power},
                "endpoint functional power is inconsistent or non-finite");
    for (const auto position : {Wall::wall_wetted_area_power, Wall::wall_young_energy_power}) {
        cases.push_back({"S5 all or none, wall position " + std::to_string(position), false,
                         [position](Records& r) { wall(r, 0)[position] = RecordValue{}; },
                         text("endpoint wall-functional power is inconsistent or non-finite")});
    }
    all_or_none("S7", false,
                {Group::active_volume_liquid_measure, Group::kinetic_energy, Group::gravitational_energy,
                 Group::gravitational_potential_power, Group::active_volume_total_energy},
                "active-volume energy does not match its declaration or geometry revision");
    all_or_none("S9", false, {Group::active_volume_dissipation_liquid_measure, Group::bulk_viscous_dissipation_rate},
                "active-volume dissipation does not match its declaration or geometry revision");
    all_or_none("S11", false,
                {Group::exterior_pressure_surface_area, Group::exterior_pressure_outward_liquid_flux_rate,
                 Group::exterior_pressure_power},
                "exterior-pressure power does not match its declaration or geometry revision");
    all_or_none("S13", true,
                {Group::endpoint_difference_endpoint_velocity_revision, Group::endpoint_difference_qpoints,
                 Group::endpoint_difference_liquid_measure, Group::endpoint_difference_kinetic_before_on_endpoint_domain,
                 Group::endpoint_difference_kinetic_after, Group::endpoint_difference_kinetic_change_on_endpoint_domain,
                 Group::endpoint_difference_step_integrated_inertia_work,
                 Group::endpoint_difference_time_discretization_loss,
                 Group::endpoint_difference_kinetic_identity_residual, Group::energy_law_kinetic_after_on_sample_domain,
                 Group::energy_law_energy_after, Group::energy_law_energy_before, Group::energy_law_remainder,
                 Group::energy_law_pairing_sum_square, Group::energy_law_pairing_difference_square,
                 Group::energy_law_identity_left, Group::energy_law_kinetic_transport_input,
                 Group::energy_law_sample_qpoints},
                "backward-Euler kinetic work does not match its declaration or contains an invalid value");
    expectEachRow(cases);
}

// The accepted group's energy endpoint refuses with the formulation's texts
// (NavierStokesPostProcessing.h data), each in its documented step: an empty
// group, a record off the group's endpoint or without a finite summed value,
// a second active-volume owner, an inadmissible value.
TEST(FunctionalGroupEnergyEndpoint, RefusesWithTheFormulationTextsInItsDocumentedSteps)
{
    using namespace row_cases;
    namespace post = svmp::Physics::formulations::navier_stokes::post;
    using Refusal = std::pair<std::string, std::string>;
    EXPECT_EQ(energyEndpointOutcome([](Records&) {}), (Refusal{"read", ""}));
    EXPECT_EQ(energyEndpointOutcome([](Records& r) { r.clear(); }),
              (Refusal{"invalid_argument", post::kFreeSurfaceEnergyEndpointEmpty}));
    EXPECT_EQ(energyEndpointOutcome([](Records& r) { r[1].stamp.step = 2u; }),
              (Refusal{"invalid_argument", post::kFreeSurfaceEnergyEndpointInconsistent}))
        << "a record off the first record's step";
    EXPECT_EQ(energyEndpointOutcome([](Records& r) {
                  r[1].values[Group::liquid_gas_surface_energy] = std::numeric_limits<Real>::infinity();
              }),
              (Refusal{"invalid_argument", post::kFreeSurfaceEnergyEndpointInconsistent}))
        << "a value summed over every record that is not finite";
    EXPECT_EQ(energyEndpointOutcome([](Records& r) { r.push_back(r[0]); }),
              (Refusal{"invalid_argument", post::kFreeSurfaceEnergyEndpointOwner}))
        << "a second active-volume owner";
    EXPECT_EQ(energyEndpointOutcome([](Records& r) { owner(r)[Group::kinetic_energy] = Real{-0.5}; }),
              (Refusal{"invalid_argument", post::kFreeSurfaceEnergyEndpointInadmissible}))
        << "a negative kinetic energy";
}

TEST(FunctionalRecords, EachContactStageCheckRowRaisesItsText)
{
    using namespace row_cases;
    using svmp::FE::RecordValue;
    // Wall 3 (index 0) is wetted and stationary at the first stage; wall 7
    // (index 1) advances without a wetted measure, and has no contact at the
    // second stage.
    const auto bump = [](std::size_t i, std::size_t position, Real delta = 0.01) {
        return [=](Records& r) { add(stageWall(r, i)[position], delta); };
    };
    const auto set = [](std::size_t i, std::size_t position, RecordValue value) {
        return [=](Records& r) { stageWall(r, i)[position] = value; };
    };
    const auto vector = [](Real x, Real y, Real z) { return RecordValue{std::vector<Real>{x, y, z}}; };
    const auto inconsistent = [](std::string_view quantity) { return text(std::string(quantity) + " is inconsistent"); };
    const std::string wall_state = text("contact-stage wall state is inconsistent or non-finite");
    const std::string bounds = text("contact-stage integral bounds are inconsistent");
    const std::string mean_presence = text("contact-stage mean presence does not match its measure");
    const auto residual_of = [](Records& r, std::size_t i) {
        return std::get<Real>(stageWall(r, i)[StageWall::contact_constitutive_residual_integral]);
    };
    const std::vector<RowCase> cases{
        // T1: the stage's walls against the declared contact walls.
        {"T1 declared walls", false, [](Records& r) { r[0].stages.back().boundaries.pop_back(); },
         text("contact-stage coefficients do not match the declaration")},
        // T2: each wall: its order, point counts and flags.
        {"T2 wall order", false,
         [](Records& r) { std::swap(r[0].stages.back().boundaries[0], r[0].stages.back().boundaries[1]); },
         wall_state},
        {"T2 point count", false, set(0, StageWall::contact_qpoints, RecordValue{std::uint64_t{2u}}), wall_state},
        {"T2 points and measure", false,
         [](Records& r) {
             stageWall(r, 0)[StageWall::contact_qpoints] = RecordValue{std::uint64_t{0u}};
             stageWall(r, 0)[StageWall::contact_stationary_qpoints] = RecordValue{std::uint64_t{0u}};
         },
         wall_state},
        {"T2 wetted points and measure", false,
         set(0, StageWall::contact_wetted_wall_qpoints, RecordValue{std::uint64_t{0u}}), wall_state},
        {"T2 flags", false, set(0, StageWall::contact_measure, RecordValue{Real{-1.0}}), wall_state},
        // T2: the integral bounds.
        {"T2 angle range", false, set(0, StageWall::contact_dynamic_angle_integral, RecordValue{Real{0.4}}), bounds},
        {"T2 cosine range", false, set(0, StageWall::contact_dynamic_cosine_integral, RecordValue{Real{0.15}}), bounds},
        {"T2 wall normal", false, set(0, StageWall::contact_wall_normal_integral, vector(0.0, -0.2, 0.0)), bounds},
        {"T2 footprint direction", false,
         set(0, StageWall::contact_footprint_direction_integral, vector(0.2, 0.0, 0.0)), bounds},
        {"T2 contact-line tangent", false, set(0, StageWall::contact_line_tangent_integral, vector(0.0, 0.0, 0.2)),
         bounds},
        {"T2 speed moment", false, set(1, StageWall::contact_speed_integral, RecordValue{Real{0.01}}), bounds},
        {"T2 residual magnitude", false,
         [=](Records& r) {
             stageWall(r, 1)[StageWall::contact_absolute_constitutive_residual_integral] =
                 RecordValue{Real{0.5 * std::abs(residual_of(r, 1))}};
         },
         bounds},
        {"T2 slip moment", false, set(0, StageWall::contact_wall_slip_speed_integral, RecordValue{Real{0.07}}), bounds},
        {"T2 tangential moment", false,
         set(0, StageWall::contact_wall_tangential_velocity_integral, vector(0.07, 0.0, 0.0)), bounds},
        // T2: the law's identities.
        {"T2 law residual", false,
         [=](Records& r) {
             add(stageWall(r, 0)[StageWall::contact_constitutive_residual_integral], 0.001);
             stageWall(r, 0)[StageWall::contact_absolute_constitutive_residual_integral] =
                 RecordValue{Real{std::abs(residual_of(r, 0))}};
         },
         inconsistent("contact-stage law residual integral")},
        {"T2 line friction", false, bump(0, StageWall::contact_line_friction_dissipation),
         inconsistent("contact-stage line-friction dissipation identity")},
        {"T2 wall slip", false, bump(0, StageWall::contact_wall_slip_dissipation),
         inconsistent("contact-stage wall-slip dissipation identity")},
        // T2: the means and their presence.
        {"T2 angle mean presence", false, set(0, StageWall::contact_mean_dynamic_angle_radians, RecordValue{}),
         mean_presence},
        {"T2 cosine mean presence", false, set(0, StageWall::contact_mean_dynamic_cosine, RecordValue{}),
         mean_presence},
        {"T2 speed mean presence", false, set(0, StageWall::contact_mean_speed, RecordValue{}), mean_presence},
        {"T2 residual mean presence", false, set(0, StageWall::contact_mean_constitutive_residual, RecordValue{}),
         mean_presence},
        {"T2 absolute residual mean presence", false,
         set(0, StageWall::contact_mean_absolute_constitutive_residual, RecordValue{}), mean_presence},
        {"T2 angle mean", false, bump(0, StageWall::contact_mean_dynamic_angle_radians),
         inconsistent("mean dynamic contact angle")},
        {"T2 cosine mean", false, bump(0, StageWall::contact_mean_dynamic_cosine),
         inconsistent("mean dynamic contact cosine")},
        {"T2 speed mean", false, bump(0, StageWall::contact_mean_speed), inconsistent("mean contact speed")},
        {"T2 residual mean", false, bump(0, StageWall::contact_mean_constitutive_residual),
         inconsistent("mean contact constitutive residual")},
        {"T2 absolute residual mean", false, bump(0, StageWall::contact_mean_absolute_constitutive_residual),
         inconsistent("mean absolute contact constitutive residual")},
        {"T2 position mean", false, bump(0, StageWall::contact_mean_position), inconsistent("mean contact position")},
        {"T2 wall normal mean", false, bump(0, StageWall::contact_mean_wall_normal),
         inconsistent("mean contact wall frame")},
        {"T2 footprint mean", false, bump(0, StageWall::contact_mean_footprint_direction),
         inconsistent("mean contact footprint frame")},
        {"T2 tangent mean", false, bump(0, StageWall::contact_mean_contact_line_tangent),
         inconsistent("mean oriented contact-line tangent")},
        {"T2 absent position", true, set(1, StageWall::contact_mean_position, vector(0.1, 0.0, 0.0)),
         inconsistent("absent contact position")},
        {"T2 absent wall normal", true, set(1, StageWall::contact_mean_wall_normal, vector(0.1, 0.0, 0.0)),
         inconsistent("absent contact wall frame")},
        {"T2 absent footprint", true, set(1, StageWall::contact_mean_footprint_direction, vector(0.1, 0.0, 0.0)),
         inconsistent("absent contact footprint frame")},
        {"T2 absent tangent", true, set(1, StageWall::contact_mean_contact_line_tangent, vector(0.1, 0.0, 0.0)),
         inconsistent("absent oriented contact-line tangent")},
        {"T2 slip mean presence", false, set(0, StageWall::contact_mean_wall_slip_speed, RecordValue{}),
         text("contact-stage wall-slip mean presence does not match its sharp wetted-wall measure")},
        {"T2 slip mean", false, bump(0, StageWall::contact_mean_wall_slip_speed), inconsistent("mean wall-slip speed")},
        {"T2 tangential mean", false, bump(0, StageWall::contact_mean_wall_tangential_velocity),
         inconsistent("mean wall-tangential velocity")},
        {"T2 absent tangential", false,
         set(1, StageWall::contact_mean_wall_tangential_velocity, vector(0.1, 0.0, 0.0)),
         inconsistent("absent wall-tangential velocity")},
        {"T2 motion label", false,
         set(0, StageWall::contact_motion,
             RecordValue{static_cast<std::uint64_t>(svmp::FE::interfaces::SignCensus::Positive)}),
         text("contact-stage motion label is inconsistent")},
        // T3: the stage's totals.
        {"T3 measure", false, [](Records& r) { add(stage(r)[Stage::contact_stage_measure], 0.01); },
         inconsistent("contact-stage total measure")},
        {"T3 line friction", false,
         [](Records& r) { add(stage(r)[Stage::contact_stage_line_friction_dissipation], 0.01); },
         inconsistent("contact-stage line-friction dissipation")},
        {"T3 wetted measure", false,
         [](Records& r) { add(stage(r)[Stage::contact_stage_wetted_wall_measure], 0.01); },
         inconsistent("contact-stage sharp wetted-wall measure")},
        {"T3 wall slip", false, [](Records& r) { add(stage(r)[Stage::contact_stage_wall_slip_dissipation], 0.01); },
         inconsistent("contact-stage wall-slip dissipation")},
        {"T3 total dissipation", false,
         [](Records& r) { add(stage(r)[Stage::contact_stage_total_dissipation], 0.01); },
         inconsistent("contact-stage total contact and wall dissipation")},
    };
    expectEachRow(cases);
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
    const auto with_level = [](svmp::FE::level_set::FunctionalGroupRecord& owner, const Level& level) {
        owner.stages.back().stage_level = level;
    };
    // The text the record raises for the golden states with the owner's stage
    // at @p level, then edited by @p edit_stage, on a fresh system; "accepted"
    // when it records them.
    const auto outcome = [&](const Level& level, const auto& edit_stage) -> std::string {
        GoldenFunctionalSystem golden;
        declareFunctionalGroup(golden.system, golden.ownerDeclaration());
        declareFunctionalGroup(golden.system, golden.plainDeclaration());
        EXPECT_NO_THROW(golden.system.setup({}));
        auto states = goldenStates(golden, false, nullptr);
        with_level(states.front(), level);
        edit_stage(states.front().stages.back());
        try {
            recordFunctionalGroups(golden.system, 1u, accepted_time, dt, 13u, 13u, states);
        } catch (const svmp::FE::InvalidArgumentException& e) {
            return e.message();
        }
        return "accepted";
    };
    const auto keep = [](svmp::FE::level_set::AcceptedInterfaceStage&) {};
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
    declareFunctionalGroup(golden.system, golden.ownerDeclaration());
    declareFunctionalGroup(golden.system, golden.plainDeclaration());
    ASSERT_NO_THROW(golden.system.setup({}));
    auto states = goldenStates(golden, false, nullptr);
    with_level(states.front(), parameter_level);
    ASSERT_NO_THROW(recordFunctionalGroups(golden.system, 1u, accepted_time, dt, 13u, 13u, states));
    auto retried = parameter_level;
    retried.prospective_attempt = 3u;
    with_level(states.front(), retried);
    EXPECT_NO_THROW(recordFunctionalGroups(golden.system, 1u, accepted_time, dt, 13u, 13u, states));
    EXPECT_EQ(acceptedGroupHistory(golden.system).size(), 2u);
    auto other_step = parameter_level;
    other_step.integrator_parameters.at(3).second = std::nextafter(dt, Real{1.0});
    with_level(states.front(), other_step);
    EXPECT_THROW(recordFunctionalGroups(golden.system, 1u, accepted_time, dt, 13u, 13u, states),
                 svmp::FE::InvalidArgumentException);
    EXPECT_EQ(acceptedGroupHistory(golden.system).size(), 2u);
}

namespace {

// Distinct-value pins of the declared functional record (map entry R2.11)
// and the accepted functional history record (R2.6): every field of a pinned
// line prints a value of its own, so a value entered under another field's
// key changes the line.  The goldens above repeat values across fields (the
// owner's liquid volume is also both active-volume measures, most counts
// are 0, 1 or 4, the two steps share most values), so they cannot see such
// a swap.  The values that repeat are listed at each test; each repeat is
// required by a check of the record.

constexpr Real kPinUnit = 1.0 / 1024.0;
constexpr int kPinMarker = 37;
constexpr Real kPinTension = 0.0859375;
constexpr Real kPinMultiplier = -0.375;
constexpr Real kPinAngle11 = 1.1875;
constexpr Real kPinAngle13 = 2.0625;

/// A system of one quadrilateral whose level set and velocity are the fields
/// 4 and 5, above every count the pinned lines print: four unused scalar
/// fields come first.
struct DistinctValueFunctionalSystem {
    std::shared_ptr<svmp::Mesh> mesh{build_single_quad_mesh()};
    std::shared_ptr<H1Space> scalar_space{std::make_shared<H1Space>(ElementType::Quad4, 1)};
    std::shared_ptr<ProductSpace> velocity_space{std::make_shared<ProductSpace>(scalar_space, 2)};
    FESystem system{mesh};
    std::array<svmp::FE::FieldId, 4> unused{scalarField("unused_record_pin_0"), scalarField("unused_record_pin_1"),
                                            scalarField("unused_record_pin_2"), scalarField("unused_record_pin_3")};
    svmp::FE::FieldId phi{scalarField("phi_record_pin")};
    svmp::FE::FieldId velocity{
        system.addField(FieldSpec{.name = "u_record_pin", .space = velocity_space, .components = 2})};

    svmp::FE::FieldId scalarField(std::string name)
    {
        return system.addField(FieldSpec{.name = std::move(name), .space = scalar_space, .components = 1});
    }

    /// The geometry revision of the history pin's interface.
    [[nodiscard]] svmp::FE::interfaces::LevelSetGeometryRevision revision(std::uint64_t source_value_revision,
                                                                          std::uint64_t snapshot) const
    {
        return svmp::FE::interfaces::LevelSetGeometryRevision{
            .source_id = "field:" + std::to_string(phi),
            .domain_id = "pin_owner",
            .interface_marker = kPinMarker,
            .isovalue = 0.03125,
            .source_layout_revision = 71u,
            .source_value_revision = source_value_revision,
            .mesh_geometry_revision = 74u,
            .mesh_topology_revision = 75u,
            .ownership_revision = 76u,
            .numbering_revision = 77u,
            .quadrature_policy_key = 78u,
            .snapshot_revision_key = snapshot,
        };
    }
};

/// The history pin's declaration: every optional channel, Young walls 11 and
/// 13, each with a Ren-E contact wall.
svmp::FE::level_set::FunctionalGroupDeclaration pinOwnerDeclaration(const DistinctValueFunctionalSystem& pin)
{
    return svmp::Physics::test::FunctionalGroupDeclarationBuilder(kPinMarker, pin.phi, "pin_owner", "FunctionalRecordsPin.Owner")
        .velocityField(pin.velocity)
        .side(CutIntegrationSide::Positive)
        .coefficient("surface_tension", kPinTension)
        .coefficient("volume_multiplier", kPinMultiplier)
        .wall(11, kPinAngle11)
        .wall(13, kPinAngle13)
        .contactWall(11, kPinAngle11, fs::FreeSurfaceContactLaw::DynamicRenE, 0.625, 0.15625, 0.0234375)
        .contactWall(13, kPinAngle13, fs::FreeSurfaceContactLaw::DynamicRenE, 0.875, 0.21875, 0.0390625)
        .enable("active_volume_energy")
        .coefficient("density", Real{1.25})
        .coefficient("gravitational_acceleration", svmp::FE::params::Vector3{{0.375, -9.625, 0.0}})
        .coefficient("gravitational_reference_point", svmp::FE::params::Vector3{{0.0, 0.5625, 0.0}})
        .enable("static_conservative_body_force_complete")
        .enable("active_volume_dissipation")
        .coefficient("dynamic_viscosity", Real{0.046875})
        .enable("external_pressure_power")
        .coefficient("external_pressure", Real{1.625})
        .enable("endpoint_functional_power")
        .select(fs::FreeSurfaceCapillaryBalanceMethod::DiscreteEnergyVolumeStationarity,
                fs::FreeSurfaceCapillaryBalanceQualification::PrerequisiteOnly)
        .build();
}


/// One Ren-E contact wall of the history pin at one stage: its point counts,
/// measures, means and additive vector integrals.  The angle, cosine and
/// speed integrals are the means times the measure; the residual integral
/// follows the law and its absolute integral lies @c residual_excess above
/// its magnitude.
struct PinContactWall {
    int marker{-1};
    Real angle{0.0};
    Real mobility{0.0};
    Real slip_length{0.0};
    Real viscosity{0.0};
    std::size_t advancing{0u};
    std::size_t receding{0u};
    std::size_t stationary{0u};
    std::size_t wetted_points{0u};
    Real measure{0.0};
    Real mean_angle{0.0};
    Real mean_cosine{0.0};
    Real mean_speed{0.0};
    Real speed_squared{0.0};
    Real residual_excess{0.0};
    Real wetted{0.0};
    Real slip_speed{0.0};
    Real slip_speed_squared{0.0};
    std::array<Real, 3> tangential{};
    std::array<Real, 3> position{};
    std::array<Real, 3> normal{};
    std::array<Real, 3> footprint{};
    std::array<Real, 3> tangent{};
};

/// The row of contact wall @p w in @p stage (its law, angle, mobility, slip length and viscosity are the
/// declaration's).
void pinContactWall(svmp::Physics::test::InterfaceStageBuilder& stage, const PinContactWall& w)
{
    const Real contact_speed_integral = w.mean_speed * w.measure;
    const Real dynamic_cosine_integral = w.mean_cosine * w.measure;
    const Real constitutive_residual_integral =
        contact_speed_integral / w.mobility -
        kPinTension * (std::cos(w.angle) * w.measure - dynamic_cosine_integral);
    stage.boundary(w.marker)
        .set("contact_qpoints", w.advancing + w.receding + w.stationary)
        .set("contact_advancing_qpoints", w.advancing)
        .set("contact_receding_qpoints", w.receding)
        .set("contact_stationary_qpoints", w.stationary)
        .set("contact_measure", w.measure)
        .set("contact_dynamic_angle_integral", w.mean_angle * w.measure)
        .set("contact_dynamic_cosine_integral", dynamic_cosine_integral)
        .set("contact_speed_integral", contact_speed_integral)
        .set("contact_speed_squared_integral", w.speed_squared)
        .set("contact_wetted_wall_qpoints", w.wetted_points)
        .set("contact_wetted_wall_measure", w.wetted)
        .set("contact_wall_slip_speed_integral", w.slip_speed)
        .set("contact_wall_slip_speed_squared_integral", w.slip_speed_squared)
        .set("contact_wall_tangential_velocity_integral", w.tangential)
        .set("contact_position_integral", w.position)
        .set("contact_wall_normal_integral", w.normal)
        .set("contact_footprint_direction_integral", w.footprint)
        .set("contact_line_tangent_integral", w.tangent)
        .set("contact_constitutive_residual_integral", constitutive_residual_integral)
        .set("contact_absolute_constitutive_residual_integral",
             std::abs(constitutive_residual_integral) + w.residual_excess);
}

/// The two contact walls of the history pin at step 7 or 8: both mixed, with
/// footprint directions that keep their orientation between the steps.
std::array<PinContactWall, 2> pinContactWalls(bool second_step)
{
    constexpr Real u = kPinUnit;
    if (!second_step) {
        return {PinContactWall{.marker = 11, .angle = kPinAngle11, .mobility = 0.625, .slip_length = 0.15625,
                               .viscosity = 0.0234375, .advancing = 2u, .receding = 3u, .stationary = 4u,
                               .wetted_points = 5u, .measure = 80 * u, .mean_angle = 1.25,
                               .mean_cosine = 0.3046875, .mean_speed = 0.0546875, .speed_squared = 0.00048828125,
                               .residual_excess = 0.001953125, .wetted = 104 * u, .slip_speed = 20 * u,
                               .slip_speed_squared = 8 * u, .tangential = {{15 * u, -6 * u, 1 * u}},
                               .position = {{24 * u, 41 * u, 7 * u}}, .normal = {{11 * u, -71 * u, 3 * u}},
                               .footprint = {{69 * u, 9 * u, -2 * u}}, .tangent = {{-5 * u, 17 * u, 74 * u}}},
                PinContactWall{.marker = 13, .angle = kPinAngle13, .mobility = 0.875, .slip_length = 0.21875,
                               .viscosity = 0.0390625, .advancing = 6u, .receding = 1u, .stationary = 3u,
                               .wetted_points = 2u, .measure = 88 * u, .mean_angle = 2.125,
                               .mean_cosine = -0.4921875, .mean_speed = -0.0390625,
                               .speed_squared = 0.0003662109375, .residual_excess = 0.0029296875, .wetted = 120 * u,
                               .slip_speed = 26 * u, .slip_speed_squared = 11 * u,
                               .tangential = {{-19 * u, 7 * u, 3 * u}}, .position = {{57 * u, 13 * u, 5 * u}},
                               .normal = {{-77 * u, 2 * u, -9 * u}}, .footprint = {{-6 * u, 83 * u, 4 * u}},
                               .tangent = {{21 * u, -1 * u, 79 * u}}}};
    }
    return {PinContactWall{.marker = 11, .angle = kPinAngle11, .mobility = 0.625, .slip_length = 0.15625,
                           .viscosity = 0.0234375, .advancing = 3u, .receding = 2u, .stationary = 5u,
                           .wetted_points = 4u, .measure = 84 * u, .mean_angle = 1.3125, .mean_cosine = 0.2578125,
                           .mean_speed = 0.0703125, .speed_squared = 0.0006103515625, .residual_excess = 0.0013671875,
                           .wetted = 98 * u, .slip_speed = 18 * u, .slip_speed_squared = 7 * u,
                           .tangential = {{13 * u, -5 * u, 2 * u}}, .position = {{29 * u, 37 * u, 6 * u}},
                           .normal = {{10 * u, -76 * u, 1 * u}}, .footprint = {{73 * u, 12 * u, -3 * u}},
                           .tangent = {{-4 * u, 15 * u, 78 * u}}},
            PinContactWall{.marker = 13, .angle = kPinAngle13, .mobility = 0.875, .slip_length = 0.21875,
                           .viscosity = 0.0390625, .advancing = 4u, .receding = 5u, .stationary = 1u,
                           .wetted_points = 3u, .measure = 92 * u, .mean_angle = 2.0, .mean_cosine = -0.4140625,
                           .mean_speed = -0.0234375, .speed_squared = 0.0002685546875,
                           .residual_excess = 0.00244140625, .wetted = 116 * u, .slip_speed = 22 * u,
                           .slip_speed_squared = 9 * u, .tangential = {{-16 * u, 9 * u, -1 * u}},
                           .position = {{51 * u, 19 * u, 4 * u}}, .normal = {{-81 * u, 3 * u, -7 * u}},
                           .footprint = {{-8 * u, 85 * u, 2 * u}}, .tangent = {{18 * u, -2 * u, 83 * u}}}};
}

/// The accepted record of the history pin's interface at step 7 (accepted at
/// 0.8125, a generalized-alpha stage with rho_inf = 0.5) or step 8 (0.875,
/// rho_inf = 0.4, the backward-Euler work and the kinematics of both contact
/// walls against @p previous).  Every channel the declaration names is
/// present; the walls are the two configured Young walls and wall 17, which
/// has no Young coefficient.  The active-volume, dissipation and
/// exterior-pressure measures lie one or two ulps from the record's, and the
/// backward-Euler endpoint kinetic energy one ulp from the energy's.
svmp::FE::level_set::FunctionalGroupRecord pinHistoryState(
    const DistinctValueFunctionalSystem& pin,
    bool second_step,
    const svmp::FE::level_set::FunctionalGroupRecord* previous)
{
    constexpr Real u = kPinUnit;
    const std::uint64_t step = second_step ? 8u : 7u;
    const Real accepted_time = second_step ? 0.875 : 0.8125;
    const Real dt = 0.0625;
    const std::uint64_t snapshot = second_step ? 102u : 101u;
    svmp::Physics::test::FunctionalGroupRecordBuilder accepted(pinOwnerDeclaration(pin),
                                                               pin.revision(second_step ? 73u : 72u, snapshot),
                                                               /*cut_topology_revision=*/second_step ? 112u : 111u);
    accepted.pruned(!second_step);
    // The walls: marker, declared angle (none for wall 17), wetted area, contact measure and their variations.
    struct PinWall {
        int marker;
        std::optional<Real> angle;
        Real wetted_wall_area;
        Real contact_measure;
        Real wetted_wall_area_power;
    };
    const std::array<PinWall, 3> walls{{{11, kPinAngle11, 112 * u, 56 * u, 8 * u},
                                        {13, kPinAngle13, 144 * u, 72 * u, -12 * u},
                                        {17, std::nullopt, 48 * u, 24 * u, 7 * u}}};
    const Real liquid_volume = 0.3125;
    const Real liquid_gas_area = 0.4375;
    Real wetted_wall_area = 0.0;
    Real contact_measure = 0.0;
    Real young_wall_energy = 0.0;
    Real wetted_wall_area_power = 0.0;
    Real young_wall_energy_power = 0.0;
    for (const auto& wall : walls) {
        const Real young = wall.angle.has_value()
                               ? -kPinTension * std::cos(*wall.angle) * wall.wetted_wall_area
                               : Real{0.0};
        const Real young_power = wall.angle.has_value()
                                     ? -kPinTension * std::cos(*wall.angle) * wall.wetted_wall_area_power
                                     : Real{0.0};
        accepted.boundary(wall.marker)
            .set("wall_wetted_area", wall.wetted_wall_area)
            .set("wall_contact_measure", wall.contact_measure)
            .set("wall_young_energy", young)
            .set("wall_wetted_area_power", wall.wetted_wall_area_power)
            .set("wall_young_energy_power", young_power);
        wetted_wall_area += wall.wetted_wall_area;
        contact_measure += wall.contact_measure;
        young_wall_energy += young;
        wetted_wall_area_power += wall.wetted_wall_area_power;
        young_wall_energy_power += young_power;
    }
    const Real liquid_gas_surface_energy = kPinTension * liquid_gas_area;
    const Real volume_constraint_potential = kPinMultiplier * liquid_volume;
    accepted.set("liquid_volume", liquid_volume)
        .set("liquid_gas_area", liquid_gas_area)
        .set("wetted_wall_area", wetted_wall_area)
        .set("contact_measure", contact_measure)
        .set("liquid_gas_surface_energy", liquid_gas_surface_energy)
        .set("young_wall_energy", young_wall_energy)
        .set("volume_constraint_potential", volume_constraint_potential)
        .set("total_potential", liquid_gas_surface_energy + young_wall_energy + volume_constraint_potential);

    const Real liquid_volume_power = 24 * u;
    const Real liquid_gas_area_power = 34 * u;
    const Real liquid_gas_surface_energy_power = kPinTension * liquid_gas_area_power;
    const Real volume_constraint_power = kPinMultiplier * liquid_volume_power;
    accepted.group("endpoint_functional_power")
        .set("endpoint_liquid_volume_power", liquid_volume_power)
        .set("endpoint_liquid_gas_area_power", liquid_gas_area_power)
        .set("endpoint_wetted_wall_area_power", wetted_wall_area_power)
        .set("endpoint_liquid_gas_surface_energy_power", liquid_gas_surface_energy_power)
        .set("endpoint_young_wall_energy_power", young_wall_energy_power)
        .set("endpoint_volume_constraint_power", volume_constraint_power)
        .set("endpoint_total_functional_power",
             liquid_gas_surface_energy_power + young_wall_energy_power + volume_constraint_power);
    accepted.group("active_volume_energy")
        .set("active_volume_qpoints", 6u)
        .set("active_volume_liquid_measure", std::nextafter(Real{0.3125}, Real{1.0}))
        .set("kinetic_energy", 0.40625)
        .set("gravitational_energy", -1.15625)
        .set("gravitational_potential_power", 0.28125)
        .set("active_volume_total_energy", 0.40625 + -1.15625);
    accepted.group("active_volume_dissipation")
        .set("active_volume_dissipation_qpoints", 6u)
        .set("active_volume_dissipation_liquid_measure",
             std::nextafter(std::nextafter(Real{0.3125}, Real{1.0}), Real{1.0}))
        .set("bulk_viscous_dissipation_rate", 53 * u);
    accepted.group("external_pressure_power")
        .set("exterior_pressure_surface_qpoints", 12u)
        .set("exterior_pressure_surface_area", std::nextafter(Real{0.4375}, Real{1.0}))
        .set("exterior_pressure_outward_liquid_flux_rate", 0.09375)
        .set("exterior_pressure_power", -1.625 * 0.09375);
    if (second_step) {
        const Real kinetic_before = 0.21875;
        const Real kinetic_after = std::nextafter(Real{0.40625}, Real{1.0});
        const Real time_discretization_loss = 28 * u;
        const Real kinetic_change = kinetic_after - kinetic_before;
        const Real inertia_work = kinetic_change + time_discretization_loss;
        accepted.group("endpoint_difference")
            .set("backward_euler_previous_velocity_revision", 91u)
            .set("backward_euler_endpoint_velocity_revision", 92u)
            .set("endpoint_difference_qpoints", 6u)
            .set("endpoint_difference_liquid_measure", 0.3125)
            .set("backward_euler_kinetic_before_on_endpoint_domain", kinetic_before)
            .set("backward_euler_kinetic_after", kinetic_after)
            .set("backward_euler_kinetic_change_on_endpoint_domain", kinetic_change)
            .set("backward_euler_step_integrated_inertia_work", inertia_work)
            .set("backward_euler_time_discretization_loss", time_discretization_loss)
            .set("backward_euler_kinetic_identity_residual", inertia_work - kinetic_change - time_discretization_loss)
            .set("energy_law_kinetic_after_on_sample_domain", kinetic_after)
            .set("energy_law_energy_after", kinetic_after)
            .set("energy_law_energy_before", kinetic_before)
            .set("energy_law_remainder", time_discretization_loss)
            .set("energy_law_pairing_sum_square", Real{0.0625} + inertia_work)
            .set("energy_law_pairing_difference_square", Real{0.0625})
            .set("energy_law_identity_left", Real{0.0625} + inertia_work + kinetic_before)
            .set("energy_law_kinetic_transport_input", kinetic_before)
            .set("energy_law_sample_qpoints", 6u);
    }
    svmp::Physics::test::InterfaceStageBuilder contact({
        .stage_level = svmp::FE::timestepping::test::issuedParameterLevel(
            second_step ? 0.4 : 0.5,
            {.step = step, .attempt = 0u, .start = accepted_time - dt, .end = accepted_time, .dt = dt}),
        .previous_state_revision = second_step ? 123u : 121u,
        .endpoint_state_revision = second_step ? 63u : 61u,
        .stage_state_revision = second_step ? 132u : 131u,
        .geometry_revision = pin.revision(second_step ? 152u : 151u, second_step ? 142u : 141u),
    });
    for (const auto& wall : pinContactWalls(second_step)) {
        pinContactWall(contact, wall);
    }
    auto stage = contact.build();
    svmp::FE::level_set::finalizeInterfaceStage(stage, pinOwnerDeclaration(pin));
    if (previous != nullptr) {
        accepted.secants(svmp::Physics::test::centroidSecants(*previous, step, stage));
    }
    accepted.stage(std::move(stage));
    return accepted.build();
}

} // namespace

// Map entry R2.11 with a value of its own in every field of each line, on the
// hand-built record before it prints from a layout (F3.5d).  The bulk
// declaration (negative active side) owns the active-volume energy and has a
// Ren-E and a prescribed-angle contact wall; the exterior declaration
// (positive active side) has exterior-pressure power and one Ren-E contact
// wall.  Repeats: the enabled/disabled words, each pair of the four switches
// differing on one of the two lines; a contact wall's angle equals its Young
// wall's (a check of the declaration), on another line.
TEST(FunctionalRecords, DeclarationRecordPrintsEachFieldFromItsOwnValue)
{
    DistinctValueFunctionalSystem pin;
    const auto bulk =
        svmp::Physics::test::FunctionalGroupDeclarationBuilder(23, pin.phi, "pin_bulk", "FunctionalRecordsPin.Bulk")
            .velocityField(pin.velocity)
            .side(CutIntegrationSide::Negative)
            .coefficient("surface_tension", Real{0.0703125})
            .coefficient("volume_multiplier", Real{0.4375})
            .wall(7, 0.9375)
            .wall(9, 1.3125)
            .wall(12, 2.4375)
            .contactWall(7, 0.9375, fs::FreeSurfaceContactLaw::DynamicRenE, 0.75, 0.0625, 0.03125)
            .contactWall(12, 2.4375, fs::FreeSurfaceContactLaw::PrescribedAngle, std::nullopt, 0.1875, 0.015625)
            .enable("active_volume_energy")
            .coefficient("density", Real{1.5})
            .coefficient("gravitational_acceleration", svmp::FE::params::Vector3{{0.25, -9.75, 0.5}})
            .coefficient("gravitational_reference_point", svmp::FE::params::Vector3{{0.125, 0.625, -0.875}})
            .enable("static_conservative_body_force_complete")
            .enable("endpoint_functional_power")
            .select(fs::FreeSurfaceCapillaryBalanceMethod::DiscreteEnergyVolumeStationarity,
                    fs::FreeSurfaceCapillaryBalanceQualification::PrerequisiteOnly)
            .build();
    const auto exterior =
        svmp::Physics::test::FunctionalGroupDeclarationBuilder(31, pin.phi, "pin_exterior", "FunctionalRecordsPin.Exterior")
            .velocityField(pin.velocity)
            .side(CutIntegrationSide::Positive)
            .coefficient("surface_tension", Real{0.15625})
            .coefficient("volume_multiplier", Real{-0.25})
            .wall(3, 0.6875)
            .wall(6, 1.8125)
            .contactWall(6, 1.8125, fs::FreeSurfaceContactLaw::DynamicRenE, 1.25, 0.09375, 0.046875)
            .enable("external_pressure_power")
            .coefficient("external_pressure", Real{1.75})
            .enable("endpoint_functional_power")
            .select(fs::FreeSurfaceCapillaryBalanceMethod::DiscreteEnergyVolumeStationarity,
                    fs::FreeSurfaceCapillaryBalanceQualification::PrerequisiteOnly)
            .build();
    const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        declareFunctionalGroup(pin.system, bulk);
        declareFunctionalGroup(pin.system, exterior);
    });
    std::vector<std::string> expected{
        "[INFO] FunctionalRecords: declared free-surface functional "
            "diagnostic=free_surface_discrete_functional_declaration interface_marker=23 level_set_field=4 "
            "velocity_field=5 geometry_domain_id='pin_bulk' liquid_side=Negative surface_tension=0.0703125 "
            "volume_multiplier=0.4375 young_wall_count=3 contact_stage_count=2 active_volume_energy=enabled "
            "static_conservative_body_force_complete=1 active_volume_dissipation=disabled "
            "external_pressure_power=disabled endpoint_functional_power=enabled "
            "capillary_balance_method=discrete_energy_volume_stationarity "
            "capillary_balance_qualification=prerequisite_only owner='FunctionalRecordsPin.Bulk' "
            "active_volume_density=1.5 gravitational_acceleration=(0.25,-9.75,0.5) "
            "gravitational_reference_point=(0.125,0.625,-0.875)",
        "[INFO] FunctionalRecords: declared free-surface functional diagnostic=free_surface_wall_declaration "
            "interface_marker=23 young_wall_marker=7 equilibrium_contact_angle_radians=0.9375",
        "[INFO] FunctionalRecords: declared free-surface functional diagnostic=free_surface_wall_declaration "
            "interface_marker=23 young_wall_marker=9 equilibrium_contact_angle_radians=1.3125",
        "[INFO] FunctionalRecords: declared free-surface functional diagnostic=free_surface_wall_declaration "
            "interface_marker=23 young_wall_marker=12 equilibrium_contact_angle_radians=2.4375",
        "[INFO] FunctionalRecords: declared free-surface functional "
            "diagnostic=free_surface_contact_stage_wall_declaration interface_marker=23 contact_stage_marker=7 "
            "contact_stage_law=DynamicRenE contact_stage_equilibrium_angle_radians=0.9375 "
            "contact_stage_mobility=0.75 contact_stage_slip_length=0.0625 contact_stage_viscosity=0.03125",
        "[INFO] FunctionalRecords: declared free-surface functional "
            "diagnostic=free_surface_contact_stage_wall_declaration interface_marker=23 contact_stage_marker=12 "
            "contact_stage_law=PrescribedAngle contact_stage_equilibrium_angle_radians=2.4375 "
            "contact_stage_mobility=0 contact_stage_slip_length=0.1875 contact_stage_viscosity=0.015625",
        "[INFO] FunctionalRecords: declared free-surface functional "
            "diagnostic=free_surface_discrete_functional_declaration interface_marker=31 level_set_field=4 "
            "velocity_field=5 geometry_domain_id='pin_exterior' liquid_side=Positive surface_tension=0.15625 "
            "volume_multiplier=-0.25 young_wall_count=2 contact_stage_count=1 active_volume_energy=disabled "
            "static_conservative_body_force_complete=0 active_volume_dissipation=disabled "
            "external_pressure_power=enabled endpoint_functional_power=enabled "
            "capillary_balance_method=discrete_energy_volume_stationarity "
            "capillary_balance_qualification=prerequisite_only owner='FunctionalRecordsPin.Exterior'",
        "[INFO] FunctionalRecords: declared free-surface functional diagnostic=free_surface_wall_declaration "
            "interface_marker=31 young_wall_marker=3 equilibrium_contact_angle_radians=0.6875",
        "[INFO] FunctionalRecords: declared free-surface functional diagnostic=free_surface_wall_declaration "
            "interface_marker=31 young_wall_marker=6 equilibrium_contact_angle_radians=1.8125",
        "[INFO] FunctionalRecords: declared free-surface functional "
            "diagnostic=free_surface_contact_stage_wall_declaration interface_marker=31 contact_stage_marker=6 "
            "contact_stage_law=DynamicRenE contact_stage_equilibrium_angle_radians=1.8125 "
            "contact_stage_mobility=1.25 contact_stage_slip_length=0.09375 contact_stage_viscosity=0.046875",
    };
    if (svmp::FE::rank_log::oopShouldLog()) {
        expected.emplace_back(kConsoleLineAfterPrecisionChange);
    }
    EXPECT_EQ(lines, expected);
}

// Map entry R2.6 with a value of its own in every field of each line, on the
// hand-built record before it prints from a layout (F3.5d): two accepted
// steps of one interface with every optional channel, three walls (one
// without a Young coefficient) and two mixed Ren-E contact walls, the second
// step with the backward-Euler work, an extension map and the kinematics of
// both contact walls.  Repeats, each required by a check of the record: the
// step and dt of the stage parameters, the stage fraction and alpha_f, the
// contact-stage endpoint revision and the pre-maintenance endpoint revision,
// the active-volume energy's and dissipation's quadrature point counts, and
// a contact wall's mean speed and its kinematics' fluid speed.
TEST(FunctionalRecords, HistoryRecordPrintsEachFieldFromItsOwnValue)
{
    DistinctValueFunctionalSystem pin;
    declareFunctionalGroup(pin.system, pinOwnerDeclaration(pin));
    ASSERT_NO_THROW(pin.system.setup({}));
    const std::vector<svmp::FE::level_set::FunctionalGroupRecord> first{pinHistoryState(pin, false, nullptr)};
    std::vector<svmp::FE::level_set::FunctionalGroupRecord> second;
    const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        ASSERT_NO_THROW(recordFunctionalGroups(pin.system, 7u, 0.8125, 0.0625, 61u, 62u, first));
        const auto history = acceptedGroupHistory(pin.system);
        ASSERT_EQ(history.size(), 1u);
        second = {pinHistoryState(pin, true, &history.front())};
        ASSERT_NO_THROW(
            recordFunctionalGroups(pin.system, 8u, 0.875, 0.0625, 63u, 64u, second, 65u));
    });
    ASSERT_EQ(second.size(), 1u);
    ASSERT_EQ(second.front().centroid_secants.size(), 2u);
    std::vector<std::string> expected{
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_discrete_functional_history accepted_step=7 accepted_time=0.8125 dt=0.0625 "
            "pre_maintenance_endpoint_state_revision=61 state_revision=62 extension_map_revision_available=false "
            "extension_map_revision=0 interface_marker=37 level_set_field=4 velocity_field=5 "
            "capillary_balance_method=discrete_energy_volume_stationarity "
            "capillary_balance_qualification=prerequisite_only geometry_source_id='field:4' "
            "geometry_domain_id='pin_owner' geometry_isovalue=0.03125 source_layout_revision=71 "
            "source_value_revision=72 mesh_geometry_revision=74 mesh_topology_revision=75 ownership_revision=76 "
            "numbering_revision=77 quadrature_policy_key=78 snapshot_revision=101 cut_topology_revision=111 "
            "geometry_pruning_occurred=true liquid_side=Positive surface_tension=0.0859375 volume_multiplier=-0.375 "
            "liquid_volume=0.3125 liquid_gas_area=0.4375 wetted_wall_area=0.296875 contact_measure=0.1484375 "
            "liquid_gas_surface_energy=0.03759765625 young_wall_energy=0.002190464006947022 "
            "volume_constraint_potential=-0.1171875 total_potential=-0.07739937974305297 wall_count=3 "
            "owner='FunctionalRecordsPin.Owner' endpoint_liquid_volume_power=0.0234375 "
            "endpoint_liquid_gas_area_power=0.033203125 endpoint_wetted_wall_area_power=0.0029296875 "
            "endpoint_liquid_gas_surface_energy_power=0.0028533935546875 "
            "endpoint_young_wall_energy_power=-0.0007265560745525945 endpoint_volume_constraint_power=-0.0087890625 "
            "endpoint_total_functional_power=-0.006662225019865095 active_volume_qpoints=6 "
            "active_volume_liquid_measure=0.31250000000000006 kinetic_energy=0.40625 gravitational_energy=-1.15625 "
            "gravitational_potential_power=0.28125 active_volume_total_energy=-0.75 "
            "active_volume_dissipation_qpoints=6 active_volume_dissipation_liquid_measure=0.3125000000000001 "
            "bulk_viscous_dissipation_rate=0.0517578125 exterior_pressure_surface_qpoints=12 "
            "exterior_pressure_surface_area=0.43750000000000006 exterior_pressure_outward_liquid_flux_rate=0.09375 "
            "exterior_pressure=1.625 exterior_pressure_power=-0.15234375 contact_stage_time=0.7916666666666666 "
            "contact_stage_alpha_f=0.6666666666666666 contact_stage_previous_state_revision=121 "
            "contact_stage_endpoint_state_revision=61 contact_stage_state_revision=131 "
            "contact_stage_snapshot_revision=141 contact_stage_source_value_revision=151 "
            "contact_stage_measure=0.1640625 contact_stage_wetted_wall_measure=0.21875 "
            "contact_stage_line_friction_dissipation=0.0011997767857142858 "
            "contact_stage_wall_slip_dissipation=0.003090122767857143 "
            "contact_stage_total_dissipation=0.004289899553571429 "
            "contact_stage_generalized_alpha_alpha_m=0.8333333333333334 "
            "contact_stage_generalized_alpha_alpha_f=0.6666666666666666 "
            "contact_stage_generalized_alpha_gamma=0.6666666666666669 contact_stage_generalized_alpha_dt=0.0625",
        "[INFO] FunctionalRecords: accepted free-surface functionals diagnostic=free_surface_wall_history "
            "accepted_step=7 interface_marker=37 wall_marker=11 wall_equilibrium_contact_angle_radians=1.1875 "
            "wall_wetted_area=0.109375 wall_contact_measure=0.0546875 wall_young_energy=-0.0035151894010606757",
        "[INFO] FunctionalRecords: accepted free-surface functionals diagnostic=free_surface_wall_history "
            "accepted_step=7 interface_marker=37 wall_marker=13 wall_equilibrium_contact_angle_radians=2.0625 "
            "wall_wetted_area=0.140625 wall_contact_measure=0.0703125 wall_young_energy=0.005705653408007698",
        "[INFO] FunctionalRecords: accepted free-surface functionals diagnostic=free_surface_wall_history "
            "accepted_step=7 interface_marker=37 wall_marker=17 wall_equilibrium_contact_angle_radians=none "
            "wall_wetted_area=0.046875 wall_contact_measure=0.0234375 wall_young_energy=0",
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_contact_stage_wall_history accepted_step=7 interface_marker=37 "
            "contact_wall_marker=11 contact_law=DynamicRenE contact_equilibrium_angle_radians=1.1875 "
            "contact_mobility=0.625 contact_slip_length=0.15625 contact_dynamic_viscosity=0.0234375 "
            "contact_qpoints=9 contact_advancing_qpoints=2 contact_receding_qpoints=3 contact_stationary_qpoints=4 "
            "contact_measure=0.078125 contact_motion=Mixed contact_line_friction_dissipation=0.00078125 "
            "contact_speed_squared_integral=0.00048828125 contact_wetted_wall_qpoints=5 "
            "contact_wetted_wall_measure=0.1015625 contact_wall_slip_speed_integral=0.01953125 "
            "contact_wall_slip_speed_squared_integral=0.0078125 contact_wall_slip_dissipation=0.001171875 "
            "contact_geometric_kinematics_available=false contact_mean_dynamic_angle_radians=1.25 "
            "contact_mean_dynamic_cosine=0.3046875 contact_mean_speed=0.0546875 "
            "contact_mean_constitutive_residual=0.08154520750726668 "
            "contact_mean_absolute_constitutive_residual=0.10654520750726669 "
            "contact_mean_wall_slip_speed=0.19230769230769232 contact_mean_position_0=0.30000000000000004 "
            "contact_mean_wall_normal_0=0.1375 contact_mean_footprint_direction_0=0.8625 "
            "contact_mean_contact_line_tangent_0=-0.0625 contact_mean_wall_tangential_velocity_0=0.14423076923076925 "
            "contact_mean_position_1=0.5125000000000001 contact_mean_wall_normal_1=-0.8875000000000001 "
            "contact_mean_footprint_direction_1=0.1125 contact_mean_contact_line_tangent_1=0.21250000000000002 "
            "contact_mean_wall_tangential_velocity_1=-0.057692307692307696 "
            "contact_mean_position_2=0.08750000000000001 contact_mean_wall_normal_2=0.037500000000000006 "
            "contact_mean_footprint_direction_2=-0.025 contact_mean_contact_line_tangent_2=0.925 "
            "contact_mean_wall_tangential_velocity_2=0.009615384615384616",
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_contact_stage_wall_history accepted_step=7 interface_marker=37 "
            "contact_wall_marker=13 contact_law=DynamicRenE contact_equilibrium_angle_radians=2.0625 "
            "contact_mobility=0.875 contact_slip_length=0.21875 contact_dynamic_viscosity=0.0390625 "
            "contact_qpoints=10 contact_advancing_qpoints=6 contact_receding_qpoints=1 contact_stationary_qpoints=3 "
            "contact_measure=0.0859375 contact_motion=Mixed contact_line_friction_dissipation=0.0004185267857142857 "
            "contact_speed_squared_integral=0.0003662109375 contact_wetted_wall_qpoints=2 "
            "contact_wetted_wall_measure=0.1171875 contact_wall_slip_speed_integral=0.025390625 "
            "contact_wall_slip_speed_squared_integral=0.0107421875 "
            "contact_wall_slip_dissipation=0.001918247767857143 contact_geometric_kinematics_available=false "
            "contact_mean_dynamic_angle_radians=2.125 contact_mean_dynamic_cosine=-0.4921875 "
            "contact_mean_speed=-0.0390625 contact_mean_constitutive_residual=-0.04636668507827462 "
            "contact_mean_absolute_constitutive_residual=0.08045759416918372 "
            "contact_mean_wall_slip_speed=0.21666666666666667 contact_mean_position_0=0.6477272727272727 "
            "contact_mean_wall_normal_0=-0.875 contact_mean_footprint_direction_0=-0.06818181818181818 "
            "contact_mean_contact_line_tangent_0=0.23863636363636365 "
            "contact_mean_wall_tangential_velocity_0=-0.15833333333333333 "
            "contact_mean_position_1=0.14772727272727273 contact_mean_wall_normal_1=0.022727272727272728 "
            "contact_mean_footprint_direction_1=0.9431818181818182 "
            "contact_mean_contact_line_tangent_1=-0.011363636363636364 "
            "contact_mean_wall_tangential_velocity_1=0.058333333333333334 "
            "contact_mean_position_2=0.05681818181818182 contact_mean_wall_normal_2=-0.10227272727272728 "
            "contact_mean_footprint_direction_2=0.045454545454545456 "
            "contact_mean_contact_line_tangent_2=0.8977272727272727 contact_mean_wall_tangential_velocity_2=0.025",
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_discrete_functional_history accepted_step=8 accepted_time=0.875 dt=0.0625 "
            "pre_maintenance_endpoint_state_revision=63 state_revision=64 extension_map_revision_available=true "
            "extension_map_revision=65 interface_marker=37 level_set_field=4 velocity_field=5 "
            "capillary_balance_method=discrete_energy_volume_stationarity "
            "capillary_balance_qualification=prerequisite_only geometry_source_id='field:4' "
            "geometry_domain_id='pin_owner' geometry_isovalue=0.03125 source_layout_revision=71 "
            "source_value_revision=73 mesh_geometry_revision=74 mesh_topology_revision=75 ownership_revision=76 "
            "numbering_revision=77 quadrature_policy_key=78 snapshot_revision=102 cut_topology_revision=112 "
            "geometry_pruning_occurred=false liquid_side=Positive surface_tension=0.0859375 volume_multiplier=-0.375 "
            "liquid_volume=0.3125 liquid_gas_area=0.4375 wetted_wall_area=0.296875 contact_measure=0.1484375 "
            "liquid_gas_surface_energy=0.03759765625 young_wall_energy=0.002190464006947022 "
            "volume_constraint_potential=-0.1171875 total_potential=-0.07739937974305297 wall_count=3 "
            "owner='FunctionalRecordsPin.Owner' endpoint_liquid_volume_power=0.0234375 "
            "endpoint_liquid_gas_area_power=0.033203125 endpoint_wetted_wall_area_power=0.0029296875 "
            "endpoint_liquid_gas_surface_energy_power=0.0028533935546875 "
            "endpoint_young_wall_energy_power=-0.0007265560745525945 endpoint_volume_constraint_power=-0.0087890625 "
            "endpoint_total_functional_power=-0.006662225019865095 active_volume_qpoints=6 "
            "active_volume_liquid_measure=0.31250000000000006 kinetic_energy=0.40625 gravitational_energy=-1.15625 "
            "gravitational_potential_power=0.28125 active_volume_total_energy=-0.75 "
            "active_volume_dissipation_qpoints=6 active_volume_dissipation_liquid_measure=0.3125000000000001 "
            "bulk_viscous_dissipation_rate=0.0517578125 exterior_pressure_surface_qpoints=12 "
            "exterior_pressure_surface_area=0.43750000000000006 exterior_pressure_outward_liquid_flux_rate=0.09375 "
            "exterior_pressure=1.625 exterior_pressure_power=-0.15234375 "
            "backward_euler_previous_velocity_revision=91 backward_euler_endpoint_velocity_revision=92 "
            "backward_euler_kinetic_before_on_endpoint_domain=0.21875 "
            "backward_euler_kinetic_after=0.40625000000000006 "
            "backward_euler_kinetic_change_on_endpoint_domain=0.18750000000000006 "
            "backward_euler_step_integrated_inertia_work=0.21484375000000006 "
            "backward_euler_time_discretization_loss=0.02734375 backward_euler_kinetic_identity_residual=0 "
            "energy_law_kinetic_after_on_sample_domain=0.40625000000000006 energy_law_energy_after=0.40625000000000006 "
            "energy_law_energy_before=0.21875 energy_law_remainder=0.02734375 "
            "energy_law_pairing_sum_square=0.27734375000000006 energy_law_pairing_difference_square=0.0625 "
            "energy_law_identity_left=0.49609375000000006 energy_law_kinetic_transport_input=0.21875 "
            "energy_law_sample_qpoints=6 contact_stage_time=0.8571428571428571 "
            "contact_stage_alpha_f=0.7142857142857143 "
            "contact_stage_previous_state_revision=123 contact_stage_endpoint_state_revision=63 "
            "contact_stage_state_revision=132 contact_stage_snapshot_revision=142 "
            "contact_stage_source_value_revision=152 contact_stage_measure=0.171875 "
            "contact_stage_wetted_wall_measure=0.208984375 "
            "contact_stage_line_friction_dissipation=0.0012834821428571429 "
            "contact_stage_wall_slip_dissipation=0.0025948660714285718 "
            "contact_stage_total_dissipation=0.0038783482142857144 "
            "contact_stage_generalized_alpha_alpha_m=0.9285714285714287 "
            "contact_stage_generalized_alpha_alpha_f=0.7142857142857143 "
            "contact_stage_generalized_alpha_gamma=0.7142857142857145 contact_stage_generalized_alpha_dt=0.0625",
        "[INFO] FunctionalRecords: accepted free-surface functionals diagnostic=free_surface_wall_history "
            "accepted_step=8 interface_marker=37 wall_marker=11 wall_equilibrium_contact_angle_radians=1.1875 "
            "wall_wetted_area=0.109375 wall_contact_measure=0.0546875 wall_young_energy=-0.0035151894010606757",
        "[INFO] FunctionalRecords: accepted free-surface functionals diagnostic=free_surface_wall_history "
            "accepted_step=8 interface_marker=37 wall_marker=13 wall_equilibrium_contact_angle_radians=2.0625 "
            "wall_wetted_area=0.140625 wall_contact_measure=0.0703125 wall_young_energy=0.005705653408007698",
        "[INFO] FunctionalRecords: accepted free-surface functionals diagnostic=free_surface_wall_history "
            "accepted_step=8 interface_marker=37 wall_marker=17 wall_equilibrium_contact_angle_radians=none "
            "wall_wetted_area=0.046875 wall_contact_measure=0.0234375 wall_young_energy=0",
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_contact_stage_wall_history accepted_step=8 interface_marker=37 "
            "contact_wall_marker=11 contact_law=DynamicRenE contact_equilibrium_angle_radians=1.1875 "
            "contact_mobility=0.625 contact_slip_length=0.15625 contact_dynamic_viscosity=0.0234375 "
            "contact_qpoints=10 contact_advancing_qpoints=3 contact_receding_qpoints=2 contact_stationary_qpoints=5 "
            "contact_measure=0.08203125 contact_motion=Mixed contact_line_friction_dissipation=0.0009765625 "
            "contact_speed_squared_integral=0.0006103515625 contact_wetted_wall_qpoints=4 "
            "contact_wetted_wall_measure=0.095703125 contact_wall_slip_speed_integral=0.017578125 "
            "contact_wall_slip_speed_squared_integral=0.0068359375 contact_wall_slip_dissipation=0.001025390625 "
            "contact_geometric_kinematics_available=true contact_geometric_previous_accepted_step=7 "
            "contact_geometric_previous_accepted_time=0.8125 "
            "contact_geometric_previous_stage_time=0.7916666666666666 "
            "contact_geometric_previous_stage_state_revision=131 contact_geometric_previous_snapshot_revision=141 "
            "contact_geometric_stage_time_interval=0.06547619047619047 "
            "contact_projected_centroid_speed=0.5313447535255149 contact_geometric_mean_fluid_speed=0.0703125 "
            "contact_fluid_minus_geometric_speed=-0.4610322535255149 contact_mean_dynamic_angle_radians=1.3125 "
            "contact_mean_dynamic_cosine=0.2578125 contact_mean_speed=0.0703125 "
            "contact_mean_constitutive_residual=0.10251688719476668 "
            "contact_mean_absolute_constitutive_residual=0.11918355386143334 "
            "contact_mean_wall_slip_speed=0.18367346938775508 contact_mean_position_0=0.34523809523809523 "
            "contact_mean_wall_normal_0=0.11904761904761904 contact_mean_footprint_direction_0=0.869047619047619 "
            "contact_mean_contact_line_tangent_0=-0.047619047619047616 "
            "contact_mean_wall_tangential_velocity_0=0.13265306122448978 "
            "contact_geometric_previous_mean_position_0=0.30000000000000004 "
            "contact_geometric_projection_direction_0=0.9887222335323392 contact_mean_position_1=0.44047619047619047 "
            "contact_mean_wall_normal_1=-0.9047619047619047 contact_mean_footprint_direction_1=0.14285714285714285 "
            "contact_mean_contact_line_tangent_1=0.17857142857142855 "
            "contact_mean_wall_tangential_velocity_1=-0.0510204081632653 "
            "contact_geometric_previous_mean_position_1=0.5125000000000001 "
            "contact_geometric_projection_direction_1=0.14570220711274995 "
            "contact_mean_position_2=0.07142857142857142 contact_mean_wall_normal_2=0.011904761904761904 "
            "contact_mean_footprint_direction_2=-0.03571428571428571 "
            "contact_mean_contact_line_tangent_2=0.9285714285714285 "
            "contact_mean_wall_tangential_velocity_2=0.02040816326530612 "
            "contact_geometric_previous_mean_position_2=0.08750000000000001 "
            "contact_geometric_projection_direction_2=-0.03462963703672941",
        "[INFO] FunctionalRecords: accepted free-surface functionals "
            "diagnostic=free_surface_contact_stage_wall_history accepted_step=8 interface_marker=37 "
            "contact_wall_marker=13 contact_law=DynamicRenE contact_equilibrium_angle_radians=2.0625 "
            "contact_mobility=0.875 contact_slip_length=0.21875 contact_dynamic_viscosity=0.0390625 "
            "contact_qpoints=10 contact_advancing_qpoints=4 contact_receding_qpoints=5 contact_stationary_qpoints=1 "
            "contact_measure=0.08984375 contact_motion=Mixed contact_line_friction_dissipation=0.0003069196428571429 "
            "contact_speed_squared_integral=0.0002685546875 contact_wetted_wall_qpoints=3 "
            "contact_wetted_wall_measure=0.11328125 contact_wall_slip_speed_integral=0.021484375 "
            "contact_wall_slip_speed_squared_integral=0.0087890625 "
            "contact_wall_slip_dissipation=0.0015694754464285715 contact_geometric_kinematics_available=true "
            "contact_geometric_previous_accepted_step=7 contact_geometric_previous_accepted_time=0.8125 "
            "contact_geometric_previous_stage_time=0.7916666666666666 "
            "contact_geometric_previous_stage_state_revision=131 contact_geometric_previous_snapshot_revision=141 "
            "contact_geometric_stage_time_interval=0.06547619047619047 "
            "contact_projected_centroid_speed=1.0051815031414209 contact_geometric_mean_fluid_speed=-0.0234375 "
            "contact_fluid_minus_geometric_speed=-1.0286190031414209 contact_mean_dynamic_angle_radians=2 "
            "contact_mean_dynamic_cosine=-0.4140625 contact_mean_speed=-0.0234375 "
            "contact_mean_constitutive_residual=-0.021795675033631768 "
            "contact_mean_absolute_constitutive_residual=0.04896958807711002 "
            "contact_mean_wall_slip_speed=0.1896551724137931 contact_mean_position_0=0.5543478260869565 "
            "contact_mean_wall_normal_0=-0.8804347826086957 contact_mean_footprint_direction_0=-0.08695652173913043 "
            "contact_mean_contact_line_tangent_0=0.19565217391304346 "
            "contact_mean_wall_tangential_velocity_0=-0.13793103448275862 "
            "contact_geometric_previous_mean_position_0=0.6477272727272727 "
            "contact_geometric_projection_direction_0=-0.08285898534968104 "
            "contact_mean_position_1=0.20652173913043478 contact_mean_wall_normal_1=0.03260869565217391 "
            "contact_mean_footprint_direction_1=0.9239130434782609 "
            "contact_mean_contact_line_tangent_1=-0.021739130434782608 "
            "contact_mean_wall_tangential_velocity_1=0.07758620689655173 "
            "contact_geometric_previous_mean_position_1=0.14772727272727273 "
            "contact_geometric_projection_direction_1=0.9959208982543345 "
            "contact_mean_position_2=0.043478260869565216 contact_mean_wall_normal_2=-0.07608695652173914 "
            "contact_mean_footprint_direction_2=0.021739130434782608 "
            "contact_mean_contact_line_tangent_2=0.9021739130434783 "
            "contact_mean_wall_tangential_velocity_2=-0.008620689655172414 "
            "contact_geometric_previous_mean_position_2=0.05681818181818182 "
            "contact_geometric_projection_direction_2=0.03572048385871549",
    };
    if (svmp::FE::rank_log::oopShouldLog()) {
        expected.emplace_back(kConsoleLineAfterPrecisionChange);
    }
    EXPECT_EQ(lines, expected);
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
        declareFunctionalGroup(golden.system, golden.ownerDeclaration());
        declareFunctionalGroup(golden.system, golden.plainDeclaration());
        ASSERT_NO_THROW(golden.system.setup({}));
        ASSERT_NO_THROW(
            recordFunctionalGroups(golden.system, 1u, 0.35, 0.05, 13u, 13u, goldenStates(golden, false, nullptr)));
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
