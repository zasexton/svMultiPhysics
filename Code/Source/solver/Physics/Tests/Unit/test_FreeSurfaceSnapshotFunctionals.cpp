#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Tests/Support/FunctionalGroupRecordBuilder.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "FE/Tests/Support/QuadCutSnapshotFixture.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <numbers>
#include <vector>

namespace {
namespace FE = svmp::FE;
namespace interfaces = FE::interfaces;
namespace free_surface = svmp::Physics::formulations::navier_stokes::free_surface;
namespace test = svmp::Physics::test;
using namespace FE::testing::quad_cut;
using test::rowHolds;
using test::rowValue;
using StageTotal = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceContactStageChannel;
using StageWall = svmp::Physics::formulations::navier_stokes::post::FreeSurfaceContactStageBoundaryChannel;

/// The rank-local contact stage block of @p declaration on @p snapshot with @p velocity (the stage harness's local
/// step, FE::level_set::sampleInterfaceStage).
FE::level_set::AcceptedInterfaceStage localContactState(const FE::interfaces::LevelSetGeometrySnapshot& snapshot,
                                                        const FE::level_set::FunctionalGroupDeclaration& declaration,
                                                        const FE::interfaces::SnapshotVectorEvaluator& velocity)
{
    return FE::level_set::sampleInterfaceStage(snapshot, declaration, velocity);
}

/// The declaration of interface 104 with the contact wall 10 under @p law (mobility: none unless given), the given
/// slip length and viscosity, surface tension 2 and the active side @p side.
FE::level_set::FunctionalGroupDeclaration contactDeclaration(free_surface::FreeSurfaceContactLaw law,
                                                             std::optional<FE::Real> mobility, FE::Real slip_length,
                                                             FE::Real dynamic_viscosity,
                                                             FE::geometry::CutIntegrationSide side =
                                                                 FE::geometry::CutIntegrationSide::Negative)
{
    return test::FunctionalGroupDeclarationBuilder(104, FE::FieldId{0}, "snapshot_functionals",
                                                   "FreeSurfaceSnapshotFunctionals.Contact")
        .side(side)
        .coefficient("surface_tension", FE::Real{2.0})
        .coefficient("volume_multiplier", FE::Real{3.0})
        .wall(10, std::acos(FE::Real{0.5}))
        .contactWall(10, std::acos(FE::Real{0.5}), law, mobility, slip_length, dynamic_viscosity)
        .build();
}
}

TEST(FreeSurfaceSnapshotFunctionals, EvaluatesContactMotionAndValidatesWallLawsOnBothSides)
{
    constexpr int interface_marker = 104;
    constexpr int wall_marker = 10;
    const SingleQuadBoundaryMesh mesh(wall_marker);
    const auto snapshot = verticalCutSnapshot(mesh, interface_marker, wall_marker);
    ASSERT_TRUE(snapshot);
    // The interface bisects the unit square and meets its bottom edge once.
    constexpr FE::Real expected_negative_wall_area = 0.5;
    constexpr FE::Real expected_contact_measure = 1.0;
    // The owned rules the declared measures integrate (D49 E4: the values are declared measured 0-forms); the record's
    // walls are the declared wall and every wall the snapshot's liquid side touches (the FE records' layout,
    // FE::level_set::functionalGroupLayouts, tested in FE).
    EXPECT_NEAR(ownedRuleMeasure(
                    *snapshot,
                    interfaces::LevelSetGeometryRuleRole::NegativeVolume),
                snapshot->ledger().owned_retained_negative_physical_volume,
                1.0e-14);
    EXPECT_NEAR(ownedRuleMeasure(
                    *snapshot,
                    interfaces::LevelSetGeometryRuleRole::Interface),
                snapshot->ledger().interface_physical_measure,
                1.0e-14);
    EXPECT_NEAR(ownedRuleMeasure(
                    *snapshot,
                    interfaces::LevelSetGeometryRuleRole::NegativeExteriorBoundary,
                    10),
                expected_negative_wall_area,
                1.0e-14);
    EXPECT_NEAR(ownedRuleMeasure(
                    *snapshot,
                    interfaces::LevelSetGeometryRuleRole::Contact,
                    10),
                expected_contact_measure,
                1.0e-14);
    const std::array<int, 1> declared_walls{wall_marker};
    EXPECT_EQ(interfaces::activeSideBoundaryMarkers(*snapshot, FE::geometry::CutIntegrationSide::Negative,
                                                    declared_walls, {}),
              std::vector<int>{wall_marker});
    constexpr FE::Real surface_tension = 2.0;

    interfaces::SnapshotVectorEvaluator velocity;
    velocity.value = [](FE::GlobalIndex,
                        const std::array<FE::Real, 3>&,
                        const FE::geometry::CutQuadratureProvenance&) {
        return std::array<FE::Real, 3>{{0.25, 0.0, 0.0}};
    };
    const auto dynamic_contact = localContactState(
        *snapshot,
        contactDeclaration(free_surface::FreeSurfaceContactLaw::DynamicRenE, FE::Real{0.5}, FE::Real{0.2},
                           FE::Real{0.4}),
        velocity);
    ASSERT_EQ(dynamic_contact.boundaries.size(), 1u);
    const auto& contact = dynamic_contact.boundaries.front().values;
    const auto real = [](const std::vector<FE::RecordValue>& row, std::size_t position) {
        return rowValue<FE::Real>(row, position);
    };
    const auto component = [](const std::vector<FE::RecordValue>& row, std::size_t position, std::size_t k) {
        return rowValue<std::vector<FE::Real>>(row, position).at(k);
    };
    EXPECT_EQ(dynamic_contact.boundaries.front().marker, wall_marker);
    EXPECT_EQ(rowValue<std::uint64_t>(contact, StageWall::contact_qpoints), 1u);
    EXPECT_EQ(rowValue<std::uint64_t>(contact, StageWall::contact_advancing_qpoints), 1u);
    EXPECT_EQ(rowValue<std::uint64_t>(contact, StageWall::contact_receding_qpoints), 0u);
    EXPECT_EQ(rowValue<std::uint64_t>(contact, StageWall::contact_motion),
              static_cast<std::uint64_t>(interfaces::SignCensus::Positive));
    EXPECT_NEAR(real(contact, StageWall::contact_measure),
                expected_contact_measure,
                1.0e-14);
    ASSERT_TRUE(rowHolds(contact, StageWall::contact_mean_dynamic_angle_radians));
    ASSERT_TRUE(rowHolds(contact, StageWall::contact_mean_dynamic_cosine));
    ASSERT_TRUE(rowHolds(contact, StageWall::contact_mean_speed));
    ASSERT_TRUE(rowHolds(contact, StageWall::contact_mean_constitutive_residual));
    ASSERT_TRUE(rowHolds(contact, StageWall::contact_mean_absolute_constitutive_residual));
    EXPECT_NEAR(real(contact, StageWall::contact_mean_dynamic_angle_radians),
                std::numbers::pi_v<FE::Real> / FE::Real{2.0},
                1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_mean_dynamic_cosine), 0.0, 1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_mean_speed), 0.25, 1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_speed_squared_integral),
                FE::Real{0.0625} * expected_contact_measure,
                1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_mean_constitutive_residual), -0.5, 1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_mean_absolute_constitutive_residual),
                0.5,
                1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_line_friction_dissipation),
                FE::Real{0.125} * expected_contact_measure,
                1.0e-14);
    EXPECT_EQ(rowValue<std::uint64_t>(contact, StageWall::contact_wetted_wall_qpoints), 2u);
    EXPECT_NEAR(real(contact, StageWall::contact_wetted_wall_measure),
                expected_negative_wall_area,
                1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_wall_slip_speed_squared_integral),
                FE::Real{0.0625} * expected_negative_wall_area,
                1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_wall_slip_dissipation),
                FE::Real{0.125} * expected_negative_wall_area,
                1.0e-14);
    ASSERT_TRUE(rowHolds(contact, StageWall::contact_mean_wall_slip_speed));
    EXPECT_NEAR(real(contact, StageWall::contact_mean_wall_slip_speed), 0.25, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_wall_tangential_velocity, 0),
                0.25,
                1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_wall_tangential_velocity, 1),
                0.0,
                1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_wall_normal, 0), 0.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_wall_normal, 1), -1.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_position, 0), 0.5, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_position, 1), 0.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_footprint_direction, 0), 1.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_footprint_direction, 1), 0.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_line_tangent_integral, 2),
                expected_contact_measure,
                1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_contact_line_tangent, 0), 0.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_contact_line_tangent, 1), 0.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_contact_line_tangent, 2), 1.0, 1.0e-14);
    EXPECT_NEAR(real(dynamic_contact.values, StageTotal::contact_stage_measure),
                real(contact, StageWall::contact_measure),
                1.0e-14);
    EXPECT_NEAR(real(dynamic_contact.values, StageTotal::contact_stage_line_friction_dissipation),
                real(contact, StageWall::contact_line_friction_dissipation),
                1.0e-14);
    EXPECT_NEAR(real(dynamic_contact.values, StageTotal::contact_stage_wetted_wall_measure),
                real(contact, StageWall::contact_wetted_wall_measure),
                1.0e-14);
    EXPECT_NEAR(real(dynamic_contact.values, StageTotal::contact_stage_wall_slip_dissipation),
                real(contact, StageWall::contact_wall_slip_dissipation),
                1.0e-14);
    EXPECT_NEAR(real(dynamic_contact.values, StageTotal::contact_stage_total_dissipation),
                real(contact, StageWall::contact_line_friction_dissipation) +
                    real(contact, StageWall::contact_wall_slip_dissipation),
                1.0e-14);

    const auto prescribed_slip = localContactState(
        *snapshot,
        contactDeclaration(free_surface::FreeSurfaceContactLaw::PrescribedAngle, std::nullopt, FE::Real{0.2},
                           FE::Real{0.4}),
        velocity);
    ASSERT_EQ(prescribed_slip.boundaries.size(), 1u);
    const auto& prescribed_wall = prescribed_slip.boundaries.front().values;
    EXPECT_NEAR(real(prescribed_wall, StageWall::contact_wall_slip_dissipation),
                real(contact, StageWall::contact_wall_slip_dissipation),
                1.0e-14);
    EXPECT_DOUBLE_EQ(real(prescribed_wall, StageWall::contact_line_friction_dissipation), 0.0);
    EXPECT_DOUBLE_EQ(real(prescribed_slip.values, StageTotal::contact_stage_line_friction_dissipation), 0.0);
    ASSERT_TRUE(
        rowHolds(prescribed_wall, StageWall::contact_mean_constitutive_residual));
    EXPECT_NEAR(real(prescribed_wall, StageWall::contact_mean_constitutive_residual),
                -surface_tension * 0.5,
                1.0e-14);
    EXPECT_NEAR(real(prescribed_slip.values, StageTotal::contact_stage_total_dissipation),
                real(prescribed_wall, StageWall::contact_wall_slip_dissipation),
                1.0e-14);

    using Law = free_surface::FreeSurfaceContactLaw;
    EXPECT_THROW(
        (void)localContactState(*snapshot, contactDeclaration(Law::DynamicRenE, FE::Real{0.5}, FE::Real{0.2},
                                                              FE::Real{0.4}), {}),
        std::invalid_argument);
    EXPECT_THROW(
        (void)localContactState(*snapshot, contactDeclaration(Law::DynamicRenE, FE::Real{0.5}, FE::Real{0.0},
                                                              FE::Real{0.4}), velocity),
        std::invalid_argument);
    EXPECT_THROW(
        (void)localContactState(*snapshot, contactDeclaration(Law::DynamicRenE, FE::Real{0.5}, FE::Real{0.2},
                                                              FE::Real{0.0}), velocity),
        std::invalid_argument);
    EXPECT_THROW(
        (void)localContactState(*snapshot, contactDeclaration(Law::PrescribedAngle, FE::Real{0.5}, FE::Real{0.2},
                                                              FE::Real{0.4}), velocity),
        std::invalid_argument);

    const auto positive_contact = localContactState(
        *snapshot,
        contactDeclaration(Law::DynamicRenE, FE::Real{0.5}, FE::Real{0.2}, FE::Real{0.4},
                           FE::geometry::CutIntegrationSide::Positive),
        velocity);
    ASSERT_EQ(positive_contact.boundaries.size(), 1u);
    ASSERT_TRUE(
        rowHolds(positive_contact.boundaries.front().values, StageWall::contact_mean_speed));
    EXPECT_NEAR(real(positive_contact.boundaries.front().values, StageWall::contact_mean_speed),
                -0.25,
                1.0e-14);
    EXPECT_EQ(rowValue<std::uint64_t>(positive_contact.boundaries.front().values, StageWall::contact_motion),
              static_cast<std::uint64_t>(interfaces::SignCensus::Negative));
}
