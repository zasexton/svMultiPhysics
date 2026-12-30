#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"
#include "Physics/Tests/Support/FunctionalGroupRecordBuilder.h"
#include "FE/Forms/FormExpr.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FunctionalFormEvaluator.h"
#include "FE/Systems/FunctionalForms.h"
#include "FE/Systems/SnapshotFieldAccess.h"
#include "FE/Systems/SystemState.h"
#include "FE/Tests/Support/QuadCutSnapshotFixture.h"
#include "FE/Tests/Support/SnapshotSystemFixture.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <numbers>
#include <string>
#include <string_view>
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

/// One contact-stage integral of post::freeSurfaceWallFunctionals and the sampled moment of the stage row it is
/// the integral of: the row's channel, the component of a vector channel, and whether it is on the contact lines
/// (else on the wetted part).
struct StageIntegral {
    std::string quantity;
    std::size_t channel;
    std::optional<std::size_t> component{};
    bool on_lines{true};
};

/// The 22 stage integrals, in their declaration order.
std::vector<StageIntegral> stageIntegrals()
{
    std::vector<StageIntegral> integrals{
        {"contact_speed_squared", StageWall::contact_speed_squared_integral},
        {"contact_dynamic_angle", StageWall::contact_dynamic_angle_integral},
        {"contact_dynamic_cosine", StageWall::contact_dynamic_cosine_integral},
        {"contact_law_residual", StageWall::contact_constitutive_residual_integral},
        {"contact_law_residual_magnitude", StageWall::contact_absolute_constitutive_residual_integral}};
    const auto vector = [&](const std::string& quantity, std::size_t channel, bool on_lines) {
        for (std::size_t k = 0; k < 3u; ++k) {
            integrals.push_back({quantity + "." + std::to_string(k), channel, k, on_lines});
        }
    };
    vector("contact_position", StageWall::contact_position_integral, true);
    vector("contact_wall_normal", StageWall::contact_wall_normal_integral, true);
    vector("contact_footprint_direction", StageWall::contact_footprint_direction_integral, true);
    vector("contact_line_tangent", StageWall::contact_line_tangent_integral, true);
    integrals.push_back({"wall_slip_speed", StageWall::contact_wall_slip_speed_integral, std::nullopt, false});
    integrals.push_back(
        {"wall_slip_speed_squared", StageWall::contact_wall_slip_speed_squared_integral, std::nullopt, false});
    vector("wall_tangential_velocity", StageWall::contact_wall_tangential_velocity_integral, false);
    return integrals;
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

// The 22 contact-stage integrals that post::freeSurfaceWallFunctionals declares on a wall evaluated at the stage,
// integrated by the functional evaluator on a one-cell snapshot system, against the sampled moments of the same wall
// on the same snapshot and velocity (sampleInterfaceStage under the point law).  On a quadrilateral and on two
// triangle cuts (one slanted, meeting the wall at two points of different wall normals), for both active sides and
// both stage laws (a Ren-E wall, L = 1/M, and a prescribed-angle wall, L = 0): every integral has the sampler's
// point count and agrees with its moment within (N + 32) eps S, N its points and S its scale: its absolute mass M;
// for a vector component the masses of the vector's three components summed; for the law residual and its
// magnitude the mass of |L s| + |gamma| (|cos theta_e| + |c|); for the angle M plus 32 eps times the mass of
// 1 / sqrt(max(1 - c^2, eps)) (the derivative of acos).  In 2D the components at the dimension and the tangent's
// first two are exactly +0, and on one contact point the tangent's third is exactly +-1 there (its integral is the
// contact measure with a sign).  With the interface normal turned along the wall's, a degenerate point, the
// tangent is finite, no longer than one, and exactly 0 where the wall normal is exact.
TEST(FreeSurfaceSnapshotFunctionals, StageIntegralsOfAWallAgreeWithTheSampledMomentsWithinTheirRoundOff)
{
    namespace post = svmp::Physics::formulations::navier_stokes::post;
    using Law = free_surface::FreeSurfaceContactLaw;
    using Side = FE::geometry::CutIntegrationSide;
    using FE::forms::FormExpr;
    constexpr FE::Real eps = std::numeric_limits<FE::Real>::epsilon();
    constexpr FE::Real gamma = 0.75;
    constexpr FE::Real angle = 1.2;
    constexpr FE::Real mobility = 0.4;
    const auto bits = [](FE::Real x) { return std::bit_cast<std::uint64_t>(x); };
    struct Cell {
        const char* name;
        FE::ElementType type;
        int interface_marker;
        int wall;
        std::function<SnapshotSystem(const SnapshotSystemPreparation&)> make;
    };
    const std::array<Cell, 3> cells{{
        {"Quad4", FE::ElementType::Quad4, 107, 13, [](const SnapshotSystemPreparation& p) { return quadSystem(p); }},
        {"Triangle3", FE::ElementType::Triangle3, 151, 17,
         [](const SnapshotSystemPreparation& p) { return triangleSystem(p); }},
        {"slanted Triangle3", FE::ElementType::Triangle3, 151, 17,
         [](const SnapshotSystemPreparation& p) { return triangleSystemCutBy({{-0.5, 0.3, 0.6}}, p); }}}};
    const auto integrals = stageIntegrals();
    for (const auto& cell : cells) {
        for (const Side side : {Side::Negative, Side::Positive}) {
            for (const Law law : {Law::DynamicRenE, Law::PrescribedAngle}) {
                SCOPED_TRACE(::testing::Message() << cell.name << (side == Side::Negative ? " negative" : " positive")
                                                  << (law == Law::DynamicRenE ? " Ren-E" : " prescribed angle"));
                FE::FieldId velocity = FE::INVALID_FIELD_ID;
                FE::level_set::FunctionalGroupDeclaration declaration;
                std::map<std::string, FE::systems::BoundaryFunctionalFormDeclaration> stage_declarations;
                auto s = cell.make([&](FE::systems::FESystem& system) {
                    const auto scalar = std::make_shared<FE::spaces::H1Space>(cell.type, 1);
                    const auto space = std::make_shared<FE::spaces::ProductSpace>(scalar, 2);
                    velocity = system.addField(FE::systems::FieldSpec{.name = "u", .space = space, .components = 2});
                    declaration =
                        test::FunctionalGroupDeclarationBuilder(cell.interface_marker, FE::FieldId{0}, "stage_forms",
                                                                "FreeSurfaceSnapshotFunctionals.StageForms")
                            .side(side)
                            .velocityField(velocity)
                            .coefficient("surface_tension", gamma)
                            .wall(cell.wall, angle)
                            .contactWall(cell.wall, angle, law,
                                         law == Law::DynamicRenE ? std::optional<FE::Real>(mobility) : std::nullopt,
                                         FE::Real{0.2}, FE::Real{0.4})
                            .build();
                    const auto statement = post::freeSurfaceEnergyStatement(declaration, *space, 2);
                    const auto walls = post::freeSurfaceContactWallStatements(declaration);
                    for (auto& functional : post::freeSurfaceWallFunctionals(statement, walls)) {
                        stage_declarations.emplace(functional.quantity, functional);
                        FE::systems::declareBoundaryFunctionalForm(system, std::move(functional));
                    }
                    for (auto& measure :
                         post::freeSurfaceWallMeasureFunctionals(cell.interface_marker, gamma, walls)) {
                        FE::systems::declareBoundaryFunctionalForm(system, std::move(measure));
                    }
                    system.setup();
                });
                ASSERT_TRUE(s.system);
                ASSERT_EQ(s.interface_marker, cell.interface_marker);
                ASSERT_EQ(s.boundary_marker, cell.wall);
                auto& system = *s.system;
                const auto dofs = static_cast<std::size_t>(system.dofHandler().getNumDofs());
                std::vector<FE::Real> state(dofs);
                for (std::size_t i = 0; i < dofs; ++i) {
                    const auto x = static_cast<FE::Real>(i);
                    state[i] = FE::Real{0.3} + FE::Real{0.17} * x - FE::Real{0.05} * x * x;
                }

                // The forms: every stage integral and the three measures and rate they are scaled by.
                std::vector<std::string> names;
                for (const auto& integral : integrals) {
                    names.push_back(integral.quantity);
                }
                names.insert(names.end(), {"contact_measure", "wetted_area", "wetted_area_rate"});
                const std::vector<std::string_view> quantities(names.begin(), names.end());
                const std::array<int, 1> walls{cell.wall};
                const auto prefix = post::freeSurfaceFunctionalName(cell.interface_marker, "");
                const auto declared =
                    FE::systems::declaredBoundaryFunctionalForms(system, prefix, *s.snapshot, walls, side, quantities);
                std::vector<FormExpr> forms;
                for (const auto& entry : declared) {
                    forms.push_back(entry.form);
                }
                FE::systems::SystemStateView view;
                view.u = state;
                const auto evaluated =
                    FE::systems::evaluateFunctionalForms(system, forms, view, FE::systems::CollectiveCommunicator{});
                std::map<std::string, FE::systems::FunctionalFormValue> values;
                for (std::size_t i = 0; i < declared.size(); ++i) {
                    EXPECT_EQ(declared[i].name,
                              prefix + "wall." + std::to_string(cell.wall) + "." + declared[i].quantity);
                    values.emplace(declared[i].quantity, evaluated.at(i));
                }
                ASSERT_EQ(values.size(), names.size());

                // The sampled moments of the same wall.
                const auto field = FE::interfaces::makeSnapshotVectorFieldEvaluator(
                    FE::systems::snapshotFieldAccess(system, velocity), state, "test");
                const auto sampled = FE::level_set::sampleInterfaceStage(*s.snapshot, declaration, field);
                ASSERT_EQ(sampled.boundaries.size(), 1u);
                ASSERT_EQ(sampled.boundaries.front().marker, cell.wall);
                const auto& row = sampled.boundaries.front().values;
                const auto moment = [&](const StageIntegral& integral) {
                    return integral.component.has_value()
                               ? rowValue<std::vector<FE::Real>>(row, integral.channel).at(*integral.component)
                               : rowValue<FE::Real>(row, integral.channel);
                };
                const auto line_points = rowValue<std::uint64_t>(row, StageWall::contact_qpoints);
                const auto wetted_points = rowValue<std::uint64_t>(row, StageWall::contact_wetted_wall_qpoints);
                ASSERT_GT(line_points, 0u);
                ASSERT_GT(wetted_points, 0u);
                const auto within = [&](const FE::systems::FunctionalFormValue& value, FE::Real expected,
                                        FE::Real scale, FE::Real extra = 0.0) {
                    const auto n = static_cast<FE::Real>(value.point_count);
                    EXPECT_LE(std::abs(value.value - expected), (n + FE::Real{32.0}) * eps * scale + extra)
                        << value.value << " against " << expected << ", scale " << scale;
                };
                const auto& measure = values.at("contact_measure");
                EXPECT_EQ(measure.point_count, line_points);
                within(measure, rowValue<FE::Real>(row, StageWall::contact_measure), measure.absolute_mass);
                EXPECT_EQ(values.at("wetted_area").point_count, wetted_points);
                within(values.at("wetted_area"), rowValue<FE::Real>(row, StageWall::contact_wetted_wall_measure),
                       values.at("wetted_area").absolute_mass);

                // The residual's and the angle's scales.
                const FE::Real line_friction = law == Law::DynamicRenE ? FE::Real{1.0} / mobility : FE::Real{0.0};
                const FE::Real residual_scale =
                    line_friction * values.at("wetted_area_rate").absolute_mass +
                    gamma * (std::abs(std::cos(angle)) * measure.value +
                             values.at("contact_dynamic_cosine").absolute_mass);
                std::vector<FE::forms::ContactLineDomain> lines;
                for (const auto& domain : s.snapshot->contactDomains()) {
                    if (domain.boundaryMarker() == cell.wall) {
                        lines.emplace_back(domain.marker(), cell.wall);
                    }
                }
                const auto evaluate = [&](const FE::systems::BoundaryFunctionalFormDeclaration& d) {
                    const std::array<FormExpr, 1> one_form{
                        FE::systems::boundaryFunctionalForm(d, cell.wall, lines, {})};
                    return FE::systems::evaluateFunctionalForms(system, one_form, view,
                                                                FE::systems::CollectiveCommunicator{})
                        .at(0);
                };
                auto angle_scale_declaration = stage_declarations.at("contact_dynamic_cosine");
                ASSERT_EQ(angle_scale_declaration.by_boundary.size(), 1u);
                const auto cosine = angle_scale_declaration.by_boundary.front().second;
                angle_scale_declaration.by_boundary.front().second =
                    FormExpr::constant(1.0) / sqrt(max(FormExpr::constant(1.0) - cosine * cosine, eps));
                const auto angle_scale = evaluate(angle_scale_declaration).value;
                ASSERT_TRUE(std::isfinite(angle_scale));

                for (const auto& integral : integrals) {
                    SCOPED_TRACE(integral.quantity);
                    const auto& value = values.at(integral.quantity);
                    EXPECT_EQ(value.point_count, integral.on_lines ? line_points : wetted_points);
                    ASSERT_TRUE(std::isfinite(value.value));
                    FE::Real scale = value.absolute_mass;
                    if (integral.component.has_value()) {
                        const auto base = integral.quantity.substr(0, integral.quantity.size() - 2u);
                        scale = 0.0;
                        for (std::size_t k = 0; k < 3u; ++k) {
                            scale += values.at(base + "." + std::to_string(k)).absolute_mass;
                        }
                    }
                    if (integral.quantity.starts_with("contact_law_residual")) {
                        scale = residual_scale;
                    }
                    const FE::Real extra = integral.quantity == "contact_dynamic_angle"
                                               ? FE::Real{32.0} * eps * angle_scale
                                               : FE::Real{0.0};
                    within(value, moment(integral), scale, extra);
                }

                // 2D: the components at the dimension and the tangent's first two are exactly +0; on one contact
                // point the tangent's third is +-1 there, so its integral is the contact measure with a sign.
                for (const char* zero :
                     {"contact_position.2", "contact_wall_normal.2", "contact_footprint_direction.2",
                      "contact_line_tangent.0", "contact_line_tangent.1", "wall_tangential_velocity.2"}) {
                    EXPECT_EQ(bits(values.at(zero).value), bits(0.0)) << zero;
                }
                const auto tangent = values.at("contact_line_tangent.2").value;
                if (line_points == 1u) {
                    EXPECT_EQ(bits(std::abs(tangent)), bits(measure.value));
                    const auto sampled_tangent =
                        rowValue<std::vector<FE::Real>>(row, StageWall::contact_line_tangent_integral).at(2);
                    EXPECT_EQ(std::signbit(tangent), std::signbit(sampled_tangent));
                }

                // A degenerate point: the interface normal turned along the wall's, so the footprint direction is
                // the zero vector where the wall normal is exact.  The tangent is finite and no longer than one;
                // where the wall normal is exact it is 0.
                auto degenerate = stage_declarations.at("contact_line_tangent.2");
                ASSERT_EQ(degenerate.by_boundary.size(), 1u);
                degenerate.by_boundary.front().second = degenerate.by_boundary.front().second.transformNodes(
                    [](const FE::forms::FormExprNode& node) -> std::optional<FormExpr> {
                        if (node.type() == FE::forms::FormExprType::Normal) {
                            return FormExpr::boundaryNormal();
                        }
                        return std::nullopt;
                    });
                const auto degenerate_tangent = evaluate(degenerate).value;
                EXPECT_TRUE(std::isfinite(degenerate_tangent));
                EXPECT_LE(std::abs(degenerate_tangent), measure.value);
                const auto exact = [&](FE::Real x) {
                    return x == 0.0 || bits(std::abs(x)) == bits(measure.value);
                };
                if (line_points == 1u && exact(values.at("contact_wall_normal.0").value) &&
                    exact(values.at("contact_wall_normal.1").value)) {
                    EXPECT_EQ(degenerate_tangent, 0.0);
                }
            }
        }
    }
}
