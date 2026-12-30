#include "Physics/Formulations/NavierStokes/IncompressibleNavierStokesVMSModule.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"
#include "Physics/Tests/Support/FunctionalGroupRecordBuilder.h"
#include "FE/Forms/FormExpr.h"
#include "FE/LevelSet/AcceptedInterfaceRecords.h"
#include "FE/Spaces/H1Space.h"
#include "FE/Spaces/ProductSpace.h"
#include "FE/Systems/FunctionalFormEvaluator.h"
#include "FE/Systems/FunctionalForms.h"
#include "FE/Systems/SystemState.h"
#include "FE/Tests/Support/QuadCutSnapshotFixture.h"
#include "FE/Tests/Support/SnapshotSystemFixture.h"
#include "FE/TimeStepping/StepIntegration.h"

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
#include <span>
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

/// The contact stage block of @p declaration at one endpoint level (0.1, step 0.05) on @p s: the evaluation of the
/// stage (FE::level_set::evaluateAcceptedInterfaceStages) on the system's state @p state.
FE::level_set::AcceptedInterfaceStage contactStageOf(const SnapshotSystem& s,
                                                     const FE::level_set::FunctionalGroupDeclaration& declaration,
                                                     std::span<const FE::Real> state)
{
    const std::array<FE::level_set::FunctionalGroupDeclaration, 1> declarations{declaration};
    const auto lists = test::interfaceStagesAt(*s.system, declarations, FE::timestepping::endpointTimeLevel(0.1),
                                               FE::Real{0.05}, 3u, 5u, state);
    return lists.at(0).stages.at(0);
}

/// The system of @p s with a P1 velocity of @p dimension components on @p type, @p declaration's velocity slot set to
/// it, and the formulation's wall functionals and measures of @p declaration declared as the module declares them
/// (post::freeSurfaceWallFunctionals, post::freeSurfaceWallMeasureFunctionals); then set up.
SnapshotSystemPreparation contactStageSystem(FE::level_set::FunctionalGroupDeclaration& declaration,
                                             FE::ElementType type, int dimension, FE::FieldId& velocity)
{
    namespace post = svmp::Physics::formulations::navier_stokes::post;
    return [&declaration, type, dimension, &velocity](FE::systems::FESystem& system) {
        const auto scalar = std::make_shared<FE::spaces::H1Space>(type, 1);
        const auto space = std::make_shared<FE::spaces::ProductSpace>(scalar, dimension);
        velocity = system.addField(FE::systems::FieldSpec{.name = "u", .space = space, .components = dimension});
        declaration = test::FunctionalGroupDeclarationBuilder(declaration).velocityField(velocity).build();
        const auto statement = post::freeSurfaceEnergyStatement(declaration, *space, dimension);
        const auto walls = post::freeSurfaceContactWallStatements(declaration);
        for (auto& functional : post::freeSurfaceWallFunctionals(statement, walls)) {
            FE::systems::declareBoundaryFunctionalForm(system, std::move(functional));
        }
        for (auto& measure : post::freeSurfaceWallMeasureFunctionals(statement.interface_marker,
                                                                    statement.surface_tension, walls)) {
            FE::systems::declareBoundaryFunctionalForm(system, std::move(measure));
        }
        system.setup();
    };
}

/// The declaration of interface 107 with the contact wall 13 (quadSystem's) under @p law (mobility: none unless
/// given), the given slip length and viscosity, surface tension 2 and the active side @p side.
FE::level_set::FunctionalGroupDeclaration contactDeclaration(free_surface::FreeSurfaceContactLaw law,
                                                             std::optional<FE::Real> mobility, FE::Real slip_length,
                                                             FE::Real dynamic_viscosity,
                                                             FE::geometry::CutIntegrationSide side =
                                                                 FE::geometry::CutIntegrationSide::Negative)
{
    return test::FunctionalGroupDeclarationBuilder(107, FE::FieldId{0}, "snapshot_functionals",
                                                   "FreeSurfaceSnapshotFunctionals.Contact")
        .side(side)
        .coefficient("surface_tension", FE::Real{2.0})
        .coefficient("volume_multiplier", FE::Real{3.0})
        .wall(13, std::acos(FE::Real{0.5}))
        .contactWall(13, std::acos(FE::Real{0.5}), law, mobility, slip_length, dynamic_viscosity)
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

// The contact stage of one wall of a quadrilateral cut vertically (the interface bisects the unit square and meets
// its bottom wall once), evaluated from the formulation's declared wall functionals with a uniform velocity of
// component 0.25 along the wall: the counts, measures, means and dissipations of a Ren-E wall and of a prescribed
// angle wall with slip, on both active sides; a wall whose coefficients the law does not admit is refused by the
// finalisation's admissibility flag.
TEST(FreeSurfaceSnapshotFunctionals, EvaluatesContactMotionAndValidatesWallLawsOnBothSides)
{
    using Law = free_surface::FreeSurfaceContactLaw;
    constexpr FE::Real expected_negative_wall_area = 0.5;
    constexpr FE::Real expected_contact_measure = 1.0;
    constexpr FE::Real surface_tension = 2.0;
    // The block of @p declaration with every velocity value 0.25 (u = (0.25, 0.25): along the wall 0.25, and the
    // interface's footprint direction is along the wall).
    const auto stage_of = [](FE::level_set::FunctionalGroupDeclaration declaration) {
        FE::FieldId velocity = FE::INVALID_FIELD_ID;
        auto s = quadSystem(contactStageSystem(declaration, FE::ElementType::Quad4, 2, velocity));
        const std::vector<FE::Real> state(static_cast<std::size_t>(s.system->dofHandler().getNumDofs()), 0.25);
        return contactStageOf(s, declaration, state);
    };
    const auto refusal = [&](const FE::level_set::FunctionalGroupDeclaration& declaration) -> std::string {
        try {
            (void)stage_of(declaration);
        } catch (const std::invalid_argument& error) {
            return error.what();
        }
        return "accepted";
    };

    // The owned rules the declared measures integrate (D49 E4: the values are declared measured 0-forms).
    {
        const auto s = quadSystem();
        ASSERT_TRUE(s.snapshot);
        EXPECT_NEAR(ownedRuleMeasure(*s.snapshot, interfaces::LevelSetGeometryRuleRole::NegativeVolume),
                    s.snapshot->ledger().owned_retained_negative_physical_volume, 1.0e-14);
        EXPECT_NEAR(ownedRuleMeasure(*s.snapshot, interfaces::LevelSetGeometryRuleRole::Interface),
                    s.snapshot->ledger().interface_physical_measure, 1.0e-14);
        EXPECT_NEAR(ownedRuleMeasure(*s.snapshot, interfaces::LevelSetGeometryRuleRole::NegativeExteriorBoundary, 13),
                    expected_negative_wall_area, 1.0e-14);
        EXPECT_NEAR(ownedRuleMeasure(*s.snapshot, interfaces::LevelSetGeometryRuleRole::Contact, 13),
                    expected_contact_measure, 1.0e-14);
        const std::array<int, 1> declared_walls{13};
        EXPECT_EQ(interfaces::activeSideBoundaryMarkers(*s.snapshot, FE::geometry::CutIntegrationSide::Negative,
                                                        declared_walls, {}),
                  std::vector<int>{13});
    }

    const auto dynamic_contact =
        stage_of(contactDeclaration(Law::DynamicRenE, FE::Real{0.5}, FE::Real{0.2}, FE::Real{0.4}));
    ASSERT_EQ(dynamic_contact.boundaries.size(), 1u);
    const auto& contact = dynamic_contact.boundaries.front().values;
    const auto real = [](const std::vector<FE::RecordValue>& row, std::size_t position) {
        return rowValue<FE::Real>(row, position);
    };
    const auto component = [](const std::vector<FE::RecordValue>& row, std::size_t position, std::size_t k) {
        return rowValue<std::vector<FE::Real>>(row, position).at(k);
    };
    EXPECT_EQ(dynamic_contact.boundaries.front().marker, 13);
    EXPECT_EQ(rowValue<std::uint64_t>(contact, StageWall::contact_qpoints), 1u);
    EXPECT_EQ(rowValue<std::uint64_t>(contact, StageWall::contact_advancing_qpoints), 1u);
    EXPECT_EQ(rowValue<std::uint64_t>(contact, StageWall::contact_receding_qpoints), 0u);
    EXPECT_EQ(rowValue<std::uint64_t>(contact, StageWall::contact_stationary_qpoints), 0u);
    EXPECT_EQ(rowValue<std::uint64_t>(contact, StageWall::contact_motion),
              static_cast<std::uint64_t>(interfaces::SignCensus::Positive));
    EXPECT_NEAR(real(contact, StageWall::contact_measure), expected_contact_measure, 1.0e-14);
    ASSERT_TRUE(rowHolds(contact, StageWall::contact_mean_dynamic_angle_radians));
    ASSERT_TRUE(rowHolds(contact, StageWall::contact_mean_dynamic_cosine));
    ASSERT_TRUE(rowHolds(contact, StageWall::contact_mean_speed));
    ASSERT_TRUE(rowHolds(contact, StageWall::contact_mean_constitutive_residual));
    ASSERT_TRUE(rowHolds(contact, StageWall::contact_mean_absolute_constitutive_residual));
    EXPECT_NEAR(real(contact, StageWall::contact_mean_dynamic_angle_radians), std::numbers::pi_v<FE::Real> / 2.0,
                1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_mean_dynamic_cosine), 0.0, 1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_mean_speed), 0.25, 1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_speed_squared_integral), FE::Real{0.0625} * expected_contact_measure,
                1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_mean_constitutive_residual), -0.5, 1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_mean_absolute_constitutive_residual), 0.5, 1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_line_friction_dissipation), FE::Real{0.125} * expected_contact_measure,
                1.0e-14);
    EXPECT_EQ(rowValue<std::uint64_t>(contact, StageWall::contact_wetted_wall_qpoints), 2u);
    EXPECT_NEAR(real(contact, StageWall::contact_wetted_wall_measure), expected_negative_wall_area, 1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_wall_slip_speed_squared_integral),
                FE::Real{0.0625} * expected_negative_wall_area, 1.0e-14);
    EXPECT_NEAR(real(contact, StageWall::contact_wall_slip_dissipation), FE::Real{0.125} * expected_negative_wall_area,
                1.0e-14);
    ASSERT_TRUE(rowHolds(contact, StageWall::contact_mean_wall_slip_speed));
    EXPECT_NEAR(real(contact, StageWall::contact_mean_wall_slip_speed), 0.25, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_wall_tangential_velocity, 0), 0.25, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_wall_tangential_velocity, 1), 0.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_wall_normal, 0), 0.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_wall_normal, 1), -1.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_position, 0), 0.5, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_position, 1), 0.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_footprint_direction, 0), 1.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_footprint_direction, 1), 0.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_line_tangent_integral, 2), expected_contact_measure, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_contact_line_tangent, 0), 0.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_contact_line_tangent, 1), 0.0, 1.0e-14);
    EXPECT_NEAR(component(contact, StageWall::contact_mean_contact_line_tangent, 2), 1.0, 1.0e-14);
    EXPECT_NEAR(real(dynamic_contact.values, StageTotal::contact_stage_measure),
                real(contact, StageWall::contact_measure), 1.0e-14);
    EXPECT_NEAR(real(dynamic_contact.values, StageTotal::contact_stage_line_friction_dissipation),
                real(contact, StageWall::contact_line_friction_dissipation), 1.0e-14);
    EXPECT_NEAR(real(dynamic_contact.values, StageTotal::contact_stage_wetted_wall_measure),
                real(contact, StageWall::contact_wetted_wall_measure), 1.0e-14);
    EXPECT_NEAR(real(dynamic_contact.values, StageTotal::contact_stage_wall_slip_dissipation),
                real(contact, StageWall::contact_wall_slip_dissipation), 1.0e-14);
    EXPECT_NEAR(real(dynamic_contact.values, StageTotal::contact_stage_total_dissipation),
                real(contact, StageWall::contact_line_friction_dissipation) +
                    real(contact, StageWall::contact_wall_slip_dissipation),
                1.0e-14);
    // The block keeps the wall slip's absolute mass, and no other.
    ASSERT_EQ(dynamic_contact.declared_functional_masses.size(), 1u);
    EXPECT_EQ(dynamic_contact.declared_functional_masses.front().quantity, "wall_slip_dissipation");
    EXPECT_EQ(dynamic_contact.declared_functional_masses.front().boundary, std::optional<int>(13));

    const auto prescribed_slip =
        stage_of(contactDeclaration(Law::PrescribedAngle, std::nullopt, FE::Real{0.2}, FE::Real{0.4}));
    ASSERT_EQ(prescribed_slip.boundaries.size(), 1u);
    const auto& prescribed_wall = prescribed_slip.boundaries.front().values;
    EXPECT_NEAR(real(prescribed_wall, StageWall::contact_wall_slip_dissipation),
                real(contact, StageWall::contact_wall_slip_dissipation), 1.0e-14);
    EXPECT_EQ(std::bit_cast<std::uint64_t>(real(prescribed_wall, StageWall::contact_line_friction_dissipation)),
              std::bit_cast<std::uint64_t>(FE::Real{0.0}));
    EXPECT_DOUBLE_EQ(real(prescribed_slip.values, StageTotal::contact_stage_line_friction_dissipation), 0.0);
    ASSERT_TRUE(rowHolds(prescribed_wall, StageWall::contact_mean_constitutive_residual));
    EXPECT_NEAR(real(prescribed_wall, StageWall::contact_mean_constitutive_residual), -surface_tension * 0.5, 1.0e-14);
    EXPECT_NEAR(real(prescribed_slip.values, StageTotal::contact_stage_total_dissipation),
                real(prescribed_wall, StageWall::contact_wall_slip_dissipation), 1.0e-14);

    // Coefficients the law does not admit: no slip length, no viscosity, a mobility on a prescribed-angle wall.
    const std::string invalid = "free-surface dynamic-contact state has invalid additive data";
    EXPECT_EQ(refusal(contactDeclaration(Law::DynamicRenE, FE::Real{0.5}, FE::Real{0.0}, FE::Real{0.4})), invalid);
    EXPECT_EQ(refusal(contactDeclaration(Law::DynamicRenE, FE::Real{0.5}, FE::Real{0.2}, FE::Real{0.0})), invalid);
    EXPECT_EQ(refusal(contactDeclaration(Law::PrescribedAngle, FE::Real{0.5}, FE::Real{0.2}, FE::Real{0.4})),
              invalid);

    const auto positive_contact = stage_of(contactDeclaration(
        Law::DynamicRenE, FE::Real{0.5}, FE::Real{0.2}, FE::Real{0.4}, FE::geometry::CutIntegrationSide::Positive));
    ASSERT_EQ(positive_contact.boundaries.size(), 1u);
    ASSERT_TRUE(rowHolds(positive_contact.boundaries.front().values, StageWall::contact_mean_speed));
    EXPECT_NEAR(real(positive_contact.boundaries.front().values, StageWall::contact_mean_speed), -0.25, 1.0e-14);
    EXPECT_EQ(rowValue<std::uint64_t>(positive_contact.boundaries.front().values, StageWall::contact_motion),
              static_cast<std::uint64_t>(interfaces::SignCensus::Negative));
}

// The 22 contact-stage integrals that post::freeSurfaceWallFunctionals declares on a wall evaluated at the stage,
// with the measures and the rate of post::freeSurfaceWallMeasureFunctionals, integrated by the functional evaluator
// on a one-cell snapshot system, are the contact stage block's channels bit for bit (the formulation's pairings,
// post::freeSurfaceContactStageEvaluation): each integral its channel's component, the measures and point counts of
// the contact lines and the wetted part, the rate's integral and sign census the speed and its census, the line
// friction on a Ren-E wall (+0.0 on a prescribed-angle wall) and the wall slip.  In 2D on a quadrilateral and on two
// triangle cuts (one slanted, meeting the wall at two points of different wall normals), in 3D on two tetrahedron
// cuts (one meeting the face z = 0 in one segment, one slanted, meeting the wall in two segments on faces of
// different normals); for both active sides and both stage laws (a Ren-E wall, L = 1/M, and a prescribed-angle wall,
// L = 0).  Every integral has the point count of its measure.  The tangent is a unit vector at every point: the
// integral of t . t is the contact measure within its round-off (N + 32) eps S, N its points and S the masses, and
// no component's integral is longer than the measure.  In 2D the components at the dimension and the tangent's first
// two are exactly +0, and on one contact point the tangent's third is exactly +-1 there (its integral is the contact
// measure with a sign).  In 3D the tangent is not a structural zero, and every vector's third component is a real
// integrand: on the slanted cut each lies beyond its bound.  With the interface normal turned along the wall's, a
// degenerate point, the tangent is finite, no longer than one, and exactly 0 where the wall normal is exact.
TEST(FreeSurfaceSnapshotFunctionals, StageIntegralsOfAWallAreItsStageBlocksChannels)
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
        // 3D: the cut meets a wall face whose normal has a third component.
        bool oblique_wall;
    };
    const std::array<Cell, 5> cells{{
        {"Quad4", FE::ElementType::Quad4, 107, 13, [](const SnapshotSystemPreparation& p) { return quadSystem(p); },
         false},
        {"Triangle3", FE::ElementType::Triangle3, 151, 17,
         [](const SnapshotSystemPreparation& p) { return triangleSystem(p); }, false},
        {"slanted Triangle3", FE::ElementType::Triangle3, 151, 17,
         [](const SnapshotSystemPreparation& p) { return triangleSystemCutBy({{-0.5, 0.3, 0.6}}, p); }, false},
        {"Tetra4", FE::ElementType::Tetra4, 173, 19, [](const SnapshotSystemPreparation& p) { return tetraSystem(p); },
         false},
        {"slanted Tetra4", FE::ElementType::Tetra4, 173, 19,
         [](const SnapshotSystemPreparation& p) { return tetraSystemCutBy({{-0.5, 0.3, 0.6, -0.2}}, p); }, true}}};
    const auto integrals = stageIntegrals();
    for (const auto& cell : cells) {
        const int dimension = FE::element_dimension(cell.type);
        for (const Side side : {Side::Negative, Side::Positive}) {
            for (const Law law : {Law::DynamicRenE, Law::PrescribedAngle}) {
                SCOPED_TRACE(::testing::Message() << cell.name << (side == Side::Negative ? " negative" : " positive")
                                                  << (law == Law::DynamicRenE ? " Ren-E" : " prescribed angle"));
                FE::FieldId velocity = FE::INVALID_FIELD_ID;
                auto declaration =
                    test::FunctionalGroupDeclarationBuilder(cell.interface_marker, FE::FieldId{0}, "stage_forms",
                                                            "FreeSurfaceSnapshotFunctionals.StageForms")
                        .side(side)
                        .coefficient("surface_tension", gamma)
                        .wall(cell.wall, angle)
                        .contactWall(cell.wall, angle, law,
                                     law == Law::DynamicRenE ? std::optional<FE::Real>(mobility) : std::nullopt,
                                     FE::Real{0.2}, FE::Real{0.4})
                        .build();
                auto s = cell.make(contactStageSystem(declaration, cell.type, dimension, velocity));
                ASSERT_TRUE(s.system);
                ASSERT_EQ(s.mesh->dimension(), dimension);
                ASSERT_EQ(s.interface_marker, cell.interface_marker);
                ASSERT_EQ(s.boundary_marker, cell.wall);
                std::map<std::string, FE::systems::BoundaryFunctionalFormDeclaration> stage_declarations;
                for (const auto& functional : FE::systems::boundaryFunctionalForms(*s.system)) {
                    stage_declarations.emplace(functional.quantity, functional);
                }
                auto& system = *s.system;
                const auto dofs = static_cast<std::size_t>(system.dofHandler().getNumDofs());
                std::vector<FE::Real> state(dofs);
                for (std::size_t i = 0; i < dofs; ++i) {
                    const auto x = static_cast<FE::Real>(i);
                    state[i] = FE::Real{0.3} + FE::Real{0.17} * x - FE::Real{0.05} * x * x;
                }

                // The forms: every stage integral, the three measures and rate, and the two dissipations.
                std::vector<std::string> names;
                for (const auto& integral : integrals) {
                    names.push_back(integral.quantity);
                }
                names.insert(names.end(), {"contact_measure", "wetted_area", "wetted_area_rate",
                                           "contact_line_friction_dissipation", "wall_slip_dissipation"});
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
                ASSERT_EQ(values.size(), names.size() - (law == Law::DynamicRenE ? 0u : 1u))
                    << "the line friction only on a Ren-E wall";

                // The stage block of the same wall on the same snapshot and state.
                const auto block = contactStageOf(s, declaration, state);
                ASSERT_EQ(block.boundaries.size(), 1u);
                ASSERT_EQ(block.boundaries.front().marker, cell.wall);
                const auto& row = block.boundaries.front().values;
                const auto channel = [&](const StageIntegral& integral) {
                    return integral.component.has_value()
                               ? rowValue<std::vector<FE::Real>>(row, integral.channel).at(*integral.component)
                               : rowValue<FE::Real>(row, integral.channel);
                };
                const auto& measure = values.at("contact_measure");
                const auto& wetted = values.at("wetted_area");
                const auto& rate = values.at("wetted_area_rate");
                const auto line_points = measure.point_count;
                const auto wetted_points = wetted.point_count;
                ASSERT_GT(line_points, 0u);
                ASSERT_GT(wetted_points, 0u);
                EXPECT_EQ(rowValue<std::uint64_t>(row, StageWall::contact_qpoints), line_points);
                EXPECT_EQ(rowValue<std::uint64_t>(row, StageWall::contact_wetted_wall_qpoints), wetted_points);
                EXPECT_EQ(bits(rowValue<FE::Real>(row, StageWall::contact_measure)), bits(measure.value));
                EXPECT_EQ(bits(rowValue<FE::Real>(row, StageWall::contact_wetted_wall_measure)), bits(wetted.value));
                EXPECT_EQ(bits(rowValue<FE::Real>(row, StageWall::contact_speed_integral)), bits(rate.value));
                ASSERT_TRUE(rate.sign_counts.has_value());
                EXPECT_EQ(rowValue<std::uint64_t>(row, StageWall::contact_advancing_qpoints), rate.sign_counts->above);
                EXPECT_EQ(rowValue<std::uint64_t>(row, StageWall::contact_receding_qpoints), rate.sign_counts->below);
                EXPECT_EQ(rowValue<std::uint64_t>(row, StageWall::contact_stationary_qpoints),
                          rate.point_count - rate.sign_counts->above - rate.sign_counts->below);
                EXPECT_EQ(bits(rowValue<FE::Real>(row, StageWall::contact_line_friction_dissipation)),
                          bits(law == Law::DynamicRenE ? values.at("contact_line_friction_dissipation").value
                                                       : FE::Real{0.0}));
                EXPECT_EQ(bits(rowValue<FE::Real>(row, StageWall::contact_wall_slip_dissipation)),
                          bits(values.at("wall_slip_dissipation").value));
                for (const auto& integral : integrals) {
                    SCOPED_TRACE(integral.quantity);
                    const auto& value = values.at(integral.quantity);
                    EXPECT_EQ(value.point_count, integral.on_lines ? line_points : wetted_points);
                    ASSERT_TRUE(std::isfinite(value.value));
                    EXPECT_EQ(bits(channel(integral)), bits(value.value));
                }

                const auto bound = [&](const FE::systems::FunctionalFormValue& value, FE::Real scale) {
                    return (static_cast<FE::Real>(value.point_count) + FE::Real{32.0}) * eps * scale;
                };
                const auto within = [&](const FE::systems::FunctionalFormValue& value, FE::Real expected,
                                        FE::Real scale) {
                    EXPECT_LE(std::abs(value.value - expected), bound(value, scale))
                        << value.value << " against " << expected << ", scale " << scale;
                };
                // A vector component's scale: the masses of its vector's three components.
                const auto component_scale = [&](const std::string& quantity) {
                    const auto base = quantity.substr(0, quantity.size() - 2u);
                    FE::Real scale = 0.0;
                    for (std::size_t k = 0; k < 3u; ++k) {
                        scale += values.at(base + "." + std::to_string(k)).absolute_mass;
                    }
                    return scale;
                };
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

                // The tangent is a unit vector at every point: the integral of t . t, built from the declared
                // components, is the contact measure within its round-off; no component's integral is longer than
                // the measure.
                auto length_declaration = stage_declarations.at("contact_line_tangent.0");
                ASSERT_EQ(length_declaration.by_boundary.size(), 1u);
                FormExpr length_squared = FormExpr::constant(0.0);
                for (std::size_t k = 0; k < 3u; ++k) {
                    const auto& d = stage_declarations.at("contact_line_tangent." + std::to_string(k));
                    ASSERT_EQ(d.by_boundary.size(), 1u);
                    const auto& t_k = d.by_boundary.front().second;
                    length_squared = length_squared + t_k * t_k;
                }
                length_declaration.by_boundary.front().second = length_squared;
                const auto length = evaluate(length_declaration);
                EXPECT_EQ(length.point_count, line_points);
                within(length, measure.value, length.absolute_mass + measure.absolute_mass);
                const auto tangent_scale = component_scale("contact_line_tangent.0");
                std::size_t beyond = 0;
                for (std::size_t k = 0; k < 3u; ++k) {
                    SCOPED_TRACE(::testing::Message() << "contact_line_tangent." << k);
                    const auto& value = values.at("contact_line_tangent." + std::to_string(k));
                    EXPECT_LE(std::abs(value.value), measure.value + bound(value, tangent_scale));
                    if (std::abs(value.value) > bound(value, tangent_scale)) {
                        ++beyond;
                    }
                }

                if (dimension == 2) {
                    // 2D: the components at the dimension and the tangent's first two are exactly +0; on one
                    // contact point the tangent's third is +-1 there, so its integral is the contact measure with a
                    // sign.
                    for (const char* zero :
                         {"contact_position.2", "contact_wall_normal.2", "contact_footprint_direction.2",
                          "contact_line_tangent.0", "contact_line_tangent.1", "wall_tangential_velocity.2"}) {
                        EXPECT_EQ(bits(values.at(zero).value), bits(0.0)) << zero;
                    }
                    if (line_points == 1u) {
                        EXPECT_EQ(bits(std::abs(values.at("contact_line_tangent.2").value)), bits(measure.value));
                    }
                } else {
                    // 3D: the tangent is not a structural zero, and on a wall face whose normal has a third
                    // component every vector's third component is a real integrand, beyond its bound.
                    EXPECT_GT(beyond, 0u);
                    if (cell.oblique_wall) {
                        for (const auto& integral : integrals) {
                            if (integral.component != 2u) {
                                continue;
                            }
                            const auto& value = values.at(integral.quantity);
                            EXPECT_GT(std::abs(value.value), bound(value, component_scale(integral.quantity)))
                                << integral.quantity;
                        }
                    }
                }

                // A degenerate point: the interface normal turned along the wall's, so the footprint direction is
                // the zero vector where the wall normal is exact.  The tangent is finite and no longer than one;
                // where the wall normal is exact it is 0.
                const auto exact = [&](FE::Real x) {
                    return x == 0.0 || bits(std::abs(x)) == bits(measure.value);
                };
                bool exact_wall_normal = true;
                for (int k = 0; k < dimension; ++k) {
                    exact_wall_normal =
                        exact_wall_normal && exact(values.at("contact_wall_normal." + std::to_string(k)).value);
                }
                for (std::size_t k = dimension == 2 ? 2u : 0u; k < 3u; ++k) {
                    SCOPED_TRACE(::testing::Message() << "degenerate contact_line_tangent." << k);
                    auto degenerate = stage_declarations.at("contact_line_tangent." + std::to_string(k));
                    ASSERT_EQ(degenerate.by_boundary.size(), 1u);
                    degenerate.by_boundary.front().second = degenerate.by_boundary.front().second.transformNodes(
                        [](const FE::forms::FormExprNode& node) -> std::optional<FormExpr> {
                            if (node.type() == FE::forms::FormExprType::Normal) {
                                return FormExpr::boundaryNormal();
                            }
                            return std::nullopt;
                        });
                    const auto degenerate_tangent = evaluate(degenerate);
                    EXPECT_TRUE(std::isfinite(degenerate_tangent.value));
                    const FE::Real slack = dimension == 2 ? FE::Real{0.0} : bound(degenerate_tangent, measure.value);
                    EXPECT_LE(std::abs(degenerate_tangent.value), measure.value + slack);
                    if ((dimension == 3 || line_points == 1u) && exact_wall_normal) {
                        EXPECT_EQ(degenerate_tangent.value, 0.0);
                    }
                }
            }
        }
    }
}
