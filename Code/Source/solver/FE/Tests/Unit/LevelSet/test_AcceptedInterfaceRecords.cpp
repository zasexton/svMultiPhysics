/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Core/FEException.h"
#include "LevelSet/AcceptedInterfaceRecords.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"
#include "Systems/FESystem.h"
#include "Systems/SystemCollectives.h"
#include "Tests/Support/CapturedLogLines.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "TimeStepping/StepIntegration.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace svmp::FE::level_set::test {
namespace {

namespace ts_test = svmp::FE::timestepping::test;
using systems::ChannelDeclaration;
using systems::ChannelFactor;
using systems::ChannelIdentity;
using systems::ChannelPresence;
using systems::ChannelTerm;
using systems::CheckStep;
using systems::ConditionalSpec;
using systems::RecordCatalogue;
using Rule = ChannelIdentity::Rule;
using Tolerance = systems::ChannelTolerance::Kind;
using Side = geometry::CutIntegrationSide;

constexpr std::uint32_t kExtra = 1u;       // a switch with a conditioned coefficient and the single-owner bit
constexpr std::uint32_t kOther = 2u;       // a switch that requires kExtra
constexpr std::uint32_t kNeedsChoice = 4u; // a switch that requires the first selector chosen
constexpr std::uint32_t kEvaluated = 1u;   // a boundary evaluated at a stage
constexpr std::uint32_t kConstrained = 2u; // a boundary with a conditioned rate

ChannelFactor valueOf(std::string name)
{
    return ChannelFactor{.name = std::move(name)};
}

/// A group catalogue with generic names: three table channels, an optional
/// channel, two instance channels; three ordered steps; two coefficients (one
/// conditioned on kExtra); two boundary coefficients (one conditioned on the
/// tags); two selectors.
std::shared_ptr<const RecordCatalogue> groupCatalogue()
{
    RecordCatalogue catalogue{
        .subject = "test group record",
        .channels = {{.name = "volume", .nonnegative = true},
                     {.name = "area", .nonnegative = true},
                     {.name = "total"},
                     {.name = "extra_rate", .presence = ChannelPresence::Optional},
                     {.name = "{}measure", .nonnegative = true},
                     {.name = "{}energy"}},
        .checks = {ChannelIdentity{.rule = Rule::IntegerSum, .operands = {"{}out_of_order"}},
                   ChannelIdentity{.rule = Rule::LinearCombination,
                                   .operands = {"{}energy"},
                                   .terms = {ChannelTerm{.factors = {valueOf("declared.gain"), valueOf("{}measure")}}},
                                   .tolerance = {.kind = Tolerance::Agree, .factor = 512.0},
                                   .failure = "a row's energy is inconsistent"},
                   ChannelIdentity{.rule = Rule::LinearCombination,
                                   .operands = {"total"},
                                   .terms = {ChannelTerm{.factors = {valueOf("volume")}},
                                             ChannelTerm{.factors = {valueOf("area")}}},
                                   .tolerance = {.kind = Tolerance::Agree, .factor = 512.0},
                                   .failure = "the total is inconsistent"},
                   ChannelIdentity{.rule = Rule::SumOverInstances,
                                   .operands = {"area"},
                                   .input = "boundary_rows",
                                   .terms = {ChannelTerm{.factors = {valueOf("{}measure")}}},
                                   .tolerance = {.kind = Tolerance::Agree, .factor = 512.0},
                                   .failure = "the area is not the sum of the rows"},
                   ChannelIdentity{.rule = Rule::IntegerSum,
                                   .operands = {"listed_declared_boundary_count", "declared_boundary_count"},
                                   .failure = "a declared boundary has no row"},
                   ChannelIdentity{.rule = Rule::PresentIff,
                                   .operands = {"extra_rate", "declared.extra"},
                                   .failure = "the optional rate does not follow its switch"}},
        .coefficient_specs = {params::Spec{.key = "gain", .type = params::ValueType::Real, .lower_bound = 0.0,
                                           .require_finite = true},
                              params::Spec{.key = "scale", .type = params::ValueType::Real, .required = false}},
        .coefficient_conditions = {ConditionalSpec{.key = "scale",
                                                   .when = kExtra,
                                                   .spec = params::Spec{.key = "scale",
                                                                        .type = params::ValueType::Real,
                                                                        .lower_bound = 0.0,
                                                                        .lower_bound_open = true,
                                                                        .require_finite = true}},
                                   ConditionalSpec{.key = "scale", .when = 0u, .spec = std::nullopt}},
        .boundary_coefficient_specs = {params::Spec{.key = "angle", .type = params::ValueType::Real,
                                                    .lower_bound = 0.0, .upper_bound = 3.0,
                                                    .lower_bound_open = true, .upper_bound_open = true,
                                                    .require_finite = true},
                                       params::Spec{.key = "rate", .type = params::ValueType::Real,
                                                    .required = false, .default_value = params::Value{0.0}}},
        .boundary_coefficient_conditions = {ConditionalSpec{.key = "rate",
                                                            .when = kEvaluated | kConstrained,
                                                            .spec = params::Spec{.key = "rate",
                                                                                 .type = params::ValueType::Real,
                                                                                 .lower_bound = 0.0,
                                                                                 .lower_bound_open = true,
                                                                                 .require_finite = true}},
                                            ConditionalSpec{.key = "rate", .when = 0u, .spec = std::nullopt}},
        .admissible_boundary_tags = {0u, kEvaluated, kEvaluated | kConstrained},
        .selectors = {{.name = "method", .value = 2u}, {.name = "grade", .value = 3u}},
        .admissible_selections = {{{.name = "method", .value = 0u}, {.name = "grade", .value = 0u}},
                                  {{.name = "method", .value = 1u}, {.name = "grade", .value = 1u}}},
        .switch_dependencies = {{kOther, kExtra}},
        .selector_dependencies = {{kNeedsChoice, "method"}},
        .single_owner_switches = kExtra,
        .slot_needs = {{.slot = "w", .switches = kExtra, .boundary_tags = kEvaluated}},
        .check_steps = {CheckStep{.flags = {"volume", "area", "total"}, .failure = "the values are invalid"},
                        CheckStep{.flags = {"{}measure", "{}energy"},
                                  .rows = 2u,
                                  .instances = "boundary_rows",
                                  .failure = "the rows are invalid or unsorted"},
                        CheckStep{.flags = {"extra_rate"}, .rows = 4u, .failure = "the optional rate is invalid"}},
        .switch_names = {"extra", "other", "needs_choice"},
        .tag_names = {"evaluated", "constrained"},
        .stage_boundary_tags = kEvaluated,
        .instance_group = "rows",
    };
    return std::make_shared<const RecordCatalogue>(std::move(catalogue));
}

/// A stage catalogue: one table channel and four instance channels.
std::shared_ptr<const RecordCatalogue> stageCatalogue()
{
    RecordCatalogue catalogue{
        .subject = "test stage record",
        .channels = {{.name = "stage_total", .nonnegative = true},
                     {.name = "{}stage_measure", .nonnegative = true},
                     {.name = "{}mean_position", .components = 3u, .presence = ChannelPresence::Optional},
                     {.name = "{}mean_direction", .components = 3u, .presence = ChannelPresence::Optional},
                     {.name = "{}mean_speed", .presence = ChannelPresence::Optional}},
        .checks = {ChannelIdentity{.rule = Rule::IntegerSum, .operands = {"boundary_row_count", "declared_boundary_count"}},
                   ChannelIdentity{.rule = Rule::IntegerSum, .operands = {"{}out_of_order"}}},
        .check_steps = {CheckStep{.flags = {"stage_total"}, .rows = 1u, .failure = "the stage rows do not match"},
                        CheckStep{.flags = {"{}stage_measure", "{}mean_position", "{}mean_direction", "{}mean_speed"},
                                  .rows = 1u,
                                  .instances = "boundary_rows",
                                  .failure = "a stage row is invalid"}},
        .instance_group = "stage_rows",
    };
    return std::make_shared<const RecordCatalogue>(std::move(catalogue));
}

FunctionalGroupTexts groupTexts()
{
    FunctionalGroupTexts texts{
        .declarations_closed = "closed",
        .interface_marker = "interface marker",
        .level_set_field_unknown = "unknown level-set field",
        .level_set_field_shape = "level-set field shape",
        .domain_id_empty = "domain id",
        .owner_empty = "owner",
        .selector_value = {"method value", "grade value"},
        .selectors_together = "selectors together",
        .selection_inadmissible = "selection inadmissible",
        .selector_dependency = "selector dependency",
        .active_side = "active side",
        .coefficient = {"gain", "scale"},
        .switch_dependency = "switch dependency",
        .boundary = "boundary",
        .boundary_duplicate = "boundary duplicate",
        .boundary_tags = "boundary tags",
        .slot_unregistered = "slot unregistered",
        .slot_shape = "slot shape",
        .interface_owned = "marker {} is owned by '{}'",
        .single_owner = "marker {} holds the single-owner switch for '{}'",
        .endpoint_incomplete = "endpoint incomplete",
        .setup_incomplete = "setup incomplete",
        .record_count = "record count",
        .record_order = "record order",
        .geometry_revision_incomplete = "geometry revision incomplete",
        .geometry_provenance = "geometry provenance",
        .stage_presence = "stage presence",
        .stage_provenance_incomplete = "stage provenance incomplete",
        .stage_endpoint_revision = "stage endpoint revision",
        .stage_time = "stage time",
        .stage_shape = "stage shape",
        .stage_parameter_family = "stage parameter family",
        .stage_fraction = "stage fraction",
        .stage_step = "stage step",
        .stage_geometry = "stage geometry",
        .secants_without_stage = "secants without stage",
        .secant_incomplete = "secant incomplete",
        .secant_check = {"secant direction", "secant interval", "secant speed", "secant field speed",
                         "secant mismatch"},
        .initial_secants = "initial secants",
        .history_incomplete = "history incomplete",
        .history_alignment = "history alignment",
        .history_order = "history order",
        .secant_binding = "secant binding",
        .replay_provenance = "replay provenance",
        .replay_differs = "replay differs",
        .secant_channels = {.measure = "stage_measure",
                            .mean_position = "mean_position",
                            .mean_direction = "mean_direction",
                            .mean_field_speed = "mean_speed"},
        .pending_stages = {.staging_phase = "staging",
                           .staging_remote = "staging remote",
                           .staging_overflow = "staging overflow",
                           .endpoint_changed = "endpoint changed",
                           .binding = {.endpoint_revision = "endpoint revision",
                                       .coverage = "coverage",
                                       .storage_phase = "binding storage",
                                       .stage_revision = "stage revision"}},
        .stage_capture = {.boundary_fingerprint_tag = 0x5354414745u,
                          .boundary_fingerprint_texts = {.invalid_marker = "invalid marker",
                                                         .empty_set = "empty set",
                                                         .invalid_incidence = "invalid incidence"},
                          .identity_factor = 512.0},
    };
    texts.stage_capture.texts.unsupported_order = "unsupported order";
    texts.stage_capture.slice_texts.state_layout = "state layout";
    texts.declaration_layout = RecordLayout{
        .owner = "TestOwner",
        .message = "declared group",
        .entries = {recordField("interface_marker"), recordField("w"), recordField("method"),
                    recordField("declared.extra"), recordFieldOrText("declared.scale", "none"),
                    recordCount("boundaries", "boundaries"),
                    recordCount("evaluated", "boundaries", recordBitsSet("tags", kEvaluated)),
                    recordChildren("boundaries", "test_boundary", {"interface_marker"},
                                   {recordField("marker"), recordField("declared.rate")},
                                   recordBitsSet("tags", kEvaluated))}};
    texts.record_layout = RecordLayout{
        .owner = "TestOwner",
        .message = "accepted group",
        .entries = {recordField("accepted_step"), recordField("interface_marker"), recordField("total"),
                    recordField("boundary_row_count"),
                    recordChildren("rows", "test_row", {"accepted_step"}, {recordField("marker"),
                                                                           recordField("measure")}),
                    recordGroup(recordPresent("stage_time"),
                                {recordField("stage_time"),
                                 recordChildren("stage_rows", "test_stage_row", {"accepted_step"},
                                                {recordField("marker"),
                                                 recordFieldOrText("secant.previous_accepted_step", "none")})})}};
    return texts;
}

/// A system on one tetrahedron: the scalar field phi and the vector field w.
struct GroupSystem {
    std::shared_ptr<forms::test::SingleTetraMeshAccess> mesh{std::make_shared<forms::test::SingleTetraMeshAccess>()};
    std::shared_ptr<spaces::H1Space> scalar{std::make_shared<spaces::H1Space>(ElementType::Tetra4, 1)};
    std::shared_ptr<spaces::ProductSpace> vector{std::make_shared<spaces::ProductSpace>(scalar, 3)};
    std::unique_ptr<systems::FESystem> system{std::make_unique<systems::FESystem>(mesh)};
    FieldId w{system->addField(systems::FieldSpec{.name = "w", .space = vector, .components = 3})};
    FieldId phi{system->addField(systems::FieldSpec{.name = "phi", .space = scalar, .components = 1})};

    void setup()
    {
        systems::SetupInputs inputs;
        inputs.topology_override = ts_test::singleTetraTopology();
        system->setup({}, inputs);
    }
};

/// A valid declaration of interface @p marker with two boundaries (5: plain; 9: evaluated and constrained).
FunctionalGroupDeclaration declaration(const GroupSystem& s, int marker = 21)
{
    return FunctionalGroupDeclaration{
        .interface = {.level_set_field = s.phi, .domain_id = "region", .interface_marker = marker},
        .active_side = Side::Negative,
        .fields = {FieldSlot{.name = "w",
                             .requirement = {.field = s.w},
                             .shape = systems::FieldShapeKind::VectorField,
                             .scope = systems::FieldScope::VolumeCell,
                             .in_unknown_vector = true}},
        .switches = kExtra,
        .coefficients = {params::Value{2.0}, params::Value{0.5}},
        .boundaries = {GroupBoundaryDeclaration{.marker = 9,
                                                .tags = kEvaluated | kConstrained,
                                                .coefficients = {params::Value{1.0}, params::Value{0.25}}},
                       GroupBoundaryDeclaration{.marker = 5, .coefficients = {params::Value{2.0}, std::nullopt}}},
        .selectors = {{.name = "method", .value = 1u}, {.name = "grade", .value = 1u}},
        .prefix = "group.",
        .owner = "TestOwner",
        .catalogue = groupCatalogue(),
        .stage_catalogue = stageCatalogue(),
    };
}

/// declaration(s, marker) without switches (so without the conditioned coefficient), owned by "Second".
FunctionalGroupDeclaration plainDeclaration(const GroupSystem& s, int marker)
{
    auto plain = declaration(s, marker);
    plain.switches = 0u;
    plain.coefficients[1] = std::nullopt;
    plain.owner = "Second";
    return plain;
}

/// The text of the InvalidArgumentException @p act throws, or "accepted".
std::string refusal(const std::function<void()>& act)
{
    try {
        act();
    } catch (const InvalidArgumentException& error) {
        return error.message();
    }
    return "accepted";
}

std::string declared(GroupSystem& s, FunctionalGroupDeclaration d)
{
    return refusal([&] {
        testing::internal::CaptureStdout();
        try {
            functionalGroupHistory(*s.system).declare(std::move(d), groupTexts());
        } catch (...) {
            (void)testing::internal::GetCapturedStdout();
            throw;
        }
        (void)testing::internal::GetCapturedStdout();
    });
}

TEST(AcceptedInterfaceRecords, DeclareChecksEachRuleInOrderWithItsText)
{
    using Change = std::function<void(GroupSystem&, FunctionalGroupDeclaration&)>;
    const std::vector<std::pair<std::string, Change>> cases{
        {"interface marker", [](GroupSystem&, auto& d) { d.interface.interface_marker = -1; }},
        {"unknown level-set field", [](GroupSystem&, auto& d) { d.interface.level_set_field = 77; }},
        {"level-set field shape", [](GroupSystem& s, auto& d) { d.interface.level_set_field = s.w; }},
        {"domain id", [](GroupSystem&, auto& d) { d.interface.domain_id.clear(); }},
        {"owner", [](GroupSystem&, auto& d) { d.owner.clear(); }},
        {"method value", [](GroupSystem&, auto& d) { d.selectors[0].value = 2u; }},
        {"grade value", [](GroupSystem&, auto& d) { d.selectors[1].value = 3u; }},
        {"selectors together", [](GroupSystem&, auto& d) { d.selectors[1].value = 0u; }},
        {"selectors together", [](GroupSystem&, auto& d) { d.selectors[0].value = 0u; d.selectors[1].value = 2u; }},
        {"selection inadmissible", [](GroupSystem&, auto& d) { d.selectors[1].value = 2u; }},
        {"selector dependency",
         [](GroupSystem&, auto& d) {
             d.selectors[0].value = 0u;
             d.selectors[1].value = 0u;
             d.switches |= kNeedsChoice;
         }},
        {"active side", [](GroupSystem&, auto& d) { d.active_side = Side::Interface; }},
        {"gain", [](GroupSystem&, auto& d) { d.coefficients[0] = params::Value{-1.0}; }},
        {"gain", [](GroupSystem&, auto& d) { d.coefficients[0] = std::nullopt; }},
        {"scale", [](GroupSystem&, auto& d) { d.coefficients[1] = params::Value{0.0}; }},
        {"scale", [](GroupSystem&, auto& d) { d.switches = 0u; }},  // present without its switch
        {"switch dependency", [](GroupSystem&, auto& d) { d.switches = kOther; d.coefficients[1] = std::nullopt; }},
        {"boundary", [](GroupSystem&, auto& d) { d.boundaries[1].marker = -5; }},
        {"boundary", [](GroupSystem&, auto& d) { d.boundaries[0].coefficients[0] = params::Value{3.0}; }},
        {"boundary duplicate", [](GroupSystem&, auto& d) { d.boundaries[1].marker = 9; }},
        {"boundary tags", [](GroupSystem&, auto& d) { d.boundaries[0].tags = kConstrained; }},
        {"boundary tags", [](GroupSystem&, auto& d) { d.boundaries[0].coefficients[1] = std::nullopt; }},
        {"boundary tags", [](GroupSystem&, auto& d) { d.boundaries[1].coefficients[1] = params::Value{0.0}; }},
        {"slot unregistered", [](GroupSystem&, auto& d) { d.fields.clear(); }},
        {"slot unregistered", [](GroupSystem&, auto& d) { d.fields[0].requirement.field = 77; }},
        {"slot shape", [](GroupSystem& s, auto& d) { d.fields[0].requirement.field = s.phi; }},
        {"slot shape", [](GroupSystem&, auto& d) { d.fields[0].scope = systems::FieldScope::InterfaceFace; }},
    };
    for (const auto& [text, change] : cases) {
        GroupSystem s;
        auto d = declaration(s);
        change(s, d);
        EXPECT_EQ(declared(s, std::move(d)), text) << text;
        EXPECT_TRUE(functionalGroupHistory(*s.system).declarations().empty()) << text;
    }
    // The first failing rule wins: a bad side and a bad gain give the side's text.
    GroupSystem s;
    auto both = declaration(s);
    both.active_side = Side::Interface;
    both.coefficients[0] = params::Value{-1.0};
    EXPECT_EQ(declared(s, std::move(both)), "active side");
    // Without the switch no slot is needed, and the conditioned coefficient is absent.
    auto plain = declaration(s);
    plain.switches = 0u;
    plain.coefficients[1] = std::nullopt;
    plain.fields.clear();
    plain.boundaries = {GroupBoundaryDeclaration{.marker = 5, .coefficients = {params::Value{2.0}, std::nullopt}}};
    EXPECT_EQ(declared(s, std::move(plain)), "accepted");
}

TEST(AcceptedInterfaceRecords, DeclarationsAreSortedUniqueAndOneHoldsTheSingleOwnerSwitch)
{
    GroupSystem s;
    EXPECT_EQ(declared(s, declaration(s, 30)), "accepted");
    EXPECT_EQ(declared(s, declaration(s, 30)), "marker 30 is owned by 'TestOwner'");
    EXPECT_EQ(declared(s, declaration(s, 12)), "marker 30 holds the single-owner switch for 'TestOwner'");
    EXPECT_EQ(declared(s, plainDeclaration(s, 12)), "accepted");
    const auto declarations = functionalGroupHistory(*s.system).declarations();
    ASSERT_EQ(declarations.size(), 2u);
    EXPECT_EQ(declarations[0].interface.interface_marker, 12);
    EXPECT_EQ(declarations[1].interface.interface_marker, 30);
    // Install sorts the boundaries ascending.
    EXPECT_EQ(declarations[1].boundaries[0].marker, 5);
    EXPECT_EQ(declarations[1].boundaries[1].marker, 9);
    EXPECT_EQ(functionalGroupHistory(static_cast<const systems::FESystem&>(*s.system)).declarations().size(), 2u);
}

TEST(AcceptedInterfaceRecords, TheDeclarationRecordPrintsTheDeclaredValues)
{
    GroupSystem s;
    testing::internal::CaptureStdout();
    functionalGroupHistory(*s.system).declare(declaration(s), groupTexts());
    const auto lines = FE::test::capturedLogLines(testing::internal::GetCapturedStdout());
    const auto values = functionalGroupDeclarationValues(functionalGroupHistory(*s.system).declarations()[0]);
    const auto expected = renderRecord(groupTexts().declaration_layout, values).lines();
    ASSERT_EQ(expected.size(), 2u);
    EXPECT_EQ(expected[0],
              "TestOwner: declared group interface_marker=21 w=" + std::to_string(s.w) +
                  " method=1 declared.extra=true declared.scale=0.5 boundaries=2 evaluated=1");
    EXPECT_EQ(expected[1], "TestOwner: declared group diagnostic=test_boundary interface_marker=21 marker=9 "
                           "declared.rate=0.25");
    for (const auto& line : expected) {
        EXPECT_NE(std::find(lines.begin(), lines.end(), "[INFO] " + line), lines.end()) << line;
    }
    // The effective value of an absent slot is its default; a slot of no declaration prints INVALID_FIELD_ID.
    auto without = declaration(s);
    without.fields.clear();
    const auto plain = functionalGroupDeclarationValues(without);
    EXPECT_EQ(std::get<std::uint64_t>(*plain.find("w")), static_cast<std::uint64_t>(INVALID_FIELD_ID));
    EXPECT_EQ(std::get<Real>(*plain.rows("boundaries")[1].find("declared.rate")), 0.0);
    EXPECT_EQ(std::get<bool>(*plain.rows("boundaries")[0].find("declared.constrained")), true);
}

// ---- Records ----

interfaces::LevelSetGeometryRevision revisionOf(const GroupSystem& s, int marker, std::uint64_t key)
{
    return interfaces::LevelSetGeometryRevision{
        .source_id = interfaces::LevelSetInterfaceSource::fromField(s.phi).identifier(),
        .domain_id = "region",
        .interface_marker = marker,
        .source_value_revision = 3u,
        .snapshot_revision_key = key,
    };
}

RecordValue real(Real x)
{
    return RecordValue(std::in_place_type<Real>, x);
}

RecordValue point(Real x, Real y, Real z)
{
    return RecordValue(std::in_place_type<std::vector<Real>>, std::vector<Real>{x, y, z});
}

/// A stage block at @p time whose evaluated boundary 9 has measure 0.5 and the
/// given mean position and speed.
AcceptedInterfaceStage stageAt(const GroupSystem& s, Real time, Real position, Real speed, std::uint64_t endpoint)
{
    AcceptedInterfaceStage stage;
    stage.stage_level = timestepping::endpointTimeLevel(time);
    stage.previous_state_revision = 11u;
    stage.endpoint_state_revision = endpoint;
    stage.stage_state_revision = 13u;
    stage.geometry_revision = revisionOf(s, 21, 99u);
    stage.values = {real(0.5)};
    stage.boundaries = {GroupBoundaryRow{.marker = 9,
                                         .values = {real(0.5), point(position, 0.0, 0.0), point(1.0, 0.0, 0.0),
                                                    real(speed)}}};
    return stage;
}

/// A record of declaration() at step @p step: volume 1, area 0.75 over two
/// rows, total 1.75, the optional rate present (kExtra), and a stage block.
FunctionalGroupRecord recordAt(const GroupSystem& s, Real time, Real position, Real speed,
                               std::uint64_t endpoint = 7u)
{
    FunctionalGroupRecord record;
    record.declaration = declaration(s);
    record.geometry_revision = revisionOf(s, 21, 98u);
    record.cut_topology_revision = 5u;
    record.values = {real(1.0), real(0.75), real(1.75), real(0.125)};
    record.boundaries = {GroupBoundaryRow{.marker = 5, .values = {real(0.25), real(0.5)}},
                         GroupBoundaryRow{.marker = 9, .values = {real(0.5), real(1.0)}}};
    record.stages = {stageAt(s, time, position, speed, endpoint)};
    return record;
}

/// recordAt for plainDeclaration(s, marker) at @p time: the optional rate absent.
FunctionalGroupRecord plainRecordAt(const GroupSystem& s, int marker, Real time)
{
    auto record = recordAt(s, time, 0.2, 0.3);
    record.declaration = plainDeclaration(s, marker);
    record.geometry_revision = revisionOf(s, marker, 98u);
    record.values[3] = RecordValue{};
    record.stages[0].geometry_revision = revisionOf(s, marker, 99u);
    return record;
}

/// The level the integrator issues, with its parameters, for step @p step from
/// @p start over @p dt: a stage inside the step (stage fraction below one).
systems::OperatorStageMeasurementMetadata parameterLevel(std::uint64_t step, Real start, Real dt)
{
    return ts_test::issuedParameterLevel(
        0.5, ts_test::IssuedAttempt{.step = step, .attempt = 0u, .start = start, .end = start + dt, .dt = dt});
}

FunctionalGroupEndpoint endpointAt(std::uint64_t step, Real time, Real dt)
{
    return FunctionalGroupEndpoint{.stamp = {.step = step, .time = time, .dt = dt},
                                   .pre_maintenance_state_revision = 7u,
                                   .state_revision = 8u};
}

/// A set-up system with declaration(s) and, when @p with_plain_group,
/// plainDeclaration(s, 12) before it.
struct RecordedSystem {
    GroupSystem s{};
    FunctionalGroupHistory history{functionalGroupHistory(*s.system)};

    explicit RecordedSystem(bool with_plain_group = false)
    {
        testing::internal::CaptureStdout();
        history.declare(declaration(s), groupTexts());
        if (with_plain_group) {
            history.declare(plainDeclaration(s, 12), groupTexts());
        }
        (void)testing::internal::GetCapturedStdout();
        s.setup();
    }

    std::string recorded(const FunctionalGroupEndpoint& endpoint, std::vector<FunctionalGroupRecord> records)
    {
        return refusal([&] {
            testing::internal::CaptureStdout();
            try {
                history.record(endpoint, records);
            } catch (...) {
                (void)testing::internal::GetCapturedStdout();
                throw;
            }
            (void)testing::internal::GetCapturedStdout();
        });
    }
};

TEST(AcceptedInterfaceRecords, ARecordIsCheckedAppendedAndPrinted)
{
    RecordedSystem r;
    testing::internal::CaptureStdout();
    r.history.record(endpointAt(1u, 0.1, 0.1), std::vector<FunctionalGroupRecord>{recordAt(r.s, 0.1, 0.2, 0.3)});
    const auto lines = FE::test::capturedLogLines(testing::internal::GetCapturedStdout());
    ASSERT_EQ(r.history.history().size(), 1u);
    const auto& kept = r.history.history().front();
    EXPECT_EQ(kept.stamp.step, 1u);
    EXPECT_EQ(kept.state_revision, 8u);
    EXPECT_EQ(kept.declaration.owner, "TestOwner");
    const std::vector<std::string> expected{
        "TestOwner: accepted group accepted_step=1 interface_marker=21 total=1.75 boundary_row_count=2 stage_time=0.1",
        "TestOwner: accepted group diagnostic=test_row accepted_step=1 marker=5 measure=0.25",
        "TestOwner: accepted group diagnostic=test_row accepted_step=1 marker=9 measure=0.5",
        "TestOwner: accepted group diagnostic=test_stage_row accepted_step=1 marker=9 "
        "secant.previous_accepted_step=none",
    };
    for (const auto& line : expected) {
        EXPECT_NE(std::find(lines.begin(), lines.end(), "[INFO] " + line), lines.end()) << line;
    }
    // Declarations close with the first accepted group.
    EXPECT_EQ(declared(r.s, declaration(r.s, 40)), "closed");
}

TEST(AcceptedInterfaceRecords, RecordChecksTheProvenanceTheCatalogueAndTheStageInOrder)
{
    using Change = std::function<void(FunctionalGroupEndpoint&, FunctionalGroupRecord&)>;
    const std::vector<std::pair<std::string, Change>> cases{
        {"endpoint incomplete", [](auto& e, auto&) { e.stamp.dt = -1.0; }},
        {"endpoint incomplete", [](auto& e, auto&) { e.state_revision = 0u; }},
        {"endpoint incomplete", [](auto& e, auto&) { e.extension_map_revision = 0u; }},
        {"record order", [](auto&, auto& g) { g.declaration.interface.interface_marker = 22; }},
        {"geometry revision incomplete", [](auto&, auto& g) { g.geometry_revision.snapshot_revision_key = 0u; }},
        {"geometry provenance", [](auto&, auto& g) { g.geometry_revision.domain_id = "other"; }},
        {"geometry provenance", [](auto&, auto& g) { g.cut_topology_revision = 0u; }},
        {"the values are invalid", [](auto&, auto& g) { g.values[1] = real(-1.0); }},
        {"the rows are invalid or unsorted", [](auto&, auto& g) { std::swap(g.boundaries[0], g.boundaries[1]); }},
        {"a row's energy is inconsistent", [](auto&, auto& g) { g.boundaries[0].values[1] = real(0.6); }},
        {"the total is inconsistent", [](auto&, auto& g) { g.values[2] = real(1.8); }},
        {"the area is not the sum of the rows", [](auto&, auto& g) { g.values[1] = real(0.7); g.values[2] = real(1.7); }},
        {"a declared boundary has no row", [](auto&, auto& g) { g.boundaries.pop_back(); g.values[1] = real(0.25); g.values[2] = real(1.25); }},
        {"the optional rate does not follow its switch", [](auto&, auto& g) { g.values[3] = RecordValue{}; }},
        {"the optional rate is invalid", [](auto&, auto& g) { g.values[3] = real(std::numeric_limits<Real>::infinity()); }},
        {"stage presence", [](auto&, auto& g) { g.stages.clear(); }},
        {"stage provenance incomplete", [](auto&, auto& g) { g.stages[0].stage_state_revision = 0u; }},
        {"stage endpoint revision", [](auto&, auto& g) { g.stages[0].endpoint_state_revision = 6u; }},
        {"stage time", [](auto&, auto& g) { g.stages[0].stage_level.state_time = 0.05; }},
        {"stage shape", [](auto&, auto& g) {
             g.stages[0].stage_level.stage_fraction = 0.5;
             g.stages[0].stage_level.state_time = 0.05;
         }},
        // A stage issued inside the step with the integrator's parameters: its
        // shape, then the parameter family, the stage fraction and the step,
        // each failing alone, then two at once (the first wins).
        {"stage shape", [](auto&, auto& g) {
             g.stages[0].stage_level = parameterLevel(1u, 0.0, 0.1);
             g.stages[0].stage_level.capabilities.exact_capture_required = false;
         }},
        {"stage parameter family", [](auto&, auto& g) {
             g.stages[0].stage_level = parameterLevel(1u, 0.0, 0.1);
             g.stages[0].stage_level.integrator_parameters[2].second += 0.125;
         }},
        {"stage fraction", [](auto&, auto& g) {
             g.stages[0].stage_level = parameterLevel(1u, 0.0, 0.1);
             g.stages[0].stage_level.stage_fraction = 0.75;
             g.stages[0].stage_level.state_time = 0.1 - 0.25 * 0.1;
         }},
        {"stage step", [](auto&, auto& g) {
             g.stages[0].stage_level = parameterLevel(1u, 0.0, 0.1);
             g.stages[0].stage_level.integrator_parameters[3].second = 0.2;
         }},
        {"stage parameter family", [](auto&, auto& g) {
             g.stages[0].stage_level = parameterLevel(1u, 0.0, 0.1);
             g.stages[0].stage_level.integrator_parameters[2].second += 0.125;
             g.stages[0].stage_level.stage_fraction = 0.75;
             g.stages[0].stage_level.state_time = 0.1 - 0.25 * 0.1;
         }},
        {"stage fraction", [](auto&, auto& g) {
             g.stages[0].stage_level = parameterLevel(1u, 0.0, 0.1);
             g.stages[0].stage_level.stage_fraction = 0.75;
             g.stages[0].stage_level.state_time = 0.1 - 0.25 * 0.1;
             g.stages[0].stage_level.integrator_parameters[3].second = 0.2;
         }},
        {"stage step", [](auto&, auto& g) {
             g.stages[0].stage_level = parameterLevel(1u, 0.0, 0.1);
             g.stages[0].stage_level.integrator_parameters[3].second = 0.2;
             g.stages[0].geometry_revision.interface_marker = 4;
         }},
        {"stage geometry", [](auto&, auto& g) { g.stages[0].geometry_revision.interface_marker = 4; }},
        {"the stage rows do not match", [](auto&, auto& g) { g.stages[0].boundaries.clear(); }},
        {"a stage row is invalid", [](auto&, auto& g) { g.stages[0].boundaries[0].marker = 5; }},
        {"secant incomplete", [](auto&, auto& g) { g.centroid_secants.push_back({.boundary_marker = 9}); }},
    };
    for (const auto& [text, change] : cases) {
        RecordedSystem r;
        auto endpoint = endpointAt(1u, 0.1, 0.1);
        auto record = recordAt(r.s, 0.1, 0.2, 0.3);
        change(endpoint, record);
        EXPECT_EQ(r.recorded(endpoint, {record}), text) << text;
        EXPECT_TRUE(r.history.history().empty()) << text;
    }
    RecordedSystem r;
    EXPECT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {}), "record count");
}

// Before any record: the endpoint, then a system that is not set up.
TEST(AcceptedInterfaceRecords, RecordRefusesASystemThatIsNotSetUp)
{
    GroupSystem s;
    auto history = functionalGroupHistory(*s.system);
    testing::internal::CaptureStdout();
    history.declare(declaration(s), groupTexts());
    (void)testing::internal::GetCapturedStdout();
    const auto recorded = [&](const FunctionalGroupEndpoint& endpoint) {
        return refusal([&] {
            history.record(endpoint, std::vector<FunctionalGroupRecord>{recordAt(s, 0.1, 0.2, 0.3)});
        });
    };
    auto incomplete = endpointAt(1u, 0.1, 0.1);
    incomplete.state_revision = 0u;
    EXPECT_EQ(recorded(incomplete), "endpoint incomplete");
    EXPECT_EQ(recorded(endpointAt(1u, 0.1, 0.1)), "setup incomplete");
    EXPECT_TRUE(history.history().empty());
}

// The latest accepted group of two declarations, written here as no record
// call writes it: not whole, or not aligned in its stamp, its revisions or its
// declarations.  Unchanged, the next step reaches the secant binding.
TEST(AcceptedInterfaceRecords, TheLatestGroupMustBeWholeAndAligned)
{
    using Change = std::function<void(std::vector<FunctionalGroupRecord>&)>;
    const std::vector<std::pair<std::string, Change>> cases{
        {"history incomplete", [](auto& h) { h.pop_back(); }},
        {"history incomplete", [](auto& h) { h.pop_back(); h[0].state_revision = 9u; }},
        {"history alignment", [](auto& h) { h[1].stamp.time = 0.2; }},
        {"history alignment", [](auto& h) { h[1].pre_maintenance_state_revision = 6u; }},
        {"history alignment", [](auto& h) { h[1].state_revision = 9u; }},
        {"history alignment", [](auto& h) { h[1].extension_map_revision = 4u; }},
        {"history alignment", [](auto& h) { h[0].declaration.owner = "Other"; }},
        {"history alignment", [](auto& h) { h[1].declaration.selectors[1].value = 0u; }},
        {"secant binding", [](auto&) {}},
    };
    for (const auto& [text, change] : cases) {
        RecordedSystem r(true);
        ASSERT_EQ(r.history.declarations().size(), 2u);
        ASSERT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {plainRecordAt(r.s, 12, 0.1), recordAt(r.s, 0.1, 0.2, 0.3)}),
                  "accepted");
        auto& kept = r.s.system->attachment<FunctionalGroupStore>().groups.history;
        ASSERT_EQ(kept.size(), 2u);
        change(kept);
        const auto size = kept.size();
        EXPECT_EQ(r.recorded(endpointAt(2u, 0.2, 0.1), {plainRecordAt(r.s, 12, 0.2), recordAt(r.s, 0.2, 0.25, 0.4)}),
                  text)
            << text;
        EXPECT_EQ(kept.size(), size) << text;
    }
}

// A stage issued inside the step with the integrator's parameters (stage
// fraction below one): the record is accepted and keeps the issued level, an
// identical replay is accepted and a replay at the step's end differs.  The
// next step is half as long, so its secant spans the two issued stage times,
// not the steps' ends: a secant over the ends is refused.
TEST(AcceptedInterfaceRecords, AStageInsideTheStepIsRecordedAndItsSecantSpansTheIssuedStageTimes)
{
    RecordedSystem r;
    const auto first_level = parameterLevel(1u, 0.0, 0.1);
    ASSERT_FALSE(first_level.integrator_parameters.empty());
    ASSERT_LT(first_level.stage_fraction, 1.0);
    auto first = recordAt(r.s, 0.1, 0.2, 0.3);
    first.stages[0].stage_level = first_level;
    EXPECT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {first}), "accepted");
    ASSERT_EQ(r.history.history().size(), 1u);
    EXPECT_EQ(r.history.history().front().stages[0].stage_level, first_level);
    const auto& declared_group = r.history.declarations()[0];
    const auto values =
        functionalGroupRecordValues(r.history.history().front(), declared_group, *declared_group.catalogue);
    EXPECT_EQ(values.real("stage_time"), std::optional<Real>(first_level.state_time));
    EXPECT_EQ(values.real("stage_fraction"), std::optional<Real>(first_level.stage_fraction));
    using Parameters = std::vector<std::pair<std::string, Real>>;
    EXPECT_EQ(std::get<Parameters>(*values.find("stage_integrator_parameters")), first_level.integrator_parameters);
    EXPECT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {first}), "accepted");
    EXPECT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {recordAt(r.s, 0.1, 0.2, 0.3)}), "replay differs");
    EXPECT_EQ(r.history.history().size(), 1u);

    const auto second_level = parameterLevel(2u, 0.1, 0.05);
    auto next = recordAt(r.s, 0.15, 0.25, 0.4);
    next.stages[0].stage_level = second_level;
    const auto secants = [](Real previous_stage_time, Real current_stage_time) {
        return interfaces::deriveCentroidSecantKinematics(
            interfaces::CentroidSecantEndpoint{
                .accepted_step = 1u, .accepted_time = 0.1, .stage_time = previous_stage_time,
                .stage_state_revision = 13u, .snapshot_revision_key = 99u,
                .samples = std::vector<interfaces::CentroidSample>{{.marker = 9, .measure = 0.5,
                                                                    .mean_position = {{0.2, 0.0, 0.0}},
                                                                    .mean_direction = {{1.0, 0.0, 0.0}},
                                                                    .mean_field_speed = 0.3}}},
            2u, current_stage_time,
            std::vector<interfaces::CentroidSample>{{.marker = 9, .measure = 0.5, .mean_position = {{0.25, 0.0, 0.0}},
                                                     .mean_direction = {{1.0, 0.0, 0.0}}, .mean_field_speed = 0.4}});
    };
    next.centroid_secants = secants(0.1, 0.15);
    ASSERT_EQ(next.centroid_secants.size(), 1u);
    EXPECT_EQ(r.recorded(endpointAt(2u, 0.15, 0.05), {next}), "secant interval");
    next.centroid_secants = secants(first_level.state_time, second_level.state_time);
    ASSERT_EQ(next.centroid_secants.size(), 1u);
    EXPECT_EQ(next.centroid_secants[0].stage_time_interval, second_level.state_time - first_level.state_time);
    EXPECT_GT(std::abs(next.centroid_secants[0].stage_time_interval - 0.05), 0.01);
    EXPECT_EQ(r.recorded(endpointAt(2u, 0.15, 0.05), {next}), "accepted");
    ASSERT_EQ(r.history.history().size(), 2u);
    EXPECT_EQ(r.history.history().back().centroid_secants, next.centroid_secants);
}

TEST(AcceptedInterfaceRecords, TheHistoryOrdersReplaysAndBindsSecants)
{
    RecordedSystem r;
    ASSERT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {recordAt(r.s, 0.1, 0.2, 0.3)}), "accepted");
    // An identical replay publishes nothing; a different one is refused.
    EXPECT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {recordAt(r.s, 0.1, 0.2, 0.3)}), "accepted");
    EXPECT_EQ(r.history.history().size(), 1u);
    auto changed = recordAt(r.s, 0.1, 0.2, 0.3);
    changed.stages[0].values[0] = real(0.4);
    EXPECT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {changed}), "replay differs");
    auto other_endpoint = endpointAt(1u, 0.1, 0.1);
    other_endpoint.state_revision = 9u;
    EXPECT_EQ(r.recorded(other_endpoint, {recordAt(r.s, 0.1, 0.2, 0.3)}), "replay provenance");
    // +0 and -0 record the same value.
    auto zero = recordAt(r.s, 0.1, 0.2, 0.3);
    zero.stages[0].boundaries[0].values[2] = point(1.0, -0.0, 0.0);
    EXPECT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {zero}), "accepted");
    // An earlier step is refused.
    EXPECT_EQ(r.recorded(endpointAt(0u, 0.0, 0.1), {recordAt(r.s, 0.0, 0.2, 0.3)}), "history order");

    // The next step: its secant must be the one the history binds.
    auto next = recordAt(r.s, 0.2, 0.25, 0.4);
    EXPECT_EQ(r.recorded(endpointAt(2u, 0.2, 0.1), {next}), "secant binding");
    const std::vector<interfaces::CentroidSample> previous{
        {.marker = 9, .measure = 0.5, .mean_position = {{0.2, 0.0, 0.0}}, .mean_direction = {{1.0, 0.0, 0.0}},
         .mean_field_speed = 0.3}};
    const std::vector<interfaces::CentroidSample> current{
        {.marker = 9, .measure = 0.5, .mean_position = {{0.25, 0.0, 0.0}}, .mean_direction = {{1.0, 0.0, 0.0}},
         .mean_field_speed = 0.4}};
    next.centroid_secants = interfaces::deriveCentroidSecantKinematics(
        interfaces::CentroidSecantEndpoint{.accepted_step = 1u, .accepted_time = 0.1, .stage_time = 0.1,
                                           .stage_state_revision = 13u, .snapshot_revision_key = 99u,
                                           .samples = previous},
        2u, 0.2, current);
    ASSERT_EQ(next.centroid_secants.size(), 1u);
    // Each of the five consistency checks fails alone, with its own text.
    using SecantChange = std::function<void(interfaces::CentroidSecantKinematics&)>;
    const std::vector<std::pair<std::string, SecantChange>> secant_cases{
        {"secant direction", [](auto& k) { k.projection_direction[0] *= 1.5; }},
        {"secant interval", [](auto& k) { k.stage_time_interval *= 1.5; }},
        {"secant speed", [](auto& k) { k.projected_centroid_speed += 1.0e-6; }},
        {"secant field speed", [](auto& k) { k.mean_field_speed += 1.0e-6; }},
        {"secant mismatch", [](auto& k) { k.field_minus_geometric_speed += 1.0e-6; }},
    };
    for (const auto& [text, change] : secant_cases) {
        auto inconsistent = next;
        change(inconsistent.centroid_secants[0]);
        EXPECT_EQ(r.recorded(endpointAt(2u, 0.2, 0.1), {inconsistent}), text) << text;
    }
    EXPECT_EQ(r.recorded(endpointAt(2u, 0.2, 0.1), {next}), "accepted");
    ASSERT_EQ(r.history.history().size(), 2u);
    const auto printed = functionalGroupRecordValues(r.history.history().back(), r.history.declarations()[0],
                                                     *r.history.declarations()[0].catalogue);
    EXPECT_EQ(std::get<std::uint64_t>(
                  *printed.rows("stage_rows").front().find("secant.previous_accepted_step")),
              1u);
}

TEST(AcceptedInterfaceRecords, TheFirstGroupCarriesNoSecantAndNoRecordsWithoutDeclarations)
{
    RecordedSystem r;
    auto record = recordAt(r.s, 0.1, 0.2, 0.3);
    record.centroid_secants = interfaces::deriveCentroidSecantKinematics(
        interfaces::CentroidSecantEndpoint{
            .accepted_step = 0u, .accepted_time = 0.0, .stage_time = 0.0, .stage_state_revision = 13u,
            .snapshot_revision_key = 99u,
            .samples = std::vector<interfaces::CentroidSample>{{.marker = 9, .measure = 0.5,
                                                                .mean_position = {{0.1, 0.0, 0.0}},
                                                                .mean_direction = {{1.0, 0.0, 0.0}},
                                                                .mean_field_speed = 0.3}}},
        1u, 0.1,
        std::vector<interfaces::CentroidSample>{{.marker = 9, .measure = 0.5, .mean_position = {{0.2, 0.0, 0.0}},
                                                 .mean_direction = {{1.0, 0.0, 0.0}}, .mean_field_speed = 0.3}});
    ASSERT_EQ(record.centroid_secants.size(), 1u);
    EXPECT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {record}), "initial secants");

    // A group without a stage boundary refuses a secant without a stage.
    GroupSystem plain_system;
    auto plain = declaration(plain_system);
    plain.boundaries = {GroupBoundaryDeclaration{.marker = 5, .coefficients = {params::Value{2.0}, std::nullopt}}};
    testing::internal::CaptureStdout();
    functionalGroupHistory(*plain_system.system).declare(plain, groupTexts());
    (void)testing::internal::GetCapturedStdout();
    plain_system.setup();
    auto unstaged = recordAt(plain_system, 0.1, 0.2, 0.3);
    unstaged.boundaries.pop_back();
    unstaged.values[1] = real(0.25);
    unstaged.values[2] = real(1.25);
    EXPECT_EQ(refusal([&] {
                  functionalGroupHistory(*plain_system.system)
                      .record(endpointAt(1u, 0.1, 0.1), std::vector<FunctionalGroupRecord>{unstaged});
              }),
              "stage presence");
    unstaged.stages.clear();
    unstaged.centroid_secants.push_back({});
    EXPECT_EQ(refusal([&] {
                  functionalGroupHistory(*plain_system.system)
                      .record(endpointAt(1u, 0.1, 0.1), std::vector<FunctionalGroupRecord>{unstaged});
              }),
              "secants without stage");

    GroupSystem empty;
    empty.setup();
    EXPECT_EQ(refusal([&] { functionalGroupHistory(*empty.system).record(endpointAt(1u, 0.1, 0.1), {}); }),
              "accepted");
    EXPECT_EQ(refusal([&] {
                  functionalGroupHistory(*empty.system)
                      .record(endpointAt(1u, 0.1, 0.1), std::vector<FunctionalGroupRecord>{record});
              }),
              "FunctionalGroupHistory::record: records were supplied without declarations");
}

// The check derives: a per-boundary derive once per boundary row, so none
// for a group without rows, and a table derive once.
TEST(AcceptedInterfaceRecords, APerBoundaryDeriveRunsOncePerRowAndNotWithoutRows)
{
    auto catalogue = std::make_shared<RecordCatalogue>(*groupCatalogue());
    catalogue->check_derives = {
        ChannelDeclaration{.name = "{}expected_energy",
                           .identity = {.rule = Rule::LinearCombination,
                                        .terms = {ChannelTerm{.factors = {valueOf("declared.gain"),
                                                                          valueOf("{}measure")}}}}},
        ChannelDeclaration{.name = "expected_total",
                           .identity = {.rule = Rule::LinearCombination,
                                        .terms = {ChannelTerm{.factors = {valueOf("volume")}},
                                                  ChannelTerm{.factors = {valueOf("area")}}}}}};
    catalogue->checks[1].terms = {ChannelTerm{.factors = {valueOf("{}expected_energy")}}};
    catalogue->checks[2].terms = {ChannelTerm{.factors = {valueOf("expected_total")}}};
    const auto recorded = [&](bool with_boundaries) {
        GroupSystem s;
        auto group = declaration(s);
        group.catalogue = catalogue;
        auto record = recordAt(s, 0.1, 0.2, 0.3);
        if (!with_boundaries) {
            group.boundaries.clear();
            record.boundaries.clear();
            record.stages.clear();
            record.values[1] = real(0.0);
            record.values[2] = real(1.0);
        }
        record.declaration = group;
        testing::internal::CaptureStdout();
        functionalGroupHistory(*s.system).declare(group, groupTexts());
        (void)testing::internal::GetCapturedStdout();
        s.setup();
        const auto outcome = refusal([&] {
            testing::internal::CaptureStdout();
            try {
                functionalGroupHistory(*s.system)
                    .record(endpointAt(1u, 0.1, 0.1), std::vector<FunctionalGroupRecord>{record});
            } catch (...) {
                (void)testing::internal::GetCapturedStdout();
                throw;
            }
            (void)testing::internal::GetCapturedStdout();
        });
        return outcome;
    };
    EXPECT_EQ(recorded(true), "accepted");
    EXPECT_EQ(recorded(false), "accepted");
}

TEST(AcceptedInterfaceRecords, TheRecordTableNamesEveryValueTheChecksRead)
{
    GroupSystem s;
    const auto d = [&] {
        auto installed = declaration(s);
        std::swap(installed.boundaries[0], installed.boundaries[1]);
        return installed;
    }();
    auto record = recordAt(s, 0.1, 0.2, 0.3);
    record.stamp = {.step = 3u, .time = 0.1, .dt = 0.1};
    const auto values = functionalGroupRecordValues(record, d, *d.catalogue);
    EXPECT_EQ(values.real("step_length"), std::optional<Real>(0.1));
    EXPECT_EQ(std::get<bool>(*values.find("declared.extra")), true);
    EXPECT_EQ(std::get<bool>(*values.find("declared.other")), false);
    EXPECT_EQ(values.real("declared.gain"), std::optional<Real>(2.0));
    EXPECT_EQ(std::vector<std::string>(values.names("boundary_rows").begin(), values.names("boundary_rows").end()),
              (std::vector<std::string>{"row.0.", "row.1."}));
    EXPECT_EQ(values.real("row.1.measure"), std::optional<Real>(0.5));
    EXPECT_EQ(std::get<std::int64_t>(*values.find("row.1.marker")), 9);
    EXPECT_EQ(std::get<std::uint64_t>(*values.find("row.1.tags")), static_cast<std::uint64_t>(kEvaluated | kConstrained));
    EXPECT_EQ(std::get<bool>(*values.find("row.1.declared.constrained")), true);
    EXPECT_EQ(values.real("row.1.declared.rate"), std::optional<Real>(0.25));
    EXPECT_EQ(std::get<std::uint64_t>(*values.find("row.0.out_of_order")), 0u);
    EXPECT_EQ(std::get<std::uint64_t>(*values.find("declared_boundary_count")), 2u);
    EXPECT_EQ(std::get<std::uint64_t>(*values.find("listed_declared_boundary_count")), 2u);
    EXPECT_EQ(values.rows("rows").size(), 2u);
    EXPECT_EQ(values.real("stage_time"), std::optional<Real>(0.1));
    EXPECT_EQ(values.real("stage_total"), std::optional<Real>(0.5));
    ASSERT_EQ(values.rows("stage_rows").size(), 1u);
    EXPECT_TRUE(std::holds_alternative<std::monostate>(
        *values.rows("stage_rows").front().find("secant.previous_accepted_step")));
    // A record without a stage leaves stage_time and the stage catalogue's table channels absent; without a stage
    // catalogue it names none of them.
    record.stages.clear();
    const auto stageless = functionalGroupRecordValues(record, d, *d.catalogue);
    EXPECT_TRUE(std::holds_alternative<std::monostate>(*stageless.find("stage_time")));
    ASSERT_NE(stageless.find("stage_total"), nullptr);
    EXPECT_TRUE(std::holds_alternative<std::monostate>(*stageless.find("stage_total")));
    EXPECT_EQ(stageless.find("stage_fraction"), nullptr);
    auto without_catalogue = d;
    without_catalogue.stage_catalogue.reset();
    EXPECT_EQ(functionalGroupRecordValues(record, without_catalogue, *d.catalogue).find("stage_total"), nullptr);
}

TEST(AcceptedInterfaceRecords, ContentKeysFollowTheWordsWithoutTheLawOrTheSignOfZero)
{
    GroupSystem s;
    const auto base = declaration(s);
    auto same = base;
    same.coefficients[1] = params::Value{0.5};
    same.boundaries[0].point_law = [](const interfaces::SnapshotPointFrame&, const interfaces::SnapshotLawInputs&,
                                      std::span<Real>) {};
    EXPECT_EQ(functionalGroupContentKey(base), functionalGroupContentKey(same));
    EXPECT_TRUE(sameFunctionalGroupDeclaration(base, same));
    auto zero = base;
    zero.interface.isovalue = -0.0;
    EXPECT_EQ(functionalGroupContentKey(base), functionalGroupContentKey(zero));
    std::vector<FunctionalGroupDeclaration> different(6u, base);
    different[0].coefficients[1] = params::Value{0.25};
    different[1].coefficients[1] = std::nullopt;
    different[2].boundaries[0].tags = kEvaluated;
    different[3].selectors[1].value = 2u;
    different[4].owner = "Other";
    different[5].fields[0].in_unknown_vector = false;
    for (std::size_t i = 0; i < different.size(); ++i) {
        EXPECT_NE(functionalGroupContentKey(base), functionalGroupContentKey(different[i])) << i;
        EXPECT_FALSE(sameFunctionalGroupDeclaration(base, different[i])) << i;
    }
    EXPECT_NE(functionalGroupContentKey(base), 0u);
}

TEST(AcceptedInterfaceRecords, CoverageNamesTheGroupsAndTheStageGroupsOnOneRank)
{
    GroupSystem s;
    const systems::DeclarationCoverageTexts texts{.count = "count", .content = "content",
                                                  .coefficients = "coefficients", .selected_count = "selected"};
    const systems::CollectiveCommunicator serial;
    const std::vector<FunctionalGroupDeclaration> none;
    const auto empty = requireFunctionalGroupCoverage(none, serial, texts);
    EXPECT_FALSE(empty.has_group);
    EXPECT_FALSE(empty.has_stage_group);
    std::vector<FunctionalGroupDeclaration> groups{declaration(s)};
    const auto staged = requireFunctionalGroupCoverage(groups, serial, texts);
    EXPECT_TRUE(staged.has_group);
    EXPECT_TRUE(staged.has_stage_group);
    groups[0].boundaries = {GroupBoundaryDeclaration{.marker = 5, .coefficients = {params::Value{2.0}, std::nullopt}}};
    EXPECT_FALSE(hasStageBoundary(groups[0]));
    const auto unstaged = requireFunctionalGroupCoverage(groups, serial, texts);
    EXPECT_TRUE(unstaged.has_group);
    EXPECT_FALSE(unstaged.has_stage_group);
}

// The stage blocks of an attempt: one stage-only record per declaration, the
// block of each declaration with a stage boundary in order; the captured
// fields (the level set and each slot the catalogue needs for a stage
// boundary) and the boundary fingerprint of those declarations only; the
// capture context with the owner's data the first declaration gave.  Staged
// with their evidence, the blocks are bound to the accepted endpoint with the
// own stage's state after the endpoint check, with the owner's texts, and
// discarded with it; a store without a declaration with a stage boundary
// binds nothing, and one without declarations stages nothing.
TEST(AcceptedInterfaceRecords, TheStageBlocksOfAnAttemptAreStagedBoundAndDiscarded)
{
    GroupSystem s;
    auto without_stage = declaration(s, 30);
    without_stage.boundaries[0].tags = 0u;
    const std::vector<FunctionalGroupDeclaration> declarations{declaration(s, 21), without_stage};
    const auto records = stageOnlyRecords(declarations, {stageAt(s, 0.5, 0.2, 0.3, 7u)});
    ASSERT_EQ(records.size(), 2u);
    ASSERT_EQ(records[0].stages.size(), 1u);
    EXPECT_EQ(records[0].stages[0].stage_level, timestepping::endpointTimeLevel(0.5));
    EXPECT_TRUE(records[1].stages.empty());
    EXPECT_TRUE(records[0].values.empty());
    EXPECT_THROW((void)stageOnlyRecords(declarations, {}), std::invalid_argument);
    EXPECT_THROW((void)stageOnlyRecords(declarations, {stageAt(s, 0.5, 0.2, 0.3, 7u), stageAt(s, 0.5, 0.2, 0.3, 7u)}),
                 std::invalid_argument);

    EXPECT_EQ(interfaceStageCapturedFields(declarations), (std::vector<FieldId>{s.phi, s.w}));
    {
        // A slot needed only where a boundary carries a tag the stage boundary lacks is not captured.
        auto catalogue = *groupCatalogue();
        catalogue.slot_needs[0].boundary_tags = kEvaluated | kConstrained;
        auto evaluated_only = declaration(s, 21);
        evaluated_only.boundaries[0].tags = kEvaluated;
        evaluated_only.catalogue = std::make_shared<const RecordCatalogue>(catalogue);
        const std::array<FunctionalGroupDeclaration, 1> one{evaluated_only};
        EXPECT_EQ(interfaceStageCapturedFields(one), (std::vector<FieldId>{s.phi}));
        auto without_slot = declaration(s, 21);
        without_slot.fields.clear();
        const std::array<FunctionalGroupDeclaration, 1> lacking{without_slot};
        EXPECT_THROW((void)interfaceStageCapturedFields(lacking), std::invalid_argument);
    }
    const auto data = groupTexts().stage_capture;
    const std::array<int, 1> stage_markers{9};
    EXPECT_EQ(interfaceStageBoundaryFingerprint(*s.mesh, declarations, data),
              systems::record_support::boundaryFaceIncidenceFingerprint(*s.mesh, stage_markers, data.boundary_fingerprint_tag,
                                                                       data.boundary_fingerprint_texts));
    EXPECT_THROW((void)interfaceStageBoundaryFingerprint(*s.mesh, std::span(declarations).subspan(1u), data),
                 std::invalid_argument)
        << "no boundary evaluated at a stage";

    RecordedSystem r;
    const systems::CollectiveCommunicator serial{};
    const systems::OperatorStageCapabilities row{};
    const auto context = stageCaptureContext(*r.s.system, serial, true, row, "row", r.history.declarations(), 3);
    EXPECT_EQ(context.captured_fields, (std::vector<FieldId>{r.s.phi, r.s.w}));
    EXPECT_EQ(context.boundary_fingerprint(*r.s.mesh), interfaceStageBoundaryFingerprint(*r.s.mesh, r.history.declarations(), data));
    EXPECT_EQ(context.identity_factor, 512.0);
    EXPECT_EQ(context.texts.unsupported_order, "unsupported order");
    EXPECT_EQ(context.slice_texts.state_layout, std::string_view("state layout"));
    EXPECT_EQ(context.stage_record_name, "row");
    EXPECT_EQ(context.state_size, 3);

    const std::vector<Real> endpoint{1.0, -2.0, 0.5};
    std::vector<timestepping::AttemptStageState> states(1u);
    states[0].state = {0.25, -0.0, 4.0};
    r.history.stagePendingStages(stageOnlyRecords(r.history.declarations(), {stageAt(r.s, 0.5, 0.2, 0.3, 7u)}),
                                 PendingStageEvidence{.stage_states = states,
                                                      .boundary_constraints = {{.interface_marker = 21}},
                                                      .endpoint_state_revision = systems::stateRevision(endpoint)},
                                 serial);
    ASSERT_EQ(r.history.pendingStages().size(), 1u);
    const auto bind_refusal = [&](std::span<const Real> state) {
        try {
            r.history.bindPendingStagesToEndpoint(state, 11u, serial);
        } catch (const std::runtime_error& error) {
            return std::string(error.what());
        }
        return std::string("bound");
    };
    auto changed = endpoint;
    changed[1] = 2.0;
    EXPECT_EQ(bind_refusal(changed), "endpoint changed");
    EXPECT_EQ(r.history.pendingStages()[0].stages[0].endpoint_state_revision, 7u);
    EXPECT_EQ(bind_refusal(endpoint), "bound");
    const auto& bound = r.history.pendingStages()[0].stages[0];
    EXPECT_EQ(bound.endpoint_state_revision, 11u);
    EXPECT_EQ(bound.stage_state_revision,
              systems::acceptedStageRevision(11u, 11u, 99u, bound.stage_level, states[0].state));
    r.history.discardPendingStages();
    EXPECT_TRUE(r.history.pendingStages().empty());
    EXPECT_EQ(bind_refusal(endpoint), "endpoint changed") << "the discarded evidence names no endpoint";

    GroupSystem plain;
    EXPECT_NO_THROW(functionalGroupHistory(*plain.system).bindPendingStagesToEndpoint(endpoint, 11u, serial));
    EXPECT_THROW(functionalGroupHistory(*plain.system).stagePendingStages({}, {}, serial), std::invalid_argument);
    EXPECT_THROW((void)stageCaptureContext(*plain.system, serial, true, row, "row", {}, 3), std::invalid_argument);
    const auto undeclared = stageCaptureContext(*plain.system, serial, false, row, "row", {}, 3);
    EXPECT_TRUE(undeclared.captured_fields.empty());
    EXPECT_FALSE(undeclared.declared);
}

TEST(AcceptedInterfaceRecords, WorkDeclarationsKeepOneOwnerEach)
{
    GroupSystem s;
    s.system->addOperator("residual");
    auto history = functionalGroupHistory(*s.system);
    const WorkChannelTexts texts{.after_setup = "after setup", .channel_invalid = "channel invalid",
                                 .owner_empty = "owner empty", .applicability_invalid = "applicability invalid",
                                 .operator_missing = "operator missing",
                                 .operator_not_installed = "operator '{}' is not installed",
                                 .operator_named = "operator named", .duplicate = "channel '{}' is owned"};
    const std::vector<std::string_view> names{"a", "b"};
    using systems::EnergyChannelApplicability;
    const auto declare = [&](std::string channel, EnergyChannelApplicability applicability, std::string owner,
                             std::string op) {
        return refusal([&] {
            history.declareResidualWork(systems::ResidualWorkDeclaration{
                                            .channel = channel,
                                            .source = {.applicability = applicability, .owner = owner},
                                            .operator_tag = op},
                                        names, texts);
        });
    };
    EXPECT_EQ(declare("c", EnergyChannelApplicability::Produced, "o", "residual"), "channel invalid");
    EXPECT_EQ(declare("a", EnergyChannelApplicability::Produced, " ", "residual"), "owner empty");
    EXPECT_EQ(declare("a", EnergyChannelApplicability::Unspecified, "o", ""), "applicability invalid");
    EXPECT_EQ(declare("a", EnergyChannelApplicability::Produced, "o", ""), "operator missing");
    EXPECT_EQ(declare("a", EnergyChannelApplicability::Produced, "o", "missing"), "operator 'missing' is not installed");
    EXPECT_EQ(declare("a", EnergyChannelApplicability::NotApplicable, "o", "residual"), "operator named");
    EXPECT_EQ(declare("a", EnergyChannelApplicability::Produced, "o", "residual"), "accepted");
    EXPECT_EQ(declare("a", EnergyChannelApplicability::NotApplicable, "o", ""), "channel 'a' is owned");
    EXPECT_EQ(declare("b", EnergyChannelApplicability::NotApplicable, "o", ""), "accepted");
    EXPECT_EQ(history.residualWork().size(), 2u);

    const WorkChannelTexts coverage_texts{.after_setup = "coverage after setup", .owner_empty = "coverage owner",
                                          .applicability_invalid = "coverage applicability",
                                          .duplicate = "coverage owned"};
    const auto cover = [&](std::string owner, EnergyChannelApplicability applicability) {
        return refusal([&] {
            history.declareExternalWorkCoverage(
                systems::ExternalWorkCoverage{.channels = {{"x", applicability}}, .owner = owner}, coverage_texts);
        });
    };
    EXPECT_EQ(cover("", EnergyChannelApplicability::NotApplicable), "coverage owner");
    EXPECT_EQ(cover("o", EnergyChannelApplicability::Produced), "coverage applicability");
    EXPECT_EQ(cover("o", EnergyChannelApplicability::NotApplicable), "accepted");
    EXPECT_EQ(cover("o", EnergyChannelApplicability::NotApplicable), "coverage owned");
    ASSERT_TRUE(history.externalWorkCoverage().has_value());
    s.setup();
    EXPECT_EQ(declare("b", EnergyChannelApplicability::NotApplicable, "o", ""), "after setup");
}

} // namespace
} // namespace svmp::FE::level_set::test
