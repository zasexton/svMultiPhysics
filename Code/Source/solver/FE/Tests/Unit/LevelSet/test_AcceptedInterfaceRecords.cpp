/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Core/FEException.h"
#include "Geometry/CutQuadratureMapping.h"
#include "Interfaces/SnapshotFieldEvaluator.h"
#include "Forms/FormExpr.h"
#include "Forms/Vocabulary.h"
#include "LevelSet/AcceptedInterfaceRecords.h"
#include "LevelSet/LevelSetCutTopology.h"
#include "LevelSet/Maintenance/MaintenanceSubstageLedger.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"
#include "Systems/FESystem.h"
#include "Systems/FunctionalFormEvaluator.h"
#include "Systems/FunctionalForms.h"
#include "Systems/SnapshotFieldAccess.h"
#include "Systems/SystemCollectives.h"
#include "Tests/Support/CapturedLogLines.h"
#include "Tests/Support/QuadCutSnapshotFixture.h"
#include "Tests/Support/SnapshotSystemFixture.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"
#include "Tests/Unit/TimeStepping/TimeSteppingTestHelpers.h"
#include "TimeStepping/StepIntegration.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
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
    texts.stage_capture.texts.missing_capture = "missing capture";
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
        ::testing::internal::CaptureStdout();
        try {
            functionalGroupHistory(*s.system).declare(std::move(d), groupTexts());
        } catch (...) {
            (void)::testing::internal::GetCapturedStdout();
            throw;
        }
        (void)::testing::internal::GetCapturedStdout();
    });
}

/// The stage catalogue and stage data of the reading tests (defined with them).
std::shared_ptr<const RecordCatalogue> readingCatalogue();
std::shared_ptr<const InterfaceStageData> readingData();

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
        {"gain", [](GroupSystem&, auto& d) { d.coefficients[0].emplace(-1.0); }},
        {"gain", [](GroupSystem&, auto& d) { d.coefficients[0] = std::nullopt; }},
        {"scale", [](GroupSystem&, auto& d) { d.coefficients[1].emplace(0.0); }},
        {"scale", [](GroupSystem&, auto& d) { d.switches = 0u; }},  // present without its switch
        {"switch dependency", [](GroupSystem&, auto& d) { d.switches = kOther; d.coefficients[1] = std::nullopt; }},
        {"boundary", [](GroupSystem&, auto& d) { d.boundaries[1].marker = -5; }},
        {"boundary", [](GroupSystem&, auto& d) { d.boundaries[0].coefficients[0].emplace(3.0); }},
        {"boundary duplicate", [](GroupSystem&, auto& d) { d.boundaries[1].marker = 9; }},
        {"boundary tags", [](GroupSystem&, auto& d) { d.boundaries[0].tags = kConstrained; }},
        {"boundary tags", [](GroupSystem&, auto& d) { d.boundaries[0].coefficients[1] = std::nullopt; }},
        {"boundary tags", [](GroupSystem&, auto& d) { d.boundaries[1].coefficients[1].emplace(0.0); }},
        {"slot unregistered", [](GroupSystem&, auto& d) { d.fields.clear(); }},
        {"slot unregistered", [](GroupSystem&, auto& d) { d.fields[0].requirement.field = 77; }},
        {"slot shape", [](GroupSystem& s, auto& d) { d.fields[0].requirement.field = s.phi; }},
        {"slot shape", [](GroupSystem&, auto& d) { d.fields[0].scope = systems::FieldScope::InterfaceFace; }},
        // The stage data's per-boundary functionals do not cover the stage catalogue's reads: a read channel
        // without a pairing; a pairing whose channel takes no value from a declared functional.
        {"read coverage 21",
         [](GroupSystem&, auto& d) {
             auto data = *readingData();
             data.boundary_functionals.pop_back();
             d.stage_catalogue = readingCatalogue();
             d.stage_evaluation = std::make_shared<const InterfaceStageData>(std::move(data));
         }},
        {"read coverage 21",
         [](GroupSystem&, auto& d) {
             auto data = *readingData();
             data.boundary_functionals = {{.quantity = "line_measure", .channel = "{}stage_measure"}};
             d.stage_evaluation = std::make_shared<const InterfaceStageData>(std::move(data));
         }},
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
    ::testing::internal::CaptureStdout();
    functionalGroupHistory(*s.system).declare(declaration(s), groupTexts());
    const auto lines = FE::test::capturedLogLines(::testing::internal::GetCapturedStdout());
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
        ::testing::internal::CaptureStdout();
        history.declare(declaration(s), groupTexts());
        if (with_plain_group) {
            history.declare(plainDeclaration(s, 12), groupTexts());
        }
        (void)::testing::internal::GetCapturedStdout();
        s.setup();
    }

    std::string recorded(const FunctionalGroupEndpoint& endpoint, std::vector<FunctionalGroupRecord> records)
    {
        return refusal([&] {
            ::testing::internal::CaptureStdout();
            try {
                history.record(endpoint, records);
            } catch (...) {
                (void)::testing::internal::GetCapturedStdout();
                throw;
            }
            (void)::testing::internal::GetCapturedStdout();
        });
    }
};

TEST(AcceptedInterfaceRecords, ARecordIsCheckedAppendedAndPrinted)
{
    RecordedSystem r;
    ::testing::internal::CaptureStdout();
    r.history.record(endpointAt(1u, 0.1, 0.1), std::vector<FunctionalGroupRecord>{recordAt(r.s, 0.1, 0.2, 0.3)});
    const auto lines = FE::test::capturedLogLines(::testing::internal::GetCapturedStdout());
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
    ::testing::internal::CaptureStdout();
    history.declare(declaration(s), groupTexts());
    (void)::testing::internal::GetCapturedStdout();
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

/// A record of declaration() at step 1 over [0, 0.1] whose level has the two
/// evaluation samples an integration source issues for a first step evaluated
/// at its start and end states: the start sample's block (its mean position
/// @p start_position), then the end sample's, the record's own stage block.
FunctionalGroupRecord sampledRecordAt(const GroupSystem& s, Real start_position)
{
    auto level = ts_test::issuedEndpointLevel(timestepping::SchemeKind::BDF2,
                                              {.step = 1u, .attempt = 0u, .start = 0.0, .end = 0.1, .dt = 0.1});
    level.evaluation_samples =
        ts_test::issuedRow(timestepping::SchemeKind::BDF2).integration_source.samples(level, 0);
    auto record = recordAt(s, 0.1, 0.2, 0.3);
    auto start = stageAt(s, 0.0, start_position, 0.3, 7u);
    start.stage_level = systems::operatorStageSampleLevel(level, 0u);
    start.sample_index = 0u;
    record.stages[0].stage_level = systems::operatorStageSampleLevel(level, 1u);
    record.stages[0].sample_index = 1u;
    record.stages.insert(record.stages.begin(), start);
    return record;
}

// A record of a level with evaluation samples holds one stage block per
// sample, the own stage's last.  Each block is checked against the step: its
// recorded level, the sample index its level names, its revisions, geometry
// and the stage catalogue's checks; a start block whose time is no sample's,
// whose sample index is not its level's own sample, or that lost its samples
// is refused with the provenance text.  The record's table names the own
// stage's sample weight and every other block as one row of stage_samples
// with its sample index, stage values and boundary rows (no secant).  An
// identical replay is accepted, and a replay whose levels list other samples
// is refused.
TEST(AcceptedInterfaceRecords, ARecordOfASampledLevelChecksNamesAndReplaysEachBlock)
{
    {
        GroupSystem s;
        const auto record = sampledRecordAt(s, 0.15);
        ASSERT_EQ(record.stages.size(), 2u);
        EXPECT_EQ(ownStage(record), &record.stages.back());
        EXPECT_EQ(ownStage(record)->sample_index, std::optional<std::uint32_t>{1u});
        const auto& d = record.declaration;
        const auto values = functionalGroupRecordValues(record, d, *d.catalogue);
        EXPECT_EQ(values.real("stage_time"), std::optional<Real>(0.1));
        EXPECT_EQ(values.real("stage_sample_weight"), std::optional<Real>(0.5));
        ASSERT_EQ(values.rows("stage_rows").size(), 1u);
        const auto samples = values.rows("stage_samples");
        ASSERT_EQ(samples.size(), 1u);
        const auto& sample = samples.front();
        EXPECT_EQ(std::get<std::uint64_t>(*sample.find("sample_index")), 0u);
        EXPECT_EQ(sample.real("stage_time"), std::optional<Real>(0.0));
        EXPECT_EQ(sample.real("stage_fraction"), std::optional<Real>(0.0));
        EXPECT_EQ(sample.real("stage_sample_weight"), std::optional<Real>(0.5));
        EXPECT_EQ(sample.real("stage_total"), std::optional<Real>(0.5));
        ASSERT_EQ(sample.rows("stage_rows").size(), 1u);
        EXPECT_EQ(std::get<std::vector<Real>>(*sample.rows("stage_rows").front().find("mean_position")),
                  (std::vector<Real>{0.15, 0.0, 0.0}));
        EXPECT_TRUE(std::holds_alternative<std::monostate>(
            *sample.rows("stage_rows").front().find("secant.previous_accepted_step")));
        // A record whose level has no samples names no sample weight and no sample row.
        const auto plain = functionalGroupRecordValues(recordAt(s, 0.1, 0.2, 0.3), d, *d.catalogue);
        EXPECT_TRUE(std::holds_alternative<std::monostate>(*plain.find("stage_sample_weight")));
        EXPECT_TRUE(plain.rows("stage_samples").empty());
    }
    using Change = std::function<void(FunctionalGroupRecord&)>;
    const std::vector<std::pair<std::string, Change>> cases{
        {"stage provenance incomplete", [](auto& g) { g.stages[0].stage_level.state_time += 0.01; }},
        {"stage provenance incomplete", [](auto& g) { g.stages[0].sample_index = 1u; }},
        {"stage provenance incomplete", [](auto& g) { g.stages[0].sample_index.reset(); }},
        {"stage provenance incomplete", [](auto& g) { g.stages[0].stage_level.evaluation_samples.clear(); }},
        {"stage provenance incomplete", [](auto& g) { g.stages[1].stage_level.evaluation_samples[0].weight = 0.25; }},
        {"stage endpoint revision", [](auto& g) { g.stages[0].endpoint_state_revision = 6u; }},
        {"stage geometry", [](auto& g) { g.stages[0].geometry_revision.interface_marker = 4; }},
        {"the stage rows do not match", [](auto& g) { g.stages[0].boundaries.clear(); }},
        {"accepted", [](auto&) {}},
    };
    for (const auto& [text, change] : cases) {
        RecordedSystem r;
        auto record = sampledRecordAt(r.s, 0.15);
        change(record);
        EXPECT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {record}), text) << text;
    }
    RecordedSystem r;
    ASSERT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {sampledRecordAt(r.s, 0.15)}), "accepted");
    EXPECT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {sampledRecordAt(r.s, 0.15)}), "accepted");
    EXPECT_EQ(r.history.history().size(), 1u);
    auto reweighted = sampledRecordAt(r.s, 0.15);
    for (auto& block : reweighted.stages) {
        block.stage_level.evaluation_samples[0].weight = 0.25;
        block.stage_level.evaluation_samples[1].weight = 0.75;
    }
    EXPECT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {reweighted}), "replay differs");
    EXPECT_EQ(r.recorded(endpointAt(1u, 0.1, 0.1), {sampledRecordAt(r.s, 0.125)}), "replay differs");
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
    ::testing::internal::CaptureStdout();
    functionalGroupHistory(*plain_system.system).declare(plain, groupTexts());
    (void)::testing::internal::GetCapturedStdout();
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
        ::testing::internal::CaptureStdout();
        functionalGroupHistory(*s.system).declare(group, groupTexts());
        (void)::testing::internal::GetCapturedStdout();
        s.setup();
        const auto outcome = refusal([&] {
            ::testing::internal::CaptureStdout();
            try {
                functionalGroupHistory(*s.system)
                    .record(endpointAt(1u, 0.1, 0.1), std::vector<FunctionalGroupRecord>{record});
            } catch (...) {
                (void)::testing::internal::GetCapturedStdout();
                throw;
            }
            (void)::testing::internal::GetCapturedStdout();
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

TEST(AcceptedInterfaceRecords, ContentKeysFollowTheWordsWithoutTheSignOfZero)
{
    GroupSystem s;
    const auto base = declaration(s);
    auto same = base;
    same.coefficients[1] = params::Value{0.5};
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

// The content key is the same for an equal declaration and sees the interface (marker, level-set field, domain), a
// coefficient's value and the declared boundaries; a coefficient's sign of zero is not content.
TEST(AcceptedInterfaceRecords, ContentKeysSeeTheInterfaceTheCoefficientsAndTheBoundaries)
{
    GroupSystem s;
    const auto base = declaration(s);
    const auto key = functionalGroupContentKey(base);
    EXPECT_EQ(functionalGroupContentKey(declaration(s)), key);
    std::set<std::uint64_t> keys{key};
    auto marker = base;
    marker.interface.interface_marker = 22;
    keys.insert(functionalGroupContentKey(marker));
    auto field = base;
    field.interface.level_set_field = base.interface.level_set_field + 7;
    keys.insert(functionalGroupContentKey(field));
    auto domain = base;
    domain.interface.domain_id = "other region";
    keys.insert(functionalGroupContentKey(domain));
    auto coefficient = base;
    coefficient.coefficients[0] = params::Value{2.5};
    keys.insert(functionalGroupContentKey(coefficient));
    auto boundary = base;
    boundary.boundaries.push_back(GroupBoundaryDeclaration{.marker = 2});
    keys.insert(functionalGroupContentKey(boundary));
    EXPECT_EQ(keys.size(), 6u);

    auto positive = base;
    positive.coefficients[0] = params::Value{0.0};
    auto negative = base;
    negative.coefficients[0] = params::Value{-0.0};
    EXPECT_EQ(functionalGroupContentKey(positive), functionalGroupContentKey(negative));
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

// What declarations need at an attempt's stage points is the one statement of
// a boundary evaluated at a stage: per declaration its stage boundary
// (hasStageBoundary), over declarations any of them, with evaluation and
// capture both following it; no declaration needs nothing.  The captured
// fields and the boundary fingerprint come from the declarations whose need
// captures.
TEST(AcceptedInterfaceRecords, TheStageNeedOfDeclarationsIsTheirStageBoundary)
{
    GroupSystem s;
    auto without_stage = declaration(s, 30);
    without_stage.boundaries[0].tags = 0u;
    const auto with_stage = declaration(s, 21);
    for (const auto& one : {with_stage, without_stage}) {
        const auto need = interfaceStageCaptureNeed(one, {});
        EXPECT_EQ(need.stage_boundaries, hasStageBoundary(one));
        EXPECT_EQ(need.evaluates(), need.stage_boundaries);
        EXPECT_EQ(need.captures(), need.stage_boundaries);
    }
    EXPECT_TRUE(interfaceStageCaptureNeed(with_stage, {}).captures());
    EXPECT_FALSE(interfaceStageCaptureNeed(without_stage, {}).captures());
    const std::vector<FunctionalGroupDeclaration> both{without_stage, with_stage};
    const std::vector<FunctionalGroupDeclaration> neither{without_stage};
    EXPECT_TRUE(interfaceStageCaptureNeed(both, {}).captures());
    EXPECT_FALSE(interfaceStageCaptureNeed(neither, {}).evaluates());
    EXPECT_FALSE(interfaceStageCaptureNeed(std::span<const FunctionalGroupDeclaration>{}, {}).captures());
    EXPECT_EQ(interfaceStageCapturedFields(both, {}), (std::vector<FieldId>{s.phi, s.w}));
    EXPECT_TRUE(interfaceStageCapturedFields(neither, {}).empty());
}

// What declarations need at law samples off an attempt's end state: the run
// samples off the end state only where its energy participant evaluates the
// laws and some issued level names such a point (exact capture under every
// row that requires it, listed samples where the source lists them); a
// declaration needs blocks there when its catalogue flags a step mean, and a
// capture only under exact capture.  Over every integrator's row and source,
// with and without the run fact, for a declaration with a stage boundary, one
// with step means only, one with both and one with neither.  The per-attempt
// answer follows the step's level; the captured fields and the fingerprint
// grow only for a capture that law samples need: every slot the declaration
// needs, its other declared boundaries, and the fixed word of no marker when
// it has no boundary at all.
TEST(AcceptedInterfaceRecords, TheLawSampleNeedFollowsTheIssuedLevelsAndTheStepMeans)
{
    GroupSystem s;
    auto catalogue = *groupCatalogue();
    catalogue.channels[3].step_mean = true;  // extra_rate
    const auto flagged = std::make_shared<const RecordCatalogue>(catalogue);
    const auto with_stage = declaration(s, 21);
    auto with_means = declaration(s, 30);
    with_means.boundaries[0].tags = 0u;
    with_means.catalogue = flagged;
    auto both = declaration(s, 40);
    both.catalogue = flagged;
    auto neither = declaration(s, 50);
    neither.boundaries[0].tags = 0u;
    ASSERT_FALSE(hasStageBoundary(with_means));
    // The owner evaluates these records without an endpoint-difference group.
    const auto owner = groupTexts().evaluation;
    ASSERT_TRUE(owner.channel_groups.empty());
    int exact_capture_rows = 0;
    int listed_sample_rows = 0;
    for (const auto scheme : ts_test::kSchemeKinds) {
        const auto row = ts_test::issuedRow(scheme);
        exact_capture_rows += row.capabilities.exact_capture_required ? 1 : 0;
        listed_sample_rows += !row.capabilities.exact_capture_required && row.integration_source.mayListSamples() ? 1 : 0;
        SCOPED_TRACE(std::string(row.record_name));
        for (const bool evaluated : {false, true}) {
            const auto sampling = interfaceStageLawSampling(row.capabilities, row.integration_source, evaluated);
            const bool off_end =
                evaluated && timestepping::issuedLevelsMaySampleOffTheEndState(row.capabilities, row.integration_source);
            EXPECT_EQ(sampling.off_end, off_end);
            EXPECT_EQ(sampling.exact_capture, off_end && row.capabilities.exact_capture_required);
            EXPECT_EQ(off_end, evaluated && (row.capabilities.exact_capture_required ||
                                             row.integration_source.mayListSamples()));
            for (const auto* one : std::array<const FunctionalGroupDeclaration*, 4>{&with_stage, &with_means, &both, &neither}) {
                const auto need = interfaceStageCaptureNeed(*one, sampling, &owner);
                const bool means = one == &with_means || one == &both;
                EXPECT_EQ(need.stage_boundaries, hasStageBoundary(*one));
                EXPECT_EQ(need.law_samples, off_end && means);
                EXPECT_EQ(need.law_sample_capture, need.law_samples && sampling.exact_capture);
                EXPECT_EQ(need.evaluates(), need.stage_boundaries || need.law_samples);
                EXPECT_EQ(need.captures(), need.stage_boundaries || need.law_sample_capture);
                for (const int step : {0, 1, 2}) {
                    EXPECT_EQ(interfaceStageEvaluatedAtStep(need, row.capabilities, row.integration_source, step),
                              need.stage_boundaries ||
                                  (need.law_samples && (row.capabilities.exact_capture_required ||
                                                        row.integration_source.listsSamples(step))))
                        << "step " << step;
                }
            }
            const std::vector<FunctionalGroupDeclaration> all{with_means, neither};
            const auto over = interfaceStageCaptureNeed(all, sampling, &owner);
            EXPECT_EQ(over.law_samples, off_end);
            EXPECT_FALSE(over.stage_boundaries);
        }
    }
    // Both ways of sampling off the end state occur among the rows.
    EXPECT_GE(exact_capture_rows, 1);
    EXPECT_GE(listed_sample_rows, 1);
    // Off the end state the need reads how the owner evaluates the records; without a sampling it reads nothing.
    EXPECT_THROW((void)interfaceStageCaptureNeed(with_means, {.off_end = true, .exact_capture = false}),
                 std::invalid_argument);
    EXPECT_NO_THROW((void)interfaceStageCaptureNeed(with_means, {}));
    // Under exact capture the law samples of a declaration without a stage boundary capture every slot it needs and
    // fingerprint every declared boundary; without exact capture they capture nothing.
    const InterfaceStageLawSampling captured{.off_end = true, .exact_capture = true};
    const InterfaceStageLawSampling rebuilt{.off_end = true, .exact_capture = false};
    const std::array<FunctionalGroupDeclaration, 1> means_only{with_means};
    EXPECT_EQ(interfaceStageCapturedFields(means_only, captured, &owner), (std::vector<FieldId>{s.phi, s.w}));
    EXPECT_TRUE(interfaceStageCapturedFields(means_only, rebuilt, &owner).empty());
    EXPECT_TRUE(interfaceStageCapturedFields(means_only, {}).empty());
    const std::array<FunctionalGroupDeclaration, 1> stage_only{with_stage};
    EXPECT_EQ(interfaceStageCapturedFields(stage_only, captured, &owner), interfaceStageCapturedFields(stage_only, {}));
    auto flagged_rows = catalogue;
    flagged_rows.channels[5].step_mean = true;  // {}energy
    auto rows_flagged = with_means;
    rows_flagged.catalogue = std::make_shared<const RecordCatalogue>(flagged_rows);
    const std::array<FunctionalGroupDeclaration, 1> boundary_means{rows_flagged};
    const auto data = groupTexts().stage_capture;
    const std::array<int, 2> declared_markers{9, 5};
    EXPECT_EQ(interfaceStageBoundaryFingerprint(*s.mesh, boundary_means, data, captured, &owner),
              systems::record_support::boundaryFaceIncidenceFingerprint(*s.mesh, declared_markers,
                                                                       data.boundary_fingerprint_tag,
                                                                       data.boundary_fingerprint_texts));
    // Rows without a step mean add no boundary: the capture reads none.
    EXPECT_EQ(interfaceStageBoundaryFingerprint(*s.mesh, means_only, data, captured, &owner),
              systems::record_support::emptyBoundaryIncidenceFingerprint(data.boundary_fingerprint_tag));
    // A declaration whose need does not capture keeps the refusal of an empty set.
    EXPECT_THROW((void)interfaceStageBoundaryFingerprint(*s.mesh, means_only, data, rebuilt, &owner),
                 std::invalid_argument);
    // The stage boundaries keep today's list under every sampling.
    const std::array<int, 1> stage_markers{9};
    EXPECT_EQ(interfaceStageBoundaryFingerprint(*s.mesh, stage_only, data, captured, &owner),
              systems::record_support::boundaryFaceIncidenceFingerprint(*s.mesh, stage_markers,
                                                                       data.boundary_fingerprint_tag,
                                                                       data.boundary_fingerprint_texts));
    // Law-sample blocks belong only to a declaration whose step means read them.
    const std::vector<FunctionalGroupDeclaration> two{with_stage, with_means};
    const auto block = stageAt(s, 0.5, 0.2, 0.3, 7u);
    const auto records =
        stageOnlyRecords(two, {InterfaceStageBlocks{.stages = {block}}, InterfaceStageBlocks{.law_samples = {block}}},
                         captured, &owner);
    ASSERT_EQ(records.size(), 2u);
    EXPECT_TRUE(records[0].law_samples.empty());
    ASSERT_EQ(records[1].law_samples.size(), 1u);
    EXPECT_TRUE(records[1].stages.empty());
    EXPECT_THROW((void)stageOnlyRecords(
                     two, {InterfaceStageBlocks{.stages = {block}}, InterfaceStageBlocks{.law_samples = {block}}}, {}),
                 std::invalid_argument)
        << "law-sample blocks without law sampling";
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
    const auto records = stageOnlyRecords(
        declarations, {InterfaceStageBlocks{.stages = {stageAt(s, 0.5, 0.2, 0.3, 7u)}}, InterfaceStageBlocks{}}, {});
    ASSERT_EQ(records.size(), 2u);
    ASSERT_EQ(records[0].stages.size(), 1u);
    EXPECT_EQ(records[0].stages[0].stage_level, timestepping::endpointTimeLevel(0.5));
    EXPECT_TRUE(records[1].stages.empty());
    EXPECT_TRUE(records[0].values.empty());
    // One block per evaluation point: a list of two blocks is one record's.
    EXPECT_EQ(stageOnlyRecords(declarations,
                               {InterfaceStageBlocks{.stages = {stageAt(s, 0.5, 0.2, 0.3, 7u),
                                                                stageAt(s, 0.5, 0.2, 0.3, 7u)}},
                                InterfaceStageBlocks{}},
                               {})
                  .front()
                  .stages.size(),
              2u);
    EXPECT_THROW((void)stageOnlyRecords(declarations, {}, {}), std::invalid_argument) << "no list per declaration";
    EXPECT_THROW((void)stageOnlyRecords(declarations, {InterfaceStageBlocks{}, InterfaceStageBlocks{}}, {}),
                 std::invalid_argument)
        << "a stage group without blocks";
    EXPECT_THROW((void)stageOnlyRecords(declarations,
                                        {InterfaceStageBlocks{.stages = {stageAt(s, 0.5, 0.2, 0.3, 7u)}},
                                         InterfaceStageBlocks{.stages = {stageAt(s, 0.5, 0.2, 0.3, 7u)}}},
                                        {}),
                 std::invalid_argument)
        << "blocks of a group without a stage boundary";

    EXPECT_EQ(interfaceStageCapturedFields(declarations, {}), (std::vector<FieldId>{s.phi, s.w}));
    {
        // A slot needed only where a boundary carries a tag the stage boundary lacks is not captured.
        auto catalogue = *groupCatalogue();
        catalogue.slot_needs[0].boundary_tags = kEvaluated | kConstrained;
        auto evaluated_only = declaration(s, 21);
        evaluated_only.boundaries[0].tags = kEvaluated;
        evaluated_only.catalogue = std::make_shared<const RecordCatalogue>(catalogue);
        const std::array<FunctionalGroupDeclaration, 1> one{evaluated_only};
        EXPECT_EQ(interfaceStageCapturedFields(one, {}), (std::vector<FieldId>{s.phi}));
        auto without_slot = declaration(s, 21);
        without_slot.fields.clear();
        const std::array<FunctionalGroupDeclaration, 1> lacking{without_slot};
        EXPECT_THROW((void)interfaceStageCapturedFields(lacking, {}), std::invalid_argument);
    }
    const auto data = groupTexts().stage_capture;
    const std::array<int, 1> stage_markers{9};
    EXPECT_EQ(interfaceStageBoundaryFingerprint(*s.mesh, declarations, data, {}),
              systems::record_support::boundaryFaceIncidenceFingerprint(*s.mesh, stage_markers, data.boundary_fingerprint_tag,
                                                                       data.boundary_fingerprint_texts));
    EXPECT_THROW((void)interfaceStageBoundaryFingerprint(*s.mesh, std::span(declarations).subspan(1u), data, {}),
                 std::invalid_argument)
        << "no boundary evaluated at a stage";

    RecordedSystem r;
    const systems::CollectiveCommunicator serial{};
    const timestepping::CandidateStageRun run{.transient_scheme = {.stage_record_name = "row"}, .comm = serial};
    const auto context = stageCaptureContext(*r.s.system, run, r.history.declarations(), 3, false);
    EXPECT_EQ(context.captured_fields, (std::vector<FieldId>{r.s.phi, r.s.w}));
    EXPECT_EQ(context.boundary_fingerprint(*r.s.mesh),
              interfaceStageBoundaryFingerprint(*r.s.mesh, r.history.declarations(), data, {}));
    EXPECT_EQ(context.identity_factor, 512.0);
    EXPECT_EQ(context.texts.missing_capture, "missing capture");
    EXPECT_EQ(context.slice_texts.state_layout, std::string_view("state layout"));
    EXPECT_EQ(context.run.transient_scheme.stage_record_name, "row");
    EXPECT_EQ(context.state_size, 3);

    const std::vector<Real> endpoint{1.0, -2.0, 0.5};
    std::vector<timestepping::AttemptStageState> states(1u);
    states[0].state = {0.25, -0.0, 4.0};
    r.history.stagePendingStages(stageOnlyRecords(r.history.declarations(),
                                                  {InterfaceStageBlocks{.stages = {stageAt(r.s, 0.5, 0.2, 0.3, 7u)}}},
                                                  {}),
                                 PendingStageEvidence{.stage_states = states,
                                                      .boundary_constraints = {{.interface_marker = 21}},
                                                      .endpoint_state_revision = systems::stateRevision(endpoint)},
                                 serial);
    ASSERT_EQ(r.history.pendingStages().size(), 1u);
    const auto bind_refusal = [&](std::span<const Real> state) {
        try {
            r.history.bindPendingStagesToEndpoint(state, 11u, serial, true);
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
    EXPECT_NO_THROW(functionalGroupHistory(*plain.system).bindPendingStagesToEndpoint(endpoint, 11u, serial, false));
    EXPECT_THROW(functionalGroupHistory(*plain.system).stagePendingStages({}, {}, serial), std::invalid_argument);
    // A declaration with a boundary evaluated at a stage needs a capture, which needs the owner's data.
    EXPECT_THROW((void)stageCaptureContext(*plain.system, run, std::array{declaration(plain)}, 3, false),
                 std::invalid_argument);
    const auto undeclared = stageCaptureContext(*plain.system, run, {}, 3, false);
    EXPECT_TRUE(undeclared.captured_fields.empty());
    EXPECT_FALSE(undeclared.declared);
}

// The pending blocks of a level with evaluation samples are bound block by
// block, each with the state of the evaluation point whose sample index is its
// own, whatever the order of the points; the own stage block is the last.  A
// block whose sample index no point carries is a defect, refused before any
// block changes.
TEST(AcceptedInterfaceRecords, EachPendingBlockIsBoundWithTheStateOfItsOwnSample)
{
    RecordedSystem r;
    const systems::CollectiveCommunicator serial{};
    const std::vector<Real> endpoint{1.0, -2.0, 0.5};
    const auto record = sampledRecordAt(r.s, 0.15);
    // The blocks carry the sample indices {1, 0}: the own stage block, an end sample, is the last.
    auto pending = record;
    std::swap(pending.stages[0], pending.stages[1]);
    ASSERT_EQ(ownStage(pending), &pending.stages.back());
    std::vector<timestepping::AttemptStageState> points(2u);
    points[0].sample_index = 0u;
    points[0].state = {0.25, -0.0, 4.0};
    points[1].sample_index = 1u;
    points[1].state = {0.5, 1.0, -4.0};
    const auto staged = [&](std::vector<timestepping::AttemptStageState> evidence_points) {
        r.history.discardPendingStages();
        r.history.stagePendingStages({pending},
                                     PendingStageEvidence{.stage_states = std::move(evidence_points),
                                                          .endpoint_state_revision = systems::stateRevision(endpoint)},
                                     serial);
    };
    staged(points);
    r.history.bindPendingStagesToEndpoint(endpoint, 11u, serial, true);
    const auto& bound = r.history.pendingStages()[0].stages;
    ASSERT_EQ(bound.size(), 2u);
    for (const auto& block : bound) {
        SCOPED_TRACE(*block.sample_index);
        const auto& state = points[*block.sample_index].state;
        EXPECT_EQ(block.endpoint_state_revision, 11u);
        EXPECT_EQ(block.stage_state_revision,
                  systems::acceptedStageRevision(11u, 11u, 99u, block.stage_level, state));
    }
    EXPECT_NE(bound[0].stage_state_revision, bound[1].stage_state_revision);
    // The points in the other order bind the same revisions.
    const std::vector<std::uint64_t> revisions{bound[0].stage_state_revision, bound[1].stage_state_revision};
    staged({points[1], points[0]});
    r.history.bindPendingStagesToEndpoint(endpoint, 11u, serial, true);
    EXPECT_EQ(r.history.pendingStages()[0].stages[0].stage_state_revision, revisions[0]);
    EXPECT_EQ(r.history.pendingStages()[0].stages[1].stage_state_revision, revisions[1]);
    // Without the point of sample 0.
    staged({points[1]});
    EXPECT_THROW(r.history.bindPendingStagesToEndpoint(endpoint, 11u, serial, true), std::logic_error);
    EXPECT_EQ(r.history.pendingStages()[0].stages[0].endpoint_state_revision, 7u) << "no block changed";
    r.history.discardPendingStages();
}

// ---------------------------------------------------------------------------
// The evaluation of stage blocks
// ---------------------------------------------------------------------------

namespace quad_cut = svmp::FE::testing::quad_cut;
using svmp::FE::test::CountingTransaction;
using Member = systems::FunctionalValueRead;

/// A stage catalogue for the reading tests: two table totals and the instance
/// channels of one boundary, its counts and integrals each the read of a
/// declared per-boundary functional, then its means and census label.
std::shared_ptr<const RecordCatalogue> readingCatalogue()
{
    RecordCatalogue catalogue{
        .subject = "test read stage",
        .channels = {{.name = "stage_measure", .nonnegative = true},
                     {.name = "stage_law_total"},
                     {.name = "{}points", .functional_read = Member::Count},
                     {.name = "{}above", .functional_read = Member::CountAbove},
                     {.name = "{}below", .functional_read = Member::CountBelow},
                     {.name = "{}rest", .functional_read = Member::CountNeither},
                     {.name = "{}measure", .nonnegative = true, .functional_read = Member::Sum},
                     {.name = "{}exterior_points", .functional_read = Member::Count},
                     {.name = "{}exterior_measure", .nonnegative = true, .functional_read = Member::Sum},
                     {.name = "{}speed_integral", .functional_read = Member::Sum},
                     {.name = "{}mean_speed", .presence = ChannelPresence::Optional},
                     {.name = "{}position_integral", .components = 3u, .functional_read = Member::Sum},
                     {.name = "{}mean_position", .components = 3u},
                     {.name = "{}law_integral", .functional_read = Member::Sum},
                     {.name = "{}exterior_law_integral", .functional_read = Member::Sum},
                     {.name = "{}label"}},
        .instance_group = "read_rows",
    };
    return std::make_shared<const RecordCatalogue>(std::move(catalogue));
}

/// The positions of readingCatalogue's instance row.
namespace read_row {
enum : std::size_t {
    points = 0, above, below, rest, measure, exterior_points, exterior_measure, speed_integral, mean_speed,
    position_integral, mean_position, law_integral, exterior_law_integral, label
};
} // namespace read_row

/// The stage data of the reading tests: the per-boundary functionals (prefix
/// "t.", addReadFieldAndFunctionals) each channel reads, the rate only on a
/// constrained boundary and the clock keeping its mass; the speed, position
/// and rate integrals per unit of the measure, means of the first two; the
/// census of the speed; the coefficient verdict, the measure and rate flags,
/// the point count identity and the presence of the measure; the summed
/// measure and rate totals.
std::shared_ptr<const InterfaceStageData> readingData()
{
    InterfaceStageData data{
        .moments = {{"{}measure", "{}speed_integral", "{}mean_speed"},
                    {"{}measure", "{}position_integral", "{}mean_position"},
                    {"{}measure", "{}law_integral", ""}},
        .point_counts = {"{}points", "{}exterior_points"},
        .census_measure = "{}measure",
        .census_above = "{}above",
        .census_below = "{}below",
        .census_label = "{}label",
        .coefficients_admissible = "{}admissible",
        .boundary_flags = {{.name = "{}admissible", .positive = true},
                           {.name = "{}measure", .nonnegative = true},
                           {.name = "{}law_integral"}},
        .boundary_checks = {ChannelIdentity{.rule = Rule::IntegerSum,
                                            .operands = {"{}points", "{}above", "{}below", "{}rest"}},
                            ChannelIdentity{.rule = Rule::PresentIffPositive,
                                            .operands = {"{}points"},
                                            .terms = {ChannelTerm{.factors = {valueOf("{}measure")}}}}},
        .totals = {ChannelDeclaration{.name = "stage_measure",
                                      .identity = {.rule = Rule::SumOverInstances,
                                                   .input = "boundary_rows",
                                                   .terms = {ChannelTerm{.factors = {valueOf("{}measure")}}}}},
                   ChannelDeclaration{.name = "stage_law_total",
                                      .identity = {.rule = Rule::SumOverInstances,
                                                   .input = "boundary_rows",
                                                   .terms = {ChannelTerm{.factors = {valueOf("{}law_integral")}}}}}},
        .total_flags = {{.name = "stage_measure"}, {.name = "stage_law_total"}},
        .boundary_functionals = {{.quantity = "line_measure", .channel = "{}points"},
                                 {.quantity = "line_speed", .channel = "{}above"},
                                 {.quantity = "line_speed", .channel = "{}below"},
                                 {.quantity = "line_speed", .channel = "{}rest"},
                                 {.quantity = "line_measure", .channel = "{}measure"},
                                 {.quantity = "wetted_measure", .channel = "{}exterior_points"},
                                 {.quantity = "wetted_measure", .channel = "{}exterior_measure"},
                                 {.quantity = "line_speed", .channel = "{}speed_integral"},
                                 {.quantity = "line_position", .channel = "{}position_integral"},
                                 {.quantity = "line_rate", .channel = "{}law_integral", .boundary_tags = kConstrained},
                                 {.quantity = "clock", .channel = "{}exterior_law_integral", .keeps_mass = true}},
        .identity_factor = 512.0,
    };
    data.texts.invalid_values = "invalid values";
    data.texts.nonfinite_totals = "nonfinite totals";
    data.texts.preparation_phase = "preparation";
    data.texts.groups_differ = "groups differ";
    data.texts.provenance_incomplete = "provenance incomplete";
    data.texts.clocks_differ = "clocks differ";
    data.texts.state_sizes_differ = "state sizes differ";
    data.texts.context_missing = "context missing";
    data.texts.snapshot = {.missing = "snapshot missing",
                           .revision_differs = "snapshot revisions differ",
                           .storage_incomplete = "snapshot not stored",
                           .stale = "snapshot stale"};
    data.texts.evaluation_failed = "stage failed {}";
    data.texts.read_coverage = "read coverage {}";
    return std::make_shared<const InterfaceStageData>(std::move(data));
}

/// A group of interface @p interface_marker on its boundaries @p boundary
/// (constrained, rate 0.25) and @p other (evaluated, no rate), ascending, with
/// gain 2 and the reading data; its functionals are named "t.wall.<b>.<quantity>".
FunctionalGroupDeclaration readingDeclaration(int interface_marker, int boundary, int other)
{
    return FunctionalGroupDeclaration{
        .interface = {.domain_id = "region", .interface_marker = interface_marker},
        .active_side = Side::Negative,
        .fields = {FieldSlot{.name = "w"}},
        .coefficients = {params::Value{2.0}, std::nullopt},
        .boundaries = {GroupBoundaryDeclaration{.marker = boundary,
                                                .tags = kEvaluated | kConstrained,
                                                .coefficients = {params::Value{1.0}, params::Value{0.25}}},
                       GroupBoundaryDeclaration{.marker = other,
                                                .tags = kEvaluated,
                                                .coefficients = {params::Value{2.0}, std::nullopt}}},
        .prefix = "t.",
        .catalogue = groupCatalogue(),
        .stage_catalogue = readingCatalogue(),
        .stage_evaluation = readingData(),
    };
}

/// @p declaration with the stage data @p edit makes of its own.
FunctionalGroupDeclaration withStageData(FunctionalGroupDeclaration declaration,
                                         const std::function<void(InterfaceStageData&)>& edit)
{
    auto data = *declaration.stage_evaluation;
    edit(data);
    declaration.stage_evaluation = std::make_shared<const InterfaceStageData>(std::move(data));
    return declaration;
}

template <class T>
const T& held(const std::vector<RecordValue>& row, std::size_t position)
{
    return std::get<T>(row.at(position));
}

std::uint64_t bitsOf(Real x)
{
    return std::bit_cast<std::uint64_t>(x);
}

/// The bits of every real of @p row in order (each component of a real
/// array), for comparing rows bit for bit beside ==.
std::vector<std::uint64_t> realBits(const std::vector<RecordValue>& row)
{
    std::vector<std::uint64_t> words;
    for (const auto& value : row) {
        if (const auto* real = std::get_if<Real>(&value)) {
            words.push_back(bitsOf(*real));
        } else if (const auto* reals = std::get_if<std::vector<Real>>(&value)) {
            for (const Real component : *reals) {
                words.push_back(bitsOf(component));
            }
        }
    }
    return words;
}

/// A hand-built stage block of the reading catalogue: per boundary, its
/// marker and its named values (every other channel absent).
AcceptedInterfaceStage readBlock(
    std::initializer_list<std::pair<int, std::vector<std::pair<std::string, RecordValue>>>> rows)
{
    const auto catalogue = readingCatalogue();
    AcceptedInterfaceStage stage;
    stage.values.assign(systems::catalogueRowSize(*catalogue), RecordValue{});
    const std::vector<RecordValue> absent(systems::catalogueRowSize(*catalogue, true));
    for (const auto& [marker, values] : rows) {
        RecordValues table;
        systems::setRowValues(table, *catalogue, absent, {}, "");
        for (const auto& [name, value] : values) {
            table.set(name, value);
        }
        stage.boundaries.push_back(GroupBoundaryRow{
            .marker = marker, .values = systems::rowFromValues<RecordValue>(*catalogue, table, {}, "")});
    }
    return stage;
}

/// A row of a block the reading data finalises: @p count contact points, of which @p up above and @p down below
/// zero, measure @p m, speed integral @p s, position integral @p x, rate integral @p r, its exterior measure 0.5.
std::vector<std::pair<std::string, RecordValue>> readRow(std::uint64_t count, std::uint64_t up, std::uint64_t down,
                                                         Real m, Real s, std::vector<Real> x, Real r)
{
    return {{"points", count},
            {"above", up},
            {"below", down},
            {"rest", count - up - down},
            {"measure", m},
            {"exterior_points", std::uint64_t{2u}},
            {"exterior_measure", Real{0.5}},
            {"speed_integral", s},
            {"position_integral", std::move(x)},
            {"law_integral", r},
            {"exterior_law_integral", Real{0.125}}};
}

// The finalisation on a hand-built block of the reading data: before its
// checks it reads each point count as an unsigned integer and each moment's
// measure and integral as reals (a defect of another type or a missing value
// is std::logic_error, also for the point counts and the rate integral,
// which no mean reads); each mean is its integral times (1 / measure) bit for
// bit where the measure is positive, absent otherwise and zero for an Always
// mean; the census label is the sign census of the counts under the measure
// in every outcome; the totals are the rows' sums from +0.0 in row order;
// finalising the finalised block again keeps it.  It refuses, with
// std::invalid_argument and its texts, a negative measure, counts that do not
// add up, a row without its declared boundary, a boundary whose coefficients
// are not admissible and a non-finite total; a group without stage data is a
// defect.
TEST(AcceptedInterfaceRecords, AStageBlockIsFinalisedFromItsReadsByItsStageData)
{
    constexpr int boundary = 13;
    constexpr int other = 17;
    const auto declaration = readingDeclaration(131, boundary, other);
    const Real m = 0.375;
    const Real s = 0.0625;
    const std::vector<Real> x{0.1875, -0.25, 0.0};
    auto block = readBlock({{boundary, readRow(3u, 1u, 1u, m, s, x, 0.03125)},
                            {other, readRow(0u, 0u, 0u, 0.0, 0.0, {0.0, 0.0, 0.0}, 0.0)}});
    finalizeInterfaceStage(block, declaration);
    ASSERT_EQ(block.boundaries.size(), 2u);
    const auto& first = block.boundaries[0].values;
    const auto& second = block.boundaries[1].values;
    EXPECT_EQ(bitsOf(held<Real>(first, read_row::mean_speed)), bitsOf(s * (Real{1.0} / m)));
    EXPECT_EQ(held<std::vector<Real>>(first, read_row::mean_position),
              (std::vector<Real>{x[0] * (Real{1.0} / m), x[1] * (Real{1.0} / m), x[2] * (Real{1.0} / m)}));
    EXPECT_EQ(realBits({first.at(read_row::mean_position)}),
              realBits({RecordValue{std::vector<Real>{x[0] * (Real{1.0} / m), x[1] * (Real{1.0} / m),
                                                      x[2] * (Real{1.0} / m)}}}));
    EXPECT_EQ(held<std::uint64_t>(first, read_row::label),
              static_cast<std::uint64_t>(interfaces::SignCensus::Mixed));
    // Without a measure: the optional mean absent, the Always mean zero, the label Absent.
    EXPECT_TRUE(std::holds_alternative<std::monostate>(second.at(read_row::mean_speed)));
    EXPECT_EQ(realBits({second.at(read_row::mean_position)}),
              realBits({RecordValue{std::vector<Real>{0.0, 0.0, 0.0}}}));
    EXPECT_EQ(held<std::uint64_t>(second, read_row::label),
              static_cast<std::uint64_t>(interfaces::SignCensus::Absent));
    // The totals from +0.0 in row order.
    EXPECT_EQ(bitsOf(held<Real>(block.values, 0)), bitsOf((0.0 + m) + 0.0));
    EXPECT_EQ(bitsOf(held<Real>(block.values, 1)), bitsOf((0.0 + 0.03125) + 0.0));
    // Finalising the finalised block again keeps it.
    auto again = block;
    finalizeInterfaceStage(again, declaration);
    EXPECT_EQ(again.values, block.values);
    EXPECT_EQ(again.boundaries[0].values, block.boundaries[0].values);
    EXPECT_EQ(again.boundaries[1].values, block.boundaries[1].values);

    // Every census outcome under a positive measure, and Absent without one.
    const auto label_of = [&](std::uint64_t count, std::uint64_t up, std::uint64_t down, Real measure) {
        auto one = readBlock({{boundary, readRow(count, up, down, measure, 0.0, {0.0, 0.0, 0.0}, 0.0)},
                              {other, readRow(0u, 0u, 0u, 0.0, 0.0, {0.0, 0.0, 0.0}, 0.0)}});
        finalizeInterfaceStage(one, declaration);
        return static_cast<interfaces::SignCensus>(held<std::uint64_t>(one.boundaries[0].values, read_row::label));
    };
    EXPECT_EQ(label_of(2u, 0u, 0u, 0.5), interfaces::SignCensus::Zero);
    EXPECT_EQ(label_of(2u, 2u, 0u, 0.5), interfaces::SignCensus::Positive);
    EXPECT_EQ(label_of(2u, 0u, 1u, 0.5), interfaces::SignCensus::Negative);
    EXPECT_EQ(label_of(2u, 1u, 1u, 0.5), interfaces::SignCensus::Mixed);
    EXPECT_EQ(label_of(0u, 0u, 0u, 0.0), interfaces::SignCensus::Absent);

    const auto valid = readBlock({{boundary, readRow(3u, 1u, 1u, m, s, x, 0.03125)},
                                  {other, readRow(0u, 0u, 0u, 0.0, 0.0, {0.0, 0.0, 0.0}, 0.0)}});
    const auto finalised = [&](AcceptedInterfaceStage stage,
                               const FunctionalGroupDeclaration& group = FunctionalGroupDeclaration{}) -> std::string {
        try {
            finalizeInterfaceStage(stage, group.stage_evaluation ? group : declaration);
        } catch (const std::invalid_argument& error) {
            return error.what();
        } catch (const std::logic_error& error) {
            return std::string("defect: ") + error.what();
        }
        return "accepted";
    };
    const auto changed = [&](std::size_t row, std::size_t position, RecordValue value) {
        auto stage = valid;
        stage.boundaries[row].values[position] = std::move(value);
        return stage;
    };
    EXPECT_EQ(finalised(valid), "accepted");
    EXPECT_EQ(finalised(changed(0u, read_row::measure, Real{-1.0})), "invalid values");
    EXPECT_EQ(finalised(changed(0u, read_row::rest, std::uint64_t{7u})), "invalid values");
    auto undeclared = valid;
    undeclared.boundaries[1].marker = 23;
    EXPECT_EQ(finalised(undeclared), "invalid values") << "a row without its declared boundary is not admissible";
    auto missing_rate = declaration;
    missing_rate.boundaries[0].coefficients[1] = std::nullopt;
    EXPECT_EQ(finalised(valid, missing_rate), "invalid values") << "the boundary's coefficients are not admissible";
    auto huge = valid;
    for (auto& row : huge.boundaries) {
        row.values[read_row::points] = RecordValue{std::uint64_t{1u}};
        row.values[read_row::above] = RecordValue{std::uint64_t{1u}};
        row.values[read_row::below] = RecordValue{std::uint64_t{0u}};
        row.values[read_row::rest] = RecordValue{std::uint64_t{0u}};
        row.values[read_row::measure] = RecordValue{std::numeric_limits<Real>::max()};
    }
    EXPECT_EQ(finalised(huge), "nonfinite totals");

    // The reads before the checks: a point count absent, a boolean or a signed integer, the exterior count a real, the
    // rate integral (no mean reads it) an integer: each a defect of the stage data, refused before any check.
    const std::string defect = "defect: A stage block holds no value '";
    EXPECT_TRUE(finalised(changed(0u, read_row::points, RecordValue{})).starts_with(defect + "row.0.points'"));
    EXPECT_TRUE(finalised(changed(0u, read_row::points, true)).starts_with(defect + "row.0.points'"));
    EXPECT_TRUE(finalised(changed(0u, read_row::points, std::int64_t{3})).starts_with(defect + "row.0.points'"));
    EXPECT_TRUE(finalised(changed(1u, read_row::exterior_points, Real{2.0}))
                    .starts_with(defect + "row.1.exterior_points'"));
    EXPECT_TRUE(finalised(changed(0u, read_row::law_integral, std::uint64_t{0u}))
                    .starts_with(defect + "row.0.law_integral'"));
    EXPECT_TRUE(finalised(changed(0u, read_row::position_integral, Real{0.0}))
                    .starts_with(defect + "row.0.position_integral'"));
    EXPECT_EQ(finalised(changed(0u, read_row::position_integral, std::vector<Real>{0.0, 0.0})),
              "defect: A stage block's value 'row.0.position_integral' holds another number of sums.");

    auto without_data = declaration;
    without_data.stage_evaluation = nullptr;
    auto stage = valid;
    EXPECT_THROW(finalizeInterfaceStage(stage, without_data), std::invalid_argument);
}

// The collective stage evaluation at one rank: no group with a stage boundary
// gives empty lists; a level without a complete provenance and a system
// without a cut integration context are refused with their texts, on every
// rank (std::runtime_error).
TEST(AcceptedInterfaceRecords, TheStageEvaluationAgreesItsInputsBeforeAnyGeometry)
{
    GroupSystem s;
    s.setup();
    const auto with_stage = readingDeclaration(41, 13, 17);
    auto without_stage = with_stage;
    for (auto& b : without_stage.boundaries) {
        b.tags = 0u;
    }
    const std::vector<Real> state(static_cast<std::size_t>(s.system->dofHandler().getNumDofs()), 0.0);
    const auto run = [&](std::span<const FunctionalGroupDeclaration> declarations,
                         const systems::OperatorStageMeasurementMetadata& level, std::uint64_t previous)
        -> std::string {
        const std::vector<timestepping::AttemptStageState> points{{.level = level, .state = state}};
        try {
            const auto lists =
                evaluateAcceptedInterfaceStages(*s.system, declarations, points, nullptr, 0.05, previous, 5u, {});
            return "lists " + std::to_string(lists.size());
        } catch (const std::runtime_error& error) {
            return error.what();
        }
    };
    const auto endpoint = timestepping::endpointTimeLevel(Real{0.1});
    const std::array<FunctionalGroupDeclaration, 1> unstaged{without_stage};
    EXPECT_EQ(run(unstaged, endpoint, 3u), "lists 1");
    const std::array<FunctionalGroupDeclaration, 1> staged{with_stage};
    EXPECT_EQ(run(staged, endpoint, 0u), "provenance incomplete");
    auto no_fraction = endpoint;
    no_fraction.stage_fraction = 0.0;
    EXPECT_EQ(run(staged, no_fraction, 3u), "provenance incomplete");
    EXPECT_EQ(run(staged, endpoint, 3u), "context missing");
}

/// Adds to @p system the vector field "w" (P1 on @p type, two components) and
/// the per-boundary functionals of prefix "t." the reading data reads, each
/// stated for every boundary: on the contact lines line_measure (1),
/// line_speed (w_0), line_position.<k> (x_k for k = 0, 1 and the constant 0
/// for k = 2) and line_rate (0.25 w_0); on the active part wetted_measure (1)
/// and clock (the state time times w.w).  Then sets the system up and
/// returns the field.
FieldId addReadFieldAndFunctionals(systems::FESystem& system, ElementType type)
{
    using forms::FormExpr;
    const auto scalar = std::make_shared<spaces::H1Space>(type, 1);
    const auto vector = std::make_shared<spaces::ProductSpace>(scalar, 2);
    const FieldId w = system.addField(systems::FieldSpec{.name = "w", .space = vector, .components = 2});
    const auto field = FormExpr::discreteField(w, *vector, "w");
    const auto declare = [&](std::string quantity, systems::BoundaryFunctionalMeasure measure, FormExpr integrand) {
        systems::declareBoundaryFunctionalForm(system, {.prefix = "t.",
                                                        .boundary_entry = "wall.{}.",
                                                        .quantity = std::move(quantity),
                                                        .kind = systems::FunctionalKind::Integral,
                                                        .measure = measure,
                                                        .integrand = std::move(integrand),
                                                        .owner = "test"});
    };
    const auto lines = systems::BoundaryFunctionalMeasure::ContactLines;
    const auto part = systems::BoundaryFunctionalMeasure::ActiveBoundarySubset;
    declare("line_measure", lines, FormExpr::constant(1.0));
    declare("line_speed", lines, forms::component(field, 0));
    declare("line_position.0", lines, forms::component(FormExpr::coordinate(), 0));
    declare("line_position.1", lines, forms::component(FormExpr::coordinate(), 1));
    declare("line_position.2", lines, FormExpr::constant(0.0));
    declare("line_rate", lines, FormExpr::constant(0.25) * forms::component(field, 0));
    declare("wetted_measure", part, FormExpr::constant(1.0));
    declare("clock", part, FormExpr::time() * forms::inner(field, field));
    system.setup();
    return w;
}

/// The names the reading data's pairings read: each quantity, a vector's with ".<k>".
std::vector<std::string_view> readNames()
{
    static const std::vector<std::string> names{"line_measure",    "line_speed",      "wetted_measure",
                                                "line_position.0", "line_position.1", "line_position.2",
                                                "line_rate",       "clock"};
    return {names.begin(), names.end()};
}

/// The row @p read would enter of the boundary @p marker: per pairing of the
/// reading data its member of the value of (marker, name) among @p declared
/// and @p values, or of an integral over no point where the boundary does
/// not carry the pairing's tags (@p tags) or has no such functional.
std::vector<RecordValue> expectedReadRow(int marker, std::uint32_t tags,
                                         std::span<const systems::DeclaredBoundaryFunctionalForm> declared,
                                         std::span<const systems::FunctionalFormValue> values)
{
    const auto value_of = [&](std::string_view name, bool read) -> std::optional<systems::FunctionalFormValue> {
        for (std::size_t i = 0; i < declared.size(); ++i) {
            if (read && declared[i].boundary == marker && declared[i].quantity == name) {
                return values[i];
            }
        }
        return std::nullopt;
    };
    const auto sum = [&](std::string_view name, bool read = true) -> RecordValue {
        const auto value = value_of(name, read);
        return value.has_value() ? value->value : Real{0.0};
    };
    const auto count = [&](std::string_view name) -> RecordValue {
        const auto value = value_of(name, true);
        return value.has_value() ? value->point_count : std::uint64_t{0u};
    };
    const auto census = value_of("line_speed", true);
    const std::uint64_t up = census.has_value() ? census->sign_counts.value().above : 0u;
    const std::uint64_t down = census.has_value() ? census->sign_counts.value().below : 0u;
    const std::uint64_t all = census.has_value() ? census->point_count : 0u;
    std::vector<RecordValue> row(14u);
    row[read_row::points] = count("line_measure");
    row[read_row::above] = up;
    row[read_row::below] = down;
    row[read_row::rest] = all - up - down;
    row[read_row::measure] = sum("line_measure");
    row[read_row::exterior_points] = count("wetted_measure");
    row[read_row::exterior_measure] = sum("wetted_measure");
    row[read_row::speed_integral] = sum("line_speed");
    row[read_row::position_integral] = std::vector<Real>{std::get<Real>(sum("line_position.0")),
                                               std::get<Real>(sum("line_position.1")),
                                               std::get<Real>(sum("line_position.2"))};
    row[read_row::law_integral] = sum("line_rate", (tags & kConstrained) == kConstrained);
    row[read_row::exterior_law_integral] = sum("clock");
    return row;
}

// The collective stage evaluation through to its blocks at one rank, on a
// quadrilateral and on a triangle, on both active sides, for a group with two
// stage boundaries beside a group without one.  On the installed geometry at
// one point, the group's block reads its declared per-boundary functionals
// bit for bit as systems::evaluateFunctionalFormsAtLevel gives them at the
// point's level and state: a Sum read the value, per component for a vector
// channel; a Count read the point count; the census reads the sign census
// and the rest of the points; on the boundary the snapshot does not list,
// and for the rate on the boundary without its tag, the read of an integral
// over no point (+0.0, a count 0).  It is finalised: its means, census label
// and totals are those of finalizeInterfaceStage on the read rows.  The
// clock's absolute mass, and only that one, is kept under its name; with a
// pairing that does not keep it the block holds no mass and the same values.
// The block carries the point's provenance: its level, the two state
// revisions, the stage revision of the snapshot, the level and the state
// (systems::acceptedStageRevision) and the snapshot's revision.  At two
// points with a transaction, each point's geometry is installed through the
// transaction before the point is evaluated (the system starts without a
// context): two refreshes with the two states in order, and two blocks in the
// group's list, each at its own level.  The group without a stage boundary
// has an empty list.  A local failure of the group's reads is refused with
// the agreed text of its interface.
TEST(AcceptedInterfaceRecords, TheStageEvaluationReadsItsFunctionalsAtEachPoint)
{
    constexpr Real step_length = 0.25;
    constexpr std::uint64_t previous = 3u;
    constexpr std::uint64_t endpoint = 5u;
    const auto check = [&](ElementType type, const auto& make_system, Side side) {
        FieldId w{};
        quad_cut::SnapshotSystem s =
            make_system([&](systems::FESystem& system) { w = addReadFieldAndFunctionals(system, type); });
        ASSERT_TRUE(s.system);
        auto& system = *s.system;
        const int other = s.boundary_marker + 10;
        auto group = readingDeclaration(s.interface_marker, s.boundary_marker, other);
        group.active_side = side;
        group.fields[0].requirement.field = w;
        auto unstaged = group;
        unstaged.interface.interface_marker = s.interface_marker + 1;
        for (auto& boundary : unstaged.boundaries) {
            boundary.tags = 0u;
        }
        const std::array<FunctionalGroupDeclaration, 2> declarations{group, unstaged};

        const auto dofs = static_cast<std::size_t>(system.dofHandler().getNumDofs());
        std::vector<timestepping::AttemptStageState> points(2u);
        points[0].level = timestepping::endpointTimeLevel(Real{0.25});
        points[1].level = timestepping::endpointTimeLevel(Real{0.5});
        for (std::size_t i = 0; i < dofs; ++i) {
            points[0].state.push_back(static_cast<Real>(i + 1u) / 8.0);
            points[1].state.push_back(-static_cast<Real>(i + 2u) / 16.0);
        }

        // Each point's declared functionals: on the boundary the snapshot holds only.
        const auto comm = systems::activeCollectiveCommunicator(system);
        const std::vector<int> markers{s.boundary_marker, other};
        const auto names = readNames();
        const auto declared = systems::declaredBoundaryFunctionalForms(system, "t.", *s.snapshot, markers, side, names);
        ASSERT_EQ(declared.size(), names.size());
        std::vector<forms::FormExpr> functionals;
        for (const auto& entry : declared) {
            EXPECT_EQ(entry.boundary, s.boundary_marker);
            functionals.push_back(entry.form);
        }

        const auto expect_block = [&](const AcceptedInterfaceStage& block,
                                      const timestepping::AttemptStageState& point) {
            const auto values = systems::evaluateFunctionalFormsAtLevel(system, functionals, point.state, point.level,
                                                                        step_length, comm, "unused");
            // The rows: the reads bit for bit, finalised.
            auto expected = AcceptedInterfaceStage{};
            expected.values.assign(2u, RecordValue{});
            expected.boundaries = {
                GroupBoundaryRow{.marker = s.boundary_marker,
                                 .values = expectedReadRow(s.boundary_marker, kEvaluated | kConstrained, declared,
                                                           values)},
                GroupBoundaryRow{.marker = other, .values = expectedReadRow(other, kEvaluated, declared, values)}};
            finalizeInterfaceStage(expected, group);
            ASSERT_EQ(block.boundaries.size(), 2u);
            for (std::size_t i = 0; i < 2u; ++i) {
                SCOPED_TRACE(i);
                EXPECT_EQ(block.boundaries[i].marker, expected.boundaries[i].marker);
                EXPECT_EQ(block.boundaries[i].values, expected.boundaries[i].values);
                EXPECT_EQ(realBits(block.boundaries[i].values), realBits(expected.boundaries[i].values));
            }
            EXPECT_EQ(realBits(block.values), realBits(expected.values));
            // The boundary the snapshot holds meets the interface at one point, with measure; the other reads
            // nothing.
            const auto& held_row = block.boundaries[0].values;
            EXPECT_EQ(held<std::uint64_t>(held_row, read_row::points), 1u);
            EXPECT_GT(held<Real>(held_row, read_row::measure), 0.0);
            EXPECT_GT(held<std::uint64_t>(held_row, read_row::exterior_points), 0u);
            EXPECT_EQ(held<std::uint64_t>(held_row, read_row::above) + held<std::uint64_t>(held_row, read_row::below),
                      1u);
            EXPECT_NE(held<Real>(held_row, read_row::law_integral), 0.0);
            const auto& empty_row = block.boundaries[1].values;
            EXPECT_EQ(held<std::uint64_t>(empty_row, read_row::points), 0u);
            EXPECT_EQ(bitsOf(held<Real>(empty_row, read_row::measure)), bitsOf(0.0));
            EXPECT_EQ(bitsOf(held<Real>(empty_row, read_row::exterior_law_integral)), bitsOf(0.0));
            EXPECT_EQ(held<std::uint64_t>(empty_row, read_row::label),
                      static_cast<std::uint64_t>(interfaces::SignCensus::Absent));
            // The clock's mass only.
            ASSERT_EQ(block.declared_functional_masses.size(), 1u);
            const auto clock = std::find_if(declared.begin(), declared.end(),
                                            [](const auto& entry) { return entry.quantity == "clock"; });
            ASSERT_NE(clock, declared.end());
            EXPECT_EQ(block.declared_functional_masses[0].name, "t.wall." + std::to_string(s.boundary_marker) +
                                                                    ".clock");
            EXPECT_EQ(block.declared_functional_masses[0].boundary, std::optional<int>(s.boundary_marker));
            EXPECT_EQ(block.declared_functional_masses[0].quantity, "clock");
            EXPECT_GT(values[static_cast<std::size_t>(clock - declared.begin())].absolute_mass, 0.0);
            EXPECT_EQ(bitsOf(block.declared_functional_masses[0].absolute_mass),
                      bitsOf(values[static_cast<std::size_t>(clock - declared.begin())].absolute_mass));
            // The provenance.
            EXPECT_EQ(block.stage_level, point.level);
            EXPECT_EQ(block.sample_index, point.sample_index);
            EXPECT_EQ(ts_test::realWords(block.stage_level), ts_test::realWords(point.level));
            EXPECT_EQ(block.previous_state_revision, previous);
            EXPECT_EQ(block.endpoint_state_revision, endpoint);
            EXPECT_EQ(block.stage_state_revision,
                      systems::acceptedStageRevision(previous, endpoint, s.revision(), point.level, point.state));
            EXPECT_EQ(block.geometry_revision.snapshot_revision_key, s.revision());
            EXPECT_TRUE(block.geometry_revision.sameSourceState(s.snapshot->revision()));
        };

        // One point on the installed geometry, without a transaction.
        const auto one = evaluateAcceptedInterfaceStages(
            system, declarations, std::span<const timestepping::AttemptStageState>(points.data(), 1u), nullptr,
            step_length, previous, endpoint, {});
        ASSERT_EQ(one.size(), 2u);
        ASSERT_EQ(one[0].stages.size(), 1u);
        EXPECT_TRUE(one[1].stages.empty());
        EXPECT_TRUE(one[0].law_samples.empty());
        expect_block(one[0].stages[0], points[0]);

        // A pairing that does not keep the mass: the channel still takes the functional's value, and the block
        // holds no mass.
        const auto massless = withStageData(group, [](InterfaceStageData& data) {
            data.boundary_functionals.back().keeps_mass = false;
        });
        const std::array<FunctionalGroupDeclaration, 2> massless_declarations{massless, unstaged};
        const auto without_mass = evaluateAcceptedInterfaceStages(
            system, massless_declarations, std::span<const timestepping::AttemptStageState>(points.data(), 1u),
            nullptr, step_length, previous, endpoint, {});
        ASSERT_EQ(without_mass[0].stages.size(), 1u);
        const auto& kept = one[0].stages[0];
        const auto& dropped = without_mass[0].stages[0];
        EXPECT_TRUE(dropped.declared_functional_masses.empty());
        EXPECT_EQ(realBits(dropped.values), realBits(kept.values));
        ASSERT_EQ(dropped.boundaries.size(), kept.boundaries.size());
        for (std::size_t i = 0; i < kept.boundaries.size(); ++i) {
            EXPECT_EQ(dropped.boundaries[i].values, kept.boundaries[i].values);
            EXPECT_EQ(realBits(dropped.boundaries[i].values), realBits(kept.boundaries[i].values));
        }
        EXPECT_EQ(dropped.stage_state_revision, kept.stage_state_revision);

        // Two points, each installed through the transaction before it is evaluated.
        system.clearCutIntegrationContext();
        CountingTransaction transaction;
        transaction.on_refresh = [&s] { s.installContext(); };
        const auto two = evaluateAcceptedInterfaceStages(system, declarations, points, &transaction, step_length,
                                                         previous, endpoint, {});
        EXPECT_EQ(transaction.refreshes, 2);
        ASSERT_EQ(transaction.candidates.size(), 2u);
        EXPECT_EQ(ts_test::bits(transaction.candidates[0]), ts_test::bits(points[0].state));
        EXPECT_EQ(ts_test::bits(transaction.candidates[1]), ts_test::bits(points[1].state));
        ASSERT_EQ(two.size(), 2u);
        ASSERT_EQ(two[0].stages.size(), 2u);
        EXPECT_TRUE(two[1].stages.empty());
        expect_block(two[0].stages[0], points[0]);
        expect_block(two[0].stages[1], points[1]);
        EXPECT_NE(two[0].stages[0].stage_state_revision, two[0].stages[1].stage_state_revision);

        // The points of a level with evaluation samples (a first step over [0.25, 0.5] evaluated at its start and
        // end states): the start sample's level, at stage fraction 0, passes the provenance check that the level
        // without its samples fails, and each block carries its point's level and sample index.  The own stage's
        // block is bit for bit the block of the one point of the issued level without samples, but for the sample
        // list its level carries.
        auto issued = ts_test::issuedEndpointLevel(
            timestepping::SchemeKind::BDF2, {.step = 1u, .attempt = 0u, .start = 0.25, .end = 0.5, .dt = 0.25});
        issued.evaluation_samples =
            ts_test::issuedRow(timestepping::SchemeKind::BDF2).integration_source.samples(issued, 0);
        ASSERT_EQ(issued.evaluation_samples.size(), 2u);
        std::vector<timestepping::AttemptStageState> sampled(2u);
        for (std::uint32_t k = 0u; k < 2u; ++k) {
            sampled[k].level = systems::operatorStageSampleLevel(issued, k);
            sampled[k].sample_index = k;
            sampled[k].state = points[k].state;
        }
        transaction.refreshes = 0;
        transaction.candidates.clear();
        const auto at_samples = evaluateAcceptedInterfaceStages(system, declarations, sampled, &transaction,
                                                                step_length, previous, endpoint, {});
        EXPECT_EQ(transaction.refreshes, 2);
        ASSERT_EQ(at_samples[0].stages.size(), 2u);
        EXPECT_TRUE(at_samples[1].stages.empty());
        expect_block(at_samples[0].stages[0], sampled[0]);
        expect_block(at_samples[0].stages[1], sampled[1]);
        EXPECT_EQ(at_samples[0].stages[1].stage_level, issued);
        auto bare = sampled[1];
        bare.level.evaluation_samples.clear();
        bare.sample_index.reset();
        const auto own_alone = evaluateAcceptedInterfaceStages(
            system, declarations, std::span<const timestepping::AttemptStageState>(&bare, 1u), &transaction,
            step_length, previous, endpoint, {});
        ASSERT_EQ(own_alone[0].stages.size(), 1u);
        const auto& alone = own_alone[0].stages[0];
        const auto& own = at_samples[0].stages[1];
        EXPECT_EQ(own.stage_state_revision, alone.stage_state_revision);
        EXPECT_EQ(own.values, alone.values);
        EXPECT_EQ(realBits(own.values), realBits(alone.values));
        ASSERT_EQ(own.boundaries.size(), alone.boundaries.size());
        for (std::size_t i = 0; i < own.boundaries.size(); ++i) {
            EXPECT_EQ(realBits(own.boundaries[i].values), realBits(alone.boundaries[i].values));
        }
        EXPECT_EQ(own.declared_functional_masses, alone.declared_functional_masses);
        auto bare_start = sampled[0];
        bare_start.level.evaluation_samples.clear();
        EXPECT_THROW((void)evaluateAcceptedInterfaceStages(
                         system, declarations, std::span<const timestepping::AttemptStageState>(&bare_start, 1u),
                         &transaction, step_length, previous, endpoint, {}),
                     std::runtime_error)
            << "a start sample's level without its samples";

        // A local failure of a group's reads (a second group of the interface without stage data: its reads cannot
        // be resolved) is refused on every rank with the agreed text of the interface.
        auto failing = group;
        failing.stage_evaluation = nullptr;
        const std::array<FunctionalGroupDeclaration, 2> refused{group, failing};
        std::string refusal = "accepted";
        try {
            (void)evaluateAcceptedInterfaceStages(system, refused,
                                                  std::span<const timestepping::AttemptStageState>(points.data(), 1u),
                                                  &transaction, step_length, previous, endpoint, {});
        } catch (const std::runtime_error& error) {
            refusal = error.what();
        }
        EXPECT_EQ(refusal, "stage failed " + std::to_string(s.interface_marker));
    };
    for (const Side side : {Side::Negative, Side::Positive}) {
        SCOPED_TRACE(side == Side::Negative ? "negative side" : "positive side");
        {
            SCOPED_TRACE("Quad4");
            check(ElementType::Quad4, quad_cut::quadSystem, side);
        }
        {
            SCOPED_TRACE("Triangle3");
            check(ElementType::Triangle3, quad_cut::triangleSystem, side);
        }
    }
}

// Where a stage boundary has no functional of a pairing's name, it reads an
// integral over no point (+0.0 bit for bit, a count 0): the tag mask decides,
// not the store, so the rate (declared on every boundary) is +0.0 on the
// boundary the snapshot holds when that boundary does not carry the rate's
// tag and its value when it does, while a pairing of mask 0 is read on every
// stage boundary; and on a snapshot that lists only one kind of the
// boundary's domains (here its contact domain, without the active
// boundaries), the functionals of the missing kind read +0.0 and 0 and no
// coverage refusal is made.
TEST(AcceptedInterfaceRecords, AStageBoundaryWithoutAFunctionalOfAReadEntersTheIntegralOverNoPoint)
{
    constexpr Real step_length = 0.25;
    const auto evaluate = [&](quad_cut::SnapshotSystem& s, FieldId w, std::uint32_t tags) {
        auto group = readingDeclaration(s.interface_marker, s.boundary_marker, s.boundary_marker + 10);
        group.fields[0].requirement.field = w;
        group.boundaries[0].tags = tags;
        if ((tags & kConstrained) == 0u) {
            group.boundaries[0].coefficients[1] = std::nullopt;
        }
        const auto dofs = static_cast<std::size_t>(s.system->dofHandler().getNumDofs());
        timestepping::AttemptStageState point{.level = timestepping::endpointTimeLevel(Real{0.25})};
        for (std::size_t i = 0; i < dofs; ++i) {
            point.state.push_back(static_cast<Real>(i + 1u) / 8.0);
        }
        const std::array<FunctionalGroupDeclaration, 1> declarations{group};
        const auto lists = evaluateAcceptedInterfaceStages(*s.system, declarations, std::span(&point, 1u), nullptr,
                                                           step_length, 3u, 5u, {});
        return lists.at(0).stages.at(0);
    };
    FieldId w{};
    auto s = quad_cut::quadSystem(
        [&](systems::FESystem& system) { w = addReadFieldAndFunctionals(system, ElementType::Quad4); });
    const auto constrained = evaluate(s, w, kEvaluated | kConstrained);
    const auto unconstrained = evaluate(s, w, kEvaluated);
    ASSERT_EQ(constrained.boundaries.size(), 2u);
    ASSERT_EQ(unconstrained.boundaries.size(), 2u);
    EXPECT_NE(held<Real>(constrained.boundaries[0].values, read_row::law_integral), 0.0);
    EXPECT_EQ(bitsOf(held<Real>(unconstrained.boundaries[0].values, read_row::law_integral)), bitsOf(0.0));
    EXPECT_EQ(bitsOf(held<Real>(unconstrained.values, 1)), bitsOf(0.0)) << "the rate total";
    // Every pairing of mask 0 is read on both boundaries alike.
    namespace r = read_row;
    for (const std::size_t position : {r::points, r::above, r::below, r::rest, r::measure, r::exterior_points,
                                       r::exterior_measure, r::speed_integral, r::position_integral,
                                       r::exterior_law_integral}) {
        EXPECT_EQ(constrained.boundaries[0].values[position], unconstrained.boundaries[0].values[position])
            << position;
    }

    // A snapshot that lists the boundary's contact domain without its active boundaries.
    quad_cut::SnapshotSystem lines_only;
    lines_only.interface_marker = 107;
    lines_only.boundary_marker = 13;
    lines_only.mesh = std::make_shared<quad_cut::SingleQuadBoundaryMesh>(lines_only.boundary_marker);
    lines_only.mesh->enableRevisionTracking();
    lines_only.snapshot = quad_cut::verticalCutSnapshot(*lines_only.mesh, lines_only.interface_marker,
                                                        lines_only.boundary_marker, /*with_active_boundaries=*/false);
    FieldId w_lines{};
    quad_cut::install(lines_only, [&](systems::FESystem& system) {
        w_lines = addReadFieldAndFunctionals(system, ElementType::Quad4);
    });
    ASSERT_TRUE(lines_only.snapshot->activeBoundaryDomains().empty());
    const auto half = evaluate(lines_only, w_lines, kEvaluated | kConstrained);
    const auto& row = half.boundaries.at(0).values;
    const auto& full = constrained.boundaries.at(0).values;
    EXPECT_EQ(held<std::uint64_t>(row, read_row::exterior_points), 0u);
    EXPECT_EQ(bitsOf(held<Real>(row, read_row::exterior_measure)), bitsOf(0.0));
    EXPECT_EQ(bitsOf(held<Real>(row, read_row::exterior_law_integral)), bitsOf(0.0));
    for (const std::size_t position : {r::points, r::above, r::below, r::rest, r::measure, r::speed_integral,
                                       r::position_integral, r::law_integral}) {
        EXPECT_EQ(row[position], full[position]) << position;
    }
}

// The coverage of a block's reads, both halves, with the one coverage text
// ("{}" the interface marker).  The data half: a read channel of the stage
// catalogue without a pairing, and a pairing whose channel takes no value
// from a declared functional, are refused at install (DeclareChecksEachRule…)
// and, on a declaration that skips the install, at the evaluation, as defects
// of the stage data (std::invalid_argument) before any value.  The
// declaration half: a stage boundary for which the snapshot lists both domain
// kinds and which carries a pairing's tags, without a functional of the
// pairing's name, is refused before any value is evaluated
// (std::invalid_argument, on every rank alike: the snapshot lists the same
// domains on every rank).  The declaration half's single-integral rule (a
// count or census read of a form of several integrals is refused with the
// same text) has no case that reaches it: a stage boundary's form sums one
// integral per contact domain of the boundary, or per active-boundary
// domain of the boundary on the active side, that the snapshot lists
// (systems::declaredBoundaryFunctionalForms), and the snapshot builder
// refuses a snapshot that lists a second of either for one boundary.  So
// every form the reads resolve is one integral, on both sides, and the
// builder's two refusals are what keep the rule unreached.
TEST(AcceptedInterfaceRecords, TheStageEvaluationRefusesReadsItsFunctionalsDoNotCover)
{
    FieldId w{};
    auto s = quad_cut::quadSystem(
        [&](systems::FESystem& system) { w = addReadFieldAndFunctionals(system, ElementType::Quad4); });
    auto group = readingDeclaration(s.interface_marker, s.boundary_marker, s.boundary_marker + 10);
    group.fields[0].requirement.field = w;
    const auto dofs = static_cast<std::size_t>(s.system->dofHandler().getNumDofs());
    timestepping::AttemptStageState point{.level = timestepping::endpointTimeLevel(Real{0.25}),
                                          .state = std::vector<Real>(dofs, 0.125)};
    const auto evaluated = [&](const FunctionalGroupDeclaration& declaration) -> std::string {
        const std::array<FunctionalGroupDeclaration, 1> declarations{declaration};
        try {
            (void)evaluateAcceptedInterfaceStages(*s.system, declarations, std::span(&point, 1u), nullptr, 0.25, 3u,
                                                  5u, {});
        } catch (const std::invalid_argument& error) {
            return error.what();
        }
        return "accepted";
    };
    const auto text = "read coverage " + std::to_string(s.interface_marker);
    EXPECT_EQ(evaluated(group), "accepted");
    // The declaration half: a name no wall declares.
    EXPECT_EQ(evaluated(withStageData(group,
                                      [](InterfaceStageData& data) {
                                          data.boundary_functionals[1].quantity = "undeclared_quantity";
                                      })),
              text);
    // A name no wall declares, on a pairing whose tags the boundary does not carry: not read, so not refused.
    EXPECT_EQ(evaluated(withStageData(group,
                                      [](InterfaceStageData& data) {
                                          data.boundary_functionals[9].quantity = "undeclared_quantity";
                                          data.boundary_functionals[9].boundary_tags = 4u;
                                      })),
              "accepted");
    // The data half on a declaration that skips the install: a read channel without a pairing, a pairing of a
    // channel without a read, a second pairing of one channel.
    EXPECT_EQ(evaluated(withStageData(group,
                                      [](InterfaceStageData& data) { data.boundary_functionals.pop_back(); })),
              text);
    EXPECT_EQ(evaluated(withStageData(group,
                                      [](InterfaceStageData& data) {
                                          data.boundary_functionals.push_back(
                                              {.quantity = "line_measure", .channel = "{}label"});
                                      })),
              text);
    EXPECT_EQ(evaluated(withStageData(group,
                                      [](InterfaceStageData& data) {
                                          data.boundary_functionals.push_back(
                                              {.quantity = "line_measure", .channel = "{}measure"});
                                      })),
              text);
    EXPECT_EQ(evaluated(withStageData(group,
                                      [](InterfaceStageData& data) {
                                          data.boundary_functionals.push_back(
                                              {.quantity = "line_measure", .channel = "stage_measure"});
                                      })),
              text);

    // The single-integral rule is not reached: every form of a read name on the stage boundary is one integral, on
    // both sides ...
    const std::vector<int> stage_boundary{s.boundary_marker};
    const auto names = readNames();
    for (const Side side : {Side::Negative, Side::Positive}) {
        const auto declared =
            systems::declaredBoundaryFunctionalForms(*s.system, "t.", *s.snapshot, stage_boundary, side, names);
        ASSERT_EQ(declared.size(), names.size());
        for (const auto& entry : declared) {
            EXPECT_TRUE(systems::isSingleIntegral(entry.form)) << entry.quantity;
        }
    }
    // ... because a snapshot of the fixture's cut that lists a second contact domain, or a second active-boundary
    // domain on one side, for the boundary is refused by the builder (built as quad_cut::verticalCutSnapshot builds
    // the one of each it lists; the second contact domain under a marker of its own).
    const auto build = [&](std::size_t contact_domains, bool second_negative_domain) -> std::string {
        auto interface_domain = quad_cut::verticalInterfaceWithVolumes(s.interface_marker);
        std::vector<interfaces::GeneratedInterfaceBoundaryIntersectionDomain> contacts;
        for (std::size_t i = 0; i < contact_domains; ++i) {
            auto request = quad_cut::contactRequest(s.interface_marker, s.boundary_marker);
            if (i > 0u) {
                request.intersection_marker = 909 + static_cast<int>(i);
            }
            contacts.push_back(
                interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(request, interface_domain, *s.mesh));
        }
        const std::array<Real, 4> values{{-1.0, 1.0, 1.0, -1.0}};
        interfaces::GeneratedActiveBoundaryScalarField nodal_field;
        nodal_field.value_at_node = [&values](GlobalIndex node) { return values.at(static_cast<std::size_t>(node)); };
        std::vector<Side> sides{Side::Negative, Side::Positive};
        if (second_negative_domain) {
            sides.push_back(Side::Negative);
        }
        std::vector<interfaces::GeneratedActiveBoundaryDomain> actives;
        for (const Side side : sides) {
            actives.push_back(interfaces::buildGeneratedActiveBoundaryDomain(
                quad_cut::activeRequest(s.interface_marker, s.boundary_marker, side), interface_domain,
                contacts.front(), *s.mesh, nodal_field));
        }
        interfaces::LevelSetGeometryScalarEvaluator scalar;
        scalar.value = [](GlobalIndex, const std::array<Real, 3>& xi, const geometry::CutQuadratureProvenance&) {
            return xi[0];
        };
        scalar.reference_gradient = [](GlobalIndex, const std::array<Real, 3>&,
                                       const geometry::CutQuadratureProvenance&) {
            return std::array<Real, 3>{{1.0, 0.0, 0.0}};
        };
        try {
            (void)interfaces::buildLevelSetGeometrySnapshot(std::move(interface_domain), std::move(contacts),
                                                            std::move(actives), *s.mesh, {}, std::move(scalar),
                                                            "sharp_boundary_test");
        } catch (const std::invalid_argument& error) {
            return error.what();
        }
        return "built";
    };
    EXPECT_EQ(build(1u, false), "built");
    EXPECT_EQ(build(2u, false), "level-set snapshot has duplicate contact domains for one boundary marker");
    EXPECT_EQ(build(1u, true), "level-set snapshot has duplicate active-boundary phase domains");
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

// ---------------------------------------------------------------------------
// The evaluation and recording of a group's records
// ---------------------------------------------------------------------------

/// The catalogue of the evaluated records: two evaluated table channels and their total, a channel group's rate (a
/// step mean) and point count, the endpoint-difference group's two revisions, point count, four values and the energy
/// law's terms on the declared quadratic quantity on the sample domain, and one instance channel per boundary row.
/// The evaluated record's catalogue; when @p staged, its boundaries tagged "evaluated" carry a stage block; without
/// @p step_means the rate is not declared a step mean, so the catalogue flags none.
std::shared_ptr<const RecordCatalogue> evaluatedCatalogue(bool staged = false, bool step_means = true)
{
    constexpr auto kOptional = ChannelPresence::Optional;
    RecordCatalogue catalogue{
        .subject = "test evaluated record",
        .channels = {{.name = "volume", .nonnegative = true},
                     {.name = "area", .nonnegative = true},
                     {.name = "total"},
                     {.name = "rate", .presence = kOptional, .step_mean = true},
                     {.name = "count", .presence = kOptional},
                     {.name = "previous_revision", .presence = kOptional},
                     {.name = "endpoint_revision", .presence = kOptional},
                     {.name = "difference_count", .presence = kOptional},
                     {.name = "after", .presence = kOptional},
                     {.name = "before", .presence = kOptional},
                     {.name = "loss", .presence = kOptional},
                     {.name = "change", .presence = kOptional},
                     {.name = "after_on_sample", .presence = kOptional},
                     {.name = "energy_after", .presence = kOptional},
                     {.name = "energy_before", .presence = kOptional},
                     {.name = "remainder", .presence = kOptional},
                     {.name = "sum_square", .presence = kOptional},
                     {.name = "difference_square", .presence = kOptional},
                     {.name = "sample_count", .presence = kOptional},
                     {.name = "{}measure", .nonnegative = true}},
        .admissible_selections = {{}},
        .slot_needs = {{.slot = "w", .switches = kExtra}},
        .check_steps = {CheckStep{.flags = {"volume", "area", "total"}, .failure = "the values are invalid"}},
        .switch_names = {"group"},
        .instance_group = "rows",
    };
    if (staged) {
        catalogue.admissible_boundary_tags = {kEvaluated};
        catalogue.tag_names = {"evaluated"};
        catalogue.stage_boundary_tags = kEvaluated;
    }
    catalogue.channels[3].step_mean = step_means;  // rate
    return std::make_shared<const RecordCatalogue>(std::move(catalogue));
}

/// stageCatalogue() with a rate in each row form, both step means.
std::shared_ptr<const RecordCatalogue> evaluatedStageCatalogue()
{
    auto catalogue = *stageCatalogue();
    catalogue.channels.insert(catalogue.channels.begin() + 1,
                              ChannelDeclaration{.name = "stage_rate", .step_mean = true});
    catalogue.channels.push_back(
        ChannelDeclaration{.name = "{}stage_rate", .presence = ChannelPresence::Optional, .step_mean = true});
    return std::make_shared<const RecordCatalogue>(std::move(catalogue));
}

ChannelDeclaration derivedSum(std::string name, std::vector<std::string> terms, std::vector<int> signs = {})
{
    ChannelDeclaration derive{.name = std::move(name),
                              .identity = {.rule = Rule::LinearCombination, .signs = std::move(signs), .replaces = true}};
    for (auto& term : terms) {
        derive.identity.terms.push_back(ChannelTerm{.factors = {valueOf(std::move(term))}});
    }
    return derive;
}

/// How the evaluated records are evaluated: the channel group "group" (rate, its point count over the active
/// side's volume), the endpoint-difference group on the quantity "kinetic", the quantities, the per-boundary
/// "measure", the required "volume" (and "rate" with the group), the total and the difference as derive rows.
FunctionalGroupEvaluation evaluatedData()
{
    FunctionalGroupEvaluation evaluation;
    evaluation.channel_groups = {RecordChannelGroup{.switch_name = "group",
                                                    .channels = {"rate"},
                                                    .point_count = "count",
                                                    .point_rule = GroupPointRule::ActiveVolume,
                                                    .texts = {.state_incomplete = "group state",
                                                              .context_missing = "group context",
                                                              .snapshot_storage = "group snapshot {}",
                                                              .evaluation_failed = "group failed {}"}}};
    evaluation.endpoint_difference = EndpointDifferenceGroup{
        .group = 0u,
        .field_slot = "w",
        .previous_revision = "previous_revision",
        .endpoint_revision = "endpoint_revision",
        .point_count = "difference_count",
        .channels = {"after", "before", "loss", "change"},
        .quantity = "kinetic",
        .previous_value = "before",
        .difference_value = "loss",
        .previous_mass = "kinetic_before",
        .difference_mass = "kinetic_loss",
        .after_value = "after_on_sample",
        .energy_after = "energy_after",
        .energy_before = "energy_before",
        .remainder = "remainder",
        .pairing_sum_square = "sum_square",
        .pairing_difference_square = "difference_square",
        .sample_point_count = "sample_count",
        .derives = {derivedSum("change", {"after", "before"}, {1, -1})},
        .texts = {.previous_presence_differs = "difference presence",
                  .state_incomplete = "difference state",
                  .context_missing = "difference context",
                  .previous_revision = {.slice_outside_state = "previous slice", .divergence = "previous divergence"},
                  .endpoint_revision = {.slice_outside_state = "endpoint slice", .divergence = "endpoint divergence"},
                  .snapshot_storage = "difference snapshot {}",
                  .evaluation_failed = "difference failed {}",
                  .point_count_differs = "difference count {}"}};
    evaluation.quantities = {{"volume", {"volume"}}, {"area", {"area"}}, {"rate", {"rate"}}, {"kinetic", {"after"}}};
    evaluation.boundary_passes = {{{"measure", {"{}measure"}}}};
    evaluation.required_quantities = {{"volume", ""}, {"rate", "count"}};
    evaluation.derives = {derivedSum("total", {"volume", "area"})};
    evaluation.texts = {.declarations_differ = "declarations differ",
                        .context_missing = "context missing",
                        .declaration_content_differs = "content differs",
                        .declaration_words_differ = "words differ",
                        .snapshot = {.missing = "snapshot missing {}",
                                     .revision_differs = "snapshot revisions differ {}",
                                     .storage_incomplete = "snapshot not stored {}",
                                     .stale = "snapshot stale {}"},
                        .snapshot_incomplete = "snapshot incomplete",
                        .boundary_count_differs = "boundary count {}",
                        .boundary_order_differs = "boundary order {}",
                        .boundary_declared_differs = "boundary declared {}",
                        .boundary_coefficients_differ = "boundary coefficients {}",
                        .quantity_missing = "interface {} needs {}",
                        .boundary_quantity_missing = "interface {} needs {}boundary.{}.{}",
                        .forms_differ = "forms {}",
                        .pre_maintenance_revision = "pre-maintenance revision",
                        .state_revision = "state revision",
                        .stage_coverage_differs = "stage coverage",
                        .stage_markers = "stage markers",
                        .record_context_missing = "record context",
                        .record_snapshot_missing = "record snapshot",
                        .stage_coverage_mismatch = "stage mismatch {}",
                        .undeclared_stage = "undeclared stage",
                        .latest_group = "latest group",
                        .latest_provenance = "latest provenance",
                        .maintenance_order_differs = "maintenance order",
                        .maintenance_snapshot_missing = "maintenance snapshot"};
    evaluation.binding = {.zero_duration_revisions_differ = "zero duration",
                          .no_previous_group = "no previous group",
                          .incomplete_history = "incomplete history",
                          .latest_group_misaligned = "misaligned",
                          .previous_without_group = "previous without group",
                          .previous_revision_differs = "revision differs"};
    evaluation.mass_layout = RecordLayout{
        .owner = "TestOwner",
        .message = "masses",
        .entries = {recordField("accepted_step"), recordField("interface_marker"),
                    recordListInstances("quantities", {recordField("{}", RecordFormat::ByType, "mass.{}")}),
                    recordChildren("boundaries", "test_mass_row", {"accepted_step"},
                                   {recordField("boundary"),
                                    recordListInstances("quantities",
                                                        {recordField("{}", RecordFormat::ByType, "mass.{}")})})}};
    evaluation.binding_layout = RecordLayout{
        .owner = "TestOwner",
        .message = "binding",
        .entries = {recordField("accepted_step"), recordFieldOrText("reason", "elsewhere")}};
    return evaluation;
}

/// A snapshot system (quadrilateral or triangle) with the vector field w, three padding fields and the level-set
/// field phi (field 4, the fixture snapshot's source), the declared functionals of "g.<marker>." (volume, area and,
/// reading w, rate and kinetic, on the negative side), the per-boundary "measure" of the negative boundary part, and
/// one group of the interface with the switch "group"; @p state holds one value per unknown.
struct EvaluatedSystem {
    quad_cut::SnapshotSystem s{};
    FieldId w{INVALID_FIELD_ID};
    std::vector<Real> state{};
    std::vector<Real> previous{};
    std::string prefix{};

    [[nodiscard]] systems::FESystem& system() { return *s.system; }
};

/// The evaluated fixture on @p type; when @p staged, the boundary the snapshot holds is declared evaluated at a stage;
/// @p step_means as evaluatedCatalogue's.
template <class MakeSystem>
EvaluatedSystem evaluatedSystem(ElementType type, const MakeSystem& make_system, bool staged = false,
                                bool step_means = true)
{
    EvaluatedSystem e;
    e.s = make_system([&](systems::FESystem& system) {
        const auto scalar = std::make_shared<spaces::H1Space>(type, 1);
        const auto vector = std::make_shared<spaces::ProductSpace>(scalar, 2);
        e.w = system.addField(systems::FieldSpec{.name = "w", .space = vector, .components = 2});
        for (const char* pad : {"pad1", "pad2", "pad3"}) {
            (void)system.addField(systems::FieldSpec{.name = pad, .space = scalar, .components = 1});
        }
        const FieldId phi = system.addField(systems::FieldSpec{.name = "phi", .space = scalar, .components = 1});
        EXPECT_EQ(phi, 4);
        const int marker = type == ElementType::Quad4 ? 107 : 151;
        e.prefix = "g." + std::to_string(marker) + ".";
        const auto field = forms::FormExpr::discreteField(e.w, *vector, "w");
        const auto negative = forms::CutVolumeSide::Negative;
        const auto one = forms::FormExpr::constant(1.0);
        using Kind = systems::FunctionalKind;
        const auto declare = [&](const char* quantity, Kind kind, forms::FormExpr form) {
            systems::declareFunctionalForm(
                system, {.name = e.prefix + quantity, .kind = kind, .form = std::move(form), .owner = "test"});
        };
        declare("volume", Kind::Measure, one.dCutVolume(marker, negative));
        declare("area", Kind::Measure, one.dI(marker));
        declare("rate", Kind::Power, forms::inner(field, field).dCutVolume(marker, negative));
        declare("kinetic", Kind::Stored,
                (forms::FormExpr::constant(0.5) * forms::inner(field, field)).dCutVolume(marker, negative));
        systems::declareBoundaryFunctionalForm(system, {.prefix = e.prefix,
                                                        .boundary_entry = "wall.{}.",
                                                        .quantity = "measure",
                                                        .kind = Kind::Measure,
                                                        .measure = systems::BoundaryFunctionalMeasure::ActiveBoundarySubset,
                                                        .integrand = one,
                                                        .owner = "test"});
        auto texts = groupTexts();
        texts.declaration_layout = RecordLayout{.owner = "TestOwner", .message = "declared group",
                                                .entries = {recordField("interface_marker")}};
        texts.record_layout = RecordLayout{.owner = "TestOwner", .message = "evaluated group",
                                           .entries = {recordField("accepted_step"), recordField("total")}};
        texts.selector_value.clear();
        texts.coefficient.clear();
        texts.evaluation = evaluatedData();
        FunctionalGroupDeclaration declaration{
            .interface = {.level_set_field = phi, .domain_id = "sharp_boundary_test", .interface_marker = marker},
            .active_side = Side::Negative,
            .fields = {FieldSlot{.name = "w",
                                 .requirement = {.field = e.w},
                                 .shape = systems::FieldShapeKind::VectorField,
                                 .scope = systems::FieldScope::VolumeCell,
                                 .in_unknown_vector = true}},
            .switches = kExtra,
            .prefix = e.prefix,
            .owner = "TestOwner",
            .catalogue = evaluatedCatalogue(staged, step_means)};
        if (staged) {
            declaration.boundaries = {
                GroupBoundaryDeclaration{.marker = type == ElementType::Quad4 ? 13 : 17, .tags = kEvaluated}};
            declaration.stage_catalogue = evaluatedStageCatalogue();
        }
        (void)FE::test::capturedOutput(
            [&] { functionalGroupHistory(system).declare(std::move(declaration), texts); });
        system.setup();
    });
    const auto dofs = static_cast<std::size_t>(e.system().dofHandler().getNumDofs());
    for (std::size_t i = 0; i < dofs; ++i) {
        e.state.push_back(Real{0.25} + static_cast<Real>(i % 5u) / Real{8.0});
        e.previous.push_back(Real{0.5} - static_cast<Real>(i % 3u) / Real{16.0});
    }
    return e;
}

template <class Check>
void forEvaluatedSystems(const Check& check, bool step_means = true)
{
    {
        SCOPED_TRACE("Quad4");
        auto e = evaluatedSystem(ElementType::Quad4, quad_cut::quadSystem, /*staged=*/false, step_means);
        check(e);
    }
    {
        SCOPED_TRACE("Triangle3");
        auto e = evaluatedSystem(ElementType::Triangle3, quad_cut::triangleSystem, /*staged=*/false, step_means);
        check(e);
    }
}

std::size_t channelAt(std::string_view name, bool instance_row = false)
{
    const auto catalogue = evaluatedCatalogue();
    const auto positions = systems::catalogueRowChannels(*catalogue, instance_row);
    for (std::size_t i = 0; i < positions.size(); ++i) {
        if (catalogue->channels[positions[i]].name == name) {
            return i;
        }
    }
    throw std::logic_error("no test channel " + std::string(name));
}

bool presentAt(const FunctionalGroupRecord& record, std::string_view name)
{
    return !std::holds_alternative<std::monostate>(record.values.at(channelAt(name)));
}

/// The values the declared functionals of @p e give at (time, dt) on @p state, in the order given (evaluated
/// directly, as the records must hold them bit for bit).
std::vector<systems::FunctionalFormValue> declaredValues(EvaluatedSystem& e, std::span<const Real> state, Real time,
                                                         Real dt, std::initializer_list<const char*> quantities)
{
    std::vector<forms::FormExpr> forms;
    for (const char* quantity : quantities) {
        forms.push_back(systems::functionalForm(e.system(), e.prefix, quantity).value());
    }
    systems::SystemStateView view;
    view.time = time;
    view.dt = dt;
    view.u = state;
    return systems::evaluateFunctionalForms(e.system(), forms, view,
                                            systems::activeCollectiveCommunicator(e.system()));
}

// The layouts: one record per declaration with a copy of its declaration and the snapshot's revision, one boundary
// row per boundary the active side touches, +0.0 in each channel the catalogue declares Always and the absent value
// in every other; on a quadrilateral and on a triangle.
TEST(AcceptedInterfaceRecords, TheLayoutsHoldEveryTouchedBoundaryAndTheAlwaysChannelsAtZero)
{
    forEvaluatedSystems([](EvaluatedSystem& e) {
        const auto records = functionalGroupLayouts(e.system());
        ASSERT_EQ(records.size(), 1u);
        const auto& record = records.front();
        EXPECT_EQ(record.declaration.interface.interface_marker, e.s.interface_marker);
        EXPECT_EQ(record.geometry_revision.snapshot_revision_key, e.s.revision());
        EXPECT_FALSE(record.geometry_pruning_occurred);
        ASSERT_EQ(record.boundaries.size(), 1u);
        EXPECT_EQ(record.boundaries.front().marker, e.s.boundary_marker);
        ASSERT_EQ(record.values.size(), 19u);
        for (std::size_t i = 0; i < record.values.size(); ++i) {
            if (i < 3u) {
                EXPECT_EQ(bitsOf(std::get<Real>(record.values[i])), bitsOf(0.0)) << i;
            } else {
                EXPECT_TRUE(std::holds_alternative<std::monostate>(record.values[i])) << i;
            }
        }
        ASSERT_EQ(record.boundaries.front().values.size(), 1u);
        EXPECT_EQ(bitsOf(std::get<Real>(record.boundaries.front().values[0])), bitsOf(0.0));
    });
}

// A snapshot that no longer matches its mesh: the layout step refuses it with the owner's text of the agreed
// currency (std::runtime_error on every rank), not with the context's rank-local assertion, for the layouts and the
// evaluation entry alike; on a quadrilateral and on a triangle.
TEST(AcceptedInterfaceRecords, TheLayoutsRefuseAStaleSnapshotWithTheAgreedText)
{
    forEvaluatedSystems([](EvaluatedSystem& e) {
        const auto refused = [](const std::function<void()>& act) -> std::string {
            try {
                act();
            } catch (const std::runtime_error& error) {
                return error.what();
            }
            return "accepted";
        };
        const auto layouts = [&] { (void)functionalGroupLayouts(e.system()); };
        const auto evaluation = [&] { (void)evaluateFunctionalGroups(e.system(), e.state, 1.25, 0.25); };
        ASSERT_EQ(refused(layouts), "accepted");
        e.s.mesh->enableRevisionTracking(99u, 98u, 97u, 96u);
        const auto stale = "snapshot stale " + std::to_string(e.s.interface_marker);
        EXPECT_EQ(refused(layouts), stale);
        EXPECT_EQ(refused(evaluation), stale);
    });
}

// The evaluation entry: the declared quantities bit for bit in their channels (the per-boundary measure in its row),
// the channel group with its owned point count, the total derived from them; without a state the forms that read a
// field are skipped and the group is not attached.
TEST(AcceptedInterfaceRecords, EvaluatedRecordsHoldTheDeclaredQuantitiesTheGroupAndTheTotal)
{
    forEvaluatedSystems([](EvaluatedSystem& e) {
        constexpr Real time = 1.25;
        constexpr Real dt = 0.25;
        const auto records = evaluateFunctionalGroups(e.system(), e.state, time, dt);
        ASSERT_EQ(records.size(), 1u);
        const auto& record = records.front();
        const auto direct = declaredValues(e, e.state, time, dt, {"volume", "area", "rate"});
        EXPECT_EQ(bitsOf(std::get<Real>(record.values[channelAt("volume")])), bitsOf(direct[0].value));
        EXPECT_EQ(bitsOf(std::get<Real>(record.values[channelAt("area")])), bitsOf(direct[1].value));
        EXPECT_EQ(bitsOf(std::get<Real>(record.values[channelAt("rate")])), bitsOf(direct[2].value));
        EXPECT_GT(direct[0].value, 0.0);
        EXPECT_GT(direct[2].value, 0.0);
        EXPECT_EQ(bitsOf(std::get<Real>(record.values[channelAt("total")])),
                  bitsOf(direct[0].value + direct[1].value));
        EXPECT_EQ(std::get<std::uint64_t>(record.values[channelAt("count")]),
                  static_cast<std::uint64_t>(interfaces::ownedSnapshotRulePointCount(
                      *e.s.snapshot, interfaces::LevelSetGeometryRuleRole::NegativeVolume,
                      &e.system().meshAccess())));
        EXPECT_FALSE(presentAt(record, "previous_revision"));
        const std::vector<int> boundaries{e.s.boundary_marker};
        const std::array<std::string_view, 1> measure{"measure"};
        const auto boundary_forms = systems::declaredBoundaryFunctionalForms(e.system(), e.prefix, *e.s.snapshot,
                                                                             boundaries, Side::Negative, measure);
        ASSERT_EQ(boundary_forms.size(), 1u);
        systems::SystemStateView view;
        view.time = time;
        view.dt = dt;
        view.u = e.state;
        const auto boundary_value = systems::evaluateFunctionalForms(
            e.system(), std::vector<forms::FormExpr>{boundary_forms[0].form}, view,
            systems::activeCollectiveCommunicator(e.system()));
        EXPECT_EQ(bitsOf(std::get<Real>(record.boundaries.front().values[0])), bitsOf(boundary_value[0].value));

        const auto without_state = evaluateFunctionalGroups(e.system(), {}, time, dt);
        ASSERT_EQ(without_state.size(), 1u);
        EXPECT_FALSE(presentAt(without_state.front(), "rate"));
        EXPECT_FALSE(presentAt(without_state.front(), "count"));
        EXPECT_EQ(bitsOf(std::get<Real>(without_state.front().values[channelAt("volume")])), bitsOf(direct[0].value));
    });
}

/// The record of @p e at step 1 over [1, 1.25] (revisions 7 and 8) with the given level, law, previous state and
/// stage records.
std::vector<FunctionalGroupRecord> recordedAt(EvaluatedSystem& e,
                                              const systems::OperatorStageMeasurementMetadata* level,
                                              const timestepping::DiscreteEnergyLaw* law, bool with_previous,
                                              std::span<const FunctionalGroupRecord> stage_records = {})
{
    std::vector<FunctionalGroupRecord> records;
    (void)FE::test::capturedOutput([&] {
        records = recordAcceptedFunctionalGroups(
            e.system(),
            FunctionalGroupEndpoint{.stamp = {.step = 1u, .time = 1.25, .dt = 0.25},
                                    .pre_maintenance_state_revision = 7u,
                                    .state_revision = 8u,
                                    .level = level,
                                    .law = law},
            stage_records, e.state, with_previous ? std::span<const Real>(e.previous) : std::span<const Real>{},
            systems::DeclarationCoverageTexts{.count = "count", .content = "content", .coefficients = "coefficients",
                                              .selected_count = "selected"});
    });
    return records;
}

// The endpoint-difference group's gate, through the orchestrator: with an attempt level, the attempt's law must be
// sampled where that level states (timestepping::energyLawMatchesTimeLevel: the law of the level's step, at its stage
// and rate fractions); without a level, the previous state alone decides.  A law sampled off the end state reads the
// step means of its samples' blocks, so its level without those blocks is refused.
TEST(AcceptedInterfaceRecords, TheEndpointDifferenceGateFollowsTheAttemptsEnergyLaw)
{
    const auto law = timestepping::energyLawForStep(ts_test::schemeOptions(timestepping::SchemeKind::BackwardEuler),
                                                    1, 0.25, 0.25);
    const ts_test::IssuedAttempt attempt{.step = 1u, .attempt = 0u, .start = 1.0, .end = 1.25, .dt = 0.25};
    const auto endpoint_level = ts_test::issuedEndpointLevel(timestepping::SchemeKind::BackwardEuler, attempt);
    const auto parameter_level = ts_test::issuedParameterLevel(0.5, attempt);
    const auto interior_law = timestepping::energyLawForStep(
        ts_test::schemeOptions(timestepping::SchemeKind::GeneralizedAlpha, 0.5), 1, 0.25, 0.25);
    ASSERT_TRUE(timestepping::energyLawMatchesTimeLevel(interior_law, parameter_level));
    const timestepping::AttemptTimeLevel unresolved{};
    auto off = law;
    off.step = std::nextafter(off.step, 1.0);
    struct Case {
        const char* name;
        const systems::OperatorStageMeasurementMetadata* level;
        const timestepping::DiscreteEnergyLaw* law;
        bool with_previous;
        bool present;
        bool refused = false;
    };
    const std::vector<Case> cases{
        {"the law at its endpoint level", &endpoint_level, &law, true, true},
        {"a level without a law", &endpoint_level, nullptr, true, false},
        {"the law at a parameter level", &parameter_level, &law, true, false},
        {"the parameter law at its level without its samples' blocks", &parameter_level, &interior_law, true, false,
         true},
        {"the law at the default level", &unresolved.level, &law, true, false},
        {"the law one ulp off the step", &endpoint_level, &off, true, false},
        {"no level with a previous state", nullptr, nullptr, true, true},
        {"no level without a previous state", nullptr, nullptr, false, false},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.name);
        forEvaluatedSystems([&](EvaluatedSystem& e) {
            if (c.refused) {
                EXPECT_THROW((void)recordedAt(e, c.level, c.law, c.with_previous), std::logic_error);
                return;
            }
            const auto records = recordedAt(e, c.level, c.law, c.with_previous);
            ASSERT_EQ(records.size(), 1u);
            EXPECT_EQ(presentAt(records.front(), "previous_revision"), c.present);
            EXPECT_EQ(presentAt(records.front(), "energy_after"), c.present && c.law != nullptr);
            EXPECT_EQ(presentAt(records.front(), "change"), c.present);
            if (c.present) {
                const auto before = declaredValues(e, e.previous, 1.0, 0.25, {"kinetic"});
                const auto after = declaredValues(e, e.state, 1.25, 0.25, {"kinetic"});
                const auto& values = records.front().values;
                EXPECT_EQ(bitsOf(std::get<Real>(values[channelAt("before")])), bitsOf(before[0].value));
                EXPECT_EQ(bitsOf(std::get<Real>(values[channelAt("after")])), bitsOf(after[0].value));
                EXPECT_EQ(bitsOf(std::get<Real>(values[channelAt("change")])),
                          bitsOf(after[0].value - before[0].value));
                EXPECT_EQ(std::get<std::uint64_t>(values[channelAt("difference_count")]),
                          std::get<std::uint64_t>(values[channelAt("count")]));
            }
        });
    }
}

// The terms of the attempt's law on the declared quadratic quantity: at a level whose state is the attempt's
// end state they are the identity evaluator's terms on the record's snapshot with q = 2K over the previous and the
// endpoint state (the newest state's value is the record's own), with the record's point count; off the end state
// (a captured stage) the per-point loop evaluates them on the stage's geometry over the levels it is given, into the
// law-sample block of the level's own stage, and the record reads them from it, with their masses.  On a
// quadrilateral and on a triangle.
TEST(AcceptedInterfaceRecords, TheQuadraticTermsAreTheLawsAtItsOwnStage)
{
    const ts_test::IssuedAttempt attempt{.step = 1u, .attempt = 0u, .start = 1.0, .end = 1.25, .dt = 0.25};
    const auto endpoint_level = ts_test::issuedEndpointLevel(timestepping::SchemeKind::BackwardEuler, attempt);
    const auto endpoint_law =
        timestepping::energyLawForStep(ts_test::schemeOptions(timestepping::SchemeKind::BackwardEuler), 1, 0.25, 0.25);
    const auto stage_level = ts_test::issuedParameterLevel(0.5, attempt);
    const auto stage_law = timestepping::energyLawForStep(
        ts_test::schemeOptions(timestepping::SchemeKind::GeneralizedAlpha, 0.5), 1, 0.25, 0.25);
    ASSERT_TRUE(timestepping::energyLawMatchesTimeLevel(stage_law, stage_level));
    const auto real_at = [](const std::vector<RecordValue>& row, std::string_view name) {
        return bitsOf(std::get<Real>(row.at(channelAt(name))));
    };
    forEvaluatedSystems([&](EvaluatedSystem& e) {
        const auto q = [&](std::span<const Real> x) {
            return Real{2.0} * declaredValues(e, x, 1.25, 0.25, {"kinetic"})[0].value;
        };
        // At the end state.
        analysis::EnergyStateSequence two;
        two.states = {e.previous, e.state};
        const auto expected = analysis::evaluateEnergyIdentity(endpoint_law, two, 0, q);
        const auto at_end = recordedAt(e, &endpoint_level, &endpoint_law, true);
        ASSERT_EQ(at_end.size(), 1u);
        const auto& values = at_end.front().values;
        EXPECT_EQ(real_at(values, "energy_after"), bitsOf(expected.energy_after));
        EXPECT_EQ(real_at(values, "energy_before"), bitsOf(expected.energy_before));
        EXPECT_EQ(real_at(values, "remainder"), bitsOf(expected.algorithmic_remainder));
        EXPECT_EQ(real_at(values, "sum_square"), bitsOf(expected.pairing_sum_square));
        EXPECT_EQ(real_at(values, "difference_square"), bitsOf(expected.pairing_difference_square));
        EXPECT_EQ(real_at(values, "before"), bitsOf(declaredValues(e, e.previous, 1.0, 0.25, {"kinetic"})[0].value));
        EXPECT_EQ(real_at(values, "after_on_sample"), real_at(values, "after"));
        EXPECT_EQ(std::get<std::uint64_t>(values.at(channelAt("sample_count"))),
                  std::get<std::uint64_t>(values.at(channelAt("difference_count"))));
    });
    // Off the end state (each system records step 1 once): the levels of the attempt with rates, and the block of
    // the own stage.
    forEvaluatedSystems([&](EvaluatedSystem& e) {
        const auto q = [&](std::span<const Real> x) {
            return Real{2.0} * declaredValues(e, x, 1.25, 0.25, {"kinetic"})[0].value;
        };
        analysis::EnergyStateSequence levels;
        levels.states = {e.previous, e.state};
        std::vector<Real> start_rate(e.state.size());
        std::vector<Real> end_rate(e.state.size());
        for (std::size_t i = 0; i < e.state.size(); ++i) {
            start_rate[i] = Real{0.125} * e.previous[i];
            end_rate[i] = Real{4.0} * (e.state[i] - e.previous[i]);
        }
        levels.rates = {start_rate, end_rate};
        std::vector<Real> stage_state(e.state.size());
        for (std::size_t i = 0; i < stage_state.size(); ++i) {
            stage_state[i] = Real{0.5} * e.state[i] + Real{0.5} * e.previous[i];
        }
        const InterfaceStageLawLevels law_levels{.law = &stage_law, .levels = levels};
        const auto declarations = functionalGroupHistory(std::as_const(e.system())).declarations();
        const std::vector<timestepping::AttemptStageState> points{{.level = stage_level, .state = stage_state}};
        const InterfaceStageLawSampling sampling{.off_end = true, .exact_capture = true};
        const auto blocks = evaluateAcceptedInterfaceStages(e.system(), declarations, points, nullptr, 0.25, 3u, 7u,
                                                            sampling, &law_levels);
        ASSERT_EQ(blocks[0].law_samples.size(), 1u);
        const auto& block = blocks[0].law_samples[0];
        const auto stage_expected = analysis::evaluateEnergyIdentity(stage_law, levels, 0, q);
        EXPECT_EQ(real_at(block.values, "energy_after"), bitsOf(stage_expected.energy_after));
        EXPECT_EQ(real_at(block.values, "energy_before"), bitsOf(stage_expected.energy_before));
        EXPECT_EQ(real_at(block.values, "remainder"), bitsOf(stage_expected.algorithmic_remainder));
        EXPECT_EQ(real_at(block.values, "sum_square"), bitsOf(stage_expected.pairing_sum_square));
        EXPECT_EQ(real_at(block.values, "difference_square"), bitsOf(stage_expected.pairing_difference_square));
        EXPECT_EQ(real_at(block.values, "after_on_sample"),
                  bitsOf(declaredValues(e, e.state, stage_level.state_time, 0.25, {"kinetic"})[0].value));
        EXPECT_TRUE(std::holds_alternative<std::uint64_t>(block.values.at(channelAt("sample_count"))));
        // Without the levels no term of the law is evaluated.
        const auto bare = evaluateAcceptedInterfaceStages(e.system(), declarations, points, nullptr, 0.25, 3u, 7u,
                                                          sampling);
        EXPECT_TRUE(std::holds_alternative<std::monostate>(bare[0].law_samples[0].values.at(channelAt("energy_after"))));

        // The record reads the block of the own stage.
        auto stage_records = stageOnlyRecords(declarations, blocks, sampling,
                                              functionalGroupHistory(std::as_const(e.system())).evaluation());
        for (auto& block_of : stage_records[0].law_samples) {
            block_of.endpoint_state_revision = 7u;
        }
        const auto off_end = recordedAt(e, &stage_level, &stage_law, true, stage_records);
        ASSERT_EQ(off_end.size(), 1u);
        for (const char* name : {"energy_after", "energy_before", "remainder", "sum_square", "difference_square",
                                 "after_on_sample", "before"}) {
            EXPECT_EQ(real_at(off_end.front().values, name), real_at(block.values, name)) << name;
        }
        EXPECT_EQ(off_end.front().values.at(channelAt("sample_count")), block.values.at(channelAt("sample_count")));
        EXPECT_EQ(real_at(off_end.front().values, "rate"), real_at(block.values, "rate"));
    });
    // A declaration whose records hold the group and whose catalogue flags no step mean: off the end state it needs
    // the law-sample block of the own stage for the law's terms alone, the per-point loop evaluates that block (no
    // step-mean channel in it), and the record reads the terms from it.  Without the group's switch it needs none.
    forEvaluatedSystems(
        [&](EvaluatedSystem& e) {
            const auto q = [&](std::span<const Real> x) {
                return Real{2.0} * declaredValues(e, x, 1.25, 0.25, {"kinetic"})[0].value;
            };
            const auto declarations = functionalGroupHistory(std::as_const(e.system())).declarations();
            const auto* owner = functionalGroupHistory(std::as_const(e.system())).evaluation();
            ASSERT_NE(owner, nullptr);
            const auto& catalogue = *declarations.front().catalogue;
            ASSERT_TRUE(std::none_of(catalogue.channels.begin(), catalogue.channels.end(),
                                     [](const ChannelDeclaration& channel) { return channel.step_mean; }));
            const InterfaceStageLawSampling sampling{.off_end = true, .exact_capture = true};
            EXPECT_TRUE(interfaceStageCaptureNeed(declarations, sampling, owner).law_samples);
            EXPECT_TRUE(interfaceStageCaptureNeed(declarations, sampling, owner).captures());
            EXPECT_FALSE(interfaceStageCaptureNeed(declarations, {}, owner).law_samples);
            auto without_group = declarations.front();
            without_group.switches = 0u;
            EXPECT_FALSE(interfaceStageCaptureNeed(without_group, sampling, owner).law_samples);
            analysis::EnergyStateSequence levels;
            levels.states = {e.previous, e.state};
            std::vector<Real> start_rate(e.state.size());
            std::vector<Real> end_rate(e.state.size());
            std::vector<Real> stage_state(e.state.size());
            for (std::size_t i = 0; i < e.state.size(); ++i) {
                start_rate[i] = Real{0.125} * e.previous[i];
                end_rate[i] = Real{4.0} * (e.state[i] - e.previous[i]);
                stage_state[i] = Real{0.5} * e.state[i] + Real{0.5} * e.previous[i];
            }
            levels.rates = {start_rate, end_rate};
            const InterfaceStageLawLevels law_levels{.law = &stage_law, .levels = levels};
            const std::vector<timestepping::AttemptStageState> points{{.level = stage_level, .state = stage_state}};
            const auto blocks = evaluateAcceptedInterfaceStages(e.system(), declarations, points, nullptr, 0.25, 3u,
                                                                7u, sampling, &law_levels);
            ASSERT_EQ(blocks[0].law_samples.size(), 1u);
            const auto& block = blocks[0].law_samples[0];
            const auto stage_expected = analysis::evaluateEnergyIdentity(stage_law, levels, 0, q);
            EXPECT_EQ(real_at(block.values, "energy_after"), bitsOf(stage_expected.energy_after));
            EXPECT_EQ(real_at(block.values, "remainder"), bitsOf(stage_expected.algorithmic_remainder));
            EXPECT_TRUE(std::holds_alternative<std::monostate>(block.values.at(channelAt("rate"))));
            auto stage_records = stageOnlyRecords(declarations, blocks, sampling, owner);
            for (auto& block_of : stage_records[0].law_samples) {
                block_of.endpoint_state_revision = 7u;
            }
            const auto off_end = recordedAt(e, &stage_level, &stage_law, true, stage_records);
            ASSERT_EQ(off_end.size(), 1u);
            for (const char* name : {"energy_after", "energy_before", "remainder", "sum_square", "difference_square",
                                     "after_on_sample", "before"}) {
                EXPECT_EQ(real_at(off_end.front().values, name), real_at(block.values, name)) << name;
            }
        },
        /*step_means=*/false);
}

// The rates keep their bits under the attempt's law: a record under an endpoint-difference law at its endpoint level
// and one with no level hold equal rows, bit for bit: the table row, the boundary rows and a stage block whose level
// observes the attempt's end, its two rates (one of them -0.0) as supplied; so do the evaluation entry's records under
// that law of the step, under the law one ulp off the step, under two laws without the endpoint-difference form (a
// two-sample starting law and a law sampled inside the step) and under no law.
TEST(AcceptedInterfaceRecords, RatesKeepTheirBitsUnderTheAttemptsEnergyLaw)
{
    const auto options = [](timestepping::SchemeKind scheme) { return ts_test::schemeOptions(scheme, 0.5); };
    const auto law = timestepping::energyLawForStep(options(timestepping::SchemeKind::BackwardEuler), 1, 0.25, 0.25);
    const ts_test::IssuedAttempt attempt{.step = 1u, .attempt = 0u, .start = 1.0, .end = 1.25, .dt = 0.25};
    const auto level = ts_test::issuedEndpointLevel(timestepping::SchemeKind::BackwardEuler, attempt);
    // The channels outside the endpoint-difference group, which under a law holds the law's terms on the declared
    // quadratic quantity.
    const auto words = [](const FunctionalGroupRecord& record) {
        std::vector<RecordValue> outside;
        for (const char* name : {"volume", "area", "total", "rate", "count"}) {
            outside.push_back(record.values.at(channelAt(name)));
        }
        auto all = realBits(outside);
        for (const auto& row : record.boundaries) {
            const auto row_words = realBits(row.values);
            all.insert(all.end(), row_words.begin(), row_words.end());
        }
        return all;
    };
    const auto stage_words = [](const AcceptedInterfaceStage& stage) {
        auto all = realBits(stage.values);
        for (const auto& row : stage.boundaries) {
            const auto row_words = realBits(row.values);
            all.insert(all.end(), row_words.begin(), row_words.end());
        }
        return all;
    };
    std::vector<std::vector<std::uint64_t>> recorded;
    std::vector<std::vector<std::uint64_t>> staged;
    std::vector<std::uint64_t> supplied;
    for (const bool with_law : {true, false}) {
        auto e = evaluatedSystem(ElementType::Quad4, quad_cut::quadSystem, /*staged=*/true);
        FunctionalGroupRecord stage_record;
        AcceptedInterfaceStage stage;
        stage.stage_level = level;
        stage.previous_state_revision = 11u;
        stage.endpoint_state_revision = 7u;
        stage.stage_state_revision = 13u;
        stage.geometry_revision = functionalGroupLayouts(e.system()).at(0).geometry_revision;
        stage.values = {real(0.5), real(0.1)};
        stage.boundaries = {GroupBoundaryRow{
            .marker = e.s.boundary_marker,
            .values = {real(0.5), point(0.25, 0.0, 0.0), point(1.0, 0.0, 0.0), real(0.3), real(-0.0)}}};
        stage_record.stages = {stage};
        supplied = stage_words(stage);
        const auto records = recordedAt(e, with_law ? &level : nullptr, with_law ? &law : nullptr, true,
                                        std::span<const FunctionalGroupRecord>(&stage_record, 1u));
        ASSERT_EQ(records.size(), 1u);
        EXPECT_TRUE(presentAt(records.front(), "rate"));
        EXPECT_TRUE(presentAt(records.front(), "previous_revision"));
        recorded.push_back(words(records.front()));
        ASSERT_EQ(records.front().stages.size(), 1u);
        EXPECT_TRUE(timestepping::timeLevelObservesAttemptEnd(records.front().stages.front().stage_level));
        staged.push_back(stage_words(records.front().stages.front()));
    }
    EXPECT_EQ(recorded[0], recorded[1]);
    EXPECT_EQ(staged[0], staged[1]);
    EXPECT_EQ(staged[0], supplied);

    auto e = evaluatedSystem(ElementType::Triangle3, quad_cut::triangleSystem);
    auto off = law;
    off.step = std::nextafter(off.step, 1.0);
    const auto starter = timestepping::energyLawForStep(options(timestepping::SchemeKind::BDF2), 0, 0.25, 0.25);
    const auto alpha = timestepping::energyLawForStep(options(timestepping::SchemeKind::GeneralizedAlpha), 1, 0.25, 0.25);
    const auto reference = words(evaluateFunctionalGroups(e.system(), e.state, 1.25, 0.25).front());
    const std::array<const timestepping::DiscreteEnergyLaw*, 4> candidates{&law, &off, &starter, &alpha};
    for (const auto* candidate : candidates) {
        const auto records = evaluateFunctionalGroups(e.system(), e.state, 1.25, 0.25, candidate);
        ASSERT_EQ(records.size(), 1u);
        EXPECT_EQ(words(records.front()), reference) << candidate->name;
    }
}

// The law-sample blocks of the per-point loop: at a point whose state is not the attempt's end state (a captured
// stage), each declaration whose step means read law samples gets one block, evaluated on the geometry installed for
// the point and at the point's level: its step-mean channels as the record evaluates them at its own state, every
// other channel absent, the masses of those quantities and the provenance of a stage block.  A point at the end
// state, a run without law sampling and a declaration without step means get none, and a point without any block
// installs nothing.  A record evaluated at a maintenance edit of the end state reads that block at the law's term
// off the end state, from the pending stage record.  On a quadrilateral and on a triangle.
TEST(AcceptedInterfaceRecords, ALawSampleOffTheEndStateIsEvaluatedAtItsOwnBlock)
{
    const ts_test::IssuedAttempt attempt{.step = 1u, .attempt = 0u, .start = 1.0, .end = 1.25, .dt = 0.25};
    const auto stage_level = ts_test::issuedParameterLevel(0.5, attempt);
    const auto law =
        timestepping::energyLawForStep(ts_test::schemeOptions(timestepping::SchemeKind::GeneralizedAlpha, 0.5), 1,
                                       0.25, 0.25);
    ASSERT_TRUE(timestepping::energyLawMatchesTimeLevel(law, stage_level));
    const auto end_level = ts_test::issuedEndpointLevel(timestepping::SchemeKind::BackwardEuler, attempt);
    const InterfaceStageLawSampling sampling{.off_end = true, .exact_capture = true};
    forEvaluatedSystems([&](EvaluatedSystem& e) {
        const auto declarations = functionalGroupHistory(std::as_const(e.system())).declarations();
        const auto* owner = functionalGroupHistory(std::as_const(e.system())).evaluation();
        ASSERT_TRUE(interfaceStageCaptureNeed(declarations, sampling, owner).law_samples);
        std::vector<Real> stage_state(e.state.size());
        for (std::size_t i = 0; i < stage_state.size(); ++i) {
            stage_state[i] = Real{0.5} * e.state[i] + Real{0.5} * e.previous[i];
        }
        const std::vector<timestepping::AttemptStageState> points{{.level = stage_level, .state = stage_state}};
        CountingTransaction transaction;
        const auto blocks =
            evaluateAcceptedInterfaceStages(e.system(), declarations, points, &transaction, 0.25, 3u, 5u, sampling);
        EXPECT_EQ(transaction.refreshes, 1);
        ASSERT_EQ(blocks.size(), 1u);
        EXPECT_TRUE(blocks[0].stages.empty());
        ASSERT_EQ(blocks[0].law_samples.size(), 1u);
        const auto& block = blocks[0].law_samples[0];
        const auto direct = declaredValues(e, stage_state, stage_level.state_time, 0.25, {"rate"});
        EXPECT_EQ(bitsOf(std::get<Real>(block.values.at(channelAt("rate")))), bitsOf(direct[0].value));
        for (const char* absent : {"volume", "area", "total", "count", "after"}) {
            EXPECT_TRUE(std::holds_alternative<std::monostate>(block.values.at(channelAt(absent)))) << absent;
        }
        ASSERT_EQ(block.boundaries.size(), 1u);
        EXPECT_EQ(block.boundaries[0].marker, e.s.boundary_marker);
        EXPECT_TRUE(std::holds_alternative<std::monostate>(block.boundaries[0].values.at(0)));
        ASSERT_EQ(block.declared_functional_masses.size(), 1u);
        EXPECT_EQ(block.declared_functional_masses[0].quantity, "rate");
        EXPECT_EQ(bitsOf(block.declared_functional_masses[0].absolute_mass), bitsOf(direct[0].absolute_mass));
        EXPECT_EQ(block.stage_level, stage_level);
        EXPECT_FALSE(block.sample_index.has_value());
        EXPECT_EQ(block.previous_state_revision, 3u);
        EXPECT_EQ(block.endpoint_state_revision, 5u);
        EXPECT_EQ(block.stage_state_revision,
                  systems::acceptedStageRevision(3u, 5u, e.s.revision(), stage_level, stage_state));
        EXPECT_EQ(block.geometry_revision.snapshot_revision_key, e.s.revision());

        // The end state, no law sampling: no block and no install.
        transaction.refreshes = 0;
        const std::vector<timestepping::AttemptStageState> end_point{{.level = end_level, .state = e.state}};
        const auto at_end =
            evaluateAcceptedInterfaceStages(e.system(), declarations, end_point, &transaction, 0.25, 3u, 5u, sampling);
        EXPECT_TRUE(at_end[0].law_samples.empty());
        const auto unsampled =
            evaluateAcceptedInterfaceStages(e.system(), declarations, points, &transaction, 0.25, 3u, 5u, {});
        EXPECT_TRUE(unsampled[0].law_samples.empty());
        EXPECT_EQ(transaction.refreshes, 0);

        // A maintenance-state record reads the block at the law's term off the end state.
        const systems::CollectiveCommunicator serial{};
        auto history = functionalGroupHistory(e.system());
        history.stagePendingStages(stageOnlyRecords(declarations, blocks, sampling, owner),
                                   PendingStageEvidence{.stage_states = points, .endpoint_state_revision = 5u}, serial);
        const auto own = evaluateFunctionalGroups(e.system(), e.state, 1.25, 0.25);
        const auto maintained = evaluateFunctionalGroups(e.system(), e.state, 1.25, 0.25, &law, &stage_level);
        ASSERT_EQ(maintained.size(), 1u);
        EXPECT_EQ(bitsOf(std::get<Real>(maintained[0].values.at(channelAt("rate")))), bitsOf(direct[0].value));
        EXPECT_NE(bitsOf(std::get<Real>(own[0].values.at(channelAt("rate")))), bitsOf(direct[0].value));
        EXPECT_EQ(maintained[0].values.at(channelAt("volume")), own[0].values.at(channelAt("volume")));
        // Without the level, or under the law of another step, the record keeps its own values.
        auto off = law;
        off.step = std::nextafter(off.step, 1.0);
        for (const auto& kept : {evaluateFunctionalGroups(e.system(), e.state, 1.25, 0.25, &law),
                                 evaluateFunctionalGroups(e.system(), e.state, 1.25, 0.25, &off, &stage_level)}) {
            EXPECT_EQ(bitsOf(std::get<Real>(kept[0].values.at(channelAt("rate")))),
                      bitsOf(std::get<Real>(own[0].values.at(channelAt("rate")))));
        }
        history.discardPendingStages();
    });
}

// The start sample of a level that lists evaluation samples, through the per-point harness (the starting step of an
// integrator whose source lists two samples, before it hands attempts to candidate stages): under the sampling of that
// integrator's row and source, a declaration whose catalogue flags a step mean and that has no boundary evaluated at
// a stage needs law-sample blocks but no capture, at the starting step only.  The level's points
// (timestepping::attemptStageStatesAtLevel, no capture: the level has no integrator parameters) are its start sample,
// whose state is the start state, then its own stage at the end state.  The harness evaluates one law-sample block,
// at the start point, and installs that point's geometry only; the end point evaluates none.  The record of the
// end state, read with the starter's law at that level and the pending block, takes the step mean of the start
// sample's value and the record's own value, each with the weight of its sample.  Under the default source, which
// lists no samples, nothing is evaluated and nothing installed.  On a quadrilateral and on a triangle.
TEST(AcceptedInterfaceRecords, TheStartSampleOfALevelWithSamplesIsEvaluatedAtItsOwnBlock)
{
    using timestepping::SchemeKind;
    const auto row = ts_test::issuedRow(SchemeKind::BDF2);
    const auto& source = row.integration_source;
    const ts_test::IssuedAttempt attempt{.step = 1u, .attempt = 0u, .start = 1.0, .end = 1.25, .dt = 0.25};
    auto level = ts_test::issuedEndpointLevel(SchemeKind::BDF2, attempt);
    level.evaluation_samples = source.samples(level, 0);
    ASSERT_EQ(level.evaluation_samples.size(), 2u);
    const auto law = timestepping::energyLawForStep(ts_test::schemeOptions(SchemeKind::BDF2), 0, 0.25, 0.25);
    ASSERT_TRUE(timestepping::energyLawMatchesTimeLevel(law, level));
    const auto sampling = interfaceStageLawSampling(row.capabilities, source, /*energy_laws_evaluated=*/true);
    EXPECT_TRUE(sampling.off_end);
    EXPECT_FALSE(sampling.exact_capture);
    const timestepping::AttemptStageContext context{};
    forEvaluatedSystems([&](EvaluatedSystem& e) {
        const auto declarations = functionalGroupHistory(std::as_const(e.system())).declarations();
        const auto* owner = functionalGroupHistory(std::as_const(e.system())).evaluation();
        ASSERT_EQ(declarations.size(), 1u);
        EXPECT_FALSE(hasStageBoundary(declarations[0]));
        const auto need = interfaceStageCaptureNeed(declarations, sampling, owner);
        EXPECT_TRUE(need.law_samples);
        EXPECT_TRUE(need.evaluates());
        EXPECT_FALSE(need.captures());
        EXPECT_TRUE(interfaceStageEvaluatedAtStep(need, row.capabilities, source, 0));
        EXPECT_FALSE(interfaceStageEvaluatedAtStep(need, row.capabilities, source, 1));

        const auto points = timestepping::attemptStageStatesAtLevel(level, std::nullopt, e.previous, e.state, context);
        ASSERT_EQ(points.size(), 2u);
        EXPECT_EQ(points[0].sample_index, std::optional<std::uint32_t>{0u});
        EXPECT_EQ(points[0].level, systems::operatorStageSampleLevel(level, 0u));
        EXPECT_EQ(ts_test::bits(points[0].state), ts_test::bits(e.previous));
        EXPECT_FALSE(timestepping::timeLevelStateIsAttemptEnd(points[0].level));
        EXPECT_EQ(points[1].level, level);
        EXPECT_EQ(ts_test::bits(points[1].state), ts_test::bits(e.state));
        EXPECT_TRUE(timestepping::timeLevelStateIsAttemptEnd(points[1].level));

        CountingTransaction transaction;
        const auto blocks =
            evaluateAcceptedInterfaceStages(e.system(), declarations, points, &transaction, 0.25, 3u, 5u, sampling);
        EXPECT_EQ(transaction.refreshes, 1);
        ASSERT_EQ(transaction.candidates.size(), 1u);
        EXPECT_EQ(ts_test::bits(transaction.candidates[0]), ts_test::bits(e.previous));
        ASSERT_EQ(blocks.size(), 1u);
        EXPECT_TRUE(blocks[0].stages.empty());
        ASSERT_EQ(blocks[0].law_samples.size(), 1u);
        const auto& block = blocks[0].law_samples[0];
        EXPECT_EQ(block.stage_level, points[0].level);
        EXPECT_EQ(block.sample_index, std::optional<std::uint32_t>{0u});
        const auto start_value = declaredValues(e, e.previous, points[0].level.state_time, 0.25, {"rate"});
        EXPECT_EQ(bitsOf(std::get<Real>(block.values.at(channelAt("rate")))), bitsOf(start_value[0].value));
        for (const char* absent : {"volume", "area", "total", "count", "after"}) {
            EXPECT_TRUE(std::holds_alternative<std::monostate>(block.values.at(channelAt(absent)))) << absent;
        }

        // The record of the end state reads the start sample at its block and its own value at the end sample.
        const systems::CollectiveCommunicator serial{};
        auto history = functionalGroupHistory(e.system());
        history.stagePendingStages(stageOnlyRecords(declarations, blocks, sampling, owner),
                                   PendingStageEvidence{.stage_states = points, .endpoint_state_revision = 5u}, serial);
        const auto own = evaluateFunctionalGroups(e.system(), e.state, 1.25, 0.25);
        const auto mean = evaluateFunctionalGroups(e.system(), e.state, 1.25, 0.25, &law, &level);
        ASSERT_EQ(mean.size(), 1u);
        const Real own_rate = std::get<Real>(own[0].values.at(channelAt("rate")));
        const Real start_rate = start_value[0].value;
        ASSERT_NE(bitsOf(own_rate), bitsOf(start_rate));
        const Real expected = analysis::lawSampleSum(
            law, 1.0, analysis::LawSampleWeighting::StepMean,
            [&](const timestepping::EnergyPairingTerm& term, double) {
                return term.time_fraction == 0.0 ? start_rate : own_rate;
            });
        EXPECT_EQ(bitsOf(std::get<Real>(mean[0].values.at(channelAt("rate")))), bitsOf(expected));
        EXPECT_DOUBLE_EQ(std::get<Real>(mean[0].values.at(channelAt("rate"))), 0.5 * start_rate + 0.5 * own_rate);
        EXPECT_EQ(mean[0].values.at(channelAt("volume")), own[0].values.at(channelAt("volume")));
        history.discardPendingStages();

        // The default source lists no samples: no law sampling, no block, nothing installed.
        const timestepping::StepIntegrationSource unsampled_source{};
        const auto unsampled = interfaceStageLawSampling(row.capabilities, unsampled_source, true);
        EXPECT_FALSE(unsampled.off_end);
        EXPECT_FALSE(interfaceStageCaptureNeed(declarations, unsampled, owner).evaluates());
        auto bare = level;
        bare.evaluation_samples = unsampled_source.samples(bare, 0);
        ASSERT_TRUE(bare.evaluation_samples.empty());
        const auto bare_points = timestepping::attemptStageStatesAtLevel(bare, std::nullopt, e.previous, e.state,
                                                                         context);
        ASSERT_EQ(bare_points.size(), 1u);
        transaction.refreshes = 0;
        const auto none = evaluateAcceptedInterfaceStages(e.system(), declarations, bare_points, &transaction, 0.25,
                                                          3u, 5u, unsampled);
        EXPECT_TRUE(none[0].stages.empty());
        EXPECT_TRUE(none[0].law_samples.empty());
        EXPECT_EQ(transaction.refreshes, 0);
    });
}

// The absolute masses: one line of the interface's quantities, the endpoint-difference group's two masses after
// them, and one child line per boundary with that boundary's quantities.
TEST(AcceptedInterfaceRecords, TheAbsoluteMassesPrintByQuantityAndBoundary)
{
    auto e = evaluatedSystem(ElementType::Quad4, quad_cut::quadSystem);
    const auto lines = FE::test::capturedLogLines(FE::test::capturedOutput([&] {
        (void)recordAcceptedFunctionalGroups(
            e.system(),
            FunctionalGroupEndpoint{.stamp = {.step = 1u, .time = 1.25, .dt = 0.25},
                                    .pre_maintenance_state_revision = 7u,
                                    .state_revision = 8u},
            {}, e.state, e.previous,
            systems::DeclarationCoverageTexts{.count = "count", .content = "content", .coefficients = "coefficients",
                                              .selected_count = "selected"});
    }));
    std::vector<std::string> mass_lines;
    for (const auto& line : lines) {
        if (line.find("TestOwner: masses") != std::string::npos) {
            mass_lines.push_back(line);
        }
    }
    ASSERT_EQ(mass_lines.size(), 2u);
    const std::string head = "[INFO] TestOwner: masses accepted_step=1 interface_marker=107 volume=";
    EXPECT_EQ(mass_lines[0].rfind(head, 0), 0u) << mass_lines[0];
    for (const char* key : {" area=", " rate=", " kinetic=", " kinetic_before=", " kinetic_loss="}) {
        EXPECT_NE(mass_lines[0].find(key), std::string::npos) << key;
    }
    EXPECT_EQ(mass_lines[1].rfind("[INFO] TestOwner: masses diagnostic=test_mass_row accepted_step=1 boundary=13 "
                                  "measure=",
                                  0),
              0u)
        << mass_lines[1];
}

// The values a maintenance ledger reads: per record its interface, snapshot and cut-topology revisions and the
// schema's interface channels read from the record's named values.
TEST(AcceptedInterfaceRecords, TheMaintenanceValuesReadTheRecordsThroughTheSchema)
{
    auto e = evaluatedSystem(ElementType::Quad4, quad_cut::quadSystem);
    MaintenanceLedgerSchema schema;
    schema.record_source = RecordCatalogue{.subject = "test source",
                                           .channels = {{.name = "volume"},
                                                        {.name = "doubled",
                                                         .identity = {.rule = Rule::LinearCombination,
                                                                      .terms = {ChannelTerm{.scale = 2.0,
                                                                                            .factors = {valueOf(
                                                                                                "volume")}}}}}}};
    schema.interface_channels =
        RecordCatalogue{.subject = "test interface",
                        .channels = {{.name = "doubled_volume",
                                      .readout = systems::ChannelReadout{.record = "test source",
                                                                         .channel = "doubled"}}}};
    const auto records = evaluateFunctionalGroups(e.system(), e.state, 1.25, 0.25);
    const auto values = interfaceChannelValuesOf(e.system(), records, schema);
    ASSERT_EQ(values.size(), 1u);
    EXPECT_EQ(values[0].interface_marker, 107);
    EXPECT_EQ(values[0].snapshot_revision, e.s.revision());
    EXPECT_EQ(values[0].cut_topology_revision,
              snapshotOwnedRuleTopologyRevision(*e.s.snapshot, systems::activeCollectiveCommunicator(e.system())));
    ASSERT_EQ(values[0].values.size(), 1u);
    ASSERT_TRUE(values[0].values[0].has_value());
    EXPECT_EQ(bitsOf(*values[0].values[0]),
              bitsOf(Real{2.0} * std::get<Real>(records[0].values[channelAt("volume")])));
    EXPECT_TRUE(interfaceChannelValuesOf(e.system(), {}, schema).empty());
}


// ---------------------------------------------------------------------------
// Two-sided groups: words and install, the evaluation on both sides and the
// trace, staging, the two bindings, commit and the printed record
// ---------------------------------------------------------------------------

constexpr std::uint32_t kAudit = static_cast<std::uint32_t>(TwoSidedStageSwitch::PhaseIntegralAudit);
constexpr std::uint32_t kEvidence = static_cast<std::uint32_t>(TwoSidedStageSwitch::SolveEvidence);

/// Coefficient positions of the test family's specs.
enum TwoSidedCoefficient : std::size_t { dim, minus_c, plus_c, gain, stabilization, step_switch, target, force, count };

std::vector<params::Spec> twoSidedSpecs()
{
    using params::ValueType;
    return {
        params::Spec{.key = "dimension", .type = ValueType::Int, .lower_bound = 2.0, .upper_bound = 3.0},
        params::Spec{.key = "minus_coefficient", .type = ValueType::Real, .lower_bound = 0.0,
                     .lower_bound_open = true, .require_finite = true},
        params::Spec{.key = "plus_coefficient", .type = ValueType::Real, .lower_bound = 0.0,
                     .lower_bound_open = true, .require_finite = true},
        params::Spec{.key = "gain", .type = ValueType::Real, .require_finite = true},
        params::Spec{.key = "stabilization", .type = ValueType::Real, .lower_bound = 0.0, .require_finite = true},
        params::Spec{.key = "step_switch", .type = ValueType::Bool},
        params::Spec{.key = "target", .type = ValueType::Real, .required = false,
                     .default_value = params::Value{0.0}, .require_finite = true},
        params::Spec{.key = "force", .type = ValueType::Vec3, .require_finite = true, .zero_beyond_dimension = true},
    };
}

/// The record catalogue: the table values, the sides' instance values, the
/// coefficient specs (the stabilisation strictly positive under kEvidence)
/// and two staging steps (the table, then each side).
std::shared_ptr<const RecordCatalogue> twoSidedRecordCatalogue()
{
    using Read = ChannelFactor::Read;
    RecordCatalogue catalogue{
        .subject = "test two-sided record",
        .channels = {{.name = "snapshot", .positive = true},
                     {.name = "time_word", .positive = true, .presence = ChannelPresence::Optional},
                     {.name = "trace_points", .positive = true},
                     {.name = "trace_measure", .positive = true},
                     {.name = "jump_sq", .nonnegative = true},
                     {.name = "normal_sq", .nonnegative = true},
                     {.name = "tangential_sq", .nonnegative = true},
                     {.name = "flux_minus"},
                     {.name = "flux_plus"},
                     {.name = "flux_jump"},
                     {.name = "law_work", .nonnegative = true},
                     {.name = "step_work", .presence = ChannelPresence::Optional},
                     {.name = "target", .presence = ChannelPresence::Optional},
                     {.name = "target_error", .nonnegative = true, .presence = ChannelPresence::Optional},
                     {.name = "{}.points", .positive = true},
                     {.name = "{}.measure", .positive = true},
                     {.name = "{}.coefficient", .positive = true},
                     {.name = "{}.weighted"},
                     {.name = "{}.integral", .components = 3},
                     {.name = "{}.mean", .components = 3},
                     {.name = "{}.max_norm", .nonnegative = true},
                     {.name = "{}.force_work"},
                     {.name = "{}.above"},
                     {.name = "{}.below"},
                     {.name = "{}.neither"}},
        .checks = {ChannelIdentity{.rule = Rule::LinearCombination,
                                   .operands = {"jump_sq"},
                                   .terms = {ChannelTerm{.factors = {valueOf("normal_sq")}},
                                             ChannelTerm{.factors = {valueOf("tangential_sq")}}},
                                   .tolerance = {.kind = Tolerance::Agree, .factor = 1024.0}},
                   ChannelIdentity{.rule = Rule::PresentIff, .operands = {"time_word", "declared.step_switch"}},
                   ChannelIdentity{.rule = Rule::LinearCombination,
                                   .operands = {"time_word"},
                                   .terms = {ChannelTerm{.factors = {valueOf("level.effective_time_step")}}},
                                   .tolerance = {.kind = Tolerance::Agree, .factor = 1024.0}},
                   ChannelIdentity{.rule = Rule::PresentIff, .operands = {"target_error", "target"}},
                   ChannelIdentity{.rule = Rule::LinearCombination,
                                   .operands = {"{}.weighted"},
                                   .terms = {ChannelTerm{.factors = {valueOf("declared.{}_coefficient"),
                                                                     valueOf("{}.measure")}}},
                                   .tolerance = {.kind = Tolerance::Agree, .factor = 1024.0},
                                   .failure = "a side's weighted measure is inconsistent"},
                   ChannelIdentity{.rule = Rule::LinearCombination,
                                   .operands = {"{}.force_work"},
                                   .terms = {ChannelTerm{.factors = {ChannelFactor{.name = "declared.force",
                                                                                   .read = Read::Dot,
                                                                                   .paired = "{}.integral"}}}},
                                   .tolerance = {.kind = Tolerance::Agree, .factor = 1024.0}}},
        .coefficient_specs = twoSidedSpecs(),
        .coefficient_conditions = {ConditionalSpec{.key = "stabilization",
                                                   .when = kEvidence,
                                                   .spec = params::Spec{.key = "stabilization",
                                                                        .type = params::ValueType::Real,
                                                                        .lower_bound = 0.0,
                                                                        .lower_bound_open = true,
                                                                        .require_finite = true}}},
        .check_steps = {CheckStep{.flags = {"snapshot", "time_word", "trace_points", "trace_measure", "jump_sq",
                                            "normal_sq", "tangential_sq", "flux_minus", "flux_plus", "flux_jump",
                                            "law_work", "step_work", "target", "target_error"},
                                  .rows = 4u,
                                  .failure = "the supplied table is invalid"},
                        CheckStep{.flags = {"{}.points", "{}.measure", "{}.coefficient", "{}.weighted", "{}.integral",
                                            "{}.mean", "{}.max_norm", "{}.force_work"},
                                  .rows = 2u,
                                  .instances = "sides",
                                  .failure = "a supplied side is invalid"}},
        .switch_names = {"audit", "evidence"},
    };
    return std::make_shared<const RecordCatalogue>(std::move(catalogue));
}

/// The evaluation catalogue: the channels read from the group's functionals
/// (twoSidedFunctionals; each side's three counts of a sign census), the
/// derived ones and three steps (finiteness alone; signs and presence; a
/// difference identity with its own text).
std::shared_ptr<const RecordCatalogue> twoSidedEvaluationCatalogue()
{
    using Read = ChannelFactor::Read;
    constexpr auto Sum = systems::FunctionalValueRead::Sum;
    constexpr auto Max = systems::FunctionalValueRead::Max;
    constexpr auto Count = systems::FunctionalValueRead::Count;
    constexpr auto CountAbove = systems::FunctionalValueRead::CountAbove;
    constexpr auto CountBelow = systems::FunctionalValueRead::CountBelow;
    constexpr auto CountNeither = systems::FunctionalValueRead::CountNeither;
    const auto derive = [](std::string name, std::vector<ChannelTerm> terms, std::vector<int> signs = {},
                           std::size_t components = 0u) {
        return ChannelDeclaration{.name = std::move(name),
                                  .identity = {.rule = Rule::LinearCombination,
                                               .terms = std::move(terms),
                                               .signs = std::move(signs),
                                               .components = components},
                                  .components = components == 0u ? 1u : components};
    };
    RecordCatalogue catalogue{
        .subject = "test two-sided evaluation",
        .channels = {{.name = "trace_points", .functional_read = Count},
                     {.name = "trace_measure", .functional_read = Sum},
                     {.name = "jump_sq", .functional_read = Sum},
                     {.name = "normal_sq", .functional_read = Sum},
                     {.name = "tangential_sq", .functional_read = Sum},
                     {.name = "flux_minus", .functional_read = Sum},
                     {.name = "flux_plus", .functional_read = Sum},
                     {.name = "law_work", .functional_read = Sum},
                     {.name = "step_work", .presence = ChannelPresence::Optional, .functional_read = Sum},
                     {.name = "target_error", .presence = ChannelPresence::Optional, .functional_read = Sum},
                     {.name = "time_word", .presence = ChannelPresence::Optional},
                     {.name = "{}.points", .functional_read = Count},
                     {.name = "{}.measure", .functional_read = Sum},
                     {.name = "{}.integral", .components = 3, .functional_read = Sum},
                     {.name = "{}.max_sq", .functional_read = Max},
                     {.name = "{}.above", .functional_read = CountAbove},
                     {.name = "{}.below", .functional_read = CountBelow},
                     {.name = "{}.neither", .functional_read = CountNeither},
                     derive("flux_jump", {ChannelTerm{.factors = {valueOf("flux_minus")}},
                                          ChannelTerm{.factors = {valueOf("flux_plus")}}},
                            {1, -1}),
                     derive("{}.coefficient", {ChannelTerm{.factors = {valueOf("declared.{}_coefficient")}}}),
                     derive("{}.weighted",
                            {ChannelTerm{.factors = {valueOf("declared.{}_coefficient"), valueOf("{}.measure")}}}),
                     derive("{}.mean",
                            {ChannelTerm{.factors = {ChannelFactor{.name = "{}.integral", .read = Read::Component}},
                                         .divisors = {valueOf("{}.measure")}}},
                            {}, 3u),
                     ChannelDeclaration{.name = "{}.max_norm",
                                        .identity = {.rule = Rule::RootOfMaximum,
                                                     .terms = {ChannelTerm{.factors = {valueOf("{}.max_sq")}}}}},
                     derive("{}.force_work", {ChannelTerm{.factors = {ChannelFactor{.name = "declared.force",
                                                                                     .read = Read::Dot,
                                                                                     .paired = "{}.integral"}}}})},
        .checks = {ChannelIdentity{.rule = Rule::PresentIff, .operands = {"time_word", "declared.step_switch"}},
                   ChannelIdentity{.rule = Rule::DifferenceIdentity,
                                   .operands = {"tangential_sq", "jump_sq", "normal_sq"},
                                   .tolerance = {.kind = Tolerance::DifferenceIdentity, .factor = 512.0},
                                   .failure = "the projection identity failed"}},
        .check_steps = {CheckStep{.flags = {"trace_measure", "jump_sq", "normal_sq", "tangential_sq", "flux_minus",
                                            "flux_plus", "law_work", "step_work", "target_error", "time_word"},
                                  .failure = "a sum is not finite",
                                  .finite_only = true},
                        CheckStep{.flags = {"trace_points", "trace_measure", "jump_sq"},
                                  .rows = 1u,
                                  .failure = "the coverage is invalid"},
                        CheckStep{.rows = 1u}},
    };
    return std::make_shared<const RecordCatalogue>(std::move(catalogue));
}

/// The evaluation data: the snapshot and time-word channels, the target as
/// declared, the sides and the audit's channels.
std::shared_ptr<const TwoSidedEvaluationData> twoSidedEvaluationData()
{
    TwoSidedEvaluationData data{
        .snapshot_revision = "snapshot",
        .time_word = "time_word",
        .time_word_switch = "step_switch",
        .declared_as_is = {{"target", "target"}},
        .sides = {"minus", "plus"},
        .audit_channels = {.coefficient = "{}.coefficient",
                           .measure = "{}.measure",
                           .weighted_measure = "{}.weighted",
                           .integral = "{}.integral",
                           .maximum_pointwise_norm = "{}.max_norm"},
    };
    return std::make_shared<const TwoSidedEvaluationData>(std::move(data));
}

/// The group's measured 0-forms on the fields of a two-sided test system
/// (addTwoSidedFields: u- 0, p- 1, u+ 2, p+ 3, P1 on @p type) at the interface
/// @p marker under @p coefficients, each named by the evaluation catalogue's
/// entry that reads it: on the interface 1 (point count and measure), |[u]|^2,
/// ([u].n)^2, their nonnegative difference, u-.n, u+.n, the gain times |[u]|^2,
/// (([p]) - target)^2 when the target is held and deltat_eff h_n when the step
/// switch holds; on each side 1 (point count and measure), u (three
/// components, the third zero), |u|^2 (read as its largest value) and three
/// forms read by their sign census: on the minus side |u|^2, its negation and
/// -0, each read by the count that holds every point (above, below, neither),
/// on the plus side -|u|^2, |u|^2 and |u|^2, each read by a count that holds
/// none.
std::vector<systems::FunctionalFormDeclaration> twoSidedFunctionals(
    int marker, ElementType type, std::span<const std::optional<params::Value>> coefficients)
{
    using forms::FormExpr;
    using Kind = systems::FunctionalKind;
    const auto scalar = std::make_shared<spaces::H1Space>(type, 1);
    const auto vector = std::make_shared<spaces::ProductSpace>(scalar, 2);
    const auto u_minus = FormExpr::discreteField(0, *vector, "u_minus");
    const auto p_minus = FormExpr::discreteField(1, *scalar, "p_minus");
    const auto u_plus = FormExpr::discreteField(2, *vector, "u_plus");
    const auto p_plus = FormExpr::discreteField(3, *scalar, "p_plus");
    const auto n = FormExpr::normal();
    const auto one = FormExpr::constant(1.0);
    const auto jump = u_minus - u_plus;
    const auto jump_sq = forms::inner(jump, jump);
    const auto normal = forms::inner(jump, n);
    const auto real = [&](std::size_t k) {
        return coefficients[k].has_value() ? params::get<Real>(*coefficients[k]).value_or(0.0) : 0.0;
    };
    std::vector<systems::FunctionalFormDeclaration> functionals;
    const auto add = [&](std::string name, Kind kind, FormExpr form) {
        functionals.push_back({.name = std::move(name), .kind = kind, .form = std::move(form)});
    };
    add("trace_points", Kind::Measure, one.dI(marker));
    add("trace_measure", Kind::Measure, one.dI(marker));
    add("jump_sq", Kind::Integral, jump_sq.dI(marker));
    add("normal_sq", Kind::Integral, (normal * normal).dI(marker));
    add("tangential_sq", Kind::Integral, forms::max(Real{0.0}, jump_sq - normal * normal).dI(marker));
    add("flux_minus", Kind::Integral, forms::inner(u_minus, n).dI(marker));
    add("flux_plus", Kind::Integral, forms::inner(u_plus, n).dI(marker));
    add("law_work", Kind::Integral, (FormExpr::constant(real(gain)) * jump_sq).dI(marker));
    if (coefficients[step_switch].has_value() && params::get<bool>(*coefficients[step_switch]).value_or(false)) {
        add("step_work", Kind::Integral, (FormExpr::effectiveTimeStep() * forms::hNormal()).dI(marker));
    }
    if (coefficients[target].has_value()) {
        const auto error = p_minus - p_plus - FormExpr::constant(real(target));
        add("target_error", Kind::Integral, (error * error).dI(marker));
    }
    for (const auto& [name, side, u] : {std::tuple{"minus", forms::CutVolumeSide::Negative, u_minus},
                                         std::tuple{"plus", forms::CutVolumeSide::Positive, u_plus}}) {
        const std::string prefix = std::string(name) + ".";
        add(prefix + "points", Kind::Measure, one.dCutVolume(marker, side));
        add(prefix + "measure", Kind::Measure, one.dCutVolume(marker, side));
        for (int k = 0; k < 3; ++k) {
            add(prefix + "integral." + std::to_string(k), Kind::Integral,
                (k < 2 ? u.component(k) : FormExpr::constant(0.0)).dCutVolume(marker, side));
        }
        add(prefix + "max_sq", Kind::Integral, forms::inner(u, u).dCutVolume(marker, side));
        // The state is positive, so |u|^2 > 0 at every point.
        const bool minus = side == forms::CutVolumeSide::Negative;
        const auto squared = forms::inner(u, u).dCutVolume(marker, side);
        add(prefix + "above", Kind::Integral, minus ? squared : -squared);
        add(prefix + "below", Kind::Integral, minus ? -squared : squared);
        add(prefix + "neither", Kind::Integral, minus ? FormExpr::constant(-0.0).dCutVolume(marker, side) : squared);
    }
    return functionals;
}

constexpr systems::AgreedRecordWordsTexts twoSidedWordsTexts(const char* phase)
{
    return {.phase = phase,
            .remote_failure = "another rank refused",
            .remote_kind = systems::RemoteRankFailure::Kind::InvalidArgument,
            .opaque_words = "opaque words",
            .word_count = "word count",
            .consensus = systems::record_support::wordConsensusTexts("test/consensus")};
}

TwoSidedStageTexts twoSidedTexts()
{
    TwoSidedStageTexts texts;
    texts.declarations_closed = "declarations closed";
    texts.declaration_invalid = "declaration invalid";
    texts.field_unknown = "field unknown";
    texts.fields_not_distinct = "fields not distinct";
    texts.field_shapes = "field shapes";
    texts.conflicting_owner = "conflicting owner";
    texts.functional_coverage = "functional coverage";
    texts.stage_invalid = "stage invalid";
    texts.stage_end_time = "stage end time";
    texts.stage_endpoint_times = "stage endpoint times";
    texts.stage_capture_times = "stage capture times";
    texts.stage_derivative_unknown = "stage derivative unknown";
    texts.stage_geometry = "stage geometry";
    texts.stage_supplied_state = "stage supplied state";
    texts.stage_words = twoSidedWordsTexts("test/stage");
    texts.stage_reserve_phase = "test/reserve";
    texts.stage_reserve_remote = "reserve remote";
    texts.stage_reserve_overflow = "reserve overflow";
    texts.audit_coverage = "audit coverage";
    texts.audit_bound = "audit bound";
    texts.audit_prefix = "audit: ";
    texts.audit_mismatch = "audit mismatch";
    texts.audit_words = twoSidedWordsTexts("test/audit");
    texts.audit_texts = {.invalid_side_states = "invalid side states",
                         .side_invalid = "side invalid",
                         .delta_inconsistent = "delta inconsistent",
                         .side_gate_inconsistent = "side gate inconsistent",
                         .provenance_invalid = "provenance invalid",
                         .metadata_invalid = "metadata invalid",
                         .verdict_inconsistent = "verdict inconsistent"};
    texts.evidence_coverage = "evidence coverage";
    texts.evidence_bound = "evidence bound";
    texts.evidence_unexpected_field = "evidence unexpected field";
    texts.evidence_duplicate = "evidence duplicate";
    texts.evidence_incomplete = "evidence incomplete";
    texts.evidence_geometry = "evidence geometry";
    texts.aggregation_texts = {.geometry_mismatch = "aggregation geometry",
                               .transition_invalid = "aggregation transition",
                               .guards_invalid = "aggregation guards",
                               .transition_end_mismatch = "aggregation end"};
    texts.telemetry_texts = {.nonlinear_invalid = "nonlinear invalid", .linear_invalid = "linear invalid"};
    texts.evidence_words = twoSidedWordsTexts("test/evidence");
    texts.stabilization_coefficient = "stabilization";
    texts.stabilization_reason = "shared operator";
    texts.iteration_reason = "shared solve";
    texts.commit_admissible = "commit admissible";
    texts.commit_pending = "commit pending";
    texts.commit_audit_prefix = "commit audit: ";
    texts.commit_audit = "commit audit";
    texts.commit_evidence = "commit evidence";
    texts.commit = {.busy = "busy",
                    .incomplete_group = "incomplete group",
                    .stamp_mismatch = "stamp mismatch",
                    .incomplete_history = "incomplete history",
                    .step_order = "step order",
                    .time_order = "time order",
                    .replay_differs = "replay differs",
                    .unreserved = "unreserved",
                    .preflight = twoSidedWordsTexts("test/commit"),
                    .publish_phase = "test/publish",
                    .publish_remote = "publish remote"};
    texts.record_layout = RecordLayout{
        .owner = "TestTwoSided",
        .message = "accepted two-sided record",
        .diagnostic = "test_two_sided",
        .entries = {recordField("accepted_step"), recordField("interface_marker"), recordField("snapshot"),
                    recordFieldOrText("time_word", "none"), recordField("jump_sq"),
                    recordInstances({"minus", "plus"}, {recordField("{}_measure", RecordFormat::ByType, "{}.measure")}),
                    recordPresence("audited", "audit.corrected_snapshot_revision"),
                    recordGroup(recordPresent("audit.corrected_snapshot_revision"),
                                {recordField("minus_delta", RecordFormat::ByType, "audit.minus.delta_norm")}),
                    recordPresence("evidenced", "solve.nonlinear.converged"),
                    recordGroup(recordPresent("solve.nonlinear.converged"),
                                {recordField("dofs", RecordFormat::ByType, "u_minus.aggregate_dofs")})}};
    texts.evaluation = {
        .coverage_differs = "coverage differs",
        .inputs_differ = "inputs differ",
        .coefficient_words_differ = "coefficient words differ",
        .snapshot = {.missing = "no snapshot for {}",
                     .revision_differs = "snapshot revision differs",
                     .stale = "snapshot stale {}"},
        .evaluation_failed = "evaluation failed {}",
        .presence_differs = "presence differs",
        .local_inputs = "local inputs",
        .functionals_differ = "functionals differ"};
    return texts;
}

/// The fields of a two-sided test system on @p system (P1 on @p type, two
/// components for a vector): u- (0), p- (1), u+ (2), p+ (3) and the level set
/// phi (4, the snapshot fixture's source field), then the setup.
void addTwoSidedFields(systems::FESystem& system, ElementType type)
{
    const auto scalar = std::make_shared<spaces::H1Space>(type, 1);
    const auto vector = std::make_shared<spaces::ProductSpace>(scalar, 2);
    (void)system.addField(systems::FieldSpec{.name = "u_minus", .space = vector, .components = 2});
    (void)system.addField(systems::FieldSpec{.name = "p_minus", .space = scalar, .components = 1});
    (void)system.addField(systems::FieldSpec{.name = "u_plus", .space = vector, .components = 2});
    (void)system.addField(systems::FieldSpec{.name = "p_plus", .space = scalar, .components = 1});
    (void)system.addField(systems::FieldSpec{.name = "phi", .space = scalar, .components = 1});
}

FieldSlot twoSidedSlot(std::string name, FieldId field, bool vector, Side side)
{
    return FieldSlot{.name = std::move(name),
                     .requirement = {.field = field,
                                     .required = assembly::RequiredData::SolutionValues,
                                     .interface_side = side == Side::Negative ? assembly::FieldEvaluationSide::Minus
                                                                              : assembly::FieldEvaluationSide::Plus},
                     .shape = vector ? systems::FieldShapeKind::VectorField : systems::FieldShapeKind::ScalarField,
                     .scope = systems::FieldScope::VolumeCell,
                     .in_unknown_vector = true};
}

/// A valid declaration of the snapshot fixture's interface @p marker, its
/// functionals on fields of P1 spaces of @p type under the prefix
/// "two_sided.<marker>.".
TwoSidedStageDeclaration twoSidedDeclaration(int marker, std::uint32_t switches = 0u,
                                             ElementType type = ElementType::Quad4)
{
    std::vector<std::optional<params::Value>> coefficients(TwoSidedCoefficient::count);
    coefficients[dim] = params::Value{2};
    coefficients[minus_c] = params::Value{1.5};
    coefficients[plus_c] = params::Value{0.75};
    coefficients[gain] = params::Value{2.0};
    coefficients[stabilization] = params::Value{0.25};
    coefficients[step_switch] = params::Value{true};
    coefficients[force] = params::Value{params::Vector3{0.5, -2.0, 0.0}};
    auto functionals = twoSidedFunctionals(marker, type, coefficients);
    return TwoSidedStageDeclaration{
        .interface = {.level_set_field = 4, .domain_id = "sharp_boundary_test", .isovalue = 0.0,
                      .interface_marker = marker},
        .fields = {twoSidedSlot("u_minus", 0, true, Side::Negative), twoSidedSlot("p_minus", 1, false, Side::Negative),
                   twoSidedSlot("u_plus", 2, true, Side::Positive), twoSidedSlot("p_plus", 3, false, Side::Positive)},
        .operator_tag = "two_sided_operator",
        .switches = switches,
        .coefficients = std::move(coefficients),
        .prefix = "two_sided." + std::to_string(marker) + ".",
        .functionals = std::move(functionals),
        .owner = "test_owner",
        .catalogue = twoSidedRecordCatalogue(),
        .evaluation_catalogue = twoSidedEvaluationCatalogue(),
        .evaluation = twoSidedEvaluationData(),
    };
}

/// A level that carries no stencil and states the step @p step, the step deltat_eff() takes at it
/// (systems::operatorStageEffectiveTimeStep), at the state time 1.
systems::OperatorStageMeasurementMetadata levelOfStep(Real step)
{
    systems::OperatorStageMeasurementMetadata level;
    level.state_time = 1.0;
    level.rate_stencil_time = step;
    return level;
}

std::string twoSidedRefusal(const std::function<void()>& call)
{
    try {
        call();
    } catch (const InvalidArgumentException& error) {
        return error.message();
    } catch (const FEException& error) {
        return error.message();
    } catch (const std::exception& error) {
        return error.what();
    }
    return "accepted";
}

// The words: the identity, the slots, the operator tag, the switch word, the
// coefficients with their presence, the owner and the functionals' prefix;
// -0 is +0; the functionals, the catalogues and the evaluation data are not
// words.
TEST(TwoSidedStages, DeclarationWordsAreItsIdentitySlotsSwitchesCoefficientsAndOwner)
{
    const auto base = twoSidedDeclaration(107);
    EXPECT_TRUE(sameTwoSidedStageDeclaration(base, base));
    auto signed_zero = base;
    signed_zero.interface.isovalue = -0.0;
    EXPECT_TRUE(sameTwoSidedStageDeclaration(base, signed_zero));
    auto no_functionals = base;
    no_functionals.functionals.clear();
    no_functionals.catalogue.reset();
    no_functionals.evaluation_catalogue.reset();
    no_functionals.evaluation.reset();
    EXPECT_TRUE(sameTwoSidedStageDeclaration(base, no_functionals));
    auto prefix = base;
    prefix.prefix = "other.";
    EXPECT_FALSE(sameTwoSidedStageDeclaration(base, prefix));
    auto with_target = base;
    with_target.coefficients[target] = params::Value{0.0};
    EXPECT_FALSE(sameTwoSidedStageDeclaration(base, with_target)) << "presence is a word";
    auto tag = base;
    tag.operator_tag = "other";
    EXPECT_FALSE(sameTwoSidedStageDeclaration(base, tag));
    auto switches = base;
    switches.switches = kAudit;
    EXPECT_FALSE(sameTwoSidedStageDeclaration(base, switches));
    auto side = base;
    side.fields[1].requirement.interface_side = assembly::FieldEvaluationSide::Plus;
    EXPECT_FALSE(sameTwoSidedStageDeclaration(base, side));
    auto owner = base;
    owner.owner = "other";
    EXPECT_FALSE(sameTwoSidedStageDeclaration(base, owner));
    // The identity's words are the functional groups' identity words.
    FunctionalGroupDeclaration functional{.interface = base.interface};
    const auto identity = functionalGroupDeclarationWords(functional);
    const auto words = twoSidedStageDeclarationWords(base);
    ASSERT_GE(words.size(), 5u);
    EXPECT_TRUE(std::equal(words.begin(), words.begin() + 5, identity.begin()));
}

// Install: each check refuses with its text, in order; a second declaration
// of an installed interface marker is refused, equal or not.
TEST(TwoSidedStages, InstallChecksEachDefectInOrderAndRefusesASecondDeclaration)
{
    auto s = quad_cut::quadSystem([](systems::FESystem& system) {
        addTwoSidedFields(system, ElementType::Quad4);
        system.setup();
    });
    auto& system = *s.system;
    const auto texts = twoSidedTexts();
    // Declarations close once the system is set up.
    EXPECT_EQ(twoSidedRefusal([&] { twoSidedStageHistory(system).declare(twoSidedDeclaration(s.interface_marker), texts); }),
              "declarations closed");

    systems::FESystem open(s.mesh);
    addTwoSidedFields(open, ElementType::Quad4);
    const auto quad_scalar = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
    auto history = twoSidedStageHistory(open);
    const auto declare = [&](TwoSidedStageDeclaration declaration) {
        return twoSidedRefusal([&] { history.declare(std::move(declaration), texts); });
    };
    // Metadata and coefficients: one text.
    for (const auto& defect : std::vector<std::function<void(TwoSidedStageDeclaration&)>>{
             [](auto& d) { d.interface.interface_marker = -1; },
             [](auto& d) { d.operator_tag.clear(); },
             [](auto& d) { d.interface.domain_id = " \t"; },
             [](auto& d) { d.owner = "\n"; },
             [](auto& d) { d.interface.isovalue = std::numeric_limits<Real>::infinity(); },
             [](auto& d) { d.coefficients[minus_c] = params::Value{0.0}; },
             [](auto& d) { d.coefficients[dim] = params::Value{4}; },
             [](auto& d) { d.coefficients[force] = params::Value{params::Vector3{0.0, 0.0, 1.0}}; },
             [](auto& d) {
                 d.switches = kEvidence;
                 d.coefficients[stabilization] = params::Value{0.0};
             }}) {
        auto declaration = twoSidedDeclaration(107);
        defect(declaration);
        EXPECT_EQ(declare(declaration), "declaration invalid");
    }
    // The fields: an unknown field before a later duplicate, interleaved.
    auto unknown = twoSidedDeclaration(107);
    unknown.fields[0].requirement.field = 77;
    unknown.fields[3].requirement.field = 1;
    EXPECT_EQ(declare(unknown), "field unknown");
    auto duplicate = twoSidedDeclaration(107);
    duplicate.fields[2].requirement.field = 0;
    duplicate.fields[3].requirement.field = 99;
    EXPECT_EQ(declare(duplicate), "fields not distinct");
    // The shapes: a scalar slot on a vector field, a vector slot on a scalar
    // field, another scope, a level set that is a vector field.
    auto scalar_on_vector = twoSidedDeclaration(107);
    scalar_on_vector.fields[0].shape = systems::FieldShapeKind::ScalarField;
    EXPECT_EQ(declare(scalar_on_vector), "field shapes");
    auto vector_on_scalar = twoSidedDeclaration(107);
    vector_on_scalar.fields[1].shape = systems::FieldShapeKind::VectorField;
    EXPECT_EQ(declare(vector_on_scalar), "field shapes");
    auto scope = twoSidedDeclaration(107);
    scope.fields[2].scope = systems::FieldScope::InterfaceFace;
    EXPECT_EQ(declare(scope), "field shapes");
    auto level_set = twoSidedDeclaration(107);
    level_set.interface.level_set_field = 0;
    level_set.fields[0].requirement.field = 4;
    EXPECT_EQ(declare(level_set), "field shapes");
    // A vector slot on a field with more components than the dimension holds
    // (the functional groups' slot rule), checked on a declaration that is not
    // kept.
    {
        systems::FESystem other(s.mesh);
        addTwoSidedFields(other, ElementType::Quad4);
        const FieldId other_wide = other.addField(systems::FieldSpec{
            .name = "wide", .space = std::make_shared<spaces::ProductSpace>(quad_scalar, 3), .components = 3});
        auto widened = twoSidedDeclaration(107);
        widened.fields[0].requirement.field = other_wide;
        EXPECT_EQ(twoSidedRefusal([&] { twoSidedStageHistory(other).declare(widened, texts); }), "accepted");
    }
    // A slot that requires the unknown vector on a prescribed field is
    // refused; one that does not require it holds.
    {
        systems::FESystem other(s.mesh);
        addTwoSidedFields(other, ElementType::Quad4);
        const FieldId data = other.addField(systems::FieldSpec{
            .name = "data", .space = quad_scalar, .components = 1, .source_kind = systems::FieldSourceKind::PrescribedData});
        auto prescribed = twoSidedDeclaration(107);
        prescribed.fields[1].requirement.field = data;
        EXPECT_EQ(twoSidedRefusal([&] { twoSidedStageHistory(other).declare(prescribed, texts); }), "field shapes");
        prescribed.fields[1].in_unknown_vector = false;
        EXPECT_EQ(twoSidedRefusal([&] { twoSidedStageHistory(other).declare(prescribed, texts); }), "accepted");
    }
    // A system without mesh access has dimension 0: a slot never holds
    // (with a zero vector coefficient, so that the coefficients admit).
    {
        systems::FESystem meshless(std::shared_ptr<const assembly::IMeshAccess>{});
        addTwoSidedFields(meshless, ElementType::Quad4);
        auto flat = twoSidedDeclaration(107);
        flat.coefficients[force] = params::Value{params::Vector3{0.0, 0.0, 0.0}};
        EXPECT_EQ(twoSidedRefusal([&] { twoSidedStageHistory(meshless).declare(flat, texts); }), "field shapes");
        EXPECT_EQ(twoSidedRefusal([&] { twoSidedStageHistory(meshless).declare(twoSidedDeclaration(107), texts); }),
                  "declaration invalid");
    }
    // The functionals cover the evaluation catalogue's reads: one per component of every read channel, all of an
    // always-present channel's, a Max read's one integral, and none that no channel reads.
    const auto without = [](std::string_view name) {
        auto declaration = twoSidedDeclaration(107);
        std::erase_if(declaration.functionals,
                      [&](const systems::FunctionalFormDeclaration& functional) { return functional.name == name; });
        return declaration;
    };
    EXPECT_EQ(declare(without("jump_sq")), "functional coverage");
    EXPECT_EQ(declare(without("plus.points")), "functional coverage");
    EXPECT_EQ(declare(without("minus.integral.2")), "functional coverage");
    auto unread = twoSidedDeclaration(107);
    unread.functionals.push_back({.name = "unread", .kind = systems::FunctionalKind::Integral,
                                  .form = forms::FormExpr::constant(1.0).dI(107)});
    EXPECT_EQ(declare(unread), "functional coverage");
    auto two_integrals = twoSidedDeclaration(107);
    for (auto& functional : two_integrals.functionals) {
        if (functional.name == "minus.max_sq") {
            functional.form = functional.form + forms::FormExpr::constant(1.0).dI(107);
        }
    }
    EXPECT_EQ(declare(two_integrals), "functional coverage");
    // A census read takes one integral too.
    auto census_of_two = twoSidedDeclaration(107);
    for (auto& functional : census_of_two.functionals) {
        if (functional.name == "plus.neither") {
            functional.form = functional.form + forms::FormExpr::constant(1.0).dI(107);
        }
    }
    EXPECT_EQ(declare(census_of_two), "functional coverage");
    EXPECT_TRUE(systems::functionalForms(open).empty()) << "a refused declaration declares nothing";
    // Accepted, with its functionals declared under its prefix and owner; a second declaration of the marker is
    // refused, equal or not, and declares nothing more.  An optional channel's functional may be absent: the
    // declaration holds no target.
    const auto declared = twoSidedDeclaration(107);
    EXPECT_EQ(declare(declared), "accepted");
    ASSERT_EQ(systems::functionalForms(open).size(), declared.functionals.size());
    for (std::size_t i = 0; i < declared.functionals.size(); ++i) {
        const auto& functional = systems::functionalForms(open)[i];
        EXPECT_EQ(functional.name, "two_sided.107." + declared.functionals[i].name);
        EXPECT_EQ(functional.owner, "test_owner");
        EXPECT_EQ(functional.kind, declared.functionals[i].kind);
    }
    EXPECT_FALSE(systems::functionalForm(open, "two_sided.107.", "target_error").has_value());
    EXPECT_EQ(declare(twoSidedDeclaration(107)), "conflicting owner");
    EXPECT_EQ(systems::functionalForms(open).size(), declared.functionals.size());
    EXPECT_EQ(history.declarations().size(), 1u);
    auto conflict = twoSidedDeclaration(107);
    conflict.coefficients[gain] = params::Value{3.0};
    EXPECT_EQ(declare(conflict), "conflicting owner");
    // Sorted by marker; the texts are the first declaration's.
    auto lower = twoSidedDeclaration(50);
    EXPECT_EQ(declare(lower), "accepted");
    ASSERT_EQ(history.declarations().size(), 2u);
    EXPECT_EQ(history.declarations()[0].interface.interface_marker, 50);
    EXPECT_EQ(history.declarations()[1].interface.interface_marker, 107);
    ASSERT_TRUE(history.texts().has_value());
    EXPECT_EQ(history.texts()->declarations_closed, "declarations closed");
    // Without catalogues or evaluation data: a defect.
    auto bare = twoSidedDeclaration(60);
    bare.evaluation.reset();
    EXPECT_THROW(history.declare(bare, texts), std::invalid_argument);
}

/// The FE-ordered state of a test system: value 0.25 + i/16 at DOF i.
std::vector<Real> twoSidedState(const systems::FESystem& system)
{
    std::vector<Real> state(static_cast<std::size_t>(system.dofHandler().getNumDofs()));
    for (std::size_t i = 0; i < state.size(); ++i) {
        state[i] = 0.25 + static_cast<Real>(i) / 16.0;
    }
    return state;
}

/// A system of @p make (a snapshot fixture) with the test fields and one
/// declaration of its interface with @p switches.
quad_cut::SnapshotSystem twoSidedSystem(quad_cut::SnapshotSystem (*make)(const quad_cut::SnapshotSystemPreparation&),
                                        ElementType type, std::uint32_t switches,
                                        std::optional<Real> target_value = std::nullopt)
{
    int marker = -1;
    auto s = make([&](systems::FESystem& system) {
        addTwoSidedFields(system, type);
        // The fixture's marker is known only once it returns; both fixtures' markers are fixed.
        marker = type == ElementType::Quad4 ? 107 : 151;
        auto declaration = twoSidedDeclaration(marker, switches, type);
        if (target_value.has_value()) {
            declaration.coefficients[target] = params::Value{*target_value};
            declaration.functionals = twoSidedFunctionals(marker, type, declaration.coefficients);
        }
        twoSidedStageHistory(system).declare(std::move(declaration), twoSidedTexts());
        system.setup();
    });
    EXPECT_EQ(s.interface_marker, marker);
    return s;
}

// The two interface-group installs side by side: each service keeps its own
// admission gate, and after it checks a declaration's interface marker
// against the markers installed in its own store only.
TEST(TwoSidedStages, BothInstallsKeepTheirGatesAndRefuseAMarkerOfTheirOwnStore)
{
    // Functional groups on a set-up system: the gate admits an equal second
    // declaration and the marker check refuses it, before the install would
    // invalidate the setup; a new marker is admitted and invalidates it.
    {
        GroupSystem g;
        ASSERT_EQ(declared(g, declaration(g, 30)), "accepted");
        g.setup();
        ASSERT_TRUE(g.system->isSetup());
        EXPECT_EQ(declared(g, declaration(g, 30)), "marker 30 is owned by 'TestOwner'");
        EXPECT_TRUE(g.system->isSetup());
        EXPECT_EQ(functionalGroupHistory(*g.system).declarations().size(), 1u);
        EXPECT_EQ(declared(g, plainDeclaration(g, 12)), "accepted");
        EXPECT_FALSE(g.system->isSetup());
        EXPECT_EQ(functionalGroupHistory(*g.system).declarations().size(), 2u);
    }
    // Two-sided groups on a set-up system: the gate refuses the equal second
    // declaration first.
    auto s = twoSidedSystem(quad_cut::quadSystem, ElementType::Quad4, 0u);
    auto history = twoSidedStageHistory(*s.system);
    EXPECT_EQ(twoSidedRefusal([&] { history.declare(twoSidedDeclaration(107), twoSidedTexts()); }),
              "declarations closed");
    EXPECT_EQ(history.declarations().size(), 1u);
    // Each install reads its own store: a two-sided group and a functional
    // group of one interface marker on one system are both admitted.
    systems::FESystem both(s.mesh);
    addTwoSidedFields(both, ElementType::Quad4);
    EXPECT_EQ(twoSidedRefusal([&] { twoSidedStageHistory(both).declare(twoSidedDeclaration(107), twoSidedTexts()); }),
              "accepted");
    GroupSystem g;
    auto functional = declaration(g, 107);
    functional.interface.level_set_field = 4;
    functional.fields[0].requirement.field = 0;
    EXPECT_EQ(twoSidedRefusal([&] {
                  ::testing::internal::CaptureStdout();
                  try {
                      functionalGroupHistory(both).declare(std::move(functional), groupTexts());
                  } catch (...) {
                      (void)::testing::internal::GetCapturedStdout();
                      throw;
                  }
                  (void)::testing::internal::GetCapturedStdout();
              }),
              "accepted");
    EXPECT_EQ(functionalGroupHistory(both).declarations().size(), 1u);
    EXPECT_EQ(twoSidedStageHistory(both).declarations().size(), 1u);
}

/// The values of the functionals of @p declaration declared on @p system, evaluated directly at @p level with its
/// step (the time word of a level without a stencil) on @p state, by their names without the prefix.
std::map<std::string, systems::FunctionalFormValue> twoSidedFunctionalValues(
    const systems::FESystem& system, const TwoSidedStageDeclaration& declaration, std::span<const Real> state,
    const systems::OperatorStageMeasurementMetadata& level)
{
    std::vector<forms::FormExpr> forms;
    std::vector<std::string> names;
    for (const auto& functional : systems::functionalForms(system)) {
        if (functional.name.starts_with(declaration.prefix)) {
            forms.push_back(functional.form);
            names.push_back(functional.name.substr(declaration.prefix.size()));
        }
    }
    const auto values = systems::evaluateFunctionalFormsAtLevel(system, forms, state, level, level.rate_stencil_time,
                                                                systems::activeCollectiveCommunicator(system), "count");
    std::map<std::string, systems::FunctionalFormValue> named;
    for (std::size_t i = 0; i < names.size(); ++i) {
        named.emplace(names[i], values[i]);
    }
    return named;
}

// The evaluation on both cell kinds: the record's rows hold the group's
// declared functionals' values under their channels (an integral, a point
// count, a largest value, a count of a sign census) and the evaluation
// catalogue's derives in today's association; an optional channel without
// its functional is absent; the time word applies under its switch.
TEST(TwoSidedStages, TheEvaluationReadsTheDeclaredFunctionalsOnBothCellKinds)
{
    const auto check = [](ElementType type,
                          quad_cut::SnapshotSystem (*make)(const quad_cut::SnapshotSystemPreparation&)) {
        for (const std::optional<Real> target_value : {std::optional<Real>{}, std::optional<Real>{0.125}}) {
            SCOPED_TRACE(target_value.has_value() ? "target" : "no target");
            auto s = twoSidedSystem(make, type, 0u, target_value);
            const auto& system = *s.system;
            const auto declarations = twoSidedStageHistory(system).declarations();
            ASSERT_EQ(declarations.size(), 1u);
            const auto state = twoSidedState(system);
            const auto comm = systems::activeCollectiveCommunicator(system);
            const auto records = evaluateTwoSidedStages(system, declarations, state, levelOfStep(0.0625), comm,
                                                        twoSidedTexts().evaluation);
            ASSERT_EQ(records.size(), 1u);
            const auto& record = records[0];
            EXPECT_EQ(record.geometry_revision.snapshot_revision_key, s.revision());
            RecordValues values;
            systems::setRowValues(values, *declarations[0].catalogue, record.values);
            systems::setRowValues(values, *declarations[0].catalogue, record.sides[0], {}, std::string_view("minus"));
            systems::setRowValues(values, *declarations[0].catalogue, record.sides[1], {}, std::string_view("plus"));
            // The functionals evaluated directly.
            const auto f = twoSidedFunctionalValues(system, declarations[0], state, levelOfStep(0.0625));
            const auto bits = [](const RecordValue* value) { return std::bit_cast<std::uint64_t>(std::get<Real>(*value)); };
            const auto value = [&](const char* name) { return std::bit_cast<std::uint64_t>(f.at(name).value); };
            EXPECT_EQ(std::get<std::uint64_t>(*values.find("trace_points")), f.at("trace_points").point_count);
            EXPECT_GT(f.at("trace_points").point_count, 0u);
            EXPECT_EQ(std::get<std::uint64_t>(*values.find("minus.points")), f.at("minus.points").point_count);
            EXPECT_EQ(bits(values.find("trace_measure")), value("trace_measure"));
            EXPECT_EQ(bits(values.find("minus.measure")), value("minus.measure"));
            EXPECT_EQ(bits(values.find("plus.measure")), value("plus.measure"));
            EXPECT_EQ(bits(values.find("flux_minus")), value("flux_minus"));
            EXPECT_EQ(bits(values.find("jump_sq")), value("jump_sq"));
            EXPECT_EQ(bits(values.find("law_work")), value("law_work"));
            EXPECT_EQ(bits(values.find("step_work")), value("step_work"));
            // The derives, in the association of the inline expressions.
            EXPECT_EQ(bits(values.find("flux_jump")),
                      std::bit_cast<std::uint64_t>(f.at("flux_minus").value - f.at("flux_plus").value));
            EXPECT_EQ(bits(values.find("minus.weighted")), std::bit_cast<std::uint64_t>(1.5 * f.at("minus.measure").value));
            const std::array<Real, 3> integral{f.at("minus.integral.0").value, f.at("minus.integral.1").value,
                                               f.at("minus.integral.2").value};
            EXPECT_EQ(std::bit_cast<std::uint64_t>(integral[2]), std::bit_cast<std::uint64_t>(0.0));
            const auto& mean = std::get<std::vector<Real>>(*values.find("minus.mean"));
            ASSERT_EQ(mean.size(), 3u);
            for (std::size_t k = 0; k < 3; ++k) {
                EXPECT_EQ(std::bit_cast<std::uint64_t>(mean[k]),
                          std::bit_cast<std::uint64_t>(integral[k] / f.at("minus.measure").value));
            }
            // The largest value of |u|^2, not its integral.
            ASSERT_TRUE(f.at("minus.max_sq").maximum.has_value());
            EXPECT_NE(*f.at("minus.max_sq").maximum, f.at("minus.max_sq").value);
            EXPECT_EQ(bits(values.find("minus.max_norm")),
                      std::bit_cast<std::uint64_t>(std::sqrt(std::max(0.0, *f.at("minus.max_sq").maximum))));
            EXPECT_EQ(bits(values.find("minus.force_work")),
                      std::bit_cast<std::uint64_t>(((0.0 + 0.5 * integral[0]) + -2.0 * integral[1]) +
                                                   0.0 * integral[2]));
            // The three counts of a sign census, each as an integer: every point of the side on the minus side
            // (|u|^2 above zero, its negation below, -0 in neither), none on the plus side.
            for (const std::string side : {"minus", "plus"}) {
                SCOPED_TRACE(side);
                const auto points = f.at(side + ".points").point_count;
                EXPECT_GT(points, 0u);
                const auto expected = side == "minus" ? points : std::uint64_t{0};
                for (const char* count : {".above", ".below", ".neither"}) {
                    SCOPED_TRACE(count);
                    ASSERT_TRUE(f.at(side + count).sign_counts.has_value());
                    EXPECT_EQ(f.at(side + count).point_count, points);
                    EXPECT_EQ(std::get<std::uint64_t>(*values.find(side + count)), expected);
                }
            }
            EXPECT_EQ(bits(values.find("time_word")), std::bit_cast<std::uint64_t>(0.0625));
            if (target_value.has_value()) {
                EXPECT_EQ(bits(values.find("target")), std::bit_cast<std::uint64_t>(0.125));
                EXPECT_EQ(bits(values.find("target_error")), value("target_error"));
            } else {
                EXPECT_EQ(f.count("target_error"), 0u);
                EXPECT_TRUE(std::holds_alternative<std::monostate>(*values.find("target")));
                EXPECT_TRUE(std::holds_alternative<std::monostate>(*values.find("target_error")));
            }
        }
    };
    {
        SCOPED_TRACE("Quad4");
        check(ElementType::Quad4, quad_cut::quadSystem);
    }
    {
        SCOPED_TRACE("Triangle3");
        check(ElementType::Triangle3, quad_cut::triangleSystem);
    }
}

// The group finalised from its functionals' reads entered by hand
// (finalizeTwoSidedStage) is the record the evaluation of the system gives,
// bit for bit.
TEST(TwoSidedStages, OneGroupFinalisedFromItsReadsIsTheRecordTheEvaluationGives)
{
    auto s = twoSidedSystem(quad_cut::quadSystem, ElementType::Quad4, 0u, Real{0.125});
    const auto& system = *s.system;
    const auto declarations = twoSidedStageHistory(system).declarations();
    ASSERT_EQ(declarations.size(), 1u);
    const auto& declaration = declarations[0];
    const auto state = twoSidedState(system);
    const auto comm = systems::activeCollectiveCommunicator(system);
    const auto texts = twoSidedTexts().evaluation;
    const auto evaluated = evaluateTwoSidedStages(system, declarations, state, levelOfStep(0.0625), comm, texts);
    ASSERT_EQ(evaluated.size(), 1u);

    // Each read by its channel: an integral, a point count, a largest value or a count of a sign census (the rest
    // of the points for neither); a vector by its components.
    const auto f = twoSidedFunctionalValues(system, declaration, state, levelOfStep(0.0625));
    RecordValues sums;
    sums.set("trace_points", f.at("trace_points").point_count);
    for (const char* name : {"trace_measure", "jump_sq", "normal_sq", "tangential_sq", "flux_minus", "flux_plus",
                             "law_work", "step_work", "target_error"}) {
        sums.set(name, f.at(name).value);
    }
    for (const std::string side : {"minus", "plus"}) {
        sums.set(side + ".points", f.at(side + ".points").point_count);
        sums.set(side + ".measure", f.at(side + ".measure").value);
        sums.set(side + ".integral", std::vector<Real>{f.at(side + ".integral.0").value, f.at(side + ".integral.1").value,
                                                       f.at(side + ".integral.2").value});
        sums.set(side + ".max_sq", *f.at(side + ".max_sq").maximum);
        sums.set(side + ".above", f.at(side + ".above").sign_counts->above);
        sums.set(side + ".below", f.at(side + ".below").sign_counts->below);
        const auto& neither = f.at(side + ".neither");
        sums.set(side + ".neither", neither.point_count - neither.sign_counts->above - neither.sign_counts->below);
    }
    const auto flags = systems::gatherCheckStepFlags(*declaration.evaluation_catalogue);
    const auto record = finalizeTwoSidedStage(declaration, flags, s.snapshot->revision(), s.snapshot->localMeshRevision(),
                                              std::move(sums), 0.0625);
    const auto revision_words = [](const interfaces::LevelSetGeometryRevision& revision) {
        CanonicalWords words;
        interfaces::appendLevelSetGeometryRevisionWords(words, revision);
        return words;
    };
    EXPECT_EQ(revision_words(record.geometry_revision), revision_words(evaluated[0].geometry_revision));
    EXPECT_EQ(record.geometry_revision.snapshot_revision_key, evaluated[0].geometry_revision.snapshot_revision_key);
    EXPECT_EQ(record.local_mesh_revision, evaluated[0].local_mesh_revision);
    ASSERT_EQ(record.values.size(), evaluated[0].values.size());
    const auto same_bits = [](const std::vector<RecordValue>& a, const std::vector<RecordValue>& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i].index() != b[i].index()) {
                return false;
            }
            if (const auto* x = std::get_if<Real>(&a[i])) {
                if (std::bit_cast<std::uint64_t>(*x) != std::bit_cast<std::uint64_t>(std::get<Real>(b[i]))) {
                    return false;
                }
            } else if (const auto* v = std::get_if<std::vector<Real>>(&a[i])) {
                const auto& w = std::get<std::vector<Real>>(b[i]);
                if (v->size() != w.size()) {
                    return false;
                }
                for (std::size_t k = 0; k < v->size(); ++k) {
                    if (std::bit_cast<std::uint64_t>((*v)[k]) != std::bit_cast<std::uint64_t>(w[k])) {
                        return false;
                    }
                }
            } else if (!(a[i] == b[i])) {
                return false;
            }
        }
        return true;
    };
    EXPECT_TRUE(same_bits(record.values, evaluated[0].values));
    EXPECT_TRUE(same_bits(record.sides[0], evaluated[0].sides[0]));
    EXPECT_TRUE(same_bits(record.sides[1], evaluated[0].sides[1]));
}

// The two-sided groups are one record store attachment of the FE system:
// created on first use, shared by every handle, empty in the read-only view
// before that; a discarded attempt clears the pending group and ends the
// transaction.
TEST(TwoSidedStages, AreOneRecordStoreOfTheSystemCreatedOnFirstUse)
{
    systems::FESystem system(std::make_shared<forms::test::SingleTetraMeshAccess>());
    const systems::FESystem& view = system;
    EXPECT_EQ(view.findAttachment<TwoSidedStageStore>(), nullptr);
    EXPECT_TRUE(twoSidedStageHistory(view).declarations().empty());
    EXPECT_TRUE(twoSidedStageHistory(view).history().empty());

    auto history = twoSidedStageHistory(system);   // creates the store
    EXPECT_NE(view.findAttachment<TwoSidedStageStore>(), nullptr);
    EXPECT_TRUE(history.pending().empty());

    systems::AcceptedStageRecords groups(system.attachment<TwoSidedStageStore>().groups);
    groups.beginTransaction();
    groups.stagePending({TwoSidedStageRecord{}});
    EXPECT_EQ(history.pending().size(), 1u);
    EXPECT_EQ(twoSidedStageHistory(view).pending().size(), 1u);

    history.discardPending();
    EXPECT_TRUE(twoSidedStageHistory(view).pending().empty());
    EXPECT_FALSE(groups.transactionActive());
    EXPECT_TRUE(twoSidedStageHistory(view).history().empty());
}

// The evaluation's collective refusals, its one agreed refusal of a failure
// of the evaluation of the group's functionals, and the evaluation
// catalogue's own refusal of a sum that is not finite.
TEST(TwoSidedStages, TheEvaluationRefusesWithItsTexts)
{
    auto s = twoSidedSystem(quad_cut::quadSystem, ElementType::Quad4, 0u);
    const auto& system = *s.system;
    const auto declarations = twoSidedStageHistory(system).declarations();
    const auto comm = systems::activeCollectiveCommunicator(system);
    const auto texts = twoSidedTexts().evaluation;
    const auto state = twoSidedState(system);
    const auto evaluate = [&](std::span<const TwoSidedStageDeclaration> declared, std::span<const Real> at, Real word) {
        return twoSidedRefusal(
            [&] { (void)evaluateTwoSidedStages(system, declared, at, levelOfStep(word), comm, texts); });
    };
    const std::string failed = "evaluation failed 107";
    EXPECT_EQ(evaluate(declarations, state, 0.0625), "accepted");
    EXPECT_TRUE(evaluateTwoSidedStages(system, {}, state, levelOfStep(0.0625), comm, texts).empty());
    EXPECT_EQ(evaluate(declarations, {}, 0.0625), "inputs differ");
    // A time word that applies must be positive and finite.
    EXPECT_EQ(evaluate(declarations, state, 0.0), failed);
    EXPECT_EQ(evaluate(declarations, state, std::numeric_limits<Real>::infinity()), failed);
    // An interface whose snapshot the context does not hold.
    auto elsewhere = declarations[0];
    elsewhere.interface.isovalue = 0.5;
    const std::array<TwoSidedStageDeclaration, 1> missing{elsewhere};
    EXPECT_EQ(evaluate(missing, state, 0.0625), "no snapshot for 107");
    // A sum that is not finite: the evaluation catalogue's finite-only step refuses it after the evaluation.
    std::vector<Real> large = state;
    for (auto& x : large) x *= 1.0e200;
    EXPECT_EQ(evaluate(declarations, large, 0.0625), "a sum is not finite");
    // The check-step flags are those gathered at install: an installed
    // declaration's copy with an equal evaluation catalogue is evaluated, one
    // with another catalogue is a local defect, refused with the agreed text.
    auto equal_catalogue = declarations[0];
    equal_catalogue.evaluation_catalogue =
        std::make_shared<const RecordCatalogue>(*declarations[0].evaluation_catalogue);
    const std::array<TwoSidedStageDeclaration, 1> equal{equal_catalogue};
    EXPECT_EQ(evaluate(equal, state, 0.0625), "accepted");
    auto other_catalogue = declarations[0];
    auto changed = *declarations[0].evaluation_catalogue;
    changed.subject = "another evaluation";
    other_catalogue.evaluation_catalogue = std::make_shared<const RecordCatalogue>(std::move(changed));
    const std::array<TwoSidedStageDeclaration, 1> other{other_catalogue};
    EXPECT_EQ(evaluate(other, state, 0.0625), failed);
    // A declaration whose prefix names no declared functional: an always-present channel has none.
    auto unprefixed = declarations[0];
    unprefixed.prefix = "elsewhere.";
    const std::array<TwoSidedStageDeclaration, 1> undeclared{unprefixed};
    EXPECT_EQ(evaluate(undeclared, state, 0.0625), failed);
    // A declaration without its record catalogue, and one with a coefficient
    // whose reals the words cannot read: the group's words are read without
    // either defect (no reals; the reals before that coefficient), so the
    // sampling body is reached and its agreed inputs refuse the defect with
    // the agreed text.
    auto uncatalogued = declarations[0];
    uncatalogued.catalogue = nullptr;
    const std::array<TwoSidedStageDeclaration, 1> without_catalogue{uncatalogued};
    EXPECT_EQ(evaluate(without_catalogue, state, 0.0625), failed);
    auto unreadable = declarations[0];
    unreadable.coefficients[gain] = params::Value{std::string("gain")};
    const std::array<TwoSidedStageDeclaration, 1> unreadable_coefficient{unreadable};
    EXPECT_EQ(evaluate(unreadable_coefficient, state, 0.0625), failed);
    // A mesh whose revisions moved after the snapshot: the snapshot is stale,
    // refused with the agreed text.
    s.mesh->enableRevisionTracking(99u, 98u, 97u, 96u);
    EXPECT_EQ(evaluate(declarations, state, 0.0625), "snapshot stale 107");
}

/// An issued backward-Euler-like level of attempt 0 of step 1 at the live
/// mesh of @p system, with nonzero revisions.
systems::OperatorStageMeasurementMetadata twoSidedLevel(const systems::FESystem& system)
{
    auto level = ts_test::issuedEndpointLevel(timestepping::SchemeKind::BackwardEuler);
    level.state_revision = 31u;
    level.rate_revision = 32u;
    level.expected_stage_geometry = systems::record_support::captureOperatorStageGeometry(system.meshAccess());
    return level;
}

/// One aggregation report per slot of @p record's declaration, certifying its
/// geometry revision.
std::vector<constraints::SmallCutAggregationRefreshReport> twoSidedReports(const TwoSidedStageRecord& record)
{
    std::vector<constraints::SmallCutAggregationRefreshReport> reports;
    for (const auto& slot : record.declaration.fields) {
        constraints::SmallCutAggregationRefreshReport report;
        report.field = slot.requirement.field;
        report.active_side = slot.requirement.interface_side == assembly::FieldEvaluationSide::Plus ? Side::Positive
                                                                                                    : Side::Negative;
        report.interface_marker = record.declaration.interface.interface_marker;
        const auto& revision = record.geometry_revision;
        auto& identity = report.geometry_identity;
        identity.kind = constraints::SmallCutAggregationGeometryIdentityKind::AuthoritativeLevelSetSnapshot;
        identity.available = true;
        identity.communicator_fingerprint_consensus_validated = true;
        identity.source_id = revision.source_id;
        identity.domain_id = revision.domain_id;
        identity.interface_marker = revision.interface_marker;
        identity.isovalue = revision.isovalue;
        identity.source_layout_revision = revision.source_layout_revision;
        identity.source_value_revision = revision.source_value_revision;
        identity.quadrature_policy_key = revision.quadrature_policy_key;
        identity.snapshot_revision_key = revision.snapshot_revision_key;
        identity.distributed_mesh_geometry_revision = revision.mesh_geometry_revision;
        identity.distributed_mesh_topology_revision = revision.mesh_topology_revision;
        identity.distributed_ownership_revision = revision.ownership_revision;
        identity.distributed_numbering_revision = revision.numbering_revision;
        identity.canonical_fingerprint = 700u;
        const auto field = static_cast<std::size_t>(slot.requirement.field);
        report.summary.canonical_feature_class_fingerprint = 800u + field;
        report.summary.canonical_slave_set_fingerprint = 900u + field;
        report.summary.maximum_root_path_length = 4u;
        report.summary.maximum_observed_root_path = 2u;
        report.summary.maximum_reference_extrapolation_distance = 1.5;
        report.summary.maximum_observed_reference_extrapolation = 0.25;
        report.summary.maximum_absolute_coefficient = 8.0;
        report.summary.maximum_observed_absolute_coefficient = 1.25;
        report.summary.maximum_row_l1_norm = 12.0;
        report.summary.maximum_observed_row_l1_norm = 2.0;
        report.summary.canonical_candidate_vertices = 2u + field;
        report.summary.canonical_rooted_candidate_vertices = 2u + field;
        report.summary.canonical_owned_aggregate_dofs = 5u + field;
        report.summary.canonical_active_feature_count = 1u;
        report.summary.canonical_rooted_active_feature_count = 1u;
        reports.push_back(std::move(report));
    }
    return reports;
}

// Staging, the two bindings and the commit: one record per declaration at
// the issued level, its audit and its solve evidence bound, published and
// printed through the owner's layout; an identical replay publishes nothing.
TEST(TwoSidedStages, StagingBindingAndCommitPublishAndPrintTheRecord)
{
    auto s = twoSidedSystem(quad_cut::quadSystem, ElementType::Quad4, kAudit | kEvidence);
    auto& system = *s.system;
    auto history = twoSidedStageHistory(system);
    const auto state = twoSidedState(system);
    const auto comm = systems::activeCollectiveCommunicator(system);
    const auto level = twoSidedLevel(system);
    const auto evaluate = [&] {
        return evaluateTwoSidedStages(system, history.declarations(), state, level, comm, twoSidedTexts().evaluation);
    };
    auto records = evaluate();
    ASSERT_EQ(records.size(), 1u);
    // Staging refusals: a level that is not observed, a record of another snapshot.
    auto unobserved = level;
    unobserved.capabilities.observation_available = false;
    EXPECT_EQ(twoSidedRefusal([&] { history.stage(unobserved, records); }), "stage invalid");
    auto other_snapshot = records;
    other_snapshot[0].geometry_revision.snapshot_revision_key += 1u;
    EXPECT_EQ(twoSidedRefusal([&] { history.stage(level, other_snapshot); }), "stage supplied state");
    // A side row whose weighted measure is off by far more than the tolerance.
    auto bad_row = records;
    {
        RecordValues values;
        systems::setRowValues(values, *records[0].declaration.catalogue, records[0].sides[0], {},
                              std::string_view("minus"));
        values.set("minus.weighted", 1.0e6);
        bad_row[0].sides[0] =
            systems::rowFromValues<RecordValue>(*records[0].declaration.catalogue, values, {}, std::string_view("minus"));
    }
    EXPECT_EQ(twoSidedRefusal([&] { history.stage(level, bad_row); }), "a side's weighted measure is inconsistent");
    EXPECT_TRUE(history.pending().empty());
    // Staged.
    EXPECT_EQ(twoSidedRefusal([&] { history.stage(level, records); }), "accepted");
    ASSERT_EQ(history.pending().size(), 1u);
    EXPECT_EQ(history.pending()[0].stage, level);
    // The audit: refusals, then bound.
    const auto& pending = history.pending()[0];
    const auto raw = twoSidedPhaseIntegralState(pending, pending.stage.state_revision);
    EXPECT_EQ(raw.sides[0].coefficient, 1.5);
    EXPECT_EQ(raw.sides[1].coefficient, 0.75);
    // A phase-integral channel that is absent is refused, not read as zeros.
    auto no_integral = pending;
    {
        RecordValues values;
        systems::setRowValues(values, *pending.declaration.catalogue, pending.sides[1], {}, std::string_view("plus"));
        values.setAbsent("plus.integral");
        no_integral.sides[1] =
            systems::rowFromValues<RecordValue>(*pending.declaration.catalogue, values, {}, std::string_view("plus"));
    }
    EXPECT_EQ(twoSidedRefusal([&] { (void)twoSidedPhaseIntegralState(no_integral, 77u); }),
              "A two-sided record's phase-integral channel 'plus.integral' is absent or does not hold 3 components.");
    const auto audit = auditPhaseIntegral(pending.declaration.interface.interface_marker, raw,
                                          twoSidedPhaseIntegralState(pending, 77u), 1.0e-8,
                                          twoSidedTexts().audit_texts);
    EXPECT_TRUE(audit.satisfied);
    EXPECT_EQ(twoSidedRefusal([&] { history.bindPhaseIntegralAudits({}); }), "audit coverage");
    // The audit binds only once the raw state, the group at the endpoint
    // before maintenance, is kept: refusals, then kept (here the stage's
    // state and revision, as under an integrator that observes the end).
    EXPECT_EQ(twoSidedRefusal([&] { history.bindPhaseIntegralAudits(std::span(&audit, 1u)); }), "audit coverage");
    EXPECT_EQ(twoSidedRefusal([&] { history.stagePreMaintenanceEndpoint({}, 31u); }), "audit coverage");
    EXPECT_EQ(twoSidedRefusal([&] { history.stagePreMaintenanceEndpoint(records, 0u); }), "audit coverage");
    EXPECT_EQ(twoSidedRefusal([&] { history.stagePreMaintenanceEndpoint(other_snapshot, 31u); }), "audit mismatch");
    EXPECT_FALSE(history.pending()[0].pre_maintenance_endpoint.has_value());
    EXPECT_EQ(twoSidedRefusal([&] { history.stagePreMaintenanceEndpoint(records, 31u); }), "accepted");
    ASSERT_TRUE(history.pending()[0].pre_maintenance_endpoint.has_value());
    EXPECT_EQ(history.pending()[0].pre_maintenance_endpoint->algebraic_revision, 31u);
    for (std::size_t side = 0; side < 2u; ++side) {
        const auto& kept = history.pending()[0].pre_maintenance_endpoint->sides[side];
        EXPECT_EQ(kept.measure, raw.sides[side].measure);
        EXPECT_EQ(kept.integral, raw.sides[side].integral);
    }
    EXPECT_EQ(twoSidedRefusal([&] { history.stagePreMaintenanceEndpoint(records, 31u); }), "audit bound");
    auto foreign = audit;
    foreign.raw_algebraic_revision += 1u;
    EXPECT_EQ(twoSidedRefusal([&] { history.bindPhaseIntegralAudits(std::span(&foreign, 1u)); }), "audit mismatch");
    EXPECT_EQ(twoSidedRefusal([&] { history.bindPhaseIntegralAudits(std::span(&audit, 1u)); }), "accepted");
    EXPECT_EQ(twoSidedRefusal([&] { history.bindPhaseIntegralAudits(std::span(&audit, 1u)); }), "audit bound");
    // The solve evidence: refusals, then bound.
    const timestepping::AcceptedSolveTelemetry telemetry{
        .nonlinear = {.converged = true,
                      .iterations = 3,
                      .outer_iterations = 1,
                      .inner_iterations_total = 3,
                      .initial_residual_norm = 2.0,
                      .final_residual_norm = 1.0e-9,
                      .reason = "converged"},
        .linear = {.converged = true,
                   .numerical_breakdown = false,
                   .iterations = 17,
                   .initial_residual_norm = 1.0,
                   .final_residual_norm = 2.0e-10,
                   .relative_residual = 2.0e-10,
                   .blockschur_outer_iterations = 6,
                   .blockschur_primary_solve_calls = 6,
                   .blockschur_primary_iterations = 12,
                   .blockschur_schur_solve_calls = 6,
                   .blockschur_schur_iterations = 9,
                   .reason = "relative residual target reached"}};
    const auto reports = twoSidedReports(pending);
    EXPECT_EQ(twoSidedRefusal([&] { history.bindSolveEvidence(telemetry, std::span(reports).first(3u)); }),
              "evidence incomplete");
    auto stranger = reports;
    stranger[1].field = 4;
    EXPECT_EQ(twoSidedRefusal([&] { history.bindSolveEvidence(telemetry, stranger); }), "evidence unexpected field");
    auto wrong_side = reports;
    wrong_side[0].active_side = Side::Positive;
    EXPECT_EQ(twoSidedRefusal([&] { history.bindSolveEvidence(telemetry, wrong_side); }), "evidence duplicate");
    const auto bound = twoSidedRefusal([&] { history.bindSolveEvidence(telemetry, reports); });
    ASSERT_EQ(bound, "accepted");
    const auto& evidence = *history.pending()[0].solve_evidence;
    EXPECT_EQ(evidence.sides[0].aggregation.size(), 2u);
    EXPECT_EQ(evidence.sides[1].aggregation.size(), 2u);
    EXPECT_EQ(evidence.sides[0].stabilization.coefficient, 0.25);
    EXPECT_EQ(evidence.sides[1].stabilization.work_reason, "shared operator");
    EXPECT_EQ(evidence.sides[0].linear_reason, "shared solve");
    // The commit prints the record through the owner's layout.
    ::testing::internal::CaptureStdout();
    history.commitAccepted(level.prospective_accepted_step, level.step_end_time, level.dt);
    const auto lines = FE::test::capturedLogLines(::testing::internal::GetCapturedStdout());
    ASSERT_EQ(history.history().size(), 1u);
    EXPECT_TRUE(history.pending().empty());
    ASSERT_EQ(lines.size(), 1u);
    EXPECT_NE(lines[0].find("accepted_step=1"), std::string::npos) << lines[0];
    EXPECT_NE(lines[0].find("interface_marker=107"), std::string::npos) << lines[0];
    EXPECT_NE(lines[0].find("audited=true"), std::string::npos) << lines[0];
    EXPECT_NE(lines[0].find("evidenced=true"), std::string::npos) << lines[0];
    EXPECT_NE(lines[0].find("dofs=5"), std::string::npos) << lines[0];
    // The record's named values.
    const auto values = twoSidedStageRecordValues(history.history()[0], 1u);
    EXPECT_EQ(std::get<std::uint64_t>(*values.find("audit.raw_algebraic_revision")), 31u);
    EXPECT_EQ(std::get<std::uint64_t>(*values.find("u_plus.aggregate_dofs")), 7u);
    // A replay of the same step with the same record publishes nothing.
    records = evaluate();
    history.stage(level, records);
    history.stagePreMaintenanceEndpoint(records, 31u);
    history.bindPhaseIntegralAudits(std::span(&audit, 1u));
    history.bindSolveEvidence(telemetry, reports);
    ::testing::internal::CaptureStdout();
    history.commitAccepted(level.prospective_accepted_step, level.step_end_time, level.dt);
    const auto replay = FE::test::capturedLogLines(::testing::internal::GetCapturedStdout());
    EXPECT_TRUE(replay.empty());
    EXPECT_EQ(history.history().size(), 1u);
    // A replay of the step with another record is refused.
    auto other_state = state;
    other_state.front() += 1.0;
    const auto other_records =
        evaluateTwoSidedStages(system, history.declarations(), other_state, level, comm, twoSidedTexts().evaluation);
    history.stage(level, other_records);
    history.stagePreMaintenanceEndpoint(other_records, 31u);
    const auto other_raw = twoSidedPhaseIntegralState(history.pending()[0], history.pending()[0].stage.state_revision);
    const auto other_audit = auditPhaseIntegral(107, other_raw, twoSidedPhaseIntegralState(history.pending()[0], 77u),
                                                1.0e-8, twoSidedTexts().audit_texts);
    history.bindPhaseIntegralAudits(std::span(&other_audit, 1u));
    history.bindSolveEvidence(telemetry, twoSidedReports(history.pending()[0]));
    EXPECT_EQ(twoSidedRefusal([&] {
                  history.commitAccepted(level.prospective_accepted_step, level.step_end_time, level.dt);
              }),
              "replay differs");
    history.discardPending();
    // A discarded candidate leaves no pending group.
    history.stage(level, evaluate());
    history.discardPending();
    EXPECT_TRUE(history.pending().empty());
}

// The phase-integral audit compares one time level, the attempt's endpoint
// before and after maintenance.  At a level whose stage lies inside the step
// the group is staged at the stage; the audit's raw state is the group at the
// endpoint before maintenance, on its own snapshot and with its own revision.
// A maintenance step that leaves the audited field unchanged is satisfied;
// the comparison of the staged stage with the corrected endpoint, two time
// levels, is not, and an audit whose raw state is the staged stage no longer
// binds.
TEST(TwoSidedStages, ThePhaseIntegralAuditComparesTheEndpointBeforeAndAfterMaintenance)
{
    auto s = twoSidedSystem(quad_cut::quadSystem, ElementType::Quad4, kAudit);
    auto& system = *s.system;
    auto history = twoSidedStageHistory(system);
    const auto comm = systems::activeCollectiveCommunicator(system);
    auto level = ts_test::issuedParameterLevel(0.5);
    level.state_revision = 31u;
    level.rate_revision = 32u;
    level.expected_stage_geometry = systems::record_support::captureOperatorStageGeometry(system.meshAccess());
    ASSERT_LT(level.state_time, level.step_end_time);
    // The attempt's endpoint, and a stage state that differs from it.
    const auto endpoint = twoSidedState(system);
    auto stage_state = endpoint;
    for (auto& value : stage_state) {
        value *= 0.5;
    }
    history.stage(level,
                  evaluateTwoSidedStages(system, history.declarations(), stage_state, level, comm,
                                         twoSidedTexts().evaluation));
    ASSERT_EQ(history.pending().size(), 1u);
    svmp::FE::test::MaintainingConfiguration maintaining(s.interface_marker);
    const std::array requests{maintaining.request()};
    const PhaseIntegralBatchTexts batch_texts{.pending_incomplete = "pending incomplete",
                                              .no_unique_request = "no unique request",
                                              .tolerance_invalid = "tolerance invalid",
                                              .preparation_phase = "test/audit preparation",
                                              .evaluation_phase = "test/audit evaluation"};
    // Without the raw state there is no audit.
    EXPECT_EQ(twoSidedRefusal([&] {
                  (void)auditTwoSidedPhaseIntegrals(system, requests, endpoint, 62u, comm, batch_texts);
              }),
              "pending incomplete");
    // The raw state: the group at the endpoint before maintenance (revision 61).
    const auto before = evaluateAuditedTwoSidedStages(system, endpoint, comm);
    ASSERT_EQ(before.size(), 1u);
    EXPECT_EQ(before[0].geometry_revision.snapshot_revision_key, s.revision());
    {
        // At the endpoint the group's functionals are evaluated at the clock of the attempt's end with the step
        // deltat_eff() takes at the staged level (systems::evaluateFunctionalForms), and the record holds them.
        const Real step = systems::operatorStageEffectiveTimeStep(level);
        const auto& declaration = history.declarations()[0];
        std::vector<forms::FormExpr> forms;
        std::vector<std::string> names;
        for (const auto& functional : systems::functionalForms(system)) {
            if (functional.name.starts_with(declaration.prefix)) {
                forms.push_back(functional.form);
                names.push_back(functional.name.substr(declaration.prefix.size()));
            }
        }
        systems::SystemStateView view;
        view.time = level.step_end_time;
        view.dt = step;
        view.u = endpoint;
        const auto direct = systems::evaluateFunctionalForms(system, forms, view, comm);
        RecordValues values;
        systems::setRowValues(values, *declaration.catalogue, before[0].values);
        const auto bits = [](Real x) { return std::bit_cast<std::uint64_t>(x); };
        EXPECT_EQ(bits(std::get<Real>(*values.find("time_word"))), bits(step));
        std::size_t compared = 0u;
        for (std::size_t i = 0; i < names.size(); ++i) {
            if (names[i] == "jump_sq" || names[i] == "step_work" || names[i] == "law_work") {
                SCOPED_TRACE(names[i]);
                EXPECT_EQ(bits(std::get<Real>(*values.find(names[i]))), bits(direct[i].value));
                ++compared;
            }
        }
        EXPECT_EQ(compared, 3u);
    }
    history.stagePreMaintenanceEndpoint(before, 61u);
    // Maintenance left the field unchanged: the corrected endpoint (revision 62).
    const auto audits = auditTwoSidedPhaseIntegrals(system, requests, endpoint, 62u, comm, batch_texts);
    ASSERT_EQ(audits.size(), 1u);
    EXPECT_TRUE(audits[0].satisfied);
    EXPECT_EQ(audits[0].raw_algebraic_revision, 61u);
    EXPECT_EQ(audits[0].corrected_algebraic_revision, 62u);
    for (const auto& side : audits[0].sides) {
        EXPECT_EQ(side.delta_norm, 0.0);
        EXPECT_GT(std::abs(side.raw_integral[0]), 0.0);
    }
    // The two-level comparison: the staged stage against the same corrected endpoint.
    const auto& staged = history.pending()[0];
    const auto stage_raw = twoSidedPhaseIntegralState(staged, staged.stage.state_revision);
    const auto corrected = twoSidedPhaseIntegralState(before[0], 62u);
    const auto tolerance = maintaining.transport.conservative_phase.phase_integral_relative_tolerance;
    const auto two_levels =
        auditPhaseIntegral(s.interface_marker, stage_raw, corrected, tolerance, twoSidedTexts().audit_texts);
    EXPECT_FALSE(two_levels.satisfied);
    // A satisfied audit whose raw state is the staged stage does not bind.
    const auto of_the_stage = auditPhaseIntegral(s.interface_marker, stage_raw,
                                                 twoSidedPhaseIntegralState(staged, 62u), tolerance,
                                                 twoSidedTexts().audit_texts);
    ASSERT_TRUE(of_the_stage.satisfied);
    EXPECT_EQ(twoSidedRefusal([&] { history.bindPhaseIntegralAudits(std::span(&of_the_stage, 1u)); }),
              "audit mismatch");
    // The one-level audit binds and is published with the endpoint's revision.
    EXPECT_EQ(twoSidedRefusal([&] { history.bindPhaseIntegralAudits(audits); }), "accepted");
    history.commitAccepted(level.prospective_accepted_step, level.step_end_time, level.dt);
    ASSERT_EQ(history.history().size(), 1u);
    const auto values = twoSidedStageRecordValues(history.history()[0], 1u);
    EXPECT_EQ(std::get<std::uint64_t>(*values.find("audit.raw_algebraic_revision")), 61u);
    EXPECT_EQ(std::get<std::uint64_t>(*values.find("audit.corrected_algebraic_revision")), 62u);
}

// The participant: armed by declarations under an integrator that observes
// every attempt, refused when it does not; it stages the declared groups at
// a ready stage.
TEST(TwoSidedStages, TheParticipantArmsOnDeclarationsAndAnObservingIntegrator)
{
    auto s = twoSidedSystem(quad_cut::quadSystem, ElementType::Quad4, kAudit);
    auto& system = *s.system;
    const TwoSidedStageParticipantTexts texts{.coverage_differs = "coverage differs",
                                              .support_differs = "support differs",
                                              .unsupported = "unsupported",
                                              .readiness = {.local = "not ready", .remote = "another not ready"},
                                              .preparation_phase = "test/preparation",
                                              .capture_phase = "test/capture",
                                              .capture_not_one_shot = "not one shot",
                                              .evidence_missing = "evidence missing"};
    timestepping::CandidateStageContext context{.system = &system};
    context.run.transient_scheme.stage_capabilities = ts_test::issuedRow(timestepping::SchemeKind::BackwardEuler).capabilities;
    const TwoSidedStageParticipant participant(context, texts);
    EXPECT_TRUE(participant.armed());
    EXPECT_TRUE(participant.auditsPhaseIntegrals());
    EXPECT_EQ(participant.hooks(), timestepping::StepHook::CandidateStage);
    EXPECT_EQ(participant.stateSize(), system.dofHandler().getNumDofs());
    auto unobserved = context;
    unobserved.run.transient_scheme.stage_capabilities = ts_test::issuedRow(timestepping::SchemeKind::BDF2).capabilities;
    EXPECT_EQ(twoSidedRefusal([&] { (void)TwoSidedStageParticipant(unobserved, texts); }), "unsupported");
    // Without declarations it is not armed under any integrator.
    auto plain = quad_cut::quadSystem([](systems::FESystem& plain_system) {
        addTwoSidedFields(plain_system, ElementType::Quad4);
        plain_system.setup();
    });
    unobserved.system = plain.system.get();
    const TwoSidedStageParticipant idle(unobserved, texts);
    EXPECT_FALSE(idle.armed());
    EXPECT_EQ(idle.hooks(), timestepping::StepHook::None);
    // The evidence is bound only after a capture.
    timestepping::NewtonReport report;
    TwoSidedStageParticipant fresh(context, texts);
    EXPECT_EQ(twoSidedRefusal([&] { fresh.bindCandidateEvidence(report); }), "evidence missing");
}

} // namespace
} // namespace svmp::FE::level_set::test
