/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/AcceptedInterfaceRecords.h"

#include "Assembly/CutIntegrationContext.h"
#include "Core/FEException.h"
#include "Forms/FormExpr.h"
#include "Interfaces/LevelSetInterfaceDomain.h"
#include "LevelSet/LevelSetConservativePhaseWorkflow.h"
#include "LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h"
#include "Spaces/FunctionSpace.h"
#include "Systems/FESystem.h"
#include "Systems/FunctionalFormEvaluator.h"
#include "Systems/FunctionalForms.h"
#include "Systems/SnapshotFieldAccess.h"
#include "Systems/SystemCollectives.h"
#include "TimeStepping/StepIntegration.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace svmp {
namespace FE {
namespace level_set {

namespace {

using systems::RecordCatalogue;

/// Real 0 written as +0, so that -0 and +0 have one word.
Real canonicalZero(Real value) noexcept
{
    return value == Real{0.0} ? Real{0.0} : value;
}

void appendRealWord(CanonicalWords& words, Real value)
{
    appendCanonicalReal(words, canonicalZero(value));
}

/// The words of one parameter value: its kind, then its contents.
void appendValueWords(CanonicalWords& words, const params::Value& value)
{
    appendCanonicalWord(words, static_cast<std::uint64_t>(value.index()));
    std::visit(
        [&words](const auto& held) {
            using T = std::decay_t<decltype(held)>;
            if constexpr (std::is_same_v<T, Real>) {
                appendRealWord(words, held);
            } else if constexpr (std::is_same_v<T, int>) {
                appendCanonicalSignExtended(words, held);
            } else if constexpr (std::is_same_v<T, bool>) {
                appendCanonicalBool(words, held);
            } else if constexpr (std::is_same_v<T, params::Vector3>) {
                for (const Real x : held) appendRealWord(words, x);
            } else if constexpr (std::is_same_v<T, params::Matrix3x3>) {
                for (const auto& row : held) {
                    for (const Real x : row) appendRealWord(words, x);
                }
            } else if constexpr (std::is_same_v<T, std::string>) {
                appendCanonicalString(words, held);
            } else if constexpr (std::is_same_v<T, std::vector<Real>>) {
                appendCanonicalSequence(words, held, appendRealWord);
            } else if constexpr (std::is_same_v<T, params::DenseMatrix>) {
                appendCanonicalWord(words, static_cast<std::uint64_t>(held.rows));
                appendCanonicalWord(words, static_cast<std::uint64_t>(held.cols));
                appendCanonicalSequence(words, held.data, appendRealWord);
            } else {
                throw std::invalid_argument("A declared coefficient holds an object, which has no canonical words.");
            }
        },
        value);
}

void appendCoefficientWords(CanonicalWords& words, std::span<const std::optional<params::Value>> values)
{
    appendCanonicalSequence(words, values, [](CanonicalWords& out, const std::optional<params::Value>& value) {
        (void)appendCanonicalOptional(out, value, appendValueWords);
    });
}

/// A parameter value as a record value: a real, an integer, a boolean or a
/// text as itself, every other kind as its reals in order.
RecordValue recordValueOf(const params::Value& value)
{
    return std::visit(
        [](const auto& held) -> RecordValue {
            using T = std::decay_t<decltype(held)>;
            if constexpr (std::is_same_v<T, Real>) {
                return RecordValue(std::in_place_type<Real>, held);
            } else if constexpr (std::is_same_v<T, int>) {
                return RecordValue(std::in_place_type<std::int64_t>, held);
            } else if constexpr (std::is_same_v<T, bool>) {
                return RecordValue(std::in_place_type<bool>, held);
            } else if constexpr (std::is_same_v<T, std::string>) {
                return RecordValue(std::in_place_type<std::string>, held);
            } else if constexpr (std::is_same_v<T, params::Vector3> || std::is_same_v<T, std::vector<Real>>) {
                return RecordValue(std::in_place_type<std::vector<Real>>, held.begin(), held.end());
            } else if constexpr (std::is_same_v<T, params::Matrix3x3>) {
                std::vector<Real> reals;
                for (const auto& row : held) reals.insert(reals.end(), row.begin(), row.end());
                return RecordValue(std::in_place_type<std::vector<Real>>, std::move(reals));
            } else if constexpr (std::is_same_v<T, params::DenseMatrix>) {
                return RecordValue(std::in_place_type<std::vector<Real>>, held.data);
            } else {
                throw std::invalid_argument("A declared coefficient holds an object, which has no record value.");
            }
        },
        value);
}

const RecordCatalogue& catalogueOf(const FunctionalGroupDeclaration& declaration)
{
    if (!declaration.catalogue) {
        throw std::invalid_argument("A functional group declaration has no record catalogue.");
    }
    return *declaration.catalogue;
}

const GroupBoundaryDeclaration* declaredBoundary(const FunctionalGroupDeclaration& declaration, int marker) noexcept
{
    for (const auto& boundary : declaration.boundaries) {
        if (boundary.marker == marker) {
            return &boundary;
        }
    }
    return nullptr;
}

bool stageBoundary(const RecordCatalogue& catalogue, const GroupBoundaryDeclaration& boundary) noexcept
{
    return (boundary.tags & catalogue.stage_boundary_tags) != 0u;
}

/// The field slot of @p declaration named @p name, or nullptr.
const FieldSlot* namedSlot(const FunctionalGroupDeclaration& declaration, std::string_view name) noexcept
{
    const auto slot = std::find_if(declaration.fields.begin(), declaration.fields.end(),
                                   [&](const FieldSlot& candidate) { return candidate.name == name; });
    return slot == declaration.fields.end() ? nullptr : &*slot;
}

/// Whether @p boundary needs the slot of @p need: the need names boundary
/// tags and the boundary carries all of them.
bool boundaryNeedsSlot(const systems::FieldSlotNeed& need, const GroupBoundaryDeclaration& boundary) noexcept
{
    return need.boundary_tags != 0u && (boundary.tags & need.boundary_tags) == need.boundary_tags;
}

/// The declared stage boundaries, in declaration order (ascending once installed).
std::vector<const GroupBoundaryDeclaration*> stageBoundaries(const FunctionalGroupDeclaration& declaration)
{
    const auto& catalogue = catalogueOf(declaration);
    std::vector<const GroupBoundaryDeclaration*> selected;
    for (const auto& boundary : declaration.boundaries) {
        if (stageBoundary(catalogue, boundary)) {
            selected.push_back(&boundary);
        }
    }
    return selected;
}

void setEffectiveValue(RecordValues& values, const std::string& name, const params::Spec& spec,
                       const std::optional<params::Value>& value)
{
    const auto effective = params::valueOrDefault(spec, value);
    if (effective.has_value()) {
        values.set(name, recordValueOf(*effective));
    } else {
        values.setAbsent(name);
    }
}

/// "declared.<switch name>" per switch bit and "declared.<key>" per coefficient.
void enterDeclaredGroupValues(RecordValues& values, const FunctionalGroupDeclaration& declaration,
                              const RecordCatalogue& catalogue)
{
    for (std::size_t bit = 0; bit < catalogue.switch_names.size(); ++bit) {
        values.set("declared." + catalogue.switch_names[bit], ((declaration.switches >> bit) & 1u) != 0u);
    }
    const auto& specs = catalogue.coefficient_specs;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const std::optional<params::Value> value =
            i < declaration.coefficients.size() ? declaration.coefficients[i] : std::nullopt;
        setEffectiveValue(values, "declared." + specs[i].key, specs[i], value);
    }
}

/// The boundary's names: marker, tags, "declared.<tag name>" and
/// "declared.<key>", each "<scope><name>" (tags and the declared values absent
/// when @p boundary is null).
void enterDeclaredBoundaryValues(RecordValues& values, const std::string& scope, int marker,
                                 const GroupBoundaryDeclaration* boundary, const RecordCatalogue& catalogue)
{
    values.set(scope + "marker", marker);
    if (boundary == nullptr) {
        values.setAbsent(scope + "tags");
    } else {
        values.set(scope + "tags", static_cast<std::uint64_t>(boundary->tags));
    }
    for (std::size_t bit = 0; bit < catalogue.tag_names.size(); ++bit) {
        const auto name = scope + "declared." + catalogue.tag_names[bit];
        if (boundary == nullptr) {
            values.setAbsent(name);
        } else {
            values.set(name, ((boundary->tags >> bit) & 1u) != 0u);
        }
    }
    const auto& specs = catalogue.boundary_coefficient_specs;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const auto name = scope + "declared." + specs[i].key;
        if (boundary == nullptr) {
            values.setAbsent(name);
            continue;
        }
        const std::optional<params::Value> value =
            i < boundary->coefficients.size() ? boundary->coefficients[i] : std::nullopt;
        setEffectiveValue(values, name, specs[i], value);
    }
}

/// The identity of a declaration: its interface, field slots, side,
/// selectors and owner.
void enterDeclarationIdentity(RecordValues& values, const FunctionalGroupDeclaration& declaration,
                              const RecordCatalogue& catalogue)
{
    values.set("interface_marker", declaration.interface.interface_marker)
        .set("level_set_field", declaration.interface.level_set_field);
    for (const auto& need : catalogue.slot_needs) {
        const auto* slot = namedSlot(declaration, need.slot);
        values.set(need.slot, slot == nullptr ? INVALID_FIELD_ID : slot->requirement.field);
    }
    values.set("active_side", static_cast<std::uint64_t>(declaration.active_side));
    for (const auto& selector : declaration.selectors) {
        values.set(selector.name, static_cast<std::uint64_t>(selector.value));
    }
    values.set("owner", declaration.owner);
}

std::string rowInstance(std::size_t row)
{
    return "row." + std::to_string(row) + ".";
}

/// Enters @p rows of @p catalogue (the instance channels, the declared values,
/// out_of_order) under "row.<i>." and as child rows of its instance_group, the
/// name list boundary_rows and the three counts.  @p stage_rows: a stage
/// block's rows, whose boundaries are the declared stage boundaries in order.
template <class Secant>
void enterBoundaryRows(RecordValues& values, std::span<const GroupBoundaryRow> rows,
                       const FunctionalGroupDeclaration& declaration, const RecordCatalogue& catalogue,
                       const RecordCatalogue& boundary_catalogue, bool stage_rows, Secant&& enter_secant)
{
    std::vector<const GroupBoundaryDeclaration*> declared;
    if (stage_rows) {
        declared = stageBoundaries(declaration);
    } else {
        for (const auto& boundary : declaration.boundaries) declared.push_back(&boundary);
    }
    std::vector<std::string> names;
    names.reserve(rows.size());
    std::uint64_t listed = 0u;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        const auto instance = rowInstance(i);
        const GroupBoundaryDeclaration* boundary = declaredBoundary(declaration, row.marker);
        if (boundary != nullptr && (!stage_rows || stageBoundary(boundary_catalogue, *boundary))) {
            ++listed;
        }
        const bool in_order = stage_rows ? (i < declared.size() && declared[i]->marker == row.marker)
                                         : (row.marker >= 0 && (i == 0u || rows[i - 1u].marker < row.marker));
        const auto out_of_order = static_cast<std::uint64_t>(in_order ? 0u : 1u);
        systems::setRowValues(values, catalogue, row.values, {}, instance);
        enterDeclaredBoundaryValues(values, instance, row.marker, boundary, boundary_catalogue);
        values.set(instance + "out_of_order", out_of_order);
        auto& child = values.addRow(catalogue.instance_group);
        systems::setRowValues(child, catalogue, row.values, {}, "");
        enterDeclaredBoundaryValues(child, {}, row.marker, boundary, boundary_catalogue);
        child.set("out_of_order", out_of_order);
        enter_secant(child, row.marker);
        names.push_back(instance);
    }
    values.setNames("boundary_rows", std::move(names));
    values.set("boundary_row_count", static_cast<std::uint64_t>(rows.size()))
        .set("declared_boundary_count", static_cast<std::uint64_t>(declared.size()))
        .set("listed_declared_boundary_count", listed);
}

const RecordCatalogue& stageCatalogueOf(const FunctionalGroupDeclaration& declaration)
{
    if (!declaration.stage_catalogue) {
        throw std::invalid_argument("A functional group declaration with a stage boundary has no stage catalogue.");
    }
    return *declaration.stage_catalogue;
}

void enterSecant(RecordValues& row, const interfaces::CentroidSecantKinematics* secant)
{
    if (secant == nullptr) {
        row.setAbsent("secant.previous_accepted_step");
        return;
    }
    row.set("secant.previous_accepted_step", secant->previous_accepted_step)
        .set("secant.previous_accepted_time", secant->previous_accepted_time)
        .set("secant.previous_stage_time", secant->previous_stage_time)
        .set("secant.previous_stage_state_revision", secant->previous_stage_state_revision)
        .set("secant.previous_snapshot_revision", secant->previous_snapshot_revision_key)
        .set("secant.stage_time_interval", secant->stage_time_interval)
        .set("secant.projected_centroid_speed", secant->projected_centroid_speed)
        .set("secant.mean_field_speed", secant->mean_field_speed)
        .set("secant.field_minus_geometric_speed", secant->field_minus_geometric_speed)
        .set("secant.previous_mean_position", secant->previous_mean_position)
        .set("secant.projection_direction", secant->projection_direction);
}

/// Enters the check derives of @p catalogue into @p table: a per-boundary
/// ("{}") derive once per entry of its boundary_rows list, so none without
/// rows, as a step over a list without names checks nothing; any other once.
void enterCheckDerives(const RecordCatalogue& catalogue, RecordValues& table)
{
    const auto names = table.names("boundary_rows");
    if (!names.empty()) {
        const std::vector<std::string_view> instances(names.begin(), names.end());
        systems::deriveChannels(catalogue.check_derives, table, instances);
        return;
    }
    std::vector<systems::ChannelDeclaration> table_derives;
    std::copy_if(catalogue.check_derives.begin(), catalogue.check_derives.end(), std::back_inserter(table_derives),
                 [](const systems::ChannelDeclaration& derive) { return !systems::isInstanceChannel(derive); });
    systems::deriveChannels(table_derives, table);
}

/// Enters the provenance and table row of the stage block @p stage of a
/// record of @p declaration under the stage names (stage_time,
/// stage_fraction, stage_sample_weight, absent without a sample index, the
/// revisions and stage_integrator_parameters) and its boundary rows as child
/// rows of the stage catalogue's instance_group, each with the centroid
/// secant @p enter_secant enters for its marker.
template <class Secant>
void enterStageBlockValues(RecordValues& values, const AcceptedInterfaceStage& stage,
                           const FunctionalGroupDeclaration& declaration, const RecordCatalogue& catalogue,
                           Secant&& enter_secant)
{
    const auto& stage_catalogue = stageCatalogueOf(declaration);
    values.set("stage_time", stage.stage_level.state_time)
        .set("stage_fraction", stage.stage_level.stage_fraction)
        .set("stage_previous_state_revision", stage.previous_state_revision)
        .set("stage_endpoint_state_revision", stage.endpoint_state_revision)
        .set("stage_state_revision", stage.stage_state_revision)
        .set("stage_snapshot_revision", stage.geometry_revision.snapshot_revision_key)
        .set("stage_source_value_revision", stage.geometry_revision.source_value_revision)
        .set("stage_integrator_parameters", stage.stage_level.integrator_parameters);
    const auto& samples = stage.stage_level.evaluation_samples;
    if (stage.sample_index.has_value() && *stage.sample_index < samples.size()) {
        values.set("stage_sample_weight", samples[*stage.sample_index].weight);
    } else {
        values.setAbsent("stage_sample_weight");
    }
    systems::setRowValues(values, stage_catalogue, stage.values);
    // The stage rows print as child rows only; their flat names are the stage check's.
    RecordValues stage_rows;
    enterBoundaryRows(stage_rows, stage.boundaries, declaration, stage_catalogue, catalogue, true,
                      std::forward<Secant>(enter_secant));
    for (const auto& row : stage_rows.rows(stage_catalogue.instance_group)) {
        values.addRow(stage_catalogue.instance_group) = row;
    }
}

/// The check table of a stage block: its table row, its rows with the
/// declared values, and the declaration's switches and coefficients.
RecordValues stageCheckValues(const AcceptedInterfaceStage& stage, const FunctionalGroupDeclaration& declaration)
{
    const auto& stage_catalogue = stageCatalogueOf(declaration);
    RecordValues values;
    systems::setRowValues(values, stage_catalogue, stage.values);
    enterDeclaredGroupValues(values, declaration, catalogueOf(declaration));
    enterBoundaryRows(values, stage.boundaries, declaration, stage_catalogue, catalogueOf(declaration), true,
                      [](RecordValues&, int) {});
    return values;
}

/// The value of the instance channel @p name of @p row of @p catalogue.
const RecordValue& rowValue(const RecordCatalogue& catalogue, const GroupBoundaryRow& row, std::string_view name)
{
    std::size_t position = 0;
    for (const auto& channel : catalogue.channels) {
        if (!systems::isInstanceChannel(channel)) {
            continue;
        }
        if (RecordValues::instanceText(channel.name, "") == name) {
            if (position >= row.values.size()) {
                throw std::logic_error("A boundary row holds fewer values than its catalogue's instance channels.");
            }
            return row.values[position];
        }
        ++position;
    }
    throw std::invalid_argument("The stage catalogue declares no instance channel '" + std::string(name) + "'.");
}

std::optional<Real> realOf(const RecordValue& value) noexcept
{
    if (const auto* x = std::get_if<Real>(&value)) {
        return *x;
    }
    return std::nullopt;
}

std::array<Real, 3> pointOf(const RecordValue& value) noexcept
{
    std::array<Real, 3> point{};
    if (const auto* x = std::get_if<std::vector<Real>>(&value)) {
        for (std::size_t k = 0; k < std::min<std::size_t>(3u, x->size()); ++k) point[k] = (*x)[k];
    }
    return point;
}

/// The centroid sample of each row of a stage block.
std::vector<interfaces::CentroidSample> centroidSamples(const AcceptedInterfaceStage& stage,
                                                        const RecordCatalogue& stage_catalogue,
                                                        const CentroidSecantChannels& channels)
{
    std::vector<interfaces::CentroidSample> samples;
    samples.reserve(stage.boundaries.size());
    for (const auto& row : stage.boundaries) {
        samples.push_back(interfaces::CentroidSample{
            .marker = row.marker,
            .measure = realOf(rowValue(stage_catalogue, row, channels.measure)).value_or(Real{0.0}),
            .mean_position = pointOf(rowValue(stage_catalogue, row, channels.mean_position)),
            .mean_direction = pointOf(rowValue(stage_catalogue, row, channels.mean_direction)),
            .mean_field_speed = realOf(rowValue(stage_catalogue, row, channels.mean_field_speed)),
        });
    }
    return samples;
}

bool sameGeometryRevision(const interfaces::LevelSetGeometryRevision& a,
                          const interfaces::LevelSetGeometryRevision& b) noexcept
{
    return a.sameSourceState(b) && a.snapshot_revision_key == b.snapshot_revision_key;
}

bool sameBoundaryRows(const RecordCatalogue& catalogue, std::span<const GroupBoundaryRow> a,
                      std::span<const GroupBoundaryRow> b)
{
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].marker != b[i].marker ||
            !systems::catalogueRowsEqualForReplay(catalogue, a[i].values, b[i].values, true)) {
            return false;
        }
    }
    return true;
}

/// Two stage blocks record the same stage: the same recorded level and sample
/// index, the same revisions and geometry, and the same values and rows (the
/// absolute masses are not compared).
bool sameStage(const RecordCatalogue& stage_catalogue, const AcceptedInterfaceStage& a,
               const AcceptedInterfaceStage& b)
{
    return timestepping::sameRecordedTimeLevel(a.stage_level, b.stage_level) && a.sample_index == b.sample_index &&
           a.previous_state_revision == b.previous_state_revision &&
           a.endpoint_state_revision == b.endpoint_state_revision &&
           a.stage_state_revision == b.stage_state_revision &&
           sameGeometryRevision(a.geometry_revision, b.geometry_revision) &&
           systems::catalogueRowsEqualForReplay(stage_catalogue, a.values, b.values) &&
           sameBoundaryRows(stage_catalogue, a.boundaries, b.boundaries);
}

[[noreturn]] void refuse(const std::string& text)
{
    FE_THROW(InvalidArgumentException, text);
}

void refuseIf(bool refused, const std::string& text)
{
    if (refused) {
        refuse(text);
    }
}

bool namedOwner(std::string_view owner) noexcept
{
    return owner.find_first_not_of(" \t\r\n") != std::string_view::npos;
}

/// The stamp, revisions and installed declaration of @p record as appended at
/// @p endpoint.
FunctionalGroupRecord appendedRecord(const FunctionalGroupRecord& record, const FunctionalGroupEndpoint& endpoint,
                                     const FunctionalGroupDeclaration& declaration)
{
    FunctionalGroupRecord appended = record;
    appended.stamp = endpoint.stamp;
    appended.pre_maintenance_state_revision = endpoint.pre_maintenance_state_revision;
    appended.state_revision = endpoint.state_revision;
    appended.extension_map_revision = endpoint.extension_map_revision;
    appended.declaration = declaration;
    return appended;
}

/// The factor of the recorded stage time's agreement with the accepted step.
constexpr Real kRecordedStageTimeFactor = 512.0;
/// The factor of the centroid secants' consistency checks.
constexpr Real kSecantFactor = 512.0;

} // namespace

const AcceptedInterfaceStage* ownStage(const FunctionalGroupRecord& record) noexcept
{
    return record.stages.empty() ? nullptr : &record.stages.back();
}

// ---------------------------------------------------------------------------
// Words, equality and the content key
// ---------------------------------------------------------------------------

CanonicalWords functionalGroupDeclarationWords(const FunctionalGroupDeclaration& declaration)
{
    CanonicalWords words;
    const auto& interface = declaration.interface;
    appendCanonicalSignExtended(words, interface.interface_marker);
    appendCanonicalZeroExtended(words, interface.level_set_field);
    appendCanonicalString(words, interface.level_set_field_name);
    appendCanonicalString(words, interface.domain_id);
    appendRealWord(words, interface.isovalue);
    appendCanonicalZeroExtended(words, declaration.active_side);
    appendCanonicalSequence(words, declaration.fields, [](CanonicalWords& out, const FieldSlot& slot) {
        appendCanonicalString(out, slot.name);
        appendCanonicalZeroExtended(out, slot.requirement.field);
        appendCanonicalZeroExtended(out, slot.requirement.required);
        appendCanonicalZeroExtended(out, slot.requirement.interface_side);
        appendCanonicalZeroExtended(out, slot.shape);
        appendCanonicalZeroExtended(out, slot.scope);
        appendCanonicalBool(out, slot.in_unknown_vector);
    });
    appendCanonicalWord(words, declaration.switches);
    appendCoefficientWords(words, declaration.coefficients);
    appendCanonicalSequence(words, declaration.boundaries,
                            [](CanonicalWords& out, const GroupBoundaryDeclaration& boundary) {
                                appendCanonicalSignExtended(out, boundary.marker);
                                appendCanonicalWord(out, boundary.tags);
                                appendCoefficientWords(out, boundary.coefficients);
                            });
    appendCanonicalSequence(words, declaration.selectors, [](CanonicalWords& out, const SelectorChoice& selector) {
        appendCanonicalString(out, selector.name);
        appendCanonicalWord(out, selector.value);
    });
    appendCanonicalString(words, declaration.prefix);
    appendCanonicalString(words, declaration.owner);
    return words;
}

bool sameFunctionalGroupDeclaration(const FunctionalGroupDeclaration& a, const FunctionalGroupDeclaration& b)
{
    return functionalGroupDeclarationWords(a) == functionalGroupDeclarationWords(b);
}

std::uint64_t functionalGroupContentKey(const FunctionalGroupDeclaration& declaration)
{
    WordDigest digest(kWordsShortBasisCanonicalZero);
    for (const auto word : functionalGroupDeclarationWords(declaration)) {
        digest.append(word);
    }
    return digest.nonzeroValue();
}

bool hasStageBoundary(const FunctionalGroupDeclaration& declaration)
{
    const auto& catalogue = catalogueOf(declaration);
    return std::any_of(declaration.boundaries.begin(), declaration.boundaries.end(),
                       [&](const GroupBoundaryDeclaration& boundary) { return stageBoundary(catalogue, boundary); });
}

// ---------------------------------------------------------------------------
// Named values
// ---------------------------------------------------------------------------

RecordValues functionalGroupDeclarationValues(const FunctionalGroupDeclaration& declaration)
{
    const auto& catalogue = catalogueOf(declaration);
    RecordValues values;
    enterDeclarationIdentity(values, declaration, catalogue);
    values.set("geometry_domain_id", declaration.interface.domain_id)
        .set("isovalue", declaration.interface.isovalue);
    enterDeclaredGroupValues(values, declaration, catalogue);
    for (const auto& boundary : declaration.boundaries) {
        enterDeclaredBoundaryValues(values.addRow("boundaries"), {}, boundary.marker, &boundary, catalogue);
    }
    return values;
}

RecordValues functionalGroupRecordValues(const FunctionalGroupRecord& record,
                                         const FunctionalGroupDeclaration& declaration,
                                         const RecordCatalogue& catalogue)
{
    const auto& revision = record.geometry_revision;
    RecordValues values;
    values.set("accepted_step", record.stamp.step)
        .set("accepted_time", record.stamp.time)
        .set("step_length", record.stamp.dt)
        .set("pre_maintenance_state_revision", record.pre_maintenance_state_revision)
        .set("state_revision", record.state_revision)
        .set("extension_map_revision", record.extension_map_revision);
    enterDeclarationIdentity(values, declaration, catalogue);
    values.set("geometry_source_id", revision.source_id)
        .set("geometry_domain_id", revision.domain_id)
        .set("geometry_isovalue", revision.isovalue)
        .set("source_layout_revision", revision.source_layout_revision)
        .set("source_value_revision", revision.source_value_revision)
        .set("mesh_geometry_revision", revision.mesh_geometry_revision)
        .set("mesh_topology_revision", revision.mesh_topology_revision)
        .set("ownership_revision", revision.ownership_revision)
        .set("numbering_revision", revision.numbering_revision)
        .set("quadrature_policy_key", revision.quadrature_policy_key)
        .set("snapshot_revision", revision.snapshot_revision_key)
        .set("cut_topology_revision", record.cut_topology_revision)
        .set("geometry_pruning_occurred", record.geometry_pruning_occurred);
    enterDeclaredGroupValues(values, declaration, catalogue);
    systems::setRowValues(values, catalogue, record.values);
    enterBoundaryRows(values, record.boundaries, declaration, catalogue, catalogue, false,
                      [](RecordValues&, int) {});
    const AcceptedInterfaceStage* stage = ownStage(record);
    if (stage == nullptr) {
        values.setAbsent("stage_time");
        if (declaration.stage_catalogue) {
            const auto& stage_catalogue = *declaration.stage_catalogue;
            systems::setRowValues(values, stage_catalogue,
                                  std::vector<RecordValue>(systems::catalogueRowSize(stage_catalogue)));
        }
        return values;
    }
    enterStageBlockValues(values, *stage, declaration, catalogue, [&](RecordValues& row, int marker) {
        const auto secant =
            std::find_if(record.centroid_secants.begin(), record.centroid_secants.end(),
                         [&](const auto& candidate) { return candidate.boundary_marker == marker; });
        enterSecant(row, secant == record.centroid_secants.end() ? nullptr : &*secant);
    });
    // Every other stage block (an evaluation sample other than the own stage), in block order, as one row of
    // stage_samples with its sample index; a sample carries no centroid secant.
    for (const auto& block : record.stages) {
        if (&block == stage) {
            continue;
        }
        auto& row = values.addRow("stage_samples");
        row.set("sample_index", block.sample_index);
        enterStageBlockValues(row, block, declaration, catalogue,
                              [](RecordValues& boundary_row, int) { enterSecant(boundary_row, nullptr); });
    }
    return values;
}

std::vector<interfaces::CentroidSecantKinematics> functionalGroupCentroidSecants(
    const FunctionalGroupRecord& previous, std::uint64_t accepted_step, const AcceptedInterfaceStage& current,
    const FunctionalGroupDeclaration& declaration, const CentroidSecantChannels& channels)
{
    const AcceptedInterfaceStage* prior = ownStage(previous);
    if (prior == nullptr) {
        return {};
    }
    const auto& stage_catalogue = stageCatalogueOf(declaration);
    const auto previous_samples = centroidSamples(*prior, stage_catalogue, channels);
    const auto current_samples = centroidSamples(current, stage_catalogue, channels);
    return interfaces::deriveCentroidSecantKinematics(
        interfaces::CentroidSecantEndpoint{
            .accepted_step = previous.stamp.step,
            .accepted_time = previous.stamp.time,
            .stage_time = prior->stage_level.state_time,
            .stage_state_revision = prior->stage_state_revision,
            .snapshot_revision_key = prior->geometry_revision.snapshot_revision_key,
            .samples = previous_samples,
        },
        accepted_step, current.stage_level.state_time, current_samples);
}


// ---------------------------------------------------------------------------
// Coverage
// ---------------------------------------------------------------------------

FunctionalGroupCoverage requireFunctionalGroupCoverage(std::span<const FunctionalGroupDeclaration> declarations,
                                                       const systems::CollectiveCommunicator& comm,
                                                       const systems::DeclarationCoverageTexts& texts)
{
    std::vector<std::vector<Real>> coefficients;
    coefficients.reserve(declarations.size());
    std::vector<systems::DeclarationWords> words;
    words.reserve(declarations.size());
    std::size_t stage_groups = 0u;
    for (const auto& declaration : declarations) {
        auto& declared = coefficients.emplace_back();
        declared.push_back(static_cast<Real>(declaration.interface.interface_marker));
        for (const auto& selector : declaration.selectors) {
            declared.push_back(static_cast<Real>(selector.value));
        }
        stage_groups += hasStageBoundary(declaration) ? 1u : 0u;
    }
    for (std::size_t i = 0; i < declarations.size(); ++i) {
        words.push_back(systems::DeclarationWords{.content_key = functionalGroupContentKey(declarations[i]),
                                                  .coefficients = coefficients[i]});
    }
    systems::requireCollectiveDeclarationCoverage(words, stage_groups, comm, texts);
    return FunctionalGroupCoverage{.has_group = !declarations.empty(), .has_stage_group = stage_groups > 0u};
}

// ---------------------------------------------------------------------------
// The store and its handle
// ---------------------------------------------------------------------------

FunctionalGroupHistory::FunctionalGroupHistory(systems::FESystem& system)
    : system_(&system), store_(&system.attachment<FunctionalGroupStore>())
{
}

std::span<const FunctionalGroupDeclaration> FunctionalGroupHistory::declarations() const noexcept
{
    return store_->groups.declarations;
}

std::span<const systems::ResidualWorkDeclaration> FunctionalGroupHistory::residualWork() const noexcept
{
    return store_->residual_work;
}

const std::optional<systems::ExternalWorkCoverage>& FunctionalGroupHistory::externalWorkCoverage() const noexcept
{
    return store_->external_work;
}

std::span<const FunctionalGroupRecord> FunctionalGroupHistory::history() const noexcept
{
    return store_->groups.history;
}

void FunctionalGroupHistory::declareResidualWork(systems::ResidualWorkDeclaration declaration,
                                                 std::span<const std::string_view> channel_names,
                                                 const WorkChannelTexts& texts)
{
    refuseIf(system_->isSetup(), texts.after_setup);
    refuseIf(std::find(channel_names.begin(), channel_names.end(), declaration.channel) == channel_names.end(),
             texts.channel_invalid);
    refuseIf(!namedOwner(declaration.source.owner), texts.owner_empty);
    const bool produced = declaration.source.applicability == systems::EnergyChannelApplicability::Produced;
    const bool inapplicable = declaration.source.applicability == systems::EnergyChannelApplicability::NotApplicable;
    refuseIf(!produced && !inapplicable, texts.applicability_invalid);
    refuseIf(produced && declaration.operator_tag.empty(), texts.operator_missing);
    refuseIf(produced && !system_->hasOperator(declaration.operator_tag),
             RecordValues::instanceText(texts.operator_not_installed, declaration.operator_tag));
    refuseIf(inapplicable && !declaration.operator_tag.empty(), texts.operator_named);
    const bool owned = std::any_of(store_->residual_work.begin(), store_->residual_work.end(),
                                   [&](const auto& existing) { return existing.channel == declaration.channel; });
    refuseIf(owned, RecordValues::instanceText(texts.duplicate, declaration.channel));
    store_->residual_work.push_back(std::move(declaration));
}

void FunctionalGroupHistory::declareExternalWorkCoverage(systems::ExternalWorkCoverage coverage,
                                                         const WorkChannelTexts& texts)
{
    refuseIf(system_->isSetup(), texts.after_setup);
    refuseIf(store_->external_work.has_value(), texts.duplicate);
    refuseIf(!namedOwner(coverage.owner), texts.owner_empty);
    // No channel has a producer: each is Unspecified or NotApplicable.
    const bool valid = std::all_of(coverage.channels.begin(), coverage.channels.end(), [](const auto& channel) {
        return channel.second == systems::EnergyChannelApplicability::Unspecified ||
               channel.second == systems::EnergyChannelApplicability::NotApplicable;
    });
    refuseIf(!valid, texts.applicability_invalid);
    store_->external_work = std::move(coverage);
}

void FunctionalGroupHistory::declare(FunctionalGroupDeclaration declaration, const FunctionalGroupTexts& texts)
{
    systems::AcceptedStageRecords groups(store_->groups);
    const auto& catalogue = catalogueOf(declaration);
    const bool has_stage_boundary = hasStageBoundary(declaration);
    if (has_stage_boundary) {
        (void)stageCatalogueOf(declaration);
    }
    if (catalogue.selectors.size() != texts.selector_value.size() ||
        catalogue.coefficient_specs.size() != texts.coefficient.size()) {
        throw std::invalid_argument("The functional group texts do not hold one text per selector and coefficient.");
    }

    refuseIf(!groups.declarationsOpen(), texts.declarations_closed);
    const auto& interface = declaration.interface;
    refuseIf(interface.interface_marker < 0, texts.interface_marker);
    refuseIf(!system_->hasField(interface.level_set_field), texts.level_set_field_unknown);
    const auto& level_set = system_->fieldRecord(interface.level_set_field);
    refuseIf(level_set.scope != systems::FieldScope::VolumeCell || level_set.space == nullptr ||
                 level_set.components != 1 || level_set.space->value_dimension() != 1,
             texts.level_set_field_shape);
    refuseIf(interface.domain_id.empty(), texts.domain_id_empty);
    refuseIf(declaration.owner.empty(), texts.owner_empty);

    // The selectors: each value, then their combination, then the switches that require one.
    if (declaration.selectors.size() != catalogue.selectors.size()) {
        throw std::invalid_argument("A functional group declaration does not choose its catalogue's selectors.");
    }
    for (std::size_t i = 0; i < catalogue.selectors.size(); ++i) {
        if (declaration.selectors[i].name != catalogue.selectors[i].name) {
            throw std::invalid_argument("A functional group declaration does not choose its catalogue's selectors.");
        }
        refuseIf(declaration.selectors[i].value >= catalogue.selectors[i].value, texts.selector_value[i]);
    }
    const bool admissible = std::any_of(
        catalogue.admissible_selections.begin(), catalogue.admissible_selections.end(),
        [&](const std::vector<SelectorChoice>& combination) { return combination == declaration.selectors; });
    if (!admissible) {
        const auto chosen = std::count_if(declaration.selectors.begin(), declaration.selectors.end(),
                                          [](const SelectorChoice& selector) { return selector.value != 0u; });
        const bool partly = chosen != 0 && static_cast<std::size_t>(chosen) != declaration.selectors.size();
        refuse(partly ? texts.selectors_together : texts.selection_inadmissible);
    }
    for (const auto& [bit, selector_name] : catalogue.selector_dependencies) {
        if ((declaration.switches & bit) == 0u) {
            continue;
        }
        const auto selector = std::find_if(declaration.selectors.begin(), declaration.selectors.end(),
                                           [&](const SelectorChoice& choice) { return choice.name == selector_name; });
        refuseIf(selector == declaration.selectors.end() || selector->value == 0u, texts.selector_dependency);
    }
    refuseIf(declaration.active_side != geometry::CutIntegrationSide::Negative &&
                 declaration.active_side != geometry::CutIntegrationSide::Positive,
             texts.active_side);

    // The coefficients in order; a switch dependency right after the last
    // coefficient its required bit conditions (after all when none does).
    const int dimension = system_->hasMeshAccess() ? system_->meshAccess().dimension() : 0;
    const auto& specs = catalogue.coefficient_specs;
    if (declaration.coefficients.size() != specs.size()) {
        throw std::invalid_argument("A functional group declaration does not hold one value per coefficient.");
    }
    const auto conditioned_on = [&](std::size_t slot, std::uint32_t bit) {
        return std::any_of(catalogue.coefficient_conditions.begin(), catalogue.coefficient_conditions.end(),
                           [&](const systems::ConditionalSpec& condition) {
                               return condition.key == specs[slot].key && (condition.when & bit) != 0u;
                           });
    };
    std::vector<std::size_t> dependency_slot;
    for (const auto& [bit, required] : catalogue.switch_dependencies) {
        std::size_t after = specs.size();
        for (std::size_t slot = 0; slot < specs.size(); ++slot) {
            if (conditioned_on(slot, required)) {
                after = slot + 1u;
            }
        }
        dependency_slot.push_back(after);
    }
    const auto check_dependencies_after = [&](std::size_t slots_checked) {
        for (std::size_t d = 0; d < catalogue.switch_dependencies.size(); ++d) {
            const auto [bit, required] = catalogue.switch_dependencies[d];
            if (dependency_slot[d] == slots_checked) {
                refuseIf((declaration.switches & bit) != 0u && (declaration.switches & required) != required,
                         texts.switch_dependency);
            }
        }
    };
    check_dependencies_after(0u);
    for (std::size_t slot = 0; slot < specs.size(); ++slot) {
        const std::optional<params::Value> one[] = {declaration.coefficients[slot]};
        const auto failing = systems::firstInadmissibleCoefficient(
            std::span<const params::Spec>(&specs[slot], 1u), catalogue.coefficient_conditions, declaration.switches,
            one, dimension);
        refuseIf(failing.has_value(), texts.coefficient[slot]);
        check_dependencies_after(slot + 1u);
    }

    // The boundaries, ascending: pass 1 the marker and every coefficient its
    // tags do not condition, then a unique marker; pass 2 the tag word and the
    // coefficients its tags condition.
    auto& boundaries = declaration.boundaries;
    std::stable_sort(boundaries.begin(), boundaries.end(),
                     [](const auto& a, const auto& b) { return a.marker < b.marker; });
    const auto& boundary_specs = catalogue.boundary_coefficient_specs;
    std::vector<bool> conditioned(boundary_specs.size(), false);
    for (std::size_t slot = 0; slot < boundary_specs.size(); ++slot) {
        conditioned[slot] = std::any_of(
            catalogue.boundary_coefficient_conditions.begin(), catalogue.boundary_coefficient_conditions.end(),
            [&](const systems::ConditionalSpec& condition) { return condition.key == boundary_specs[slot].key; });
    }
    const auto boundary_slots_admissible = [&](const GroupBoundaryDeclaration& boundary, bool conditioned_slots) {
        if (boundary.coefficients.size() != boundary_specs.size()) {
            throw std::invalid_argument("A declared boundary does not hold one value per boundary coefficient.");
        }
        for (std::size_t slot = 0; slot < boundary_specs.size(); ++slot) {
            if (conditioned[slot] != conditioned_slots) {
                continue;
            }
            const std::optional<params::Value> one[] = {boundary.coefficients[slot]};
            if (systems::firstInadmissibleCoefficient(std::span<const params::Spec>(&boundary_specs[slot], 1u),
                                                      catalogue.boundary_coefficient_conditions, boundary.tags, one,
                                                      dimension)
                    .has_value()) {
                return false;
            }
        }
        return true;
    };
    for (std::size_t i = 0; i < boundaries.size(); ++i) {
        refuseIf(boundaries[i].marker < 0 || !boundary_slots_admissible(boundaries[i], false), texts.boundary);
        refuseIf(i != 0u && boundaries[i - 1u].marker == boundaries[i].marker, texts.boundary_duplicate);
    }
    for (const auto& boundary : boundaries) {
        const bool tags_admissible =
            std::find(catalogue.admissible_boundary_tags.begin(), catalogue.admissible_boundary_tags.end(),
                      boundary.tags) != catalogue.admissible_boundary_tags.end();
        refuseIf(!tags_admissible || !boundary_slots_admissible(boundary, true), texts.boundary_tags);
    }

    // The field slots the switches or the boundaries need.
    for (const auto& need : catalogue.slot_needs) {
        const bool needed =
            (declaration.switches & need.switches) != 0u ||
            std::any_of(boundaries.begin(), boundaries.end(),
                        [&](const GroupBoundaryDeclaration& boundary) { return boundaryNeedsSlot(need, boundary); });
        if (!needed) {
            continue;
        }
        const auto* slot = namedSlot(declaration, need.slot);
        refuseIf(slot == nullptr || !system_->hasField(slot->requirement.field), texts.slot_unregistered);
        const auto& field = system_->fieldRecord(slot->requirement.field);
        bool shape_holds = false;
        if (field.space != nullptr) {
            const int value_dimension = field.space->value_dimension();
            if (slot->shape == systems::FieldShapeKind::VectorField) {
                shape_holds = field.components >= dimension && value_dimension >= dimension;
            } else if (slot->shape == systems::FieldShapeKind::ScalarField) {
                shape_holds = field.components == 1 && value_dimension == 1;
            }
        }
        refuseIf(dimension < 1 || dimension > 3 || field.scope != slot->scope || !shape_holds ||
                     (slot->in_unknown_vector && !system_->fieldParticipatesInUnknownVector(slot->requirement.field)),
                 texts.slot_shape);
    }

    // One declaration per interface marker; one holder of the single-owner switches.
    const auto declared = groups.declarations();
    const auto conflict = std::find_if(declared.begin(), declared.end(), [&](const auto& existing) {
        return existing.interface.interface_marker == interface.interface_marker;
    });
    if (conflict != declared.end()) {
        refuse(RecordValues::instanceText(
            RecordValues::instanceText(texts.interface_owned, std::to_string(interface.interface_marker)),
            conflict->owner));
    }
    if ((declaration.switches & catalogue.single_owner_switches) != 0u) {
        const auto holder = std::find_if(declared.begin(), declared.end(), [&](const auto& existing) {
            return (existing.switches & catalogue.single_owner_switches) != 0u;
        });
        if (holder != declared.end()) {
            refuse(RecordValues::instanceText(
                RecordValues::instanceText(texts.single_owner, std::to_string(holder->interface.interface_marker)),
                holder->owner));
        }
    }

    // Install, keep the declarations sorted by marker, print the declaration.
    std::array<std::vector<std::vector<systems::ChannelDeclaration>>, 2> step_flags{
        systems::gatherCheckStepFlags(catalogue),
        has_stage_boundary ? systems::gatherCheckStepFlags(*declaration.stage_catalogue)
                           : std::vector<std::vector<systems::ChannelDeclaration>>{}};
    const int marker = interface.interface_marker;
    system_->invalidateSetup();
    if (!store_->texts.has_value()) {
        store_->texts = texts;
    }
    groups.declare(std::move(declaration));
    store_->check_step_flags.push_back(std::move(step_flags));
    auto& stored = store_->groups.declarations;
    std::vector<std::size_t> order(stored.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return stored[a].interface.interface_marker < stored[b].interface.interface_marker;
    });
    std::vector<FunctionalGroupDeclaration> sorted_declarations;
    std::vector<std::array<std::vector<std::vector<systems::ChannelDeclaration>>, 2>> sorted_flags;
    for (const auto i : order) {
        sorted_declarations.push_back(std::move(stored[i]));
        sorted_flags.push_back(std::move(store_->check_step_flags[i]));
    }
    stored = std::move(sorted_declarations);
    store_->check_step_flags = std::move(sorted_flags);
    const auto installed = std::find_if(stored.begin(), stored.end(), [&](const auto& candidate) {
        return candidate.interface.interface_marker == marker;
    });
    logRecord(renderRecord(texts.declaration_layout, functionalGroupDeclarationValues(*installed)));
}

void FunctionalGroupHistory::record(const FunctionalGroupEndpoint& endpoint,
                                    std::span<const FunctionalGroupRecord> records)
{
    systems::AcceptedStageRecords groups(store_->groups);
    const auto declarations = groups.declarations();
    if (declarations.empty()) {
        if (!records.empty()) {
            FE_THROW(InvalidArgumentException,
                     "FunctionalGroupHistory::record: records were supplied without declarations");
        }
        return;
    }
    const auto& texts = *store_->texts;
    const auto& stamp = endpoint.stamp;
    refuseIf(!std::isfinite(stamp.time) || !std::isfinite(stamp.dt) || stamp.dt < Real{0.0} ||
                 endpoint.pre_maintenance_state_revision == 0u || endpoint.state_revision == 0u ||
                 (endpoint.extension_map_revision.has_value() && *endpoint.extension_map_revision == 0u),
             texts.endpoint_incomplete);
    refuseIf(!system_->isSetup(), texts.setup_incomplete);
    refuseIf(records.size() != declarations.size(), texts.record_count);

    std::vector<FunctionalGroupRecord> appended;
    appended.reserve(records.size());
    for (std::size_t i = 0; i < records.size(); ++i) {
        const auto& declaration = declarations[i];
        const auto& catalogue = catalogueOf(declaration);
        const auto& flags = store_->check_step_flags[i];
        appended.push_back(appendedRecord(records[i], endpoint, declaration));
        const auto& record = appended.back();
        refuseIf(records[i].declaration.interface.interface_marker != declaration.interface.interface_marker,
                 texts.record_order);
        const auto& revision = record.geometry_revision;
        refuseIf(!revision.complete(), texts.geometry_revision_incomplete);
        const auto expected_source =
            interfaces::LevelSetInterfaceSource::fromField(declaration.interface.level_set_field).identifier();
        refuseIf(revision.interface_marker != declaration.interface.interface_marker ||
                     revision.source_id != expected_source || revision.domain_id != declaration.interface.domain_id ||
                     record.cut_topology_revision == 0u,
                 texts.geometry_provenance);

        // The record's checks: its derives, then its ordered steps.
        {
            auto table = functionalGroupRecordValues(record, declaration, catalogue);
            enterCheckDerives(catalogue, table);
            if (const auto failure = systems::firstCatalogueCheckFailure(catalogue, flags[0], table)) {
                refuse(std::string(*failure));
            }
        }

        // The stage blocks: the own stage's presence, then each block in order: its recorded level and the
        // sample it names, its revisions and geometry, then its checks.
        const AcceptedInterfaceStage* stage = ownStage(record);
        refuseIf((stage != nullptr) != hasStageBoundary(declaration), texts.stage_presence);
        for (const auto& block : record.stages) {
            const auto level_check = timestepping::checkRecordedTimeLevel(block.stage_level, stamp.time, stamp.dt,
                                                                          kRecordedStageTimeFactor);
            const auto named_sample = block.stage_level.evaluation_samples.empty()
                                          ? std::nullopt
                                          : systems::ownStageSampleIndex(block.stage_level);
            refuseIf(!level_check.complete || block.previous_state_revision == 0u ||
                         block.endpoint_state_revision == 0u || block.stage_state_revision == 0u ||
                         block.sample_index.has_value() != named_sample.has_value() ||
                         (named_sample.has_value() && *block.sample_index != *named_sample),
                     texts.stage_provenance_incomplete);
            refuseIf(block.endpoint_state_revision != endpoint.pre_maintenance_state_revision,
                     texts.stage_endpoint_revision);
            refuseIf(!level_check.stage_time, texts.stage_time);
            refuseIf(!level_check.shape, texts.stage_shape);
            refuseIf(!level_check.parameters.family, texts.stage_parameter_family);
            refuseIf(!level_check.parameters.stage_fraction, texts.stage_fraction);
            refuseIf(!level_check.parameters.step, texts.stage_step);
            const auto& stage_revision = block.geometry_revision;
            refuseIf(!stage_revision.complete() ||
                         stage_revision.interface_marker != declaration.interface.interface_marker ||
                         stage_revision.source_id != expected_source ||
                         stage_revision.domain_id != declaration.interface.domain_id,
                     texts.stage_geometry);
            const auto& stage_catalogue = stageCatalogueOf(declaration);
            auto table = stageCheckValues(block, declaration);
            enterCheckDerives(stage_catalogue, table);
            if (const auto failure = systems::firstCatalogueCheckFailure(stage_catalogue, flags[1], table)) {
                refuse(std::string(*failure));
            }
        }

        // The centroid secants of the own stage.
        refuseIf(stage == nullptr && !record.centroid_secants.empty(), texts.secants_without_stage);
        if (stage != nullptr) {
            const auto& stage_catalogue = stageCatalogueOf(declaration);
            const auto samples = centroidSamples(*stage, stage_catalogue, texts.secant_channels);
            const auto finite_point = [](const std::array<Real, 3>& point) {
                return std::all_of(point.begin(), point.end(), [](Real x) { return std::isfinite(x); });
            };
            for (std::size_t k = 0; k < record.centroid_secants.size(); ++k) {
                const auto& secant = record.centroid_secants[k];
                const auto sample = std::find_if(samples.begin(), samples.end(), [&](const auto& candidate) {
                    return candidate.marker == secant.boundary_marker;
                });
                refuseIf(secant.boundary_marker < 0 ||
                             (k != 0u && record.centroid_secants[k - 1u].boundary_marker >= secant.boundary_marker) ||
                             sample == samples.end() || !(sample->measure > Real{0.0}) ||
                             !sample->mean_field_speed.has_value() || secant.previous_accepted_step >= stamp.step ||
                             !std::isfinite(secant.previous_accepted_time) ||
                             secant.previous_accepted_time > stamp.time ||
                             !std::isfinite(secant.previous_stage_time) ||
                             secant.previous_stage_state_revision == 0u ||
                             secant.previous_snapshot_revision_key == 0u ||
                             !std::isfinite(secant.stage_time_interval) ||
                             !(secant.stage_time_interval > Real{0.0}) ||
                             !finite_point(secant.previous_mean_position) ||
                             !finite_point(secant.projection_direction) ||
                             !std::isfinite(secant.projected_centroid_speed) ||
                             !std::isfinite(secant.mean_field_speed) ||
                             !std::isfinite(secant.field_minus_geometric_speed),
                         texts.secant_incomplete);
                if (const auto failing = interfaces::centroidSecantKinematicsFailure(
                        secant, *sample, stage->stage_level.state_time, kSecantFactor)) {
                    refuse(texts.secant_check[*failing]);
                }
            }
        }
    }

    // Against the accepted history.
    const auto history = groups.history();
    const auto declaration_count = declarations.size();
    if (history.empty()) {
        refuseIf(std::any_of(appended.begin(), appended.end(),
                             [](const auto& record) { return !record.centroid_secants.empty(); }),
                 texts.initial_secants);
    } else {
        const auto history_begin =
            systems::latestAcceptedGroupBegin(history.size(), declaration_count, texts.history_incomplete.c_str());
        const auto& latest = history[history_begin];
        for (std::size_t i = 0; i < declaration_count; ++i) {
            const auto& row = history[history_begin + i];
            refuseIf(!(row.stamp == latest.stamp) ||
                         row.pre_maintenance_state_revision != latest.pre_maintenance_state_revision ||
                         row.state_revision != latest.state_revision ||
                         row.extension_map_revision != latest.extension_map_revision ||
                         !sameFunctionalGroupDeclaration(row.declaration, declarations[i]),
                     texts.history_alignment);
        }
        const bool same_step = systems::requireAcceptedGroupOrder(latest.stamp, stamp, texts.history_order.c_str(),
                                                                  texts.history_order.c_str());
        if (!same_step) {
            for (std::size_t i = 0; i < declaration_count; ++i) {
                const AcceptedInterfaceStage* stage = ownStage(appended[i]);
                const auto expected =
                    stage != nullptr ? functionalGroupCentroidSecants(history[history_begin + i], stamp.step, *stage,
                                                                     declarations[i], texts.secant_channels)
                                     : std::vector<interfaces::CentroidSecantKinematics>{};
                refuseIf(appended[i].centroid_secants != expected, texts.secant_binding);
            }
        } else {
            refuseIf(stamp.time != latest.stamp.time || stamp.dt != latest.stamp.dt ||
                         endpoint.pre_maintenance_state_revision != latest.pre_maintenance_state_revision ||
                         endpoint.state_revision != latest.state_revision ||
                         endpoint.extension_map_revision != latest.extension_map_revision,
                     texts.replay_provenance);
            const auto same_row = [&](std::size_t i) {
                const auto& kept = history[history_begin + i];
                const auto& replayed = appended[i];
                const auto& catalogue = catalogueOf(declarations[i]);
                if (kept.extension_map_revision != latest.extension_map_revision ||
                    !sameFunctionalGroupDeclaration(kept.declaration, declarations[i]) ||
                    !sameGeometryRevision(kept.geometry_revision, replayed.geometry_revision) ||
                    kept.cut_topology_revision != replayed.cut_topology_revision ||
                    kept.geometry_pruning_occurred != replayed.geometry_pruning_occurred ||
                    !systems::catalogueRowsEqualForReplay(catalogue, kept.values, replayed.values) ||
                    !sameBoundaryRows(catalogue, kept.boundaries, replayed.boundaries) ||
                    kept.stages.size() != replayed.stages.size() ||
                    kept.centroid_secants != replayed.centroid_secants) {
                    return false;
                }
                for (std::size_t s = 0; s < kept.stages.size(); ++s) {
                    if (!sameStage(stageCatalogueOf(declarations[i]), kept.stages[s], replayed.stages[s])) {
                        return false;
                    }
                }
                return true;
            };
            systems::requireIdenticalReplay(declaration_count, same_row, texts.replay_differs.c_str());
            return;
        }
    }

    // Append and print each record.
    groups.growHistoryFor(appended.size());
    for (std::size_t i = 0; i < appended.size(); ++i) {
        groups.appendHistory(std::move(appended[i]));
        const auto& stored = groups.history().back();
        logRecord(renderRecord(texts.record_layout,
                               functionalGroupRecordValues(stored, declarations[i], catalogueOf(declarations[i]))));
    }
}

// ---------------------------------------------------------------------------
// The read-only view
// ---------------------------------------------------------------------------

std::span<const FunctionalGroupRecord> FunctionalGroupHistory::pendingStages() const noexcept
{
    return store_->groups.pending;
}

void FunctionalGroupHistory::stagePendingStages(std::vector<FunctionalGroupRecord> records,
                                                PendingStageEvidence evidence,
                                                const systems::CollectiveCommunicator& comm)
{
    if (!store_->texts.has_value()) {
        throw std::invalid_argument("FunctionalGroupHistory::stagePendingStages: no declaration has given the owner's texts.");
    }
    const auto& texts = store_->texts->pending_stages;
    systems::AcceptedStageRecords groups(store_->groups);
    groups.stagePendingCollectively(
        comm, [&records] { return std::move(records); }, texts.staging_phase, texts.staging_remote,
        texts.staging_overflow);
    static_assert(std::is_nothrow_move_assignable_v<PendingStageEvidence>);
    store_->pending_stage_evidence = std::move(evidence);
}

void FunctionalGroupHistory::discardPendingStages() noexcept
{
    systems::AcceptedStageRecords groups(store_->groups);
    groups.discardPending();
    store_->pending_stage_evidence = PendingStageEvidence{};
}

void FunctionalGroupHistory::bindPendingStagesToEndpoint(std::span<const Real> endpoint_state,
                                                         std::uint64_t endpoint_revision,
                                                         const systems::CollectiveCommunicator& comm)
{
    const auto& declarations = store_->groups.declarations;
    if (std::none_of(declarations.begin(), declarations.end(),
                     [](const FunctionalGroupDeclaration& declaration) { return hasStageBoundary(declaration); })) {
        return;
    }
    // The first declaration gave the owner's texts.
    const auto& texts = store_->texts.value().pending_stages;
    auto& evidence = store_->pending_stage_evidence;
    systems::requireEndpointUnchanged(evidence.endpoint_state_revision, endpoint_state, comm,
                                      kMaintenanceAlgebraicRevisionDivergenceText, texts.endpoint_changed);
    // Each block was evaluated at the state of the point with its sample index (the level's own stage, the one
    // point, when no block carries one).
    const auto& points = evidence.stage_states;
    const auto state_of = [&points](const AcceptedInterfaceStage& block) {
        const auto point = std::find_if(points.begin(), points.end(), [&](const timestepping::AttemptStageState& at) {
            return at.sample_index == block.sample_index;
        });
        return point == points.end() ? std::span<const Real>{} : std::span<const Real>(point->state);
    };
    for (const auto& record : store_->groups.pending) {
        for (const auto& block : record.stages) {
            if (std::none_of(points.begin(), points.end(), [&](const timestepping::AttemptStageState& at) {
                    return at.sample_index == block.sample_index;
                })) {
                throw std::logic_error("FunctionalGroupHistory::bindPendingStagesToEndpoint: a pending stage block "
                                       "has no evaluation point of its sample index.");
            }
        }
    }
    systems::bindAcceptedStagesToEndpointRevision(
        std::span<FunctionalGroupRecord>(store_->groups.pending),
        [](FunctionalGroupRecord& record) { return std::span<AcceptedInterfaceStage>(record.stages); }, state_of,
        endpoint_revision, comm, texts.binding);
}

// ---------------------------------------------------------------------------
// The stage blocks of an attempt
// ---------------------------------------------------------------------------

std::vector<FunctionalGroupRecord> stageOnlyRecords(std::span<const FunctionalGroupDeclaration> declarations,
                                                    std::vector<std::vector<AcceptedInterfaceStage>> stages)
{
    bool shaped = stages.size() == declarations.size();
    for (std::size_t i = 0; shaped && i < declarations.size(); ++i) {
        shaped = hasStageBoundary(declarations[i]) != stages[i].empty();
    }
    if (!shaped) {
        throw std::invalid_argument("stageOnlyRecords: each declaration with a stage boundary has its stage blocks, "
                                    "and every other declaration none.");
    }
    std::vector<FunctionalGroupRecord> records(declarations.size());
    for (std::size_t i = 0; i < declarations.size(); ++i) {
        records[i].stages = std::move(stages[i]);
    }
    return records;
}

namespace {

const InterfaceStageData& stageDataOf(const FunctionalGroupDeclaration& declaration)
{
    if (!declaration.stage_evaluation) {
        throw std::invalid_argument("A functional group declaration with a stage boundary has no stage evaluation data.");
    }
    return *declaration.stage_evaluation;
}

/// The effective value of a coefficient slot as a real: its value or its
/// spec's default, +0.0 when there is neither or it is not a real.
Real coefficientReal(const params::Spec& spec, const std::optional<params::Value>& value)
{
    const auto effective = params::valueOrDefault(spec, value);
    return effective.has_value() ? params::get<Real>(*effective).value_or(Real{0.0}) : Real{0.0};
}

/// The value named @p name of @p table as @p T; a missing value or one of
/// another type is a defect of the stage data.
template <class T>
const T& stageValue(const RecordValues& table, const std::string& name)
{
    const RecordValue* value = table.find(name);
    const T* held = value == nullptr ? nullptr : std::get_if<T>(value);
    if (held == nullptr) {
        throw std::logic_error("A stage block holds no value '" + name + "' of the type its stage data reads.");
    }
    return *held;
}

/// The check table of a stage block's boundary rows: per row i, under
/// "row.<i>.", its instance channels, its declared boundary values and the
/// verdict of its coefficients; the name list boundary_rows.  Returns the
/// instance names.
std::vector<std::string> enterStageRows(RecordValues& table, const AcceptedInterfaceStage& stage,
                                        const FunctionalGroupDeclaration& declaration)
{
    const auto& data = stageDataOf(declaration);
    const auto& catalogue = catalogueOf(declaration);
    const auto& stage_catalogue = stageCatalogueOf(declaration);
    std::vector<std::string> names;
    names.reserve(stage.boundaries.size());
    for (std::size_t i = 0; i < stage.boundaries.size(); ++i) {
        const auto& row = stage.boundaries[i];
        auto instance = rowInstance(i);
        systems::setRowValues(table, stage_catalogue, row.values, {}, instance);
        const GroupBoundaryDeclaration* boundary = declaredBoundary(declaration, row.marker);
        enterDeclaredBoundaryValues(table, instance, row.marker, boundary, catalogue);
        // The boundary specs read no dimension.
        const bool admissible =
            boundary != nullptr && !systems::firstInadmissibleCoefficient(catalogue.boundary_coefficient_specs,
                                                                         catalogue.boundary_coefficient_conditions,
                                                                         boundary->tags, boundary->coefficients, 0)
                                        .has_value();
        table.set(RecordValues::instanceText(data.coefficients_admissible, instance),
                  admissible ? Real{1.0} : Real{0.0});
        names.push_back(std::move(instance));
    }
    table.setNames("boundary_rows", names);
    return names;
}

/// The samples of the rows @p names of @p table (the moments, the frames and
/// the census of the stage data) for the markers of @p rows.
interfaces::SnapshotSampleAccumulators stageSamples(const RecordValues& table, const std::vector<std::string>& names,
                                                    std::span<const GroupBoundaryRow> rows,
                                                    const InterfaceStageData& data)
{
    const auto at = [](const std::string& pattern, const std::string& instance) {
        return RecordValues::instanceText(pattern, instance);
    };
    interfaces::SnapshotSampleAccumulators samples;
    for (const auto& moment : data.moments) {
        samples.moments.push_back(moment.moment);
    }
    if (data.census_quantity.has_value()) {
        samples.census_frame = data.census_frame;
    }
    samples.markers.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& instance = names[i];
        interfaces::SnapshotSampleAccumulators::Marker marker;
        marker.marker = rows[i].marker;
        for (std::size_t frame = 0; frame < data.frames.size(); ++frame) {
            marker.point_counts[frame] = stageValue<std::uint64_t>(table, at(data.frames[frame].point_count, instance));
            marker.measures[frame] = stageValue<Real>(table, at(data.frames[frame].measure, instance));
        }
        for (const auto& moment : data.moments) {
            const auto width = interfaces::sampleMomentWidth(moment.moment);
            const auto name = at(moment.sum, instance);
            if (width == 1u) {
                marker.sums.push_back(stageValue<Real>(table, name));
                continue;
            }
            const auto& sums = stageValue<std::vector<Real>>(table, name);
            if (sums.size() != width) {
                throw std::logic_error("A stage block's value '" + name + "' holds another number of sums.");
            }
            marker.sums.insert(marker.sums.end(), sums.begin(), sums.end());
        }
        if (data.census_quantity.has_value()) {
            marker.census_above = stageValue<std::uint64_t>(table, at(data.census_above, instance));
            marker.census_below = stageValue<std::uint64_t>(table, at(data.census_below, instance));
        }
        samples.markers.push_back(std::move(marker));
    }
    return samples;
}

/// Enters the samples @p samples of one marker into the row @p instance: per
/// frame its point count and measure, per moment its sum, and the census
/// counts with the remainder of the census frame's points.
void enterStageSamples(RecordValues& table, const std::string& instance,
                       const interfaces::SnapshotSampleAccumulators::Marker& samples, const InterfaceStageData& data)
{
    const auto at = [&instance](const std::string& pattern) { return RecordValues::instanceText(pattern, instance); };
    for (std::size_t frame = 0; frame < data.frames.size(); ++frame) {
        table.set(at(data.frames[frame].point_count), samples.point_counts[frame]);
        table.set(at(data.frames[frame].measure), samples.measures[frame]);
    }
    std::size_t offset = 0u;
    for (const auto& moment : data.moments) {
        const auto width = interfaces::sampleMomentWidth(moment.moment);
        const auto first = samples.sums.begin() + static_cast<std::ptrdiff_t>(offset);
        if (width == 1u) {
            table.set(at(moment.sum), *first);
        } else {
            table.set(at(moment.sum), std::vector<Real>(first, first + static_cast<std::ptrdiff_t>(width)));
        }
        offset += width;
    }
    if (data.census_quantity.has_value()) {
        const auto census_points = samples.point_counts[static_cast<std::size_t>(data.census_frame)];
        table.set(at(data.census_above), samples.census_above)
            .set(at(data.census_below), samples.census_below)
            .set(at(data.census_remainder), census_points - samples.census_above - samples.census_below);
    }
}

/// Enters the means and census label of @p summary into the row @p instance.
/// A mean whose channel the stage catalogue declares Always is zero where it
/// is absent.
void enterStageMeans(RecordValues& table, const std::string& instance,
                     const interfaces::SnapshotSampleSummary::Marker& summary, const InterfaceStageData& data,
                     const RecordCatalogue& stage_catalogue)
{
    std::size_t offset = 0u;
    for (const auto& moment : data.moments) {
        const auto width = interfaces::sampleMomentWidth(moment.moment);
        if (!moment.mean.empty()) {
            const auto channel = std::find_if(
                stage_catalogue.channels.begin(), stage_catalogue.channels.end(),
                [&moment](const systems::ChannelDeclaration& candidate) { return candidate.name == moment.mean; });
            if (channel == stage_catalogue.channels.end()) {
                throw std::invalid_argument("The stage data names a mean '" + moment.mean +
                                            "' that its stage catalogue does not declare.");
            }
            const bool zero_when_absent = channel->presence == systems::ChannelPresence::Always;
            const auto first = summary.means.begin() + static_cast<std::ptrdiff_t>(offset);
            const auto last = first + static_cast<std::ptrdiff_t>(width);
            const auto name = RecordValues::instanceText(moment.mean, instance);
            const bool present = std::all_of(first, last, [](const std::optional<Real>& mean) { return mean.has_value(); });
            if (!present && !zero_when_absent) {
                table.setAbsent(name);
            } else if (width == 1u) {
                table.set(name, first->value_or(Real{0.0}));
            } else {
                std::vector<Real> means;
                means.reserve(width);
                for (auto mean = first; mean != last; ++mean) {
                    means.push_back(mean->value_or(Real{0.0}));
                }
                table.set(name, std::move(means));
            }
        }
        offset += width;
    }
    if (data.census_quantity.has_value()) {
        table.set(RecordValues::instanceText(data.census_label, instance),
                  static_cast<std::uint64_t>(summary.census));
    }
}

/// The boundary rows of @p stage from @p table.
void takeStageRows(AcceptedInterfaceStage& stage, const RecordValues& table, const std::vector<std::string>& names,
                   const RecordCatalogue& stage_catalogue)
{
    for (std::size_t i = 0; i < stage.boundaries.size(); ++i) {
        stage.boundaries[i].values = systems::rowFromValues<RecordValue>(stage_catalogue, table, {}, names[i]);
    }
}

/// Finalises the rows @p names of @p table (a block of @p declaration with
/// the boundary rows @p rows): checks, derives, means and labels, totals.
void finalizeStageTable(RecordValues& table, const std::vector<std::string>& names,
                        std::span<const GroupBoundaryRow> rows, const FunctionalGroupDeclaration& declaration)
{
    const auto& data = stageDataOf(declaration);
    const auto& stage_catalogue = stageCatalogueOf(declaration);
    const auto summary = interfaces::finalizeSnapshotSamples(stageSamples(table, names, rows, data));
    if (!names.empty()) {
        const std::vector<std::string_view> instances(names.begin(), names.end());
        if (const auto failure = systems::firstChannelCheckFailure(data.boundary_flags, data.boundary_checks, table,
                                                                   data.texts.invalid_values, instances)) {
            throw std::invalid_argument(std::string(*failure));
        }
        systems::deriveChannels(data.boundary_derives, table, instances);
    }
    for (std::size_t i = 0; i < names.size(); ++i) {
        enterStageMeans(table, names[i], summary.markers.at(i), data, stage_catalogue);
    }
    systems::deriveChannels(data.totals, table);
    if (const auto failure = systems::firstChannelCheckFailure(data.total_flags, {}, table, data.texts.nonfinite_totals)) {
        throw std::invalid_argument(std::string(*failure));
    }
}

/// The declared per-boundary functionals of the stage data at the point's
/// level replace their channels in @p stage, whose totals are then derived
/// again; their absolute masses are appended in order.  Collective.
void evaluateStageBoundaryFunctionals(const systems::FESystem& system, const FunctionalGroupDeclaration& declaration,
                                      const interfaces::LevelSetGeometrySnapshot& snapshot,
                                      const timestepping::AttemptStageState& point, Real step_length,
                                      const systems::CollectiveCommunicator& comm, AcceptedInterfaceStage& stage)
{
    const auto& data = stageDataOf(declaration);
    std::vector<int> boundaries;
    boundaries.reserve(stage.boundaries.size());
    for (const auto& row : stage.boundaries) {
        boundaries.push_back(row.marker);
    }
    std::vector<std::string_view> quantities;
    quantities.reserve(data.boundary_functionals.size());
    for (const auto& functional : data.boundary_functionals) {
        quantities.push_back(functional.first);
    }
    const auto declared = systems::declaredBoundaryFunctionalForms(system, declaration.prefix, snapshot, boundaries,
                                                                   declaration.active_side, quantities);
    std::vector<forms::FormExpr> functional_forms;
    functional_forms.reserve(declared.size());
    for (const auto& entry : declared) {
        functional_forms.push_back(entry.form);
    }
    const auto values = systems::evaluateFunctionalFormsAtLevel(
        system, functional_forms, point.state, point.level, step_length, comm,
        RecordValues::instanceText(data.texts.boundary_functionals_differ,
                                   std::to_string(declaration.interface.interface_marker)));
    if (declared.empty()) {
        return;
    }
    RecordValues table;
    const auto names = enterStageRows(table, stage, declaration);
    for (std::size_t k = 0; k < declared.size(); ++k) {
        const auto functional = std::find_if(
            data.boundary_functionals.begin(), data.boundary_functionals.end(),
            [&](const std::pair<std::string, std::string>& entry) { return entry.first == declared[k].quantity; });
        for (std::size_t i = 0; i < stage.boundaries.size(); ++i) {
            if (stage.boundaries[i].marker == declared[k].boundary) {
                table.set(RecordValues::instanceText(functional->second, names[i]), values[k].value);
            }
        }
        stage.declared_functional_masses.emplace_back(declared[k].name, values[k].absolute_mass);
    }
    systems::deriveChannels(data.totals, table);
    const auto& stage_catalogue = stageCatalogueOf(declaration);
    stage.values = systems::rowFromValues<RecordValue>(stage_catalogue, table);
    takeStageRows(stage, table, names, stage_catalogue);
}

/// The stage block of the group @p declaration at @p point.  Collective.
AcceptedInterfaceStage evaluateGroupStage(const systems::FESystem& system,
                                          const FunctionalGroupDeclaration& declaration,
                                          const assembly::CutIntegrationContext& context,
                                          const timestepping::AttemptStageState& point, Real step_length,
                                          std::uint64_t previous_state_revision,
                                          std::uint64_t endpoint_state_revision,
                                          const systems::CollectiveCommunicator& comm,
                                          const InterfaceStageEvaluationTexts& texts)
{
    const auto& data = stageDataOf(declaration);
    const auto& catalogue = catalogueOf(declaration);
    const int interface_marker = declaration.interface.interface_marker;
    const auto marker_text = std::to_string(interface_marker);
    const auto* slot = namedSlot(declaration, data.field_slot);
    if (slot == nullptr) {
        throw std::invalid_argument("A functional group declaration lacks the field slot its stage data samples.");
    }
    const auto field = slot->requirement.field;
    const auto boundaries = stageBoundaries(declaration);
    // The group's words, then each stage boundary's: marker, tag word and
    // effective coefficients in spec order.
    const auto boundary_text = RecordValues::instanceText(texts.boundary_words_differ, marker_text);
    systems::requireCoefficientWordConsensus(
        std::array<Real, 3>{static_cast<Real>(interface_marker), static_cast<Real>(field),
                            static_cast<Real>(boundaries.size())},
        comm, texts.group_words_differ);
    for (const auto* boundary : boundaries) {
        std::vector<Real> words{static_cast<Real>(boundary->marker), static_cast<Real>(boundary->tags)};
        for (std::size_t i = 0; i < catalogue.boundary_coefficient_specs.size(); ++i) {
            words.push_back(coefficientReal(catalogue.boundary_coefficient_specs[i],
                                            i < boundary->coefficients.size() ? boundary->coefficients[i]
                                                                              : std::nullopt));
        }
        systems::requireCoefficientWordConsensus(words, comm, boundary_text);
    }
    const auto& snapshot = agreedInterfaceSnapshot(context, system.meshAccess(), interface_marker, comm, texts.snapshot);
    std::optional<AcceptedInterfaceStage> local;
    try {
        const auto evaluator = interfaces::makeSnapshotVectorFieldEvaluator(
            systems::snapshotFieldAccess(system, field), point.state, texts.field_context,
            /*allow_scalar_product_fast_path=*/true, texts.field_name);
        local = sampleInterfaceStage(snapshot, declaration, evaluator);
    } catch (const std::exception&) {
        local.reset();
    }
    if (systems::collectiveMinDouble(local.has_value() ? 1.0 : 0.0, comm) != 1.0) {
        throw std::runtime_error(RecordValues::instanceText(texts.evaluation_failed, marker_text));
    }
    auto stage = std::move(*local);
    const std::array<std::uint64_t, 1> row_count{stage.boundaries.size()};
    systems::requireWordConsensus(row_count, comm,
                                  RecordValues::instanceText(texts.boundary_count_differs, marker_text));
    // The rows' samples, summed over the ranks in order.
    {
        RecordValues table;
        const auto names = enterStageRows(table, stage, declaration);
        auto samples = stageSamples(table, names, stage.boundaries, data);
        interfaces::reduceSnapshotSamples(samples, comm);
        for (std::size_t i = 0; i < names.size(); ++i) {
            enterStageSamples(table, names[i], samples.markers[i], data);
        }
        takeStageRows(stage, table, names, stageCatalogueOf(declaration));
    }
    std::exception_ptr local_completion_failure;
    try {
        finalizeInterfaceStage(stage, declaration);
        static_cast<systems::AcceptedStageProvenance&>(stage) = systems::AcceptedStageProvenance{
            .stage_level = point.level,
            .sample_index = point.sample_index,
            .previous_state_revision = previous_state_revision,
            .endpoint_state_revision = endpoint_state_revision,
            .stage_state_revision = systems::acceptedStageRevision(previous_state_revision, endpoint_state_revision,
                                                                   snapshot.revision().snapshot_revision_key,
                                                                   point.level, point.state),
            .geometry_revision = snapshot.revision(),
        };
    } catch (...) {
        local_completion_failure = std::current_exception();
    }
    systems::requireCollectivePhasePreparation(local_completion_failure, comm, texts.completion_phase);
    evaluateStageBoundaryFunctionals(system, declaration, snapshot, point, step_length, comm, stage);
    return stage;
}

/// The stage blocks of the declarations at @p point, appended to @p stages.
/// Collective.
void evaluateStagesAtPoint(const systems::FESystem& system, std::span<const FunctionalGroupDeclaration> declarations,
                           const timestepping::AttemptStageState& point, Real step_length,
                           std::uint64_t previous_state_revision, std::uint64_t endpoint_state_revision,
                           std::vector<std::vector<AcceptedInterfaceStage>>& stages)
{
    const auto comm = systems::activeCollectiveCommunicator(system);
    const FunctionalGroupDeclaration* first = nullptr;
    std::uint64_t group_count = 0u;
    for (const auto& declaration : declarations) {
        if (hasStageBoundary(declaration)) {
            first = first == nullptr ? &declaration : first;
            ++group_count;
        }
    }
    // The texts of the first group's stage data; a rank without such a group
    // reaches a refusal only when the count differs.
    const InterfaceStageEvaluationTexts texts =
        first != nullptr ? stageDataOf(*first).texts : InterfaceStageEvaluationTexts{};
    std::exception_ptr local_preparation_failure;
    try {
        for (std::size_t i = 0; i < declarations.size(); ++i) {
            if (hasStageBoundary(declarations[i])) {
                stages[i].reserve(stages[i].size() + 1u);
            }
        }
    } catch (...) {
        local_preparation_failure = std::current_exception();
    }
    systems::requireCollectivePhasePreparation(local_preparation_failure, comm, texts.preparation_phase);
    systems::requireWordConsensus(std::span<const std::uint64_t>(&group_count, 1u), comm, texts.groups_differ);
    if (group_count == 0u) {
        return;
    }
    // The level of the point: finite times, a stage fraction in (0, 1] (in [0, 1] for a level with evaluation
    // samples, whose list is well formed and names the point's stage); with integrator parameters, parameters of
    // the issuing integrator's family that agree with the stage fraction and with the step length.
    const auto identities = systems::operatorStageTimeIdentities(point.level, stageDataOf(*first).identity_factor);
    const bool local_provenance_incomplete =
        !(identities.finite_times && identities.stage_fraction && identities.samples) || !std::isfinite(step_length) ||
        step_length < 0. || previous_state_revision == 0u || endpoint_state_revision == 0u ||
        !timestepping::timeLevelParametersAgree(point.level, step_length).all();
    if (systems::collectiveAnyTrue(local_provenance_incomplete, comm)) {
        throw std::runtime_error(std::string(texts.provenance_incomplete));
    }
    systems::requireCoefficientWordConsensus(std::array<Real, 2>{point.level.state_time, step_length}, comm,
                                             texts.clocks_differ);
    const std::array<std::uint64_t, 1> state_size{point.state.size()};
    systems::requireWordConsensus(state_size, comm, texts.state_sizes_differ);
    const auto* context = system.cutIntegrationContext();
    if (systems::collectiveMinDouble(context != nullptr ? 1.0 : 0.0, comm) != 1.0) {
        throw std::runtime_error(std::string(texts.context_missing));
    }
    for (std::size_t i = 0; i < declarations.size(); ++i) {
        if (!hasStageBoundary(declarations[i])) {
            continue;
        }
        stages[i].push_back(evaluateGroupStage(system, declarations[i], *context, point, step_length,
                                               previous_state_revision, endpoint_state_revision, comm, texts));
    }
}

} // namespace

AcceptedInterfaceStage sampleInterfaceStage(const interfaces::LevelSetGeometrySnapshot& snapshot,
                                            const FunctionalGroupDeclaration& declaration,
                                            const interfaces::SnapshotVectorEvaluator& field)
{
    const auto& data = stageDataOf(declaration);
    const auto& catalogue = catalogueOf(declaration);
    const auto& stage_catalogue = stageCatalogueOf(declaration);
    // The law's coefficients: the group's, then each stage boundary's.
    std::vector<Real> group_coefficients;
    for (const auto position : data.law_group_coefficients) {
        const auto& spec = catalogue.coefficient_specs.at(position);
        const std::optional<params::Value> value =
            position < declaration.coefficients.size() ? declaration.coefficients[position] : std::nullopt;
        if (systems::firstInadmissibleCoefficient(std::span<const params::Spec>(&spec, 1u),
                                                  catalogue.coefficient_conditions, declaration.switches,
                                                  std::span<const std::optional<params::Value>>(&value, 1u), 0)
                .has_value()) {
            throw std::invalid_argument(std::string(data.texts.group_coefficients));
        }
        group_coefficients.push_back(coefficientReal(spec, value));
    }
    interfaces::SnapshotSampleSpec spec;
    spec.active_side = declaration.active_side;
    for (const auto* boundary : stageBoundaries(declaration)) {
        if (systems::firstInadmissibleCoefficient(catalogue.boundary_coefficient_specs,
                                                  catalogue.boundary_coefficient_conditions, boundary->tags,
                                                  boundary->coefficients, 0)
                .has_value()) {
            throw std::invalid_argument(std::string(data.texts.boundary_coefficients));
        }
        if (boundary->point_law == nullptr || (spec.law != nullptr && boundary->point_law != spec.law)) {
            throw std::invalid_argument("sampleInterfaceStage: the stage boundaries of a group share one point law.");
        }
        spec.law = boundary->point_law;
        auto coefficients = group_coefficients;
        for (std::size_t i = 0; i < catalogue.boundary_coefficient_specs.size(); ++i) {
            coefficients.push_back(coefficientReal(catalogue.boundary_coefficient_specs[i], boundary->coefficients[i]));
        }
        spec.markers.push_back(interfaces::SnapshotSampleMarker{
            .marker = boundary->marker, .tags = boundary->tags, .coefficients = std::move(coefficients)});
    }
    spec.field = &field;
    for (const auto& moment : data.moments) {
        spec.moments.push_back(moment.moment);
    }
    spec.census_quantity = data.census_quantity;
    spec.census_frame = data.census_frame;
    spec.law_output_count = data.law_output_count;
    spec.texts = data.texts.samples;
    const auto samples = interfaces::sampleSnapshot(snapshot, spec);

    AcceptedInterfaceStage stage;
    stage.values.assign(systems::catalogueRowSize(stage_catalogue), RecordValue{});
    for (const auto& marker : samples.markers) {
        stage.boundaries.push_back(GroupBoundaryRow{
            .marker = marker.marker,
            .values = std::vector<RecordValue>(systems::catalogueRowSize(stage_catalogue, true))});
    }
    RecordValues table;
    const auto names = enterStageRows(table, stage, declaration);
    for (std::size_t i = 0; i < names.size(); ++i) {
        enterStageSamples(table, names[i], samples.markers[i], data);
    }
    finalizeStageTable(table, names, stage.boundaries, declaration);
    stage.values = systems::rowFromValues<RecordValue>(stage_catalogue, table);
    takeStageRows(stage, table, names, stage_catalogue);
    return stage;
}

void finalizeInterfaceStage(AcceptedInterfaceStage& stage, const FunctionalGroupDeclaration& declaration)
{
    RecordValues table;
    const auto names = enterStageRows(table, stage, declaration);
    finalizeStageTable(table, names, stage.boundaries, declaration);
    const auto& stage_catalogue = stageCatalogueOf(declaration);
    stage.values = systems::rowFromValues<RecordValue>(stage_catalogue, table);
    takeStageRows(stage, table, names, stage_catalogue);
}

std::vector<std::vector<AcceptedInterfaceStage>> evaluateAcceptedInterfaceStages(
    const systems::FESystem& system, std::span<const FunctionalGroupDeclaration> declarations,
    std::span<const timestepping::AttemptStageState> points, ConservativePhaseGeometryTransaction* transaction,
    Real step_length, std::uint64_t previous_state_revision, std::uint64_t endpoint_state_revision)
{
    std::vector<std::vector<AcceptedInterfaceStage>> stages(declarations.size());
    for (const auto& point : points) {
        if (transaction != nullptr) {
            (void)transaction->refresh(point.state);
        }
        evaluateStagesAtPoint(system, declarations, point, step_length, previous_state_revision,
                              endpoint_state_revision, stages);
    }
    return stages;
}

std::vector<FieldId> interfaceStageCapturedFields(std::span<const FunctionalGroupDeclaration> declarations)
{
    std::vector<FieldId> fields;
    for (const auto& declaration : declarations) {
        const auto boundaries = stageBoundaries(declaration);
        if (boundaries.empty()) {
            continue;
        }
        fields.push_back(declaration.interface.level_set_field);
        for (const auto& need : catalogueOf(declaration).slot_needs) {
            if (std::none_of(boundaries.begin(), boundaries.end(), [&](const GroupBoundaryDeclaration* boundary) {
                    return boundaryNeedsSlot(need, *boundary);
                })) {
                continue;
            }
            const auto* slot = namedSlot(declaration, need.slot);
            if (slot == nullptr) {
                throw std::invalid_argument("interfaceStageCapturedFields: a declaration lacks a field slot its "
                                            "catalogue needs for a boundary evaluated at a stage.");
            }
            fields.push_back(slot->requirement.field);
        }
    }
    return fields;
}

std::uint64_t interfaceStageBoundaryFingerprint(const assembly::IMeshAccess& mesh,
                                                std::span<const FunctionalGroupDeclaration> declarations,
                                                const InterfaceStageCaptureData& data)
{
    std::vector<int> markers;
    for (const auto& declaration : declarations) {
        for (const auto* boundary : stageBoundaries(declaration)) {
            markers.push_back(boundary->marker);
        }
    }
    return systems::record_support::boundaryFaceIncidenceFingerprint(mesh, markers, data.boundary_fingerprint_tag,
                                                                    data.boundary_fingerprint_texts);
}

timestepping::AttemptStageContext stageCaptureContext(const systems::FESystem& system,
                                                      const systems::CollectiveCommunicator& comm, bool declared,
                                                      const systems::OperatorStageCapabilities& stage_capabilities,
                                                      std::string_view stage_record_name,
                                                      const timestepping::StepIntegrationSource& integration_source,
                                                      std::span<const FunctionalGroupDeclaration> declarations,
                                                      GlobalIndex state_size)
{
    const auto* store = system.findAttachment<FunctionalGroupStore>();
    const bool owner_data = store != nullptr && store->texts.has_value();
    if (declared && !owner_data) {
        throw std::invalid_argument("stageCaptureContext: a declared capture needs the owner's data of the system's "
                                    "functional groups.");
    }
    const InterfaceStageCaptureData data = owner_data ? store->texts->stage_capture : InterfaceStageCaptureData{};
    return timestepping::AttemptStageContext{
        .system = &system,
        .comm = comm,
        .declared = declared,
        .stage_capabilities = stage_capabilities,
        .stage_record_name = stage_record_name,
        .integration_source = integration_source,
        .state_size = state_size,
        .captured_fields = interfaceStageCapturedFields(declarations),
        .boundary_fingerprint =
            [declarations, data](const assembly::IMeshAccess& mesh) {
                return interfaceStageBoundaryFingerprint(mesh, declarations, data);
            },
        .identity_factor = data.identity_factor,
        .texts = data.texts,
        .slice_texts = data.slice_texts,
    };
}

ConstFunctionalGroupHistory::ConstFunctionalGroupHistory(const systems::FESystem& system) noexcept
    : store_(system.findAttachment<FunctionalGroupStore>())
{
}

std::span<const FunctionalGroupDeclaration> ConstFunctionalGroupHistory::declarations() const noexcept
{
    return store_ == nullptr ? std::span<const FunctionalGroupDeclaration>{}
                             : std::span<const FunctionalGroupDeclaration>(store_->groups.declarations);
}

std::span<const systems::ResidualWorkDeclaration> ConstFunctionalGroupHistory::residualWork() const noexcept
{
    return store_ == nullptr ? std::span<const systems::ResidualWorkDeclaration>{}
                             : std::span<const systems::ResidualWorkDeclaration>(store_->residual_work);
}

const std::optional<systems::ExternalWorkCoverage>& ConstFunctionalGroupHistory::externalWorkCoverage()
    const noexcept
{
    static const std::optional<systems::ExternalWorkCoverage> none{};
    return store_ == nullptr ? none : store_->external_work;
}

std::span<const FunctionalGroupRecord> ConstFunctionalGroupHistory::history() const noexcept
{
    return store_ == nullptr ? std::span<const FunctionalGroupRecord>{}
                             : std::span<const FunctionalGroupRecord>(store_->groups.history);
}

FunctionalGroupHistory functionalGroupHistory(systems::FESystem& system)
{
    return FunctionalGroupHistory(system);
}

ConstFunctionalGroupHistory functionalGroupHistory(const systems::FESystem& system) noexcept
{
    return ConstFunctionalGroupHistory(system);
}

} // namespace level_set
} // namespace FE
} // namespace svmp
