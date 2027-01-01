/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/AcceptedInterfaceRecords.h"

#include "Analysis/DiscreteEnergyIdentity.h"
#include "Assembly/CutIntegrationContext.h"
#include "Core/FEConfig.h"
#include "Core/FEException.h"
#include "Forms/FormExpr.h"
#include "Geometry/CutQuadratureMapping.h"
#include "Interfaces/LevelSetInterfaceDomain.h"
#include "LevelSet/LevelSetConservativePhaseWorkflow.h"
#include "LevelSet/LevelSetCutTopology.h"
#include "LevelSet/LevelSetOptions.h"
#include "LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h"
#include "LevelSet/Maintenance/MaintenanceSubstageLedger.h"
#include "PostProcessing/DerivedResultRegistry.h"
#include "Spaces/FunctionSpace.h"
#include "Systems/FESystem.h"
#include "Systems/FunctionalFormEvaluator.h"
#include "Systems/FunctionalForms.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemState.h"
#include "TimeStepping/DiscreteEnergyLaw.h"
#include "TimeStepping/StepIntegration.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <exception>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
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

/// "declared.<switch name>" per bit of @p switches and "declared.<key>" per
/// coefficient of @p coefficients (its effective value), as @p catalogue names
/// them.
void enterDeclaredGroupValues(RecordValues& values, std::uint32_t switches,
                              std::span<const std::optional<params::Value>> coefficients,
                              const RecordCatalogue& catalogue)
{
    for (std::size_t bit = 0; bit < catalogue.switch_names.size(); ++bit) {
        values.set("declared." + catalogue.switch_names[bit], ((switches >> bit) & 1u) != 0u);
    }
    const auto& specs = catalogue.coefficient_specs;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const std::optional<params::Value> value = i < coefficients.size() ? coefficients[i] : std::nullopt;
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

/// The channel of @p catalogue that @p functional fills; nullptr when the catalogue declares none.
const systems::ChannelDeclaration* pairedChannel(const RecordCatalogue& catalogue,
                                                 const InterfaceStageBoundaryFunctional& functional) noexcept
{
    const auto position = systems::catalogueChannelPosition(catalogue, functional.channel);
    return position.has_value() ? &catalogue.channels[*position] : nullptr;
}

/// The name of the functional that component @p k of @p functional reads into its channel @p channel: the quantity,
/// with ".<k>" for a channel of several components (catalogueEntryName).
std::string pairedQuantity(const InterfaceStageBoundaryFunctional& functional,
                           const systems::ChannelDeclaration& channel, std::size_t k)
{
    return systems::catalogueEntryName(functional.quantity, {}, std::nullopt,
                                       channel.components > 1u ? std::optional<std::size_t>(k) : std::nullopt);
}

/// Whether @p boundary carries every tag of @p functional.
bool carriesTags(const GroupBoundaryDeclaration& boundary, const InterfaceStageBoundaryFunctional& functional) noexcept
{
    return (boundary.tags & functional.boundary_tags) == functional.boundary_tags;
}

/// Whether the per-boundary functionals of @p data cover the reads of @p stage_catalogue: each names an instance
/// channel that takes its value from a declared functional (functional_read), and each such channel of the catalogue
/// is named by exactly one of them.  Reads only the declaration's data.
bool boundaryFunctionalsCoverReads(const RecordCatalogue& stage_catalogue, const InterfaceStageData& data)
{
    std::vector<std::size_t> named(stage_catalogue.channels.size(), 0u);
    for (const auto& functional : data.boundary_functionals) {
        const auto position = systems::catalogueChannelPosition(stage_catalogue, functional.channel);
        if (!position.has_value()) {
            return false;
        }
        const auto& channel = stage_catalogue.channels[*position];
        if (!channel.functional_read.has_value() || !systems::isInstanceChannel(channel)) {
            return false;
        }
        ++named[*position];
    }
    for (std::size_t i = 0; i < stage_catalogue.channels.size(); ++i) {
        if (stage_catalogue.channels[i].functional_read.has_value() && named[i] != 1u) {
            return false;
        }
    }
    return true;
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
    enterDeclaredGroupValues(values, declaration.switches, declaration.coefficients, catalogueOf(declaration));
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

/// A text that holds a character other than white space.
bool namedText(std::string_view text) noexcept
{
    return text.find_first_not_of(" \t\r\n") != std::string_view::npos;
}

// ---- The shared parts of the declared interface groups' words and installs ----

/// The words of an interface identity: its marker (sign-extended), level-set
/// field, level-set field name, domain id and isovalue (-0 as +0).
void appendInterfaceIdentityWords(CanonicalWords& words, const LevelSetGeometryDeclaration& interface)
{
    appendCanonicalSignExtended(words, interface.interface_marker);
    appendCanonicalZeroExtended(words, interface.level_set_field);
    appendCanonicalString(words, interface.level_set_field_name);
    appendCanonicalString(words, interface.domain_id);
    appendRealWord(words, interface.isovalue);
}

/// The words of field slots, in order: each slot's name, field, required
/// data, side, shape, scope and unknown-vector flag.
void appendFieldSlotWords(CanonicalWords& words, std::span<const FieldSlot> fields)
{
    appendCanonicalSequence(words, fields, [](CanonicalWords& out, const FieldSlot& slot) {
        appendCanonicalString(out, slot.name);
        appendCanonicalZeroExtended(out, slot.requirement.field);
        appendCanonicalZeroExtended(out, slot.requirement.required);
        appendCanonicalZeroExtended(out, slot.requirement.interface_side);
        appendCanonicalZeroExtended(out, slot.shape);
        appendCanonicalZeroExtended(out, slot.scope);
        appendCanonicalBool(out, slot.in_unknown_vector);
    });
}

/// Whether a registered field has a declared shape and scope: it has a space
/// and the scope; a vector field at least @p dimension components and value
/// dimension; a scalar field one of each (@p dimension unread); any other
/// shape does not hold.
bool fieldShapeHolds(const systems::FieldRecord& field, systems::FieldShapeKind shape, systems::FieldScope scope,
                     int dimension)
{
    if (field.scope != scope || field.space == nullptr) {
        return false;
    }
    const int value_dimension = field.space->value_dimension();
    if (shape == systems::FieldShapeKind::VectorField) {
        return field.components >= dimension && value_dimension >= dimension;
    }
    if (shape == systems::FieldShapeKind::ScalarField) {
        return field.components == 1 && value_dimension == 1;
    }
    return false;
}

/// Whether a declared slot's registered field fits the slot: a spatial
/// dimension in [1, 3], the slot's shape and scope (fieldShapeHolds), and the
/// unknown vector when the slot says so.
bool fieldSlotHolds(const systems::FESystem& system, const FieldSlot& slot, int dimension)
{
    return dimension >= 1 && dimension <= 3 &&
           fieldShapeHolds(system.fieldRecord(slot.requirement.field), slot.shape, slot.scope, dimension) &&
           (!slot.in_unknown_vector || system.fieldParticipatesInUnknownVector(slot.requirement.field));
}

/// The installed declaration of interface marker @p marker, or nullptr.
template <class Declaration>
const Declaration* declarationForMarker(std::span<const Declaration> declarations, int marker) noexcept
{
    const auto found = std::find_if(declarations.begin(), declarations.end(), [&](const Declaration& existing) {
        return existing.interface.interface_marker == marker;
    });
    return found == declarations.end() ? nullptr : &*found;
}

/// The one repeated-declaration rule of the interface-group installs. After
/// this service's own admission gate and every validation: a declaration of
/// an installed interface marker is refused, equal or not.  @p installed is
/// the service's own store; @p refusal gives the service's text for the
/// installed declaration of @p marker.
template <class Declaration, class Refusal>
void refuseInstalledMarker(std::span<const Declaration> installed, int marker, const Refusal& refusal)
{
    if (const auto* existing = declarationForMarker(installed, marker)) {
        refuse(refusal(*existing));
    }
}

/// Keeps @p declarations and their gathered check-step flags @p flags (one
/// entry per declaration) ordered by interface marker, a stable sort.
template <class Declaration, class Flags>
void sortByInterfaceMarker(std::vector<Declaration>& declarations, std::vector<Flags>& flags)
{
    std::vector<std::size_t> order(declarations.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return declarations[a].interface.interface_marker < declarations[b].interface.interface_marker;
    });
    std::vector<Declaration> sorted_declarations;
    std::vector<Flags> sorted_flags;
    for (const auto i : order) {
        sorted_declarations.push_back(std::move(declarations[i]));
        sorted_flags.push_back(std::move(flags[i]));
    }
    declarations = std::move(sorted_declarations);
    flags = std::move(sorted_flags);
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
    appendInterfaceIdentityWords(words, declaration.interface);
    appendCanonicalZeroExtended(words, declaration.active_side);
    appendFieldSlotWords(words, declaration.fields);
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
    enterDeclaredGroupValues(values, declaration.switches, declaration.coefficients, catalogue);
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
    enterDeclaredGroupValues(values, declaration.switches, declaration.coefficients, catalogue);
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
    refuseIf(!namedText(declaration.source.owner), texts.owner_empty);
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
    refuseIf(!namedText(coverage.owner), texts.owner_empty);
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
    refuseIf(!fieldShapeHolds(system_->fieldRecord(interface.level_set_field), systems::FieldShapeKind::ScalarField,
                              systems::FieldScope::VolumeCell, 0),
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
        refuseIf(!fieldSlotHolds(*system_, *slot, dimension), texts.slot_shape);
    }

    // The per-boundary functionals of the stage data cover the stage catalogue's reads.
    if (has_stage_boundary && declaration.stage_evaluation) {
        const auto& data = *declaration.stage_evaluation;
        refuseIf(!boundaryFunctionalsCoverReads(*declaration.stage_catalogue, data),
                 RecordValues::instanceText(data.texts.read_coverage, std::to_string(interface.interface_marker)));
    }

    // One declaration per interface marker; one holder of the single-owner switches.
    const auto declared = groups.declarations();
    refuseInstalledMarker(declared, interface.interface_marker, [&](const FunctionalGroupDeclaration& installed) {
        return RecordValues::instanceText(
            RecordValues::instanceText(texts.interface_owned, std::to_string(interface.interface_marker)),
            installed.owner);
    });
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
    sortByInterfaceMarker(stored, store_->check_step_flags);
    const auto* installed = declarationForMarker(std::span<const FunctionalGroupDeclaration>(stored), marker);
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
                    kept.law_samples.size() != replayed.law_samples.size() ||
                    kept.centroid_secants != replayed.centroid_secants) {
                    return false;
                }
                for (std::size_t s = 0; s < kept.stages.size(); ++s) {
                    if (!sameStage(stageCatalogueOf(declarations[i]), kept.stages[s], replayed.stages[s])) {
                        return false;
                    }
                }
                // The law-sample blocks are rows of the record catalogue.
                for (std::size_t s = 0; s < kept.law_samples.size(); ++s) {
                    if (!sameStage(catalogue, kept.law_samples[s], replayed.law_samples[s])) {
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
                                                         const systems::CollectiveCommunicator& comm,
                                                         bool attempt_evaluated)
{
    if (!attempt_evaluated) {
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
        for (const auto* blocks : {&record.stages, &record.law_samples}) {
            for (const auto& block : *blocks) {
                if (std::none_of(points.begin(), points.end(), [&](const timestepping::AttemptStageState& at) {
                        return at.sample_index == block.sample_index;
                    })) {
                    throw std::logic_error("FunctionalGroupHistory::bindPendingStagesToEndpoint: a pending stage "
                                           "block has no evaluation point of its sample index.");
                }
            }
        }
    }
    systems::bindAcceptedStagesToEndpointRevision(
        std::span<FunctionalGroupRecord>(store_->groups.pending),
        [](FunctionalGroupRecord& record) { return std::span<AcceptedInterfaceStage>(record.stages); }, state_of,
        endpoint_revision, comm, texts.binding);
    systems::bindAcceptedStagesToEndpointRevision(
        std::span<FunctionalGroupRecord>(store_->groups.pending),
        [](FunctionalGroupRecord& record) { return std::span<AcceptedInterfaceStage>(record.law_samples); },
        state_of, endpoint_revision, comm, texts.binding);
}

// ---------------------------------------------------------------------------
// The stage blocks of an attempt
// ---------------------------------------------------------------------------

std::vector<FunctionalGroupRecord> stageOnlyRecords(std::span<const FunctionalGroupDeclaration> declarations,
                                                    std::vector<InterfaceStageBlocks> blocks,
                                                    const InterfaceStageLawSampling& sampling,
                                                    const FunctionalGroupEvaluation* evaluation)
{
    bool shaped = blocks.size() == declarations.size();
    for (std::size_t i = 0; shaped && i < declarations.size(); ++i) {
        shaped = hasStageBoundary(declarations[i]) != blocks[i].stages.empty();
    }
    if (!shaped) {
        throw std::invalid_argument("stageOnlyRecords: each declaration with a stage boundary has its stage blocks, "
                                    "and every other declaration none.");
    }
    for (std::size_t i = 0; i < declarations.size(); ++i) {
        if (!blocks[i].law_samples.empty() &&
            !interfaceStageCaptureNeed(declarations[i], sampling, evaluation).law_samples) {
            throw std::invalid_argument("stageOnlyRecords: only a declaration whose step means read law samples has "
                                        "law-sample blocks.");
        }
    }
    std::vector<FunctionalGroupRecord> records(declarations.size());
    for (std::size_t i = 0; i < declarations.size(); ++i) {
        records[i].stages = std::move(blocks[i].stages);
        records[i].law_samples = std::move(blocks[i].law_samples);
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

/// The number of components of the channel @p name of @p catalogue, which the stage data names as @p what; a name
/// the catalogue does not declare is a defect of the stage data.
std::size_t stageChannelComponents(const RecordCatalogue& catalogue, const std::string& name, std::string_view what)
{
    const auto position = systems::catalogueChannelPosition(catalogue, name);
    if (!position.has_value()) {
        throw std::invalid_argument("The stage data names " + std::string(what) + " '" + name +
                                    "' that its stage catalogue does not declare.");
    }
    return catalogue.channels[*position].components;
}

/// What the finalisation reads of one row of a stage block before its checks: each moment's measure and the
/// components of its integral, and the census measure and counts.
struct StageRowReads {
    std::vector<Real> measures{};
    std::vector<std::vector<Real>> sums{};
    Real census_measure{0.0};
    std::uint64_t census_above{0};
    std::uint64_t census_below{0};
};

/// The reads of the rows @p names of @p table by the stage data @p data: per row each of its point counts as an
/// unsigned integer, each moment's measure as a real and its integral as a real or, for a channel of several
/// components, a real array of that many, and, with a census, the census measure and counts (stageValue).
std::vector<StageRowReads> readStageRows(const RecordValues& table, const std::vector<std::string>& names,
                                         const InterfaceStageData& data, const RecordCatalogue& stage_catalogue)
{
    const auto at = [](const std::string& pattern, const std::string& instance) {
        return RecordValues::instanceText(pattern, instance);
    };
    std::vector<std::size_t> widths;
    widths.reserve(data.moments.size());
    for (const auto& moment : data.moments) {
        widths.push_back(stageChannelComponents(stage_catalogue, moment.sum, "an integral"));
    }
    std::vector<StageRowReads> rows;
    rows.reserve(names.size());
    for (const auto& instance : names) {
        auto& row = rows.emplace_back();
        for (const auto& count : data.point_counts) {
            static_cast<void>(stageValue<std::uint64_t>(table, at(count, instance)));
        }
        for (std::size_t m = 0; m < data.moments.size(); ++m) {
            const auto& moment = data.moments[m];
            row.measures.push_back(stageValue<Real>(table, at(moment.measure, instance)));
            const auto name = at(moment.sum, instance);
            if (widths[m] == 1u) {
                row.sums.push_back({stageValue<Real>(table, name)});
                continue;
            }
            const auto& sums = stageValue<std::vector<Real>>(table, name);
            if (sums.size() != widths[m]) {
                throw std::logic_error("A stage block's value '" + name + "' holds another number of sums.");
            }
            row.sums.push_back(sums);
        }
        if (!data.census_measure.empty()) {
            row.census_measure = stageValue<Real>(table, at(data.census_measure, instance));
            row.census_above = stageValue<std::uint64_t>(table, at(data.census_above, instance));
            row.census_below = stageValue<std::uint64_t>(table, at(data.census_below, instance));
        }
    }
    return rows;
}

/// Enters into the row @p instance the means and the census label of its reads @p row: each moment's mean, its
/// integral times (1 / measure) per component where the measure is positive, absent otherwise and zero for a mean
/// whose channel the stage catalogue declares Always; the label interfaces::signCensusOf(census measure, above,
/// below).
void enterStageMeans(RecordValues& table, const std::string& instance, const StageRowReads& row,
                     const InterfaceStageData& data, const RecordCatalogue& stage_catalogue)
{
    for (std::size_t m = 0; m < data.moments.size(); ++m) {
        const auto& moment = data.moments[m];
        if (moment.mean.empty()) {
            continue;
        }
        const auto channel = systems::catalogueChannelPosition(stage_catalogue, moment.mean);
        if (!channel.has_value()) {
            throw std::invalid_argument("The stage data names a mean '" + moment.mean +
                                        "' that its stage catalogue does not declare.");
        }
        const bool zero_when_absent = stage_catalogue.channels[*channel].presence == systems::ChannelPresence::Always;
        const auto name = RecordValues::instanceText(moment.mean, instance);
        const Real measure = row.measures[m];
        const auto& sums = row.sums[m];
        if (!(measure > Real{0.0}) && !zero_when_absent) {
            table.setAbsent(name);
            continue;
        }
        std::vector<Real> means(sums.size(), Real{0.0});
        if (measure > Real{0.0}) {
            const Real inverse_measure = Real{1.0} / measure;
            for (std::size_t k = 0; k < sums.size(); ++k) {
                means[k] = sums[k] * inverse_measure;
            }
        }
        if (means.size() == 1u) {
            table.set(name, means.front());
        } else {
            table.set(name, std::move(means));
        }
    }
    if (!data.census_measure.empty()) {
        table.set(RecordValues::instanceText(data.census_label, instance),
                  static_cast<std::uint64_t>(
                      interfaces::signCensusOf(row.census_measure, row.census_above, row.census_below)));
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

/// Finalises the rows @p names of @p table, a block of @p declaration: reads, checks, means and labels, totals.
void finalizeStageTable(RecordValues& table, const std::vector<std::string>& names,
                        const FunctionalGroupDeclaration& declaration)
{
    const auto& data = stageDataOf(declaration);
    const auto& stage_catalogue = stageCatalogueOf(declaration);
    const auto reads = readStageRows(table, names, data, stage_catalogue);
    if (!names.empty()) {
        const std::vector<std::string_view> instances(names.begin(), names.end());
        if (const auto failure = systems::firstChannelCheckFailure(data.boundary_flags, data.boundary_checks, table,
                                                                   data.texts.invalid_values, instances)) {
            throw std::invalid_argument(std::string(*failure));
        }
    }
    for (std::size_t i = 0; i < names.size(); ++i) {
        enterStageMeans(table, names[i], reads[i], data, stage_catalogue);
    }
    systems::deriveChannels(data.totals, table);
    if (const auto failure = systems::firstChannelCheckFailure(data.total_flags, {}, table, data.texts.nonfinite_totals)) {
        throw std::invalid_argument(std::string(*failure));
    }
}

/// One list of words of an interface group that every rank must hold, and
/// the text that refuses it.
struct GroupWordList {
    std::span<const Real> words{};
    std::string_view text{};
};

/// The rank-local result of an interface group's collective sampling and the
/// agreed snapshot it was taken on.
template <class Local>
struct CollectiveGroupSample {
    const interfaces::LevelSetGeometrySnapshot* snapshot{nullptr};
    Local local;
};

/**
 * The one collective sampling body of a declared interface group, which the
 * stage blocks (evaluateGroupStage) and the two-sided groups
 * (evaluateTwoSidedStages) share: each list of @p words agreed across @p comm
 * in order (systems::requireCoefficientWordConsensus with its text); the
 * agreed snapshot of @p interface (agreedInterfaceSnapshot: an interface
 * marker, or the identity of a LevelSetGeometryDeclaration, with
 * @p snapshot_texts); then @p local_work on that snapshot on each rank.  A
 * throw out of the local work on any rank is refused on every rank with
 * @p failure_text ("{}" taking the interface marker) as std::runtime_error, so
 * that no rank leaves the sequence of collectives alone; the failing rank's
 * own reason is not part of the text.  Collective.
 */
template <class Interface, class LocalWork>
auto sampleInterfaceGroupCollectively(const systems::FESystem& system, const assembly::CutIntegrationContext& context,
                                      const Interface& interface, std::span<const GroupWordList> words,
                                      const InterfaceSnapshotAgreementTexts& snapshot_texts,
                                      std::string_view failure_text, const systems::CollectiveCommunicator& comm,
                                      LocalWork&& local_work)
    -> CollectiveGroupSample<std::invoke_result_t<LocalWork&, const interfaces::LevelSetGeometrySnapshot&>>
{
    using Local = std::invoke_result_t<LocalWork&, const interfaces::LevelSetGeometrySnapshot&>;
    for (const auto& list : words) {
        systems::requireCoefficientWordConsensus(list.words, comm, list.text);
    }
    const auto& snapshot = agreedInterfaceSnapshot(context, system.meshAccess(), interface, comm, snapshot_texts);
    std::optional<Local> local;
    try {
        local.emplace(local_work(snapshot));
    } catch (...) {
        local.reset();
    }
    if (systems::collectiveMinDouble(local.has_value() ? 1.0 : 0.0, comm) != 1.0) {
        int marker = -1;
        if constexpr (std::is_same_v<Interface, LevelSetGeometryDeclaration>) {
            marker = interface.interface_marker;
        } else {
            marker = interface;
        }
        throw std::runtime_error(RecordValues::instanceText(failure_text, std::to_string(marker)));
    }
    return {&snapshot, std::move(*local)};
}

/// Where an interface group's declared functionals are evaluated: at an
/// issued level (its state time), or, with no level, at the clock @p time;
/// with the step the evaluation's view carries, its dt, which deltat_eff()
/// takes when no stencil is given.
struct GroupFunctionalPoint {
    const systems::OperatorStageMeasurementMetadata* level{nullptr};
    Real time{0.0};
    Real step{0.0};
};

/// The values of @p forms at @p point on @p state, evaluated in one call
/// after every rank agrees on their count (@p count_text): at a level
/// systems::evaluateFunctionalFormsAtLevel, at a clock the same agreement
/// (systems::requireWordConsensus) and then
/// systems::evaluateFunctionalFormsOnState.  Collective.
std::vector<systems::FunctionalFormValue> evaluateGroupFunctionals(const systems::FESystem& system,
                                                                   std::span<const forms::FormExpr> forms,
                                                                   std::span<const Real> state,
                                                                   const GroupFunctionalPoint& point,
                                                                   const systems::CollectiveCommunicator& comm,
                                                                   std::string_view count_text)
{
    if (point.level != nullptr) {
        return systems::evaluateFunctionalFormsAtLevel(system, forms, state, *point.level, point.step, comm,
                                                       count_text);
    }
    const auto count = static_cast<std::uint64_t>(forms.size());
    systems::requireWordConsensus(std::span<const std::uint64_t>(&count, 1u), comm, count_text);
    return systems::evaluateFunctionalFormsOnState(system, forms, state, point.time, point.step, comm);
}

/// The count that @p read (Count or a census read) takes of @p value: its
/// point count, the points of its sign census above or below zero, or the
/// rest of its points (the point count less both).  A census read of a value
/// without a sign census (a functional of more than one integral) throws.
std::uint64_t countRead(const systems::FunctionalFormValue& value, systems::FunctionalValueRead read)
{
    using systems::FunctionalValueRead;
    if (read == FunctionalValueRead::Count) {
        return value.point_count;
    }
    if (!value.sign_counts.has_value()) {
        throw std::invalid_argument("A group reads the sign census of a functional that is not one integral.");
    }
    const auto& signs = *value.sign_counts;
    if (read == FunctionalValueRead::CountAbove) {
        return signs.above;
    }
    if (read == FunctionalValueRead::CountBelow) {
        return signs.below;
    }
    return value.point_count - signs.above - signs.below;
}

/// The value a channel reading @p read takes of @p values, the values of the
/// functionals of its components in order: of one component an unsigned
/// integer for a count read (countRead) and a real otherwise, of several the
/// real array of the components' reads.  Sum reads the integral and Max the
/// largest integrand value; a Max read of a value without one (a functional of
/// more than one integral) throws, as countRead does.
RecordValue functionalReadValue(std::span<const systems::FunctionalFormValue> values,
                                systems::FunctionalValueRead read)
{
    using systems::FunctionalValueRead;
    if (read != FunctionalValueRead::Sum && read != FunctionalValueRead::Max && values.size() == 1u) {
        return countRead(values.front(), read);
    }
    std::vector<Real> reals;
    reals.reserve(values.size());
    for (const auto& value : values) {
        switch (read) {
        case FunctionalValueRead::Sum:
            reals.push_back(value.value);
            break;
        case FunctionalValueRead::Max:
            if (!value.maximum.has_value()) {
                throw std::invalid_argument("A group reads the largest value of a functional that is not one "
                                            "integral.");
            }
            reals.push_back(*value.maximum);
            break;
        case FunctionalValueRead::Count:
        case FunctionalValueRead::CountAbove:
        case FunctionalValueRead::CountBelow:
        case FunctionalValueRead::CountNeither:
            reals.push_back(static_cast<Real>(countRead(value, read)));
            break;
        }
    }
    if (reals.size() == 1u) {
        return reals.front();
    }
    return reals;
}

/// The value of an integral over no point: +0.0 with no mass, no point, the
/// largest integrand value -infinity and a sign census of none.
systems::FunctionalFormValue integralOverNoPoint()
{
    return systems::FunctionalFormValue{.value = Real{0.0},
                                        .absolute_mass = Real{0.0},
                                        .point_count = 0u,
                                        .maximum = -std::numeric_limits<Real>::infinity(),
                                        .sign_counts = systems::PointSignCounts{}};
}

/// The reads of a stage block on one snapshot (resolveStageReads): the
/// declared per-boundary functionals of its stage boundaries that a pairing
/// whose tags the boundary carries reads, by boundary in declaration order and
/// then in the functionals' declaration order, and whether they cover the
/// block's reads.
struct StageReads {
    std::vector<systems::DeclaredBoundaryFunctionalForm> functionals{};
    bool covered{false};
};

/// Whether a pairing of @p data whose tags @p boundary carries reads the
/// functional named @p quantity (one of the pairing's names, pairedQuantity),
/// and, with @p mass_kept, one that keeps its absolute mass.
bool readOnBoundary(const InterfaceStageData& data, const RecordCatalogue& stage_catalogue,
                    const GroupBoundaryDeclaration& boundary, std::string_view quantity, bool mass_kept)
{
    return std::any_of(data.boundary_functionals.begin(), data.boundary_functionals.end(),
                       [&](const InterfaceStageBoundaryFunctional& functional) {
                           if (!carriesTags(boundary, functional) || (mass_kept && !functional.keeps_mass)) {
                               return false;
                           }
                           const auto& channel = *pairedChannel(stage_catalogue, functional);
                           for (std::size_t k = 0; k < channel.components; ++k) {
                               if (pairedQuantity(functional, channel, k) == quantity) {
                                   return true;
                               }
                           }
                           return false;
                       });
}

/**
 * The reads of the stage boundaries of @p declaration on @p snapshot: the
 * declared per-boundary functionals of the names its pairings read
 * (systems::declaredBoundaryFunctionalForms) that a pairing whose tags the
 * boundary carries reads, and whether they cover the block's reads: the
 * pairings cover the stage catalogue's (boundaryFunctionalsCoverReads), and
 * on every stage boundary for which the snapshot lists a contact domain and
 * an active boundary domain on the active side, each name such a pairing
 * reads has a functional, of one integral (systems::isSingleIntegral) for a
 * read other than Sum.  Rank-local and without collectives: the snapshot lists
 * the same boundary domains on every rank.
 */
StageReads resolveStageReads(const systems::FESystem& system, const FunctionalGroupDeclaration& declaration,
                             const interfaces::LevelSetGeometrySnapshot& snapshot)
{
    const auto& data = stageDataOf(declaration);
    const auto& stage_catalogue = stageCatalogueOf(declaration);
    StageReads reads;
    if (!boundaryFunctionalsCoverReads(stage_catalogue, data)) {
        return reads;
    }
    const auto boundaries = stageBoundaries(declaration);
    std::vector<int> markers;
    markers.reserve(boundaries.size());
    for (const auto* boundary : boundaries) {
        markers.push_back(boundary->marker);
    }
    std::vector<std::string> names;
    for (const auto& functional : data.boundary_functionals) {
        const auto& channel = *pairedChannel(stage_catalogue, functional);
        for (std::size_t k = 0; k < channel.components; ++k) {
            auto name = pairedQuantity(functional, channel, k);
            if (std::find(names.begin(), names.end(), name) == names.end()) {
                names.push_back(std::move(name));
            }
        }
    }
    const std::vector<std::string_view> quantities(names.begin(), names.end());
    auto declared = systems::declaredBoundaryFunctionalForms(system, declaration.prefix, snapshot, markers,
                                                             declaration.active_side, quantities);
    reads.covered = true;
    for (const auto* boundary : boundaries) {
        const int marker = boundary->marker;
        const auto& contacts = snapshot.contactDomains();
        const auto& actives = snapshot.activeBoundaryDomains();
        const bool lists_both_kinds =
            std::any_of(contacts.begin(), contacts.end(),
                        [&](const auto& domain) { return domain.boundaryMarker() == marker; }) &&
            std::any_of(actives.begin(), actives.end(), [&](const auto& domain) {
                return domain.request().boundary_marker == marker && domain.request().side == declaration.active_side;
            });
        for (const auto& functional : data.boundary_functionals) {
            if (!carriesTags(*boundary, functional)) {
                continue;
            }
            const auto& channel = *pairedChannel(stage_catalogue, functional);
            for (std::size_t k = 0; k < channel.components; ++k) {
                const auto name = pairedQuantity(functional, channel, k);
                const auto form = std::find_if(declared.begin(), declared.end(), [&](const auto& entry) {
                    return entry.boundary == marker && entry.quantity == name;
                });
                if (form == declared.end()) {
                    reads.covered = reads.covered && !lists_both_kinds;
                } else if (*channel.functional_read != systems::FunctionalValueRead::Sum &&
                           !systems::isSingleIntegral(form->form)) {
                    reads.covered = false;
                }
            }
        }
    }
    std::erase_if(declared, [&](const systems::DeclaredBoundaryFunctionalForm& entry) {
        return !readOnBoundary(data, stage_catalogue, *declaredBoundary(declaration, entry.boundary), entry.quantity,
                               false);
    });
    reads.functionals = std::move(declared);
    return reads;
}

/**
 * The stage block of @p declaration from @p values, the values of the
 * functionals of @p reads in order: one boundary row per stage boundary in
 * declaration order, every channel absent but those of the pairings, each
 * holding its read (functionalReadValue) of the boundary's functionals of the
 * pairing's names, or of an integral over no point where the boundary lacks
 * the pairing's tags or has no such functional; and the absolute masses of the
 * functionals that a pairing that keeps it reads, in order.  Rank-local.
 */
AcceptedInterfaceStage enterStageReads(const FunctionalGroupDeclaration& declaration, const StageReads& reads,
                                       std::span<const systems::FunctionalFormValue> values)
{
    const auto& data = stageDataOf(declaration);
    const auto& stage_catalogue = stageCatalogueOf(declaration);
    const auto none = integralOverNoPoint();
    const std::vector<RecordValue> absent(systems::catalogueRowSize(stage_catalogue, true));
    AcceptedInterfaceStage stage;
    stage.values.assign(systems::catalogueRowSize(stage_catalogue), RecordValue{});
    RecordValues table;
    for (const auto* boundary : stageBoundaries(declaration)) {
        const auto instance = rowInstance(stage.boundaries.size());
        systems::setRowValues(table, stage_catalogue, absent, {}, instance);
        for (const auto& functional : data.boundary_functionals) {
            const auto& channel = *pairedChannel(stage_catalogue, functional);
            const bool read = carriesTags(*boundary, functional);
            std::vector<systems::FunctionalFormValue> components;
            components.reserve(channel.components);
            for (std::size_t k = 0; k < channel.components; ++k) {
                const auto name = pairedQuantity(functional, channel, k);
                const auto& functionals = reads.functionals;
                const auto form = std::find_if(functionals.begin(), functionals.end(), [&](const auto& entry) {
                    return entry.boundary == boundary->marker && entry.quantity == name;
                });
                components.push_back(read && form != functionals.end()
                                         ? values[static_cast<std::size_t>(form - functionals.begin())]
                                         : none);
            }
            table.set(RecordValues::instanceText(functional.channel, instance),
                      functionalReadValue(components, *channel.functional_read));
        }
        stage.boundaries.push_back(GroupBoundaryRow{
            .marker = boundary->marker,
            .values = systems::rowFromValues<RecordValue>(stage_catalogue, table, {}, instance)});
    }
    for (std::size_t i = 0; i < reads.functionals.size(); ++i) {
        const auto& entry = reads.functionals[i];
        if (readOnBoundary(data, stage_catalogue, *declaredBoundary(declaration, entry.boundary), entry.quantity,
                           true)) {
            stage.declared_functional_masses.push_back(
                DeclaredFunctionalMass{.name = entry.name, .boundary = entry.boundary, .quantity = entry.quantity,
                                       .absolute_mass = values[i].absolute_mass});
        }
    }
    return stage;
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
    const auto& catalogue = catalogueOf(declaration);
    const int interface_marker = declaration.interface.interface_marker;
    const auto marker_text = std::to_string(interface_marker);
    const auto boundaries = stageBoundaries(declaration);
    // The group's words, then each stage boundary's: marker, tag word and
    // effective coefficients in spec order.
    const auto boundary_text = RecordValues::instanceText(texts.boundary_words_differ, marker_text);
    const std::array<Real, 2> group_words{static_cast<Real>(interface_marker), static_cast<Real>(boundaries.size())};
    std::vector<std::vector<Real>> boundary_words;
    boundary_words.reserve(boundaries.size());
    for (const auto* boundary : boundaries) {
        auto& words = boundary_words.emplace_back(
            std::vector<Real>{static_cast<Real>(boundary->marker), static_cast<Real>(boundary->tags)});
        for (std::size_t i = 0; i < catalogue.boundary_coefficient_specs.size(); ++i) {
            words.push_back(coefficientReal(catalogue.boundary_coefficient_specs[i],
                                            i < boundary->coefficients.size() ? boundary->coefficients[i]
                                                                              : std::nullopt));
        }
    }
    std::vector<GroupWordList> word_lists{{group_words, texts.group_words_differ}};
    for (const auto& words : boundary_words) {
        word_lists.push_back({words, boundary_text});
    }
    // The block's reads among the declared per-boundary functionals on the agreed snapshot, then their coverage,
    // agreed before any value is evaluated.
    const auto resolved = sampleInterfaceGroupCollectively(
        system, context, interface_marker, word_lists, texts.snapshot, texts.evaluation_failed, comm,
        [&](const interfaces::LevelSetGeometrySnapshot& agreed) {
            return resolveStageReads(system, declaration, agreed);
        });
    const auto& snapshot = *resolved.snapshot;
    const auto& reads = resolved.local;
    if (systems::collectiveAnyTrue(!reads.covered, comm)) {
        throw std::invalid_argument(RecordValues::instanceText(texts.read_coverage, marker_text));
    }
    std::vector<forms::FormExpr> functional_forms;
    functional_forms.reserve(reads.functionals.size());
    for (const auto& entry : reads.functionals) {
        functional_forms.push_back(entry.form);
    }
    const auto values = evaluateGroupFunctionals(
        system, functional_forms, point.state,
        GroupFunctionalPoint{.level = &point.level, .time = point.level.state_time, .step = step_length}, comm,
        RecordValues::instanceText(texts.boundary_functionals_differ, marker_text));
    auto stage = enterStageReads(declaration, reads, values);
    const std::array<std::uint64_t, 1> row_count{stage.boundaries.size()};
    systems::requireWordConsensus(row_count, comm,
                                  RecordValues::instanceText(texts.boundary_count_differs, marker_text));
    systems::runCollectivePreparation(comm, texts.completion_phase, [&] {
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
    });
    return stage;
}

/// The stage blocks of the declarations at @p point, appended to @p stages.
/// Collective.
void evaluateStagesAtPoint(const systems::FESystem& system, std::span<const FunctionalGroupDeclaration> declarations,
                           const timestepping::AttemptStageState& point, Real step_length,
                           std::uint64_t previous_state_revision, std::uint64_t endpoint_state_revision,
                           std::vector<InterfaceStageBlocks>& blocks)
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
    systems::runCollectivePreparation(comm, texts.preparation_phase, [&] {
        for (std::size_t i = 0; i < declarations.size(); ++i) {
            if (hasStageBoundary(declarations[i])) {
                blocks[i].stages.reserve(blocks[i].stages.size() + 1u);
            }
        }
    });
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
        blocks[i].stages.push_back(evaluateGroupStage(system, declarations[i], *context, point, step_length,
                                                      previous_state_revision, endpoint_state_revision, comm, texts));
    }
}

/// The law-sample blocks of the declarations at @p point, appended to @p blocks (evaluateAcceptedInterfaceStages;
/// defined with the evaluation of the records).  Collective.
void evaluateLawSampleBlocksAtPoint(const systems::FESystem& system,
                                    std::span<const FunctionalGroupDeclaration> declarations,
                                    const timestepping::AttemptStageState& point, Real step_length,
                                    std::uint64_t previous_state_revision, std::uint64_t endpoint_state_revision,
                                    const InterfaceStageLawSampling& sampling, const InterfaceStageLawLevels* law_levels,
                                    std::vector<InterfaceStageBlocks>& blocks);

/// Whether @p catalogue declares a channel of its row form (the instance row when @p instance_row) as a step mean.
bool catalogueRowFlagsStepMean(const RecordCatalogue& catalogue, bool instance_row)
{
    const auto positions = systems::catalogueRowChannels(catalogue, instance_row);
    return std::any_of(positions.begin(), positions.end(),
                       [&](std::size_t position) { return catalogue.channels[position].step_mean; });
}

/// Whether the switch named @p name is set in @p declaration (defined with the evaluation of the records).
bool switchSet(const FunctionalGroupDeclaration& declaration, std::string_view name);

/// Whether the records of @p declaration hold the endpoint-difference group of @p evaluation
/// (EndpointDifferenceGroup): the switch of the channel group it names is set.  An evaluation whose group names no
/// channel group holds it in no record.
bool recordsHoldLawTerms(const FunctionalGroupDeclaration& declaration, const FunctionalGroupEvaluation& evaluation)
{
    const auto group = evaluation.endpoint_difference.group;
    return group < evaluation.channel_groups.size() &&
           switchSet(declaration, evaluation.channel_groups[group].switch_name);
}

} // namespace

void finalizeInterfaceStage(AcceptedInterfaceStage& stage, const FunctionalGroupDeclaration& declaration)
{
    RecordValues table;
    const auto names = enterStageRows(table, stage, declaration);
    finalizeStageTable(table, names, declaration);
    const auto& stage_catalogue = stageCatalogueOf(declaration);
    stage.values = systems::rowFromValues<RecordValue>(stage_catalogue, table);
    takeStageRows(stage, table, names, stage_catalogue);
}

std::vector<InterfaceStageBlocks> evaluateAcceptedInterfaceStages(
    const systems::FESystem& system, std::span<const FunctionalGroupDeclaration> declarations,
    std::span<const timestepping::AttemptStageState> points, ConservativePhaseGeometryTransaction* transaction,
    Real step_length, std::uint64_t previous_state_revision, std::uint64_t endpoint_state_revision,
    const InterfaceStageLawSampling& sampling, const InterfaceStageLawLevels* law_levels)
{
    std::vector<InterfaceStageBlocks> blocks(declarations.size());
    const bool stage_blocks = std::any_of(declarations.begin(), declarations.end(),
                                          [](const FunctionalGroupDeclaration& d) { return hasStageBoundary(d); });
    const bool law_sample_blocks =
        interfaceStageCaptureNeed(declarations, sampling, functionalGroupHistory(system).evaluation()).law_samples;
    for (const auto& point : points) {
        // A point's geometry is installed only where a block is evaluated.
        const bool off_end = law_sample_blocks && !timestepping::timeLevelStateIsAttemptEnd(point.level);
        if (transaction != nullptr && (stage_blocks || off_end)) {
            (void)transaction->refresh(point.state);
        }
        evaluateStagesAtPoint(system, declarations, point, step_length, previous_state_revision,
                              endpoint_state_revision, blocks);
        if (off_end) {
            // The last point is the level's own stage (timestepping::attemptStageStatesAtLevel), where the law's
            // terms on the declared quadratic quantity are evaluated.
            const bool own_stage = &point == &points.back();
            evaluateLawSampleBlocksAtPoint(system, declarations, point, step_length, previous_state_revision,
                                           endpoint_state_revision, sampling, own_stage ? law_levels : nullptr,
                                           blocks);
        }
    }
    return blocks;
}

InterfaceStageLawSampling interfaceStageLawSampling(const systems::OperatorStageCapabilities& row,
                                                    const timestepping::StepIntegrationSource& source,
                                                    bool energy_laws_evaluated) noexcept
{
    const bool off_end = energy_laws_evaluated && timestepping::issuedLevelsMaySampleOffTheEndState(row, source);
    return InterfaceStageLawSampling{.off_end = off_end, .exact_capture = off_end && row.exact_capture_required};
}

InterfaceStageCaptureNeed interfaceStageCaptureNeed(const FunctionalGroupDeclaration& declaration,
                                                    const InterfaceStageLawSampling& sampling,
                                                    const FunctionalGroupEvaluation* evaluation)
{
    InterfaceStageCaptureNeed need{.stage_boundaries = hasStageBoundary(declaration)};
    if (sampling.off_end) {
        if (evaluation == nullptr) {
            throw std::invalid_argument("interfaceStageCaptureNeed: a need off the attempt's end state reads how the "
                                        "owner evaluates the declaration's records.");
        }
        // A step mean reads the law's samples at their blocks, and the law's terms on the declared quadratic
        // quantity are read at the block of its own stage.
        need.law_samples = catalogueRowFlagsStepMean(catalogueOf(declaration), false) ||
                           recordsHoldLawTerms(declaration, *evaluation);
    }
    need.law_sample_capture = need.law_samples && sampling.exact_capture;
    return need;
}

InterfaceStageCaptureNeed interfaceStageCaptureNeed(std::span<const FunctionalGroupDeclaration> declarations,
                                                    const InterfaceStageLawSampling& sampling,
                                                    const FunctionalGroupEvaluation* evaluation)
{
    InterfaceStageCaptureNeed need;
    for (const auto& declaration : declarations) {
        const auto one = interfaceStageCaptureNeed(declaration, sampling, evaluation);
        need.stage_boundaries = need.stage_boundaries || one.stage_boundaries;
        need.law_samples = need.law_samples || one.law_samples;
        need.law_sample_capture = need.law_sample_capture || one.law_sample_capture;
    }
    return need;
}

bool interfaceStageEvaluatedAtStep(const InterfaceStageCaptureNeed& need, const systems::OperatorStageCapabilities& row,
                                   const timestepping::StepIntegrationSource& source, int step_index) noexcept
{
    return need.stage_boundaries ||
           (need.law_samples && timestepping::issuedLevelSamplesOffTheEndState(row, source, step_index));
}

std::vector<FieldId> interfaceStageCapturedFields(std::span<const FunctionalGroupDeclaration> declarations,
                                                  const InterfaceStageLawSampling& sampling,
                                                  const FunctionalGroupEvaluation* evaluation)
{
    std::vector<FieldId> fields;
    for (const auto& declaration : declarations) {
        const auto declaration_need = interfaceStageCaptureNeed(declaration, sampling, evaluation);
        if (!declaration_need.captures()) {
            continue;
        }
        const auto boundaries = stageBoundaries(declaration);
        fields.push_back(declaration.interface.level_set_field);
        for (const auto& need : catalogueOf(declaration).slot_needs) {
            const bool stage_needed =
                std::any_of(boundaries.begin(), boundaries.end(),
                            [&](const GroupBoundaryDeclaration* boundary) { return boundaryNeedsSlot(need, *boundary); });
            // A capture for law samples keeps every slot the declaration needs (the install rule).
            const bool sample_needed =
                declaration_need.law_sample_capture &&
                ((declaration.switches & need.switches) != 0u ||
                 std::any_of(declaration.boundaries.begin(), declaration.boundaries.end(),
                             [&](const GroupBoundaryDeclaration& boundary) { return boundaryNeedsSlot(need, boundary); }));
            if (!stage_needed && !sample_needed) {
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
                                                const InterfaceStageCaptureData& data,
                                                const InterfaceStageLawSampling& sampling,
                                                const FunctionalGroupEvaluation* evaluation)
{
    std::vector<int> markers;
    bool captured = false;
    for (const auto& declaration : declarations) {
        const auto need = interfaceStageCaptureNeed(declaration, sampling, evaluation);
        if (!need.captures()) {
            continue;
        }
        captured = true;
        const auto boundaries = stageBoundaries(declaration);
        for (const auto* boundary : boundaries) {
            markers.push_back(boundary->marker);
        }
        if (need.law_sample_capture && catalogueRowFlagsStepMean(catalogueOf(declaration), true)) {
            for (const auto& boundary : declaration.boundaries) {
                if (std::find(boundaries.begin(), boundaries.end(), &boundary) == boundaries.end()) {
                    markers.push_back(boundary.marker);
                }
            }
        }
    }
    // A stage boundary always has a marker, so an empty list of a capture is one that law samples alone need: its
    // evaluation reads no boundary.
    if (captured && markers.empty()) {
        return systems::record_support::emptyBoundaryIncidenceFingerprint(data.boundary_fingerprint_tag);
    }
    return systems::record_support::boundaryFaceIncidenceFingerprint(mesh, markers, data.boundary_fingerprint_tag,
                                                                    data.boundary_fingerprint_texts);
}

timestepping::AttemptStageContext stageCaptureContext(const systems::FESystem& system,
                                                      const timestepping::CandidateStageRun& run,
                                                      std::span<const FunctionalGroupDeclaration> declarations,
                                                      GlobalIndex state_size, bool energy_laws_evaluated)
{
    const auto sampling = interfaceStageLawSampling(run.transient_scheme.stage_capabilities,
                                                    run.transient_scheme.integration_source, energy_laws_evaluated);
    const auto* store = system.findAttachment<FunctionalGroupStore>();
    const bool owner_data = store != nullptr && store->texts.has_value();
    const FunctionalGroupEvaluation* evaluation = owner_data ? &store->texts->evaluation : nullptr;
    const bool declared = interfaceStageCaptureNeed(declarations, sampling, evaluation).captures();
    if (declared && !owner_data) {
        throw std::invalid_argument("stageCaptureContext: a declared capture needs the owner's data of the system's "
                                    "functional groups.");
    }
    const InterfaceStageCaptureData data = owner_data ? store->texts->stage_capture : InterfaceStageCaptureData{};
    return timestepping::AttemptStageContext{
        .system = &system,
        .run = run,
        .declared = declared,
        .state_size = state_size,
        .captured_fields = interfaceStageCapturedFields(declarations, sampling, evaluation),
        .boundary_fingerprint =
            [declarations, data, sampling, evaluation](const assembly::IMeshAccess& mesh) {
                return interfaceStageBoundaryFingerprint(mesh, declarations, data, sampling, evaluation);
            },
        .identity_factor = data.identity_factor,
        .texts = data.texts,
        .slice_texts = data.slice_texts,
    };
}

// ---------------------------------------------------------------------------
// Two-sided groups
// ---------------------------------------------------------------------------

namespace {

constexpr std::uint32_t kAuditSwitch = static_cast<std::uint32_t>(TwoSidedStageSwitch::PhaseIntegralAudit);
constexpr std::uint32_t kEvidenceSwitch = static_cast<std::uint32_t>(TwoSidedStageSwitch::SolveEvidence);
constexpr std::array<geometry::CutIntegrationSide, 2> kSides{geometry::CutIntegrationSide::Negative,
                                                             geometry::CutIntegrationSide::Positive};

/// The gathered check-step flags of one catalogue (systems::gatherCheckStepFlags).
using CheckStepFlags = std::vector<std::vector<systems::ChannelDeclaration>>;

const RecordCatalogue& recordCatalogueOf(const TwoSidedStageDeclaration& declaration)
{
    if (!declaration.catalogue) {
        throw std::invalid_argument("A two-sided group declaration has no record catalogue.");
    }
    return *declaration.catalogue;
}

const RecordCatalogue& evaluationCatalogueOf(const TwoSidedStageDeclaration& declaration)
{
    if (!declaration.evaluation_catalogue) {
        throw std::invalid_argument("A two-sided group declaration has no evaluation catalogue.");
    }
    return *declaration.evaluation_catalogue;
}

const TwoSidedEvaluationData& evaluationDataOf(const TwoSidedStageDeclaration& declaration)
{
    if (!declaration.evaluation) {
        throw std::invalid_argument("A two-sided group declaration has no evaluation data.");
    }
    return *declaration.evaluation;
}

/// The side of a slot's interface side (Minus: negative, Plus: positive).
geometry::CutIntegrationSide slotSide(const FieldSlot& slot) noexcept
{
    return slot.requirement.interface_side == assembly::FieldEvaluationSide::Plus
               ? geometry::CutIntegrationSide::Positive
               : geometry::CutIntegrationSide::Negative;
}

/// Coefficient @p key of a declaration: its spec and its value (std::nullopt
/// when the declaration does not hold it).
struct KeyedCoefficient {
    const params::Spec& spec;
    std::optional<params::Value> value;
};

/// Coefficient @p key of @p declaration (systems::coefficientSpecIndex); a
/// key its record catalogue does not declare is a defect of the data.
KeyedCoefficient keyedCoefficient(const TwoSidedStageDeclaration& declaration, std::string_view key)
{
    const auto& specs = recordCatalogueOf(declaration).coefficient_specs;
    const auto position = systems::coefficientSpecIndex(specs, key);
    if (!position.has_value()) {
        throw std::invalid_argument("A two-sided group's data names the coefficient '" + std::string(key) +
                                    "', which its catalogue does not declare.");
    }
    return {.spec = specs[*position],
            .value = *position < declaration.coefficients.size() ? declaration.coefficients[*position]
                                                                 : std::nullopt};
}

/// The effective value of coefficient @p key: its value or its spec's default.
std::optional<params::Value> effectiveCoefficient(const TwoSidedStageDeclaration& declaration, std::string_view key)
{
    const auto coefficient = keyedCoefficient(declaration, key);
    return params::valueOrDefault(coefficient.spec, coefficient.value);
}

/// The declared stabilisation coefficient of @p declaration as a real
/// (coefficientReal of its spec and value).
Real stabilizationCoefficient(const TwoSidedStageDeclaration& declaration, const TwoSidedStageTexts& texts)
{
    const auto coefficient = keyedCoefficient(declaration, texts.stabilization_coefficient);
    return coefficientReal(coefficient.spec, coefficient.value);
}

/// The reals of the coefficients @p coefficients declared by @p specs,
/// appended to @p values and @p present: each coefficient's effective value as
/// its reals in spec order (a real, an integer or a boolean as one real, a
/// vector as its components; absent without a value or a default: +0.0), and
/// per real whether its coefficient is held.  False at the first coefficient
/// of another kind, the lists then ending before it.  Throws nothing of its
/// own, so that a group's words can be read with it before any collective.
bool appendCoefficientReals(std::span<const params::Spec> specs,
                            std::span<const std::optional<params::Value>> coefficients, std::vector<Real>& values,
                            std::vector<std::uint8_t>& present)
{
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const std::optional<params::Value> held = i < coefficients.size() ? coefficients[i] : std::nullopt;
        const auto effective = params::valueOrDefault(specs[i], held);
        const std::uint8_t holds = held.has_value() ? 1u : 0u;
        const auto append = [&](Real x) {
            values.push_back(x);
            present.push_back(holds);
        };
        if (!effective.has_value()) {
            append(Real{0.0});
            continue;
        }
        const bool read = std::visit(
            [&](const auto& x) {
                using T = std::decay_t<decltype(x)>;
                if constexpr (std::is_same_v<T, Real>) {
                    append(x);
                    return true;
                } else if constexpr (std::is_same_v<T, int>) {
                    append(static_cast<Real>(x));
                    return true;
                } else if constexpr (std::is_same_v<T, bool>) {
                    append(x ? Real{1.0} : Real{0.0});
                    return true;
                } else if constexpr (std::is_same_v<T, params::Vector3>) {
                    for (const Real component : x) append(component);
                    return true;
                } else {
                    return false;
                }
            },
            *effective);
        if (!read) {
            return false;
        }
    }
    return true;
}

/// Whether the declaration's time word applies: its switch coefficient holds
/// true (no switch: always).
bool timeWordApplies(const TwoSidedStageDeclaration& declaration)
{
    const auto& data = evaluationDataOf(declaration);
    if (data.time_word_switch.empty()) {
        return true;
    }
    const auto value = effectiveCoefficient(declaration, data.time_word_switch);
    return value.has_value() && params::get<bool>(*value).value_or(false);
}

/// One read of a two-sided group's evaluation catalogue: a channel that
/// takes its value from a declared functional (functional_read), on one side
/// for a channel of each side, with the forms of its components resolved
/// among the system's declared functionals (empty where none is declared).
struct CatalogueRead {
    const systems::ChannelDeclaration* channel{nullptr};
    std::optional<std::string_view> instance{};
    std::vector<std::optional<forms::FormExpr>> forms{};

    /// The table entry the read fills (catalogueEntryName).
    [[nodiscard]] std::string entry() const { return systems::catalogueEntryName(channel->name, {}, instance); }
    /// Every component's functional is declared.
    [[nodiscard]] bool present() const noexcept
    {
        return std::all_of(forms.begin(), forms.end(), [](const auto& form) { return form.has_value(); });
    }
};

/// The name of the functional of component @p k of channel @p channel on the
/// side @p instance (none for a channel of the group): its catalogue entry,
/// with ".<k>" for a channel of several components.
std::string functionalEntryName(const systems::ChannelDeclaration& channel, std::optional<std::string_view> instance,
                                std::size_t k)
{
    return systems::catalogueEntryName(channel.name, {}, instance,
                                       channel.components > 1u ? std::optional<std::size_t>(k) : std::nullopt);
}

/// The reads of the evaluation catalogue of @p declaration, in channel order
/// and each side's in side order, resolved on @p system under the
/// declaration's prefix (systems::functionalForm).  Not collective.
std::vector<CatalogueRead> catalogueReads(const systems::FESystem& system, const TwoSidedStageDeclaration& declaration)
{
    const auto& catalogue = evaluationCatalogueOf(declaration);
    const auto& sides = evaluationDataOf(declaration).sides;
    std::vector<CatalogueRead> reads;
    for (const auto& channel : catalogue.channels) {
        if (!channel.functional_read.has_value()) {
            continue;
        }
        const bool per_side = systems::isInstanceChannel(channel);
        for (std::size_t side = 0; side < (per_side ? sides.size() : 1u); ++side) {
            CatalogueRead read{.channel = &channel};
            if (per_side) {
                read.instance = sides[side];
            }
            for (std::size_t k = 0; k < channel.components; ++k) {
                read.forms.push_back(
                    systems::functionalForm(system, declaration.prefix, functionalEntryName(channel, read.instance, k)));
            }
            reads.push_back(std::move(read));
        }
    }
    return reads;
}

/// Whether @p read takes a member that only a functional of one integral has:
/// its largest integrand value or its sign census.
bool readsOneIntegral(systems::FunctionalValueRead read) noexcept
{
    return read != systems::FunctionalValueRead::Sum && read != systems::FunctionalValueRead::Count;
}

/// Whether the functionals of @p declaration cover the reads of its
/// evaluation catalogue: one per component of each read (a channel's, once
/// per side for a channel of each side), all of an always-present channel's
/// and all or none of an optional one's, one integral (systems::isSingleIntegral)
/// for a read of a member only such a functional has (readsOneIntegral), and no
/// functional that no read names.
bool functionalsCoverReads(const TwoSidedStageDeclaration& declaration)
{
    const auto& catalogue = evaluationCatalogueOf(declaration);
    const auto& sides = evaluationDataOf(declaration).sides;
    const auto& functionals = declaration.functionals;
    std::vector<bool> named(functionals.size(), false);
    for (const auto& channel : catalogue.channels) {
        if (!channel.functional_read.has_value()) {
            continue;
        }
        const bool per_side = systems::isInstanceChannel(channel);
        for (std::size_t side = 0; side < (per_side ? sides.size() : 1u); ++side) {
            const std::optional<std::string_view> instance =
                per_side ? std::optional<std::string_view>(sides[side]) : std::nullopt;
            std::size_t found = 0u;
            for (std::size_t k = 0; k < channel.components; ++k) {
                const auto name = functionalEntryName(channel, instance, k);
                const auto it = std::find_if(functionals.begin(), functionals.end(),
                                             [&](const systems::FunctionalFormDeclaration& f) { return f.name == name; });
                if (it == functionals.end()) {
                    continue;
                }
                const auto index = static_cast<std::size_t>(it - functionals.begin());
                if (named[index] || (readsOneIntegral(*channel.functional_read) &&
                                     !systems::isSingleIntegral(it->form))) {
                    return false;
                }
                named[index] = true;
                ++found;
            }
            if (found != channel.components &&
                (found != 0u || channel.presence == systems::ChannelPresence::Always)) {
                return false;
            }
        }
    }
    return std::all_of(named.begin(), named.end(), [](bool x) { return x; });
}

/// Enters into @p table what the evaluation of @p declaration knows before
/// its samples: the evaluated snapshot's key, the time word when it applies
/// (absent otherwise), the declared values and the coefficients entered as
/// declared.
void enterEvaluationInputs(RecordValues& table, const TwoSidedStageDeclaration& declaration,
                           std::uint64_t snapshot_revision, Real time_word)
{
    const auto& data = evaluationDataOf(declaration);
    table.set(data.snapshot_revision, snapshot_revision);
    if (timeWordApplies(declaration)) {
        table.set(data.time_word, time_word);
    } else {
        table.setAbsent(data.time_word);
    }
    enterDeclaredGroupValues(table, declaration.switches, declaration.coefficients, recordCatalogueOf(declaration));
    for (const auto& [key, channel] : data.declared_as_is) {
        const auto coefficient = keyedCoefficient(declaration, key);
        if (coefficient.value.has_value()) {
            table.set(channel, recordValueOf(*coefficient.value));
        } else {
            table.setAbsent(channel);
        }
    }
}

/// The side names of @p declaration as instance names.
std::vector<std::string_view> sideInstances(const TwoSidedStageDeclaration& declaration)
{
    const auto& sides = evaluationDataOf(declaration).sides;
    return {sides[0], sides[1]};
}

/// The evaluation table of @p declaration before its derives: the group's
/// functional reads @p sums by channel entry name, its inputs and the side
/// names as the name list "sides".
RecordValues evaluationTable(const TwoSidedStageDeclaration& declaration, std::uint64_t snapshot_revision,
                             RecordValues sums, Real time_word)
{
    RecordValues table = std::move(sums);
    enterEvaluationInputs(table, declaration, snapshot_revision, time_word);
    const auto& sides = evaluationDataOf(declaration).sides;
    table.setNames("sides", {sides[0], sides[1]});
    return table;
}

/// Enters a record's rows (the table row and each side's row) into @p values.
void enterRecordRows(RecordValues& values, const TwoSidedStageRecord& record)
{
    const auto& catalogue = recordCatalogueOf(record.declaration);
    const auto& sides = evaluationDataOf(record.declaration).sides;
    systems::setRowValues(values, catalogue, record.values);
    for (std::size_t side = 0; side < 2u; ++side) {
        systems::setRowValues(values, catalogue, record.sides[side], {}, std::string_view(sides[side]));
    }
    values.setNames("sides", {sides[0], sides[1]});
}

/// The rows of @p record as one table (enterRecordRows).
RecordValues recordRows(const TwoSidedStageRecord& record)
{
    RecordValues values;
    enterRecordRows(values, record);
    return values;
}

/// The value of channel @p pattern ("{}" the side's name) of side @p side in
/// @p rows, the rows of a record of @p declaration (recordRows), as a real
/// array (a real as one component); empty when absent.
std::vector<Real> sideReals(const RecordValues& rows, const TwoSidedStageDeclaration& declaration, std::size_t side,
                            const std::string& pattern)
{
    const auto name = RecordValues::instanceText(pattern, evaluationDataOf(declaration).sides[side]);
    const RecordValue* value = rows.find(name);
    if (value == nullptr) {
        throw std::invalid_argument("A two-sided record holds no value '" + name + "'.");
    }
    if (const auto* x = std::get_if<Real>(value)) {
        return {*x};
    }
    if (const auto* x = std::get_if<std::vector<Real>>(value)) {
        return *x;
    }
    return {};
}

/// The evaluated snapshot key (TwoSidedEvaluationData::snapshot_revision) in
/// @p rows, the rows of a record of @p declaration.
std::uint64_t evaluatedSnapshotKey(const RecordValues& rows, const TwoSidedStageDeclaration& declaration)
{
    const RecordValue* value = rows.find(evaluationDataOf(declaration).snapshot_revision);
    const auto* key = value == nullptr ? nullptr : std::get_if<std::uint64_t>(value);
    return key == nullptr ? 0u : *key;
}

/// The words of a record's rows: its table row, then each side's instance
/// row (systems::appendCatalogueRowWords over the record catalogue).
void appendTwoSidedRowWords(CanonicalWords& words, const TwoSidedStageRecord& record)
{
    const auto& catalogue = recordCatalogueOf(record.declaration);
    systems::appendCatalogueRowWords(words, catalogue, record.values);
    systems::appendCatalogueRowWords(words, catalogue, record.sides[0], true);
    systems::appendCatalogueRowWords(words, catalogue, record.sides[1], true);
}

/// The words of an evaluated record: its marker, its geometry revision (the
/// rank-local mesh revision excluded) and its rows.
void appendEvaluatedRecordWords(CanonicalWords& words, const TwoSidedStageRecord& record)
{
    appendCanonicalSignExtended(words, record.geometry_revision.interface_marker);
    interfaces::appendLevelSetGeometryRevisionWords(words, record.geometry_revision);
    appendTwoSidedRowWords(words, record);
}

/// Whether @p record was evaluated on a revision-complete snapshot of the
/// interface of @p declaration: its geometry revision of the interface's
/// level-set source, marker, domain and isovalue, complete, and the snapshot
/// key its rows record.
bool evaluatedOnDeclaredInterface(const TwoSidedStageDeclaration& declaration, const TwoSidedStageRecord& record)
{
    const auto& revision = record.geometry_revision;
    const auto source_id =
        interfaces::LevelSetInterfaceSource::fromField(declaration.interface.level_set_field).identifier();
    return revision.source_id == source_id && revision.interface_marker == declaration.interface.interface_marker &&
           revision.domain_id == declaration.interface.domain_id &&
           revision.isovalue == declaration.interface.isovalue && revision.complete() &&
           revision.snapshot_revision_key == evaluatedSnapshotKey(recordRows(record), record.declaration);
}

void appendSideEvidenceWords(CanonicalWords& words, const SideSolveEvidence& side)
{
    appendCanonicalZeroExtended(words, side.side);
    for (const auto& evidence : side.aggregation) {
        constraints::appendSmallCutAggregationEvidenceTokens(words, evidence);
    }
    appendCanonicalReal(words, side.stabilization.coefficient);
    appendCanonicalOptional(words, side.stabilization.accepted_stage_work, appendCanonicalReal);
    appendCanonicalString(words, side.stabilization.work_reason);
    appendCanonicalZeroExtended(words, side.linear_scope);
    appendCanonicalOptional(words, side.linear_iterations, appendCanonicalZeroExtended<int>);
    appendCanonicalString(words, side.linear_reason);
    appendCanonicalZeroExtended(words, side.nonlinear_scope);
    appendCanonicalOptional(words, side.nonlinear_iterations, appendCanonicalZeroExtended<int>);
    appendCanonicalString(words, side.nonlinear_reason);
}

void appendSolveEvidenceWords(CanonicalWords& words, const TwoSidedSolveEvidence& evidence)
{
    timestepping::appendAcceptedSolveTelemetryTokens(words, evidence.solve);
    appendSideEvidenceWords(words, evidence.sides[0]);
    appendSideEvidenceWords(words, evidence.sides[1]);
}

/// The words of a record: its declaration, its level, its marker, its
/// geometry revision (the rank-local mesh revision excluded), its rows and
/// its bound evidence.
void appendTwoSidedRecordWords(CanonicalWords& words, const TwoSidedStageRecord& record)
{
    const auto declaration_words = twoSidedStageDeclarationWords(record.declaration);
    words.insert(words.end(), declaration_words.begin(), declaration_words.end());
    systems::record_support::appendOperatorStageMeasurementMetadata(words, record.stage);
    appendEvaluatedRecordWords(words, record);
    appendCanonicalOptional(words, record.phase_integral_audit, appendPhaseIntegralAuditWords);
    appendCanonicalOptional(words, record.solve_evidence, appendSolveEvidenceWords);
}

/// The texts of the store, set by the first declaration.
const TwoSidedStageTexts& storeTexts(const TwoSidedStageStore& store)
{
    if (!store.texts.has_value()) {
        throw std::invalid_argument("No two-sided group declaration has given the owner's texts.");
    }
    return *store.texts;
}

/**
 * The two-sided records as an accepted group family
 * (systems::AcceptedGroupFamily): the record words above; an accepted stamp
 * needs a set-up system, finite values and a positive step length; a record
 * was staged for its level's stamp; a pending record repeats its declaration
 * and the group's level and carries exactly the evidence its switches
 * require, each consistent (an audit of the raw state the record keeps for
 * the endpoint before maintenance); a replay repeats the rank-local mesh
 * revision and stage geometry the words exclude.
 */
struct TwoSidedStageFamily {
    const systems::FESystem& system;
    const TwoSidedStageTexts& texts;

    [[nodiscard]] bool declarationWords(CanonicalWords& words, const TwoSidedStageDeclaration& declaration) const
    {
        const auto declaration_words = twoSidedStageDeclarationWords(declaration);
        words.insert(words.end(), declaration_words.begin(), declaration_words.end());
        return false;
    }
    [[nodiscard]] bool recordWords(CanonicalWords& words, const TwoSidedStageRecord& record) const
    {
        appendTwoSidedRecordWords(words, record);
        return false;
    }
    void requireAdmissible(const systems::AcceptedGroupStamp& accepted) const
    {
        refuseIf(!system.isSetup() || !system.dofHandler().isFinalized() || !std::isfinite(accepted.time) ||
                     !std::isfinite(accepted.dt) || !(accepted.dt > Real{0.0}),
                 texts.commit_admissible);
    }
    [[nodiscard]] systems::AcceptedGroupStamp stampOf(const TwoSidedStageRecord& record) const noexcept
    {
        return systems::acceptedGroupStamp(record.stage);
    }
    void requireConsistent(const TwoSidedStageRecord& pending, const TwoSidedStageDeclaration& declaration,
                           const TwoSidedStageRecord& first) const
    {
        refuseIf(!sameTwoSidedStageDeclaration(pending.declaration, declaration) || pending.stage != first.stage ||
                     pending.geometry_revision.interface_marker != pending.declaration.interface.interface_marker ||
                     ((pending.declaration.switches & kAuditSwitch) != 0u) != pending.phase_integral_audit.has_value() ||
                     ((pending.declaration.switches & kEvidenceSwitch) != 0u) != pending.solve_evidence.has_value(),
                 texts.commit_pending);
        if (pending.phase_integral_audit.has_value()) {
            try {
                requireConsistentPhaseIntegralAudit(*pending.phase_integral_audit, texts.audit_texts);
            } catch (const std::invalid_argument& error) {
                throw InvalidArgumentException(texts.commit_audit_prefix + error.what());
            }
            // The audit's raw state is the endpoint before maintenance.
            refuseIf(!pending.phase_integral_audit->satisfied ||
                         pending.phase_integral_audit->interface_marker !=
                             pending.declaration.interface.interface_marker ||
                         !pending.pre_maintenance_endpoint.has_value() ||
                         pending.phase_integral_audit->raw_algebraic_revision !=
                             pending.pre_maintenance_endpoint->algebraic_revision,
                     texts.commit_audit);
        }
        if (pending.solve_evidence.has_value()) {
            timestepping::validateAcceptedSolveTelemetry(pending.solve_evidence->solve, texts.telemetry_texts);
            const auto coefficient = stabilizationCoefficient(pending.declaration, texts);
            bool matches = true;
            for (std::size_t side = 0; side < 2u; ++side) {
                const auto& evidence = pending.solve_evidence->sides[side];
                matches = matches && evidence.side == kSides[side] && evidence.stabilization.coefficient == coefficient &&
                          !evidence.stabilization.accepted_stage_work.has_value() &&
                          evidence.linear_scope == SideSolveScope::SharedCoupledSolve &&
                          !evidence.linear_iterations.has_value() &&
                          evidence.nonlinear_scope == SideSolveScope::SharedCoupledSolve &&
                          !evidence.nonlinear_iterations.has_value();
            }
            refuseIf(!matches, texts.commit_evidence);
        }
    }
    [[nodiscard]] bool sameLocalProvenance(const TwoSidedStageRecord& pending,
                                           const TwoSidedStageRecord& accepted) const noexcept
    {
        return pending.local_mesh_revision == accepted.local_mesh_revision &&
               pending.stage.expected_stage_geometry == accepted.stage.expected_stage_geometry;
    }
};

/// The check-step flags of the evaluation catalogue of @p declaration,
/// gathered when its interface's declaration was installed
/// (TwoSidedStageStore); a declaration that no installed declaration of its
/// interface marker and evaluation catalogue matches is a defect.
const CheckStepFlags& installedEvaluationStepFlags(const systems::FESystem& system,
                                                   const TwoSidedStageDeclaration& declaration)
{
    const auto* store = system.findAttachment<TwoSidedStageStore>();
    const auto* installed =
        store == nullptr ? nullptr
                         : declarationForMarker(std::span<const TwoSidedStageDeclaration>(store->groups.declarations),
                                                declaration.interface.interface_marker);
    if (installed == nullptr || (installed->evaluation_catalogue != declaration.evaluation_catalogue &&
                                 !(evaluationCatalogueOf(*installed) == evaluationCatalogueOf(declaration)))) {
        throw std::invalid_argument("A two-sided group is evaluated without an installed declaration of its interface "
                                    "and evaluation catalogue.");
    }
    return store->check_step_flags[static_cast<std::size_t>(installed - store->groups.declarations.data())][1];
}

/**
 * The sums of the group of @p declaration on @p snapshot at @p state: the
 * local work of the collective sampling body.  Every rank first agrees that
 * its inputs hold (texts.local_inputs; @p resolved says whether the reads
 * @p reads could be resolved), then the reads' present forms are evaluated in
 * one call at @p point (evaluateGroupFunctionals, texts.functionals_differ)
 * and each read entered by its catalogue entry (functionalReadValue);
 * @p step_flags receives the
 * evaluation catalogue's installed check-step flags.  Collective; every throw
 * out of it happens on every rank.
 */
RecordValues evaluateTwoSidedFunctionals(const systems::FESystem& system, const TwoSidedStageDeclaration& declaration,
                                         std::span<const CatalogueRead> reads, bool resolved,
                                         const interfaces::LevelSetGeometrySnapshot& snapshot,
                                         std::span<const Real> state, const GroupFunctionalPoint& point,
                                         const CheckStepFlags*& step_flags, const systems::CollectiveCommunicator& comm,
                                         const TwoSidedStageEvaluationTexts& texts)
{
    bool inputs_hold = false;
    try {
        step_flags = &installedEvaluationStepFlags(system, declaration);
        const bool applies = timeWordApplies(declaration);
        std::vector<Real> reals;
        std::vector<std::uint8_t> held;
        inputs_hold = resolved && declaration.catalogue &&
                      appendCoefficientReals(declaration.catalogue->coefficient_specs, declaration.coefficients, reals,
                                             held) &&
                      snapshot.revision().complete() &&
                      snapshot.revision().interface_marker == declaration.interface.interface_marker &&
                      std::isfinite(point.step) && (!applies || point.step > Real{0.0}) &&
                      std::all_of(reads.begin(), reads.end(), [](const CatalogueRead& read) {
                          return read.present() || read.channel->presence != systems::ChannelPresence::Always;
                      });
    } catch (...) {
        inputs_hold = false;
    }
    if (systems::collectiveAnyTrue(!inputs_hold, comm)) {
        throw std::invalid_argument(std::string(texts.local_inputs));
    }
    std::vector<forms::FormExpr> forms;
    for (const auto& read : reads) {
        if (read.present()) {
            for (const auto& form : read.forms) {
                forms.push_back(*form);
            }
        }
    }
    const auto values = evaluateGroupFunctionals(system, forms, state, point, comm, texts.functionals_differ);
    RecordValues sums;
    std::size_t next = 0u;
    for (const auto& read : reads) {
        const auto entry = read.entry();
        if (!read.present()) {
            sums.setAbsent(entry);
            continue;
        }
        const std::span<const systems::FunctionalFormValue> read_values(values.data() + next, read.forms.size());
        sums.set(entry, functionalReadValue(read_values, *read.channel->functional_read));
        next += read.forms.size();
    }
    return sums;
}

} // namespace

TwoSidedStageRecord finalizeTwoSidedStage(const TwoSidedStageDeclaration& declaration,
                                          std::span<const std::vector<systems::ChannelDeclaration>> step_flags,
                                          const interfaces::LevelSetGeometryRevision& revision,
                                          const interfaces::LevelSetGeometryLocalMeshRevision& local_mesh_revision,
                                          RecordValues sums, Real time_word)
{
    const auto& catalogue = evaluationCatalogueOf(declaration);
    auto table = evaluationTable(declaration, revision.snapshot_revision_key, std::move(sums), time_word);
    const auto instances = sideInstances(declaration);
    systems::deriveChannels(catalogue.channels, table, instances);
    if (const auto failure = systems::firstCatalogueCheckFailure(catalogue, step_flags, table)) {
        throw std::invalid_argument(std::string(*failure));
    }
    const auto& record_catalogue = recordCatalogueOf(declaration);
    TwoSidedStageRecord record;
    record.declaration = declaration;
    record.geometry_revision = revision;
    record.local_mesh_revision = local_mesh_revision;
    record.values = systems::rowFromValues<RecordValue>(record_catalogue, table);
    for (std::size_t side = 0; side < 2u; ++side) {
        record.sides[side] = systems::rowFromValues<RecordValue>(record_catalogue, table, {}, instances[side]);
    }
    return record;
}

CanonicalWords twoSidedStageDeclarationWords(const TwoSidedStageDeclaration& declaration)
{
    CanonicalWords words;
    appendInterfaceIdentityWords(words, declaration.interface);
    appendFieldSlotWords(words, declaration.fields);
    appendCanonicalString(words, declaration.operator_tag);
    appendCanonicalWord(words, declaration.switches);
    appendCoefficientWords(words, declaration.coefficients);
    appendCanonicalString(words, declaration.owner);
    appendCanonicalString(words, declaration.prefix);
    return words;
}

bool sameTwoSidedStageDeclaration(const TwoSidedStageDeclaration& a, const TwoSidedStageDeclaration& b)
{
    return twoSidedStageDeclarationWords(a) == twoSidedStageDeclarationWords(b);
}

TwoSidedStageHistory::TwoSidedStageHistory(systems::FESystem& system)
    : system_(&system), store_(&system.attachment<TwoSidedStageStore>())
{
}

std::span<const TwoSidedStageDeclaration> TwoSidedStageHistory::declarations() const noexcept
{
    return store_->groups.declarations;
}

std::span<const TwoSidedStageRecord> TwoSidedStageHistory::pending() const noexcept
{
    return store_->groups.pending;
}

std::span<const TwoSidedStageRecord> TwoSidedStageHistory::history() const noexcept
{
    return store_->groups.history;
}

const std::optional<TwoSidedStageTexts>& TwoSidedStageHistory::texts() const noexcept
{
    return store_->texts;
}

void TwoSidedStageHistory::declare(TwoSidedStageDeclaration declaration, const TwoSidedStageTexts& texts)
{
    systems::AcceptedStageRecords groups(store_->groups);
    const auto& catalogue = recordCatalogueOf(declaration);
    const auto& evaluation_catalogue = evaluationCatalogueOf(declaration);
    (void)evaluationDataOf(declaration);
    refuseIf(system_->isSetup() || !groups.declarationsOpen(), texts.declarations_closed);
    const int dimension = system_->hasMeshAccess() ? system_->meshAccess().dimension() : 0;
    const auto& interface = declaration.interface;
    if (declaration.coefficients.size() != catalogue.coefficient_specs.size()) {
        throw std::invalid_argument("A two-sided group declaration does not hold one value per coefficient.");
    }
    refuseIf(interface.interface_marker < 0 || declaration.operator_tag.empty() || !namedText(interface.domain_id) ||
                 !namedText(declaration.owner) || !std::isfinite(interface.isovalue) ||
                 systems::firstInadmissibleCoefficient(catalogue.coefficient_specs, catalogue.coefficient_conditions,
                                                       declaration.switches, declaration.coefficients, dimension)
                     .has_value(),
             texts.declaration_invalid);
    // The fields (the level-set field, then each slot's): each registered and
    // distinct from every later one, interleaved.
    std::vector<FieldId> fields{interface.level_set_field};
    for (const auto& slot : declaration.fields) {
        fields.push_back(slot.requirement.field);
    }
    for (std::size_t index = 0; index < fields.size(); ++index) {
        refuseIf(!system_->hasField(fields[index]), texts.field_unknown);
        for (std::size_t other = index + 1u; other < fields.size(); ++other) {
            refuseIf(fields[index] == fields[other], texts.fields_not_distinct);
        }
    }
    bool shapes_hold = fieldShapeHolds(system_->fieldRecord(interface.level_set_field),
                                       systems::FieldShapeKind::ScalarField, systems::FieldScope::VolumeCell, 0);
    for (const auto& slot : declaration.fields) {
        shapes_hold = shapes_hold && fieldSlotHolds(*system_, slot, dimension);
    }
    refuseIf(!shapes_hold, texts.field_shapes);
    // One declaration per interface marker.
    refuseInstalledMarker(groups.declarations(), interface.interface_marker,
                          [&](const TwoSidedStageDeclaration&) { return texts.conflicting_owner; });
    // The functionals: they cover the evaluation catalogue's reads, then each is declared under the prefix.
    refuseIf(!functionalsCoverReads(declaration), texts.functional_coverage);
    for (const auto& functional : declaration.functionals) {
        systems::declareFunctionalForm(*system_, systems::FunctionalFormDeclaration{.name = declaration.prefix +
                                                                                            functional.name,
                                                                                    .kind = functional.kind,
                                                                                    .form = functional.form,
                                                                                    .owner = declaration.owner});
    }
    std::array<std::vector<std::vector<systems::ChannelDeclaration>>, 2> step_flags{
        systems::gatherCheckStepFlags(catalogue), systems::gatherCheckStepFlags(evaluation_catalogue)};
    if (!store_->texts.has_value()) {
        store_->texts = texts;
    }
    groups.declare(std::move(declaration));
    store_->check_step_flags.push_back(std::move(step_flags));
    sortByInterfaceMarker(store_->groups.declarations, store_->check_step_flags);
}

void TwoSidedStageHistory::stage(systems::OperatorStageMeasurementMetadata level,
                                 std::span<const TwoSidedStageRecord> records)
{
    const auto& texts = storeTexts(*store_);
    const auto collective = systems::activeCollectiveCommunicator(*system_);
    systems::AcceptedStageRecords groups(store_->groups);
    const auto& declarations = store_->groups.declarations;
    // The words hold no value without cross-rank identity, so the opaque flag
    // of the agreed word preflight stays clear.
    const auto stage_words = [&](CanonicalWords& words, bool& /*opaque*/) {
        std::sort(level.derivative_fields.begin(), level.derivative_fields.end());
        level.derivative_fields.erase(std::unique(level.derivative_fields.begin(), level.derivative_fields.end()),
                                      level.derivative_fields.end());
        // The neutral identities of the issued level; a failure takes the text
        // of the parameter shape its integrator certifies.
        const auto identities = systems::operatorStageTimeIdentities(level, 64.0);
        refuseIf(!system_->isSetup() || !system_->dofHandler().isFinalized() || groups.transactionActive() ||
                     !store_->groups.pending.empty() || !level.capabilities.observation_available ||
                     level.prospective_accepted_step == 0u || !identities.finite_times || !identities.positive_step ||
                     !identities.stage_fraction || level.state_revision == 0u || level.rate_revision == 0u ||
                     records.size() != declarations.size(),
                 texts.stage_invalid);
        refuseIf(!identities.end_time, texts.stage_end_time);
        if (!level.capabilities.exact_capture_required) {
            refuseIf(!identities.shape || !identities.state_time || !identities.rate_time, texts.stage_endpoint_times);
        } else {
            refuseIf(!identities.shape || !identities.rate_stencil_time || !identities.state_time ||
                         !identities.rate_time,
                     texts.stage_capture_times);
        }
        for (const auto field : level.derivative_fields) {
            refuseIf(!system_->hasField(field), texts.stage_derivative_unknown);
        }
        if (!declarations.empty()) {
            const auto& mesh = system_->meshAccess();
            refuseIf(!level.expected_stage_geometry.has_value() || !mesh.revisionTrackingAvailable() ||
                         systems::record_support::captureOperatorStageGeometry(mesh) != *level.expected_stage_geometry,
                     texts.stage_geometry);
        }
        for (std::size_t index = 0; index < records.size(); ++index) {
            const auto& declaration = declarations[index];
            const auto& supplied = records[index];
            const auto& local = supplied.local_mesh_revision;
            const auto& expected = *level.expected_stage_geometry;
            refuseIf((index != 0u &&
                      declaration.interface.interface_marker <= declarations[index - 1u].interface.interface_marker) ||
                         supplied.declaration.interface.interface_marker != declaration.interface.interface_marker ||
                         !evaluatedOnDeclaredInterface(declaration, supplied) ||
                         local.mesh_geometry_revision != expected.geometry_revision ||
                         local.mesh_topology_revision != expected.topology_revision ||
                         local.ownership_revision != expected.ownership_revision ||
                         local.numbering_revision != expected.numbering_revision,
                     texts.stage_supplied_state);
            // The record catalogue's check steps over the record's values, the
            // declared values and the step deltat_eff() takes at the level.
            RecordValues values;
            enterRecordRows(values, supplied);
            enterDeclaredGroupValues(values, declaration.switches, declaration.coefficients,
                                     recordCatalogueOf(declaration));
            values.set("level.effective_time_step", systems::operatorStageEffectiveTimeStep(level));
            if (const auto failure = systems::firstCatalogueCheckFailure(
                    recordCatalogueOf(declaration), store_->check_step_flags[index][0], values)) {
                refuse(std::string(*failure));
            }
        }
        appendCanonicalWord(words, static_cast<std::uint64_t>(declarations.size()));
        appendCanonicalWord(words, groups.declarationsFrozen() ? 1u : 0u);
        for (const auto& declaration : declarations) {
            const auto declaration_words = twoSidedStageDeclarationWords(declaration);
            words.insert(words.end(), declaration_words.begin(), declaration_words.end());
        }
        systems::record_support::appendOperatorStageMeasurementMetadata(words, level);
        appendCanonicalWord(words, static_cast<std::uint64_t>(store_->groups.history.size()));
        appendCanonicalSequence(words, records, appendEvaluatedRecordWords);
    };
    systems::requireAgreedRecordWords(collective, texts.stage_words, stage_words);
    if (declarations.empty()) {
        return;
    }
    // One record per declaration, staged with the accepted-history room
    // reserved while the candidate can still be discarded.
    const auto staged_group = [&] {
        std::vector<TwoSidedStageRecord> staged;
        staged.reserve(records.size());
        for (std::size_t index = 0; index < records.size(); ++index) {
            auto record = records[index];
            record.declaration = declarations[index];
            record.stage = level;
            record.pre_maintenance_endpoint.reset();
            record.phase_integral_audit.reset();
            record.solve_evidence.reset();
            staged.push_back(std::move(record));
        }
        return staged;
    };
    groups.stagePendingCollectively(collective, staged_group, texts.stage_reserve_phase, texts.stage_reserve_remote,
                                    texts.stage_reserve_overflow);
}

void TwoSidedStageHistory::stagePreMaintenanceEndpoint(std::span<const TwoSidedStageRecord> records,
                                                       std::uint64_t algebraic_revision)
{
    const auto& texts = storeTexts(*store_);
    const auto collective = systems::activeCollectiveCommunicator(*system_);
    systems::AcceptedStageRecords groups(store_->groups);
    const auto& declarations = store_->groups.declarations;
    const auto& pending = store_->groups.pending;
    std::vector<PhaseIntegralState> states;
    const auto endpoint_words = [&](CanonicalWords& words, bool& /*opaque*/) {
        const auto required = static_cast<std::size_t>(
            std::count_if(declarations.begin(), declarations.end(),
                          [](const TwoSidedStageDeclaration& d) { return (d.switches & kAuditSwitch) != 0u; }));
        refuseIf(!system_->isSetup() || groups.transactionActive() || pending.size() != declarations.size() ||
                     records.size() != required || algebraic_revision == 0u,
                 texts.audit_coverage);
        states.clear();
        std::size_t next = 0u;
        for (const auto& record : pending) {
            refuseIf(record.pre_maintenance_endpoint.has_value() || record.phase_integral_audit.has_value(),
                     texts.audit_bound);
            if ((record.declaration.switches & kAuditSwitch) == 0u) {
                continue;
            }
            const auto& endpoint = records[next++];
            refuseIf(!sameTwoSidedStageDeclaration(endpoint.declaration, record.declaration) ||
                         !evaluatedOnDeclaredInterface(record.declaration, endpoint),
                     texts.audit_mismatch);
            states.push_back(twoSidedPhaseIntegralState(endpoint, algebraic_revision));
        }
        appendCanonicalWord(words, algebraic_revision);
        appendCanonicalSequence(words, records, appendEvaluatedRecordWords);
    };
    systems::requireAgreedRecordWords(collective, texts.audit_words, endpoint_words);
    static_assert(std::is_nothrow_move_constructible_v<PhaseIntegralState>);
    std::size_t next = 0u;
    for (auto& record : groups.mutablePending()) {
        if ((record.declaration.switches & kAuditSwitch) != 0u) {
            record.pre_maintenance_endpoint.emplace(std::move(states[next++]));
        }
    }
}

void TwoSidedStageHistory::bindPhaseIntegralAudits(std::span<const PhaseIntegralAudit> audits)
{
    const auto& texts = storeTexts(*store_);
    const auto collective = systems::activeCollectiveCommunicator(*system_);
    systems::AcceptedStageRecords groups(store_->groups);
    const auto& declarations = store_->groups.declarations;
    const auto& pending = store_->groups.pending;
    std::vector<PhaseIntegralAudit> staged;
    const auto binding_words = [&](CanonicalWords& words, bool& /*opaque*/) {
        const auto required = static_cast<std::size_t>(
            std::count_if(declarations.begin(), declarations.end(),
                          [](const TwoSidedStageDeclaration& d) { return (d.switches & kAuditSwitch) != 0u; }));
        refuseIf(!system_->isSetup() || groups.transactionActive() || pending.size() != declarations.size() ||
                     audits.size() != required,
                 texts.audit_coverage);
        staged.assign(audits.begin(), audits.end());
        std::size_t next = 0u;
        for (const auto& record : pending) {
            refuseIf(record.phase_integral_audit.has_value(), texts.audit_bound);
            if ((record.declaration.switches & kAuditSwitch) == 0u) {
                continue;
            }
            // The audit's raw state is the group at the endpoint before maintenance.
            refuseIf(!record.pre_maintenance_endpoint.has_value(), texts.audit_coverage);
            const auto& raw = *record.pre_maintenance_endpoint;
            const auto& audit = staged[next++];
            try {
                requireConsistentPhaseIntegralAudit(audit, texts.audit_texts);
            } catch (const std::invalid_argument& error) {
                throw InvalidArgumentException(texts.audit_prefix + error.what());
            }
            bool sides_match = true;
            for (std::size_t side = 0; side < 2u; ++side) {
                const auto& audited = audit.sides[side];
                const auto& kept = raw.sides[side];
                sides_match = sides_match && audited.side == kept.side && audited.coefficient == kept.coefficient &&
                              audited.raw_measure == kept.measure &&
                              audited.raw_weighted_measure == kept.weighted_measure &&
                              audited.raw_integral == kept.integral;
            }
            refuseIf(!audit.satisfied || audit.interface_marker != record.declaration.interface.interface_marker ||
                         !sameGeometryRevision(audit.raw_geometry_revision, raw.geometry_revision) ||
                         audit.raw_algebraic_revision != raw.algebraic_revision || !sides_match,
                     texts.audit_mismatch);
        }
        appendCanonicalSequence(words, staged, appendPhaseIntegralAuditWords);
    };
    systems::requireAgreedRecordWords(collective, texts.audit_words, binding_words);
    static_assert(std::is_nothrow_move_constructible_v<PhaseIntegralAudit>);
    std::size_t next = 0u;
    for (auto& record : groups.mutablePending()) {
        if ((record.declaration.switches & kAuditSwitch) != 0u) {
            record.phase_integral_audit.emplace(std::move(staged[next++]));
        }
    }
}

void TwoSidedStageHistory::bindSolveEvidence(timestepping::AcceptedSolveTelemetry solve,
                                             std::span<const constraints::SmallCutAggregationRefreshReport> reports)
{
    const auto& texts = storeTexts(*store_);
    const auto collective = systems::activeCollectiveCommunicator(*system_);
    systems::AcceptedStageRecords groups(store_->groups);
    const auto& declarations = store_->groups.declarations;
    const auto& pending = store_->groups.pending;
    std::vector<std::pair<std::size_t, TwoSidedSolveEvidence>> staged;
    const auto binding_words = [&](CanonicalWords& words, bool& /*opaque*/) {
        const auto required = static_cast<std::size_t>(
            std::count_if(declarations.begin(), declarations.end(),
                          [](const TwoSidedStageDeclaration& d) { return (d.switches & kEvidenceSwitch) != 0u; }));
        refuseIf(!system_->isSetup() || groups.transactionActive() || pending.size() != declarations.size() ||
                     required == 0u,
                 texts.evidence_coverage);
        timestepping::validateAcceptedSolveTelemetry(solve, texts.telemetry_texts);
        staged.reserve(required);
        for (std::size_t index = 0; index < pending.size(); ++index) {
            const auto& record = pending[index];
            refuseIf(record.solve_evidence.has_value(), texts.evidence_bound);
            if ((record.declaration.switches & kEvidenceSwitch) == 0u) {
                continue;
            }
            const auto& slots = record.declaration.fields;
            std::vector<const constraints::SmallCutAggregationRefreshReport*> matched(slots.size(), nullptr);
            for (const auto& report : reports) {
                if (report.interface_marker != record.declaration.interface.interface_marker) {
                    continue;
                }
                const auto slot = std::find_if(slots.begin(), slots.end(), [&](const FieldSlot& candidate) {
                    return candidate.requirement.field == report.field;
                });
                refuseIf(slot == slots.end(), texts.evidence_unexpected_field);
                const auto position = static_cast<std::size_t>(std::distance(slots.begin(), slot));
                refuseIf(matched[position] != nullptr || report.active_side != slotSide(*slot),
                         texts.evidence_duplicate);
                matched[position] = &report;
            }
            refuseIf(std::any_of(matched.begin(), matched.end(),
                                 [](const auto* report) { return report == nullptr; }),
                     texts.evidence_incomplete);
            std::vector<constraints::SmallCutAggregationEvidence> compact(slots.size());
            for (std::size_t position = 0; position < slots.size(); ++position) {
                compact[position] = constraints::compactSmallCutAggregationEvidence(
                    *matched[position], record.geometry_revision, texts.aggregation_texts);
                refuseIf(position != 0u && compact[position].geometry_identity != compact.front().geometry_identity,
                         texts.evidence_geometry);
            }
            TwoSidedSolveEvidence evidence{.solve = solve};
            const auto coefficient = stabilizationCoefficient(record.declaration, texts);
            for (std::size_t side = 0; side < 2u; ++side) {
                auto& entry = evidence.sides[side];
                entry.side = kSides[side];
                for (std::size_t position = 0; position < slots.size(); ++position) {
                    if (slotSide(slots[position]) == kSides[side]) {
                        entry.aggregation.push_back(std::move(compact[position]));
                    }
                }
                entry.stabilization = StabilizationEvidence{
                    .coefficient = coefficient, .accepted_stage_work = std::nullopt,
                    .work_reason = texts.stabilization_reason};
                entry.linear_reason = texts.iteration_reason;
                entry.nonlinear_reason = texts.iteration_reason;
            }
            staged.emplace_back(index, std::move(evidence));
        }
        appendCanonicalSequence(words, staged, [](CanonicalWords& out, const auto& entry) {
            appendCanonicalWord(out, static_cast<std::uint64_t>(entry.first));
            appendSolveEvidenceWords(out, entry.second);
        });
    };
    systems::requireAgreedRecordWords(collective, texts.evidence_words, binding_words);
    static_assert(std::is_nothrow_move_constructible_v<TwoSidedSolveEvidence>);
    for (auto& [index, evidence] : staged) {
        groups.mutablePending()[index].solve_evidence.emplace(std::move(evidence));
    }
}

void TwoSidedStageHistory::discardPending() noexcept
{
    systems::AcceptedStageRecords groups(store_->groups);
    groups.discardPending();
}

void TwoSidedStageHistory::commitAccepted(std::uint64_t step, Real time, Real dt)
{
    const auto& texts = storeTexts(*store_);
    const auto collective = systems::activeCollectiveCommunicator(*system_);
    systems::AcceptedStageRecords groups(store_->groups);
    const auto first = groups.commitAcceptedGroup(collective,
                                                  systems::AcceptedGroupStamp{.step = step, .time = time, .dt = dt},
                                                  TwoSidedStageFamily{.system = *system_, .texts = texts}, texts.commit);
    if (!first.has_value() || collective.rank() != 0) {
        return;
    }
    try {
        const auto& history = store_->groups.history;
        for (std::size_t index = *first; index < history.size(); ++index) {
            logRecord(renderRecord(texts.record_layout, twoSidedStageRecordValues(history[index], step)));
        }
    } catch (...) {
        // The accepted history is authoritative; its printed record is best effort.
    }
}

ConstTwoSidedStageHistory::ConstTwoSidedStageHistory(const systems::FESystem& system) noexcept
    : store_(system.findAttachment<TwoSidedStageStore>())
{
}

std::span<const TwoSidedStageDeclaration> ConstTwoSidedStageHistory::declarations() const noexcept
{
    return store_ == nullptr ? std::span<const TwoSidedStageDeclaration>{}
                             : std::span<const TwoSidedStageDeclaration>(store_->groups.declarations);
}

std::span<const TwoSidedStageRecord> ConstTwoSidedStageHistory::pending() const noexcept
{
    return store_ == nullptr ? std::span<const TwoSidedStageRecord>{}
                             : std::span<const TwoSidedStageRecord>(store_->groups.pending);
}

std::span<const TwoSidedStageRecord> ConstTwoSidedStageHistory::history() const noexcept
{
    return store_ == nullptr ? std::span<const TwoSidedStageRecord>{}
                             : std::span<const TwoSidedStageRecord>(store_->groups.history);
}

TwoSidedStageHistory twoSidedStageHistory(systems::FESystem& system)
{
    return TwoSidedStageHistory(system);
}

ConstTwoSidedStageHistory twoSidedStageHistory(const systems::FESystem& system) noexcept
{
    return ConstTwoSidedStageHistory(system);
}

namespace {

/// The records of @p declarations at @p state evaluated at @p point, whose step is the time word
/// (evaluateTwoSidedStages). Collective.
std::vector<TwoSidedStageRecord> evaluateTwoSidedGroups(const systems::FESystem& system,
                                                        std::span<const TwoSidedStageDeclaration> declarations,
                                                        std::span<const Real> state, const GroupFunctionalPoint& point,
                                                        const systems::CollectiveCommunicator& comm,
                                                        const TwoSidedStageEvaluationTexts& texts)
{
    const std::array<Real, 1> count{static_cast<Real>(declarations.size())};
    systems::requireCoefficientWordConsensus(count, comm, texts.coverage_differs);
    if (declarations.empty()) {
        return {};
    }
    const auto* context = system.cutIntegrationContext();
    if (systems::collectiveMinDouble(context != nullptr ? 1.0 : 0.0, comm) != 1.0 ||
        systems::collectiveMinDouble(state.empty() ? 0.0 : 1.0, comm) != 1.0 ||
        systems::collectiveMinDouble(static_cast<double>(state.size()), comm) !=
            systems::collectiveMaxDouble(static_cast<double>(state.size()), comm)) {
        throw std::runtime_error(std::string(texts.inputs_differ));
    }
    std::vector<TwoSidedStageRecord> records;
    records.reserve(declarations.size());
    for (const auto& declaration : declarations) {
        // The reads of the evaluation catalogue among the system's declared functionals, resolved without a throw:
        // a declaration whose reads cannot be resolved is refused by the evaluation's agreed inputs.
        std::vector<CatalogueRead> reads;
        bool resolved = true;
        try {
            reads = catalogueReads(system, declaration);
        } catch (...) {
            reads.clear();
            resolved = false;
        }
        // The presence of each optional channel's functionals, agreed before the evaluation: their count first, so
        // that lists of another length are refused at the count, then each read's presence.
        std::vector<Real> presence{Real{0.0}};
        for (const auto& read : reads) {
            if (read.channel->presence != systems::ChannelPresence::Always) {
                presence.push_back(read.present() ? Real{1.0} : Real{0.0});
            }
        }
        presence[0] = static_cast<Real>(presence.size() - 1u);
        systems::requireCoefficientWordConsensus(presence, comm, texts.presence_differs);
        // The group's words: its interface marker, the count of the reals of its coefficients (so that lists of
        // another length are refused at the count), then those reals.  They are read without a throw, so that every
        // rank reaches the body's collectives: a declaration without a record catalogue gives no reals, and the
        // reals end before a coefficient of another kind.  Such a defect is then refused on every rank, by these
        // words when it makes them differ, and otherwise by the evaluation's agreed inputs under the body's
        // failure text.
        std::vector<Real> words{static_cast<Real>(declaration.interface.interface_marker), Real{0.0}};
        if (declaration.catalogue) {
            std::vector<std::uint8_t> held;
            static_cast<void>(appendCoefficientReals(declaration.catalogue->coefficient_specs,
                                                     declaration.coefficients, words, held));
        }
        words[1] = static_cast<Real>(words.size() - 2u);
        const std::array<GroupWordList, 1> word_lists{{{words, texts.coefficient_words_differ}}};
        // The agreed snapshot of the declared interface (found by its identity on every rank, of one revision, and
        // every snapshot current on every rank), then the evaluation of the group's functionals on it.
        const CheckStepFlags* step_flags = nullptr;
        auto sampled = sampleInterfaceGroupCollectively(
            system, *context, declaration.interface, word_lists, texts.snapshot, texts.evaluation_failed, comm,
            [&](const interfaces::LevelSetGeometrySnapshot& agreed) {
                return evaluateTwoSidedFunctionals(system, declaration, reads, resolved, agreed, state, point,
                                                   step_flags, comm, texts);
            });
        const auto& snapshot = *sampled.snapshot;
        records.push_back(finalizeTwoSidedStage(declaration, *step_flags, snapshot.revision(),
                                                snapshot.localMeshRevision(), std::move(sampled.local), point.step));
    }
    return records;
}

} // namespace

std::vector<TwoSidedStageRecord> evaluateTwoSidedStages(const systems::FESystem& system,
                                                        std::span<const TwoSidedStageDeclaration> declarations,
                                                        std::span<const Real> state,
                                                        const systems::OperatorStageMeasurementMetadata& level,
                                                        const systems::CollectiveCommunicator& comm,
                                                        const TwoSidedStageEvaluationTexts& texts)
{
    return evaluateTwoSidedGroups(system, declarations, state,
                                  GroupFunctionalPoint{.level = &level,
                                                       .time = level.state_time,
                                                       .step = systems::operatorStageEffectiveTimeStep(level)},
                                  comm, texts);
}

PhaseIntegralState twoSidedPhaseIntegralState(const TwoSidedStageRecord& record, std::uint64_t algebraic_revision)
{
    const auto& channels = evaluationDataOf(record.declaration).audit_channels;
    const auto rows = recordRows(record);
    PhaseIntegralState state{.geometry_revision = record.geometry_revision,
                             .evaluated_snapshot_revision_key = evaluatedSnapshotKey(rows, record.declaration),
                             .algebraic_revision = algebraic_revision};
    // Each channel holds its components: a real, or the integral's three.
    const auto reals = [&](std::size_t side, const std::string& pattern, std::size_t components) {
        auto values = sideReals(rows, record.declaration, side, pattern);
        if (values.size() != components) {
            throw std::invalid_argument(
                "A two-sided record's phase-integral channel '" +
                RecordValues::instanceText(pattern, evaluationDataOf(record.declaration).sides[side]) +
                "' is absent or does not hold " + std::to_string(components) + " components.");
        }
        return values;
    };
    for (std::size_t side = 0; side < 2u; ++side) {
        auto& entry = state.sides[side];
        entry.side = kSides[side];
        entry.coefficient = reals(side, channels.coefficient, 1u)[0];
        entry.measure = reals(side, channels.measure, 1u)[0];
        entry.weighted_measure = reals(side, channels.weighted_measure, 1u)[0];
        const auto integral = reals(side, channels.integral, entry.integral.size());
        std::copy(integral.begin(), integral.end(), entry.integral.begin());
        entry.maximum_pointwise_norm = reals(side, channels.maximum_pointwise_norm, 1u)[0];
    }
    return state;
}

std::vector<TwoSidedStageRecord> evaluateAuditedTwoSidedStages(const systems::FESystem& system,
                                                               std::span<const Real> state,
                                                               const systems::CollectiveCommunicator& comm)
{
    const ConstTwoSidedStageHistory history(system);
    std::vector<TwoSidedStageDeclaration> audited;
    for (const auto& declaration : history.declarations()) {
        if ((declaration.switches & kAuditSwitch) != 0u) {
            audited.push_back(declaration);
        }
    }
    const auto* store = system.findAttachment<TwoSidedStageStore>();
    const auto evaluation_texts = store != nullptr && store->texts.has_value() ? store->texts->evaluation
                                                                                : TwoSidedStageEvaluationTexts{};
    // The clock of the attempt's end and the time word of its operator: the step deltat_eff() takes at the level one
    // certified stage staged every declaration of the pending group with.  The pending group is the same on every
    // rank.
    const auto pending = history.pending();
    GroupFunctionalPoint point;
    if (!audited.empty()) {
        refuseIf(pending.size() != history.declarations().size(), storeTexts(*store).audit_coverage);
        point.time = pending.front().stage.step_end_time;
        point.step = systems::operatorStageEffectiveTimeStep(pending.front().stage);
    }
    return evaluateTwoSidedGroups(system, audited, state, point, comm, evaluation_texts);
}

std::vector<PhaseIntegralAudit> auditTwoSidedPhaseIntegrals(const systems::FESystem& system,
                                                            std::span<const ConservativePhaseRequest> requests,
                                                            std::span<const Real> corrected_state,
                                                            std::uint64_t corrected_revision,
                                                            const systems::CollectiveCommunicator& comm,
                                                            const PhaseIntegralBatchTexts& texts)
{
    const ConstTwoSidedStageHistory history(system);
    const auto declarations = history.declarations();
    const auto pending = history.pending();
    std::vector<std::size_t> required_indices;
    std::vector<Real> tolerances;
    systems::runCollectivePreparation(comm, texts.preparation_phase, [&] {
        if (pending.size() != declarations.size() || corrected_revision == 0u) {
            throw std::runtime_error(std::string(texts.pending_incomplete));
        }
        // The step deltat_eff() takes at each audited declaration's pending level, the corrected endpoint's time
        // word.
        for (std::size_t index = 0; index < declarations.size(); ++index) {
            if ((declarations[index].switches & kAuditSwitch) == 0u) {
                continue;
            }
            const Real step = systems::operatorStageEffectiveTimeStep(pending[index].stage);
            if (!std::isfinite(step) || !(step > Real{0.0})) {
                throw std::runtime_error(std::string(texts.pending_incomplete));
            }
        }
        for (std::size_t index = 0; index < declarations.size(); ++index) {
            const auto& declaration = declarations[index];
            if ((declaration.switches & kAuditSwitch) == 0u) {
                continue;
            }
            const auto& level_set_name = system.fieldRecord(declaration.interface.level_set_field).name;
            std::size_t count = 0u;
            const auto* request =
                matchingConservativePhaseRequest(requests, declaration.interface, level_set_name, count);
            if (count != 1u || !sameTwoSidedStageDeclaration(pending[index].declaration, declaration)) {
                throw std::runtime_error(std::string(texts.no_unique_request));
            }
            const auto tolerance =
                request->configuration->transport.conservative_phase.phase_integral_relative_tolerance;
            if (!std::isfinite(tolerance) || !(tolerance > Real{0.0})) {
                throw std::runtime_error(std::string(texts.tolerance_invalid));
            }
            // The raw state: the group at the endpoint before maintenance.
            if (!pending[index].pre_maintenance_endpoint.has_value()) {
                throw std::runtime_error(std::string(texts.pending_incomplete));
            }
            required_indices.push_back(index);
            tolerances.push_back(tolerance);
        }
    });
    if (required_indices.empty()) {
        return {};
    }
    const auto& owner_texts = storeTexts(*system.findAttachment<TwoSidedStageStore>());
    const auto corrected = evaluateAuditedTwoSidedStages(system, corrected_state, comm);
    std::vector<PhaseIntegralAudit> audits;
    systems::runCollectivePreparation(comm, texts.evaluation_phase, [&] {
        audits.reserve(required_indices.size());
        for (std::size_t i = 0; i < required_indices.size(); ++i) {
            const auto& raw = pending[required_indices[i]];
            audits.push_back(auditPhaseIntegral(raw.declaration.interface.interface_marker,
                                                *raw.pre_maintenance_endpoint,
                                                twoSidedPhaseIntegralState(corrected[i], corrected_revision),
                                                tolerances[i], owner_texts.audit_texts));
        }
    });
    return audits;
}

RecordValues twoSidedStageRecordValues(const TwoSidedStageRecord& record, std::uint64_t accepted_step)
{
    RecordValues values;
    enterRecordRows(values, record);
    values.set("scheme", record.stage.scheme_name)
        .set("accepted_step", accepted_step)
        .set("attempt", record.stage.prospective_attempt)
        .set("state_time", record.stage.state_time)
        .set("interface_marker", record.declaration.interface.interface_marker);
    const auto& sides = evaluationDataOf(record.declaration).sides;
    if (const auto& audit = record.phase_integral_audit) {
        values.set("audit.corrected_snapshot_revision", audit->corrected_geometry_revision.snapshot_revision_key)
            .set("audit.raw_algebraic_revision", audit->raw_algebraic_revision)
            .set("audit.corrected_algebraic_revision", audit->corrected_algebraic_revision)
            .set("audit.relative_tolerance", audit->relative_tolerance);
        for (std::size_t side = 0; side < 2u; ++side) {
            values.set("audit." + sides[side] + ".delta_norm", audit->sides[side].delta_norm)
                .set("audit." + sides[side] + ".allowed_delta", audit->sides[side].allowed_delta);
        }
    } else {
        values.setAbsent("audit.corrected_snapshot_revision");
    }
    if (const auto& evidence = record.solve_evidence) {
        const auto& solve = evidence->solve;
        values.set("solve.nonlinear.converged", solve.nonlinear.converged)
            .set("solve.nonlinear.iterations", solve.nonlinear.iterations)
            .set("solve.nonlinear.initial_residual_norm", solve.nonlinear.initial_residual_norm)
            .set("solve.nonlinear.final_residual_norm", solve.nonlinear.final_residual_norm)
            .set("solve.nonlinear.reason", solve.nonlinear.reason)
            .set("solve.linear.converged", solve.linear.converged)
            .set("solve.linear.iterations", solve.linear.iterations)
            .set("solve.linear.relative_residual", solve.linear.relative_residual)
            .set("solve.linear.reason", solve.linear.reason)
            .set("solve.linear.outer_iterations", solve.linear.blockschur_outer_iterations);
        const auto& slots = record.declaration.fields;
        for (std::size_t side = 0; side < 2u; ++side) {
            std::size_t next = 0u;
            for (const auto& slot : slots) {
                if (slotSide(slot) != kSides[side]) {
                    continue;
                }
                const auto& aggregation = evidence->sides[side].aggregation;
                if (next < aggregation.size()) {
                    values.set(slot.name + ".aggregate_dofs", aggregation[next].summary.canonical_owned_aggregate_dofs);
                }
                ++next;
            }
        }
    } else {
        values.setAbsent("solve.nonlinear.converged");
    }
    return values;
}

TwoSidedStageParticipant::TwoSidedStageParticipant(const timestepping::CandidateStageContext& context,
                                                   const TwoSidedStageParticipantTexts& texts)
    : context_(context), texts_(texts)
{
    const auto declarations = ConstTwoSidedStageHistory(*context_.system).declarations();
    const std::array<std::uint64_t, 1> count{static_cast<std::uint64_t>(declarations.size())};
    systems::requireWordConsensus(count, context_.run.comm, texts_.coverage_differs);
    const std::array<std::uint64_t, 1> supported{
        context_.run.transient_scheme.stage_capabilities.observation_available ? 1u : 0u};
    systems::requireWordConsensus(supported, context_.run.comm, texts_.support_differs);
    if (count[0] != 0u && supported[0] == 0u) {
        throw std::runtime_error(std::string(texts_.unsupported));
    }
    armed_ = count[0] != 0u;
    audits_ = std::any_of(declarations.begin(), declarations.end(), [](const TwoSidedStageDeclaration& declaration) {
        return (declaration.switches & kAuditSwitch) != 0u;
    });
    state_size_ = context_.system->dofHandler().getNumDofs();
}

timestepping::StepHook TwoSidedStageParticipant::hooks() const noexcept
{
    return armed_ ? timestepping::StepHook::CandidateStage : timestepping::StepHook::None;
}

void TwoSidedStageParticipant::onCandidateStage(const timestepping::CandidateStageObservation& observation)
{
    const auto& comm = context_.run.comm;
    timestepping::requireCandidateStageReady(observation, state_size_, context_.run, texts_.readiness);
    const auto state_revision = context_.state_fingerprint(*observation.state_vector);
    const auto rate_revision = context_.state_fingerprint(*observation.rate_vector);
    std::vector<Real> state;
    std::optional<systems::OperatorStageMeasurementMetadata> level;
    systems::runCollectivePreparation(comm, texts_.preparation_phase, [&] {
        systems::SystemStateView view;
        view.u_vector = observation.state_vector;
        state = systems::captureFeOrderedVectorCollectively(view, comm);
        level.emplace(timestepping::certifiedStageLevel(observation, state_revision, rate_revision));
    });
    auto history = twoSidedStageHistory(*context_.system);
    const auto declarations = history.declarations();
    const auto& owner_texts = history.texts();
    const auto evaluation_texts = owner_texts.has_value() ? owner_texts->evaluation : TwoSidedStageEvaluationTexts{};
    const auto records = evaluateTwoSidedStages(*context_.system, declarations, state, *level, comm, evaluation_texts);
    history.stage(std::move(*level), records);
    std::vector<constraints::SmallCutAggregationRefreshReport> captured;
    systems::runCollectivePreparation(comm, texts_.capture_phase, [&] {
        if (reports_captured_) {
            throw std::logic_error(std::string(texts_.capture_not_one_shot));
        }
        const auto reports = context_.system->completedSmallCutAggregationRefreshReports();
        for (const auto& report : reports) {
            const bool declared = std::any_of(declarations.begin(), declarations.end(), [&](const auto& declaration) {
                return report.interface_marker == declaration.interface.interface_marker &&
                       std::any_of(declaration.fields.begin(), declaration.fields.end(),
                                   [&](const FieldSlot& slot) { return slot.requirement.field == report.field; });
            });
            if (!declared) {
                continue;
            }
            auto retained = report;
            constraints::stripRankLocalLineage(retained);
            captured.push_back(std::move(retained));
        }
    });
    pending_reports_ = std::move(captured);
    reports_captured_ = true;
}

void TwoSidedStageParticipant::bindCandidateEvidence(const timestepping::NewtonReport& report)
{
    if (!armed_) {
        return;
    }
    if (!reports_captured_) {
        throw std::logic_error(std::string(texts_.evidence_missing));
    }
    twoSidedStageHistory(*context_.system).bindSolveEvidence(timestepping::acceptedSolveTelemetry(report),
                                                             pending_reports_);
    pending_reports_.clear();
    reports_captured_ = false;
}

void TwoSidedStageParticipant::resetAggregationEvidence() noexcept
{
    pending_reports_.clear();
    reports_captured_ = false;
}

void TwoSidedStageParticipant::discardCandidate() noexcept
{
    twoSidedStageHistory(*context_.system).discardPending();
}

void TwoSidedStageParticipant::commitAccepted(const timestepping::TimeHistory& history)
{
    if (armed_) {
        twoSidedStageHistory(*context_.system)
            .commitAccepted(static_cast<std::uint64_t>(history.stepIndex()), static_cast<Real>(history.time()),
                            static_cast<Real>(history.dt()));
    }
}

bool TwoSidedStageParticipant::armed() const noexcept
{
    return armed_;
}

bool TwoSidedStageParticipant::auditsPhaseIntegrals() const noexcept
{
    return audits_;
}

GlobalIndex TwoSidedStageParticipant::stateSize() const noexcept
{
    return state_size_;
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

std::span<const FunctionalGroupRecord> ConstFunctionalGroupHistory::pendingStages() const noexcept
{
    return store_ == nullptr ? std::span<const FunctionalGroupRecord>{}
                             : std::span<const FunctionalGroupRecord>(store_->groups.pending);
}

const FunctionalGroupEvaluation* ConstFunctionalGroupHistory::evaluation() const noexcept
{
    return store_ == nullptr || !store_->texts.has_value() ? nullptr : &store_->texts->evaluation;
}

FunctionalGroupHistory functionalGroupHistory(systems::FESystem& system)
{
    return FunctionalGroupHistory(system);
}

ConstFunctionalGroupHistory functionalGroupHistory(const systems::FESystem& system) noexcept
{
    return ConstFunctionalGroupHistory(system);
}

// ---------------------------------------------------------------------------
// The evaluation and recording of a group's records
// ---------------------------------------------------------------------------

namespace {

using systems::collectiveMaxDouble;
using systems::collectiveMinDouble;
using systems::collectiveMinMaxUint64;
using systems::collectiveSumSize;

/// The owner's data of the functional groups of @p system: set by the first declaration.  A system that evaluates
/// a group has one; its absence is a defect of the caller (std::logic_error).
const FunctionalGroupTexts& ownerData(const systems::FESystem& system)
{
    const auto* store = system.findAttachment<FunctionalGroupStore>();
    if (store == nullptr || !store->texts.has_value()) {
        throw std::logic_error("The functional groups of a system without declarations have no owner's data.");
    }
    return *store->texts;
}

/// Whether the switch named @p name (RecordCatalogue::switch_names) is set in @p declaration.  A name its catalogue
/// does not declare is a defect of the owner's data.
bool switchSet(const FunctionalGroupDeclaration& declaration, std::string_view name)
{
    const auto& names = catalogueOf(declaration).switch_names;
    const auto found = std::find(names.begin(), names.end(), name);
    if (found == names.end()) {
        throw std::logic_error("The evaluation data of a functional group names the switch '" + std::string(name) +
                               "', which its catalogue does not declare.");
    }
    return ((declaration.switches >> static_cast<std::size_t>(found - names.begin())) & 1u) != 0u;
}

/// @p pattern with each "{}" in turn taking the next of @p values.
std::string filled(std::string_view pattern, std::initializer_list<std::string_view> values)
{
    std::string text(pattern);
    for (const auto value : values) {
        text = RecordValues::instanceText(text, value);
    }
    return text;
}

std::string markerText(int marker)
{
    return std::to_string(marker);
}

/// Whether @p text is not empty and holds letters, digits and '_' only.
bool wordText(std::string_view text) noexcept
{
    return !text.empty() && std::all_of(text.begin(), text.end(), [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
    });
}

/// The position in one row form of @p catalogue of the channel named @p name (as the catalogue spells it, "{}"
/// included for an instance channel).  A name the catalogue does not declare is a defect of the owner's data.
std::size_t rowPosition(const RecordCatalogue& catalogue, std::string_view name, bool instance_row)
{
    const auto channels = systems::catalogueRowChannels(catalogue, instance_row);
    for (std::size_t i = 0; i < channels.size(); ++i) {
        if (catalogue.channels[channels[i]].name == name) {
            return i;
        }
    }
    throw std::logic_error("The evaluation data of a functional group names the channel '" + std::string(name) +
                           "', which its catalogue does not declare in that row.");
}

bool present(const RecordValue& value) noexcept
{
    return !std::holds_alternative<std::monostate>(value);
}

/// Whether @p record holds a value of its table channel @p name.
bool holdsChannel(const FunctionalGroupRecord& record, std::string_view name)
{
    const auto position = rowPosition(catalogueOf(record.declaration), name, false);
    return position < record.values.size() && present(record.values[position]);
}

/// Whether the boundary rows of @p record hold a value of the instance channel @p name (its first row decides: a
/// group's channels are present on every row or on none).
bool boundaryRowsHold(const FunctionalGroupRecord& record, std::string_view name)
{
    if (record.boundaries.empty()) {
        return false;
    }
    const auto position = rowPosition(catalogueOf(record.declaration), name, true);
    const auto& row = record.boundaries.front().values;
    return position < row.size() && present(row[position]);
}

void setChannel(FunctionalGroupRecord& record, std::string_view name, RecordValue value)
{
    const auto position = rowPosition(catalogueOf(record.declaration), name, false);
    record.values.at(position) = std::move(value);
}

/// +0.0 for a channel the catalogue declares Always (a real, or a real array of its components), the absent value
/// otherwise.
RecordValue layoutValue(const systems::ChannelDeclaration& channel)
{
    if (channel.presence != systems::ChannelPresence::Always) {
        return RecordValue{};
    }
    if (channel.components == 1u) {
        return RecordValue(std::in_place_type<Real>, Real{0.0});
    }
    return RecordValue(std::in_place_type<std::vector<Real>>, channel.components, Real{0.0});
}

std::vector<RecordValue> layoutRow(const RecordCatalogue& catalogue, bool instance_row)
{
    std::vector<RecordValue> row;
    for (const auto position : systems::catalogueRowChannels(catalogue, instance_row)) {
        row.push_back(layoutValue(catalogue.channels[position]));
    }
    return row;
}

std::vector<FunctionalGroupRecord> layoutsOf(const systems::FESystem& system, const FunctionalGroupEvaluationTexts& texts)
{
    const auto declarations = functionalGroupHistory(system).declarations();
    const auto comm = systems::activeCollectiveCommunicator(system);
    const auto count = static_cast<Real>(declarations.size());
    systems::requireCoefficientWordConsensus(std::span<const Real>(&count, 1u), comm, texts.declarations_differ);
    if (declarations.empty()) {
        return {};
    }
    const auto* context = system.cutIntegrationContext();
    if (collectiveMinDouble(context != nullptr ? 1.0 : 0.0, comm) != 1.0) {
        throw std::runtime_error(texts.context_missing);
    }
    std::vector<FunctionalGroupRecord> records;
    records.reserve(declarations.size());
    for (const auto& declaration : declarations) {
        const auto& catalogue = catalogueOf(declaration);
        const int marker = declaration.interface.interface_marker;
        const auto key = functionalGroupContentKey(declaration);
        systems::requireWordConsensus(std::span<const std::uint64_t>(&key, 1u), comm,
                                      texts.declaration_content_differs);
        systems::requireWordConsensus(functionalGroupDeclarationWords(declaration), comm,
                                      texts.declaration_words_differ);
        // The agreed snapshot of the interface: presence, revision, storage and the currency of every snapshot.
        const auto& snapshot = agreedInterfaceSnapshot(*context, system.meshAccess(), marker, comm, texts.snapshot);
        const bool pruned = collectiveMaxDouble(snapshot.ledger().pruned_rule_count != 0u ? 1.0 : 0.0, comm) == 1.0;
        if (!snapshot.revision().complete()) {
            throw std::invalid_argument(texts.snapshot_incomplete);
        }
        std::vector<int> declared;
        declared.reserve(declaration.boundaries.size());
        for (const auto& boundary : declaration.boundaries) {
            declared.push_back(boundary.marker);
        }
        const auto markers = interfaces::activeSideBoundaryMarkers(snapshot, declaration.active_side, declared,
                                                                   texts.boundary_markers);
        const auto boundary_count = static_cast<Real>(markers.size());
        systems::requireCoefficientWordConsensus(std::span<const Real>(&boundary_count, 1u), comm,
                                                 filled(texts.boundary_count_differs, {markerText(marker)}));
        for (const int boundary_marker : markers) {
            const auto value = static_cast<Real>(boundary_marker);
            systems::requireCoefficientWordConsensus(std::span<const Real>(&value, 1u), comm,
                                                     filled(texts.boundary_order_differs, {markerText(marker)}));
            const GroupBoundaryDeclaration* boundary = declaredBoundary(declaration, boundary_marker);
            const Real declared_here = boundary != nullptr ? Real{1.0} : Real{0.0};
            systems::requireCoefficientWordConsensus(std::span<const Real>(&declared_here, 1u), comm,
                                                     filled(texts.boundary_declared_differs, {markerText(marker)}));
            if (boundary != nullptr) {
                CanonicalWords coefficients;
                appendCoefficientWords(coefficients, boundary->coefficients);
                systems::requireWordConsensus(coefficients, comm,
                                              filled(texts.boundary_coefficients_differ, {markerText(marker)}));
            }
        }
        FunctionalGroupRecord record;
        record.declaration = declaration;
        record.geometry_revision = snapshot.revision();
        record.geometry_pruning_occurred = pruned;
        record.values = layoutRow(catalogue, false);
        for (const int boundary_marker : markers) {
            record.boundaries.push_back(
                GroupBoundaryRow{.marker = boundary_marker, .values = layoutRow(catalogue, true)});
        }
        records.push_back(std::move(record));
    }
    return records;
}

/// The one attach of an optional channel group (RecordChannelGroup) to the @p records of @p declarations
/// (collective).
void attachChannelGroup(const systems::FESystem& system, const RecordChannelGroup& group,
                        std::span<const Real> state, std::span<FunctionalGroupRecord> records,
                        std::span<const FunctionalGroupDeclaration> declarations)
{
    const auto holds = [&](const FunctionalGroupDeclaration& declaration) {
        return switchSet(declaration, group.switch_name);
    };
    if (std::none_of(declarations.begin(), declarations.end(), holds)) {
        return;
    }
    const auto comm = systems::activeCollectiveCommunicator(system);
    const double local_coverage = records.size() == declarations.size() && !state.empty() ? 1.0 : 0.0;
    const auto size = static_cast<double>(state.size());
    if (collectiveMinDouble(local_coverage, comm) != 1.0 ||
        collectiveMinDouble(size, comm) != collectiveMaxDouble(size, comm)) {
        throw std::runtime_error(group.texts.state_incomplete);
    }
    const auto* context = system.cutIntegrationContext();
    if (collectiveMinDouble(context != nullptr ? 1.0 : 0.0, comm) != 1.0) {
        throw std::runtime_error(group.texts.context_missing);
    }
    for (std::size_t i = 0; i < declarations.size(); ++i) {
        const auto& declaration = declarations[i];
        if (!holds(declaration)) {
            continue;
        }
        auto& record = records[i];
        const auto marker = markerText(declaration.interface.interface_marker);
        const auto found = context->levelSetGeometrySnapshotForRevision(record.geometry_revision.snapshot_revision_key);
        if (collectiveMinDouble(found != nullptr ? 1.0 : 0.0, comm) != 1.0) {
            throw std::runtime_error(filled(group.texts.snapshot_storage, {marker}));
        }
        std::optional<std::size_t> local_count;
        std::exception_ptr local_failure;
        try {
            switch (group.point_rule) {
                case GroupPointRule::None:
                    local_count = 0u;
                    break;
                case GroupPointRule::ActiveVolume:
                    local_count = interfaces::ownedSnapshotRulePointCount(
                        *found, interfaces::activeVolumeRole(declaration.active_side), &system.meshAccess());
                    break;
                case GroupPointRule::Interface:
                    local_count = interfaces::ownedSnapshotRulePointCount(
                        *found, interfaces::LevelSetGeometryRuleRole::Interface);
                    break;
            }
        } catch (...) {
            local_failure = std::current_exception();
        }
        if (collectiveMinDouble(local_count.has_value() ? 1.0 : 0.0, comm) != 1.0) {
            if (local_failure) {
                std::rethrow_exception(local_failure);
            }
            throw std::runtime_error(filled(group.texts.evaluation_failed, {marker}));
        }
        for (const auto& channel : group.channels) {
            setChannel(record, channel, RecordValue(std::in_place_type<Real>, Real{0.0}));
        }
        const auto& catalogue = catalogueOf(record.declaration);
        for (auto& row : record.boundaries) {
            for (const auto& channel : group.boundary_channels) {
                row.values.at(rowPosition(catalogue, channel, true)) = RecordValue(std::in_place_type<Real>, Real{0.0});
            }
        }
        if (group.point_rule != GroupPointRule::None) {
            setChannel(record, group.point_count,
                       RecordValue(std::in_place_type<std::uint64_t>,
                                   static_cast<std::uint64_t>(collectiveSumSize(*local_count, comm))));
        }
    }
}

/// The attach of the endpoint-difference group (EndpointDifferenceGroup) with the previous state @p previous
/// (collective).
void attachEndpointDifference(const systems::FESystem& system, const FunctionalGroupEvaluation& evaluation,
                              std::span<const Real> previous, std::span<const Real> state,
                              std::span<FunctionalGroupRecord> records,
                              std::span<const FunctionalGroupDeclaration> declarations)
{
    const auto& group = evaluation.endpoint_difference;
    const auto& texts = group.texts;
    const auto comm = systems::activeCollectiveCommunicator(system);
    const Real previous_present = previous.empty() ? Real{0.0} : Real{1.0};
    systems::requireCoefficientWordConsensus(std::span<const Real>(&previous_present, 1u), comm,
                                             texts.previous_presence_differs);
    if (previous.empty()) {
        return;
    }
    const double local_coverage =
        records.size() == declarations.size() && !state.empty() && previous.size() == state.size() ? 1.0 : 0.0;
    const auto size = static_cast<double>(state.size());
    if (collectiveMinDouble(local_coverage, comm) != 1.0 ||
        collectiveMinDouble(size, comm) != collectiveMaxDouble(size, comm)) {
        throw std::runtime_error(texts.state_incomplete);
    }
    const auto* context = system.cutIntegrationContext();
    if (collectiveMinDouble(context != nullptr ? 1.0 : 0.0, comm) != 1.0) {
        throw std::runtime_error(texts.context_missing);
    }
    const auto& owner_group = evaluation.channel_groups.at(group.group);
    std::map<FieldId, std::pair<std::uint64_t, std::uint64_t>> revisions;
    for (std::size_t i = 0; i < declarations.size(); ++i) {
        const auto& declaration = declarations[i];
        if (!switchSet(declaration, owner_group.switch_name)) {
            continue;
        }
        auto& record = records[i];
        const auto marker = markerText(declaration.interface.interface_marker);
        const FieldSlot* slot = namedSlot(declaration, group.field_slot);
        const FieldId field = slot != nullptr ? slot->requirement.field : INVALID_FIELD_ID;
        const auto [entry, inserted] = revisions.try_emplace(field, std::uint64_t{0u}, std::uint64_t{0u});
        if (inserted) {
            entry->second.first =
                systems::collectiveFieldRevision(system, field, previous, comm, texts.previous_revision);
            entry->second.second = systems::collectiveFieldRevision(system, field, state, comm, texts.endpoint_revision);
        }
        const auto found = context->levelSetGeometrySnapshotForRevision(record.geometry_revision.snapshot_revision_key);
        if (collectiveMinDouble(found != nullptr ? 1.0 : 0.0, comm) != 1.0) {
            throw std::runtime_error(filled(texts.snapshot_storage, {marker}));
        }
        std::optional<std::size_t> local_count;
        std::exception_ptr local_failure;
        try {
            local_count = interfaces::ownedSnapshotRulePointCount(
                *found, interfaces::activeVolumeRole(declaration.active_side), &system.meshAccess());
        } catch (...) {
            local_failure = std::current_exception();
        }
        if (collectiveMinDouble(local_count.has_value() ? 1.0 : 0.0, comm) != 1.0) {
            if (local_failure) {
                std::rethrow_exception(local_failure);
            }
            throw std::runtime_error(filled(texts.evaluation_failed, {marker}));
        }
        const auto point_count = static_cast<std::uint64_t>(collectiveSumSize(*local_count, comm));
        const auto group_count_position = rowPosition(catalogueOf(record.declaration), owner_group.point_count, false);
        const auto* group_count = std::get_if<std::uint64_t>(&record.values.at(group_count_position));
        if (group_count == nullptr || point_count != *group_count) {
            throw std::runtime_error(filled(texts.point_count_differs, {marker}));
        }
        for (const auto& channel : group.channels) {
            setChannel(record, channel, RecordValue(std::in_place_type<Real>, Real{0.0}));
        }
        setChannel(record, group.previous_revision, RecordValue(std::in_place_type<std::uint64_t>, entry->second.first));
        setChannel(record, group.endpoint_revision,
                   RecordValue(std::in_place_type<std::uint64_t>, entry->second.second));
        setChannel(record, group.point_count, RecordValue(std::in_place_type<std::uint64_t>, point_count));
    }
}

/// The absolute mass of the declared functional @p name under @p prefix that is not per-boundary: its quantity is the
/// name after @p prefix when that is a word, else the whole name.
DeclaredFunctionalMass groupMass(std::string_view prefix, const std::string& name, Real mass)
{
    const bool word = name.compare(0, prefix.size(), prefix) == 0 && wordText(std::string_view(name).substr(prefix.size()));
    return DeclaredFunctionalMass{.name = name, .quantity = word ? name.substr(prefix.size()) : name, .absolute_mass = mass};
}

/// The text of a pairing term of an attempt's law at which a record holds no value.
constexpr const char* kNoTermValue = "lawSampleSum: no value for a pairing term of the attempt's law";

/// Where a record's step means read the value at each pairing term of the attempt's law: @p level, the level the
/// record's own values were evaluated at (null for a record whose caller admits only laws sampled at the record's
/// own state alone), and the blocks at the law's other samples (FunctionalGroupRecord::law_samples), rows of the
/// record's catalogue.
struct LawSamplePoints {
    const systems::OperatorStageMeasurementMetadata* level{nullptr};
    std::span<const AcceptedInterfaceStage> blocks{};
};

/// Whether pairing term @p t of the law reads the record's own value: its point is the attempt's end state
/// (timestepping::timeLevelStateIsAttemptEnd) of the record's level, or of the level of the term's sample when the
/// level lists evaluation samples (in the law's term order).
bool termReadsOwnValue(const LawSamplePoints& points, std::size_t t)
{
    if (points.level == nullptr) {
        return true;
    }
    const auto& level = *points.level;
    if (level.evaluation_samples.empty()) {
        return timestepping::timeLevelStateIsAttemptEnd(level);
    }
    return t < level.evaluation_samples.size() &&
           timestepping::timeLevelStateIsAttemptEnd(systems::operatorStageSampleLevel(level, t));
}

/// The block of @p blocks whose level's stage fraction is @p fraction bit for bit; null when none is.
const AcceptedInterfaceStage* blockAtFraction(std::span<const AcceptedInterfaceStage> blocks, Real fraction)
{
    const auto at = std::find_if(blocks.begin(), blocks.end(), [&](const AcceptedInterfaceStage& block) {
        return std::bit_cast<std::uint64_t>(block.stage_level.stage_fraction) ==
               std::bit_cast<std::uint64_t>(fraction);
    });
    return at == blocks.end() ? nullptr : &*at;
}

/// The value of @p channel of @p catalogue in @p block: its table row, or for an instance channel the row of the
/// boundary @p marker; empty when the block holds none.
std::optional<Real> blockValue(const RecordCatalogue& catalogue, const AcceptedInterfaceStage& block,
                               const systems::ChannelDeclaration& channel, std::optional<int> marker)
{
    if (!marker.has_value()) {
        RecordValues table;
        systems::setRowValues(table, catalogue, block.values);
        return table.real(channel.name);
    }
    const auto row = std::find_if(block.boundaries.begin(), block.boundaries.end(),
                                  [&](const GroupBoundaryRow& candidate) { return candidate.marker == *marker; });
    if (row == block.boundaries.end()) {
        return std::nullopt;
    }
    RecordValues boundary;
    systems::setRowValues(boundary, catalogue, row->values, {}, "");
    return boundary.real(RecordValues::instanceText(channel.name, std::string_view{}));
}

/// The position of pairing term @p term in @p law.
std::size_t termIndex(const timestepping::DiscreteEnergyLaw& law, const timestepping::EnergyPairingTerm& term)
{
    return static_cast<std::size_t>(&term - law.pairing.data());
}

/// The step mean, under @p law, of each channel of one row of @p catalogue declared a step mean (the table row, or
/// the instance row @p instance of the boundary @p marker): at each pairing term, the value the row holds in
/// @p values where the term reads the record's own value (termReadsOwnValue), else the value of the block of
/// @p points at the term's stage fraction (kNoTermValue when there is none).  An absent own value stays absent.
void enterStepMeans(RecordValues& values, const RecordCatalogue& catalogue, std::optional<std::string_view> instance,
                    std::optional<int> marker, const timestepping::DiscreteEnergyLaw& law, double step_start_time,
                    const LawSamplePoints& points)
{
    for (const std::size_t j : systems::catalogueRowChannels(catalogue, instance.has_value())) {
        const auto& channel = catalogue.channels[j];
        if (!channel.step_mean) {
            continue;
        }
        const std::string name = systems::catalogueEntryName(channel.name, {}, instance);
        const std::optional<Real> value = values.real(name);
        if (!value) {
            continue;
        }
        values.set(name, analysis::lawSampleSum(law, step_start_time, analysis::LawSampleWeighting::StepMean,
                                                [&](const timestepping::EnergyPairingTerm& term, double) {
                                                    if (termReadsOwnValue(points, termIndex(law, term))) {
                                                        return *value;
                                                    }
                                                    const auto* block = blockAtFraction(points.blocks,
                                                                                        term.time_fraction);
                                                    const auto sampled =
                                                        block != nullptr ? blockValue(catalogue, *block, channel,
                                                                                      marker)
                                                                         : std::nullopt;
                                                    if (!sampled) {
                                                        throw std::logic_error(kNoTermValue);
                                                    }
                                                    return *sampled;
                                                }));
    }
}

/// Whether @p identity reads a channel of @p catalogue declared a step mean.
bool readsStepMean(const RecordCatalogue& catalogue, const systems::ChannelIdentity& identity)
{
    const auto step_mean = [&](const std::string& name) {
        return std::any_of(catalogue.channels.begin(), catalogue.channels.end(),
                           [&](const systems::ChannelDeclaration& channel) {
                               return channel.step_mean && channel.name == name;
                           });
    };
    for (const auto& term : identity.terms) {
        for (const auto* factors : {&term.factors, &term.divisors}) {
            if (std::any_of(factors->begin(), factors->end(),
                            [&](const systems::ChannelFactor& factor) { return step_mean(factor.name); })) {
                return true;
            }
        }
    }
    return std::any_of(identity.operands.begin(), identity.operands.end(), step_mean);
}

/// The step means of the stage rates of @p record across its stage blocks: each block keeps its own sample, and the
/// record's own stage block (ownStage) takes the mean of each step-mean channel over the law's pairing terms, each
/// term reading the block at its stage fraction (kNoTermValue when there is none); the totals of the declaration's
/// stage data (when it has any) that read a step mean and are none are derived again from the means.  A value the
/// own block lacks stays absent.
void enterStageStepMeans(FunctionalGroupRecord& record, const timestepping::DiscreteEnergyLaw& law,
                         double step_start_time)
{
    if (!record.declaration.stage_catalogue || record.stages.empty()) {
        return;
    }
    const auto& stage_catalogue = *record.declaration.stage_catalogue;
    const std::span<const AcceptedInterfaceStage> blocks(record.stages);
    const auto mean = [&](RecordValues& row_values, const std::string& name,
                          const systems::ChannelDeclaration& channel, std::optional<int> marker) {
        if (!row_values.real(name)) {
            return false;
        }
        row_values.set(name, analysis::lawSampleSum(law, step_start_time, analysis::LawSampleWeighting::StepMean,
                                                    [&](const timestepping::EnergyPairingTerm& term, double) {
                                                        const auto* block = blockAtFraction(blocks,
                                                                                            term.time_fraction);
                                                        const auto sampled =
                                                            block != nullptr
                                                                ? blockValue(stage_catalogue, *block, channel, marker)
                                                                : std::nullopt;
                                                        if (!sampled) {
                                                            throw std::logic_error(kNoTermValue);
                                                        }
                                                        return *sampled;
                                                    }));
        return true;
    };
    auto& own = record.stages.back();
    RecordValues table;
    systems::setRowValues(table, stage_catalogue, own.values);
    bool entered = false;
    for (const std::size_t j : systems::catalogueRowChannels(stage_catalogue, false)) {
        const auto& channel = stage_catalogue.channels[j];
        if (channel.step_mean) {
            entered = mean(table, channel.name, channel, std::nullopt) || entered;
        }
    }
    if (entered && record.declaration.stage_evaluation) {
        // The totals of the stage data that read a mean, derived again from the means.
        std::vector<systems::ChannelDeclaration> totals;
        for (const auto& total : record.declaration.stage_evaluation->totals) {
            const auto declared = std::find_if(stage_catalogue.channels.begin(), stage_catalogue.channels.end(),
                                               [&](const systems::ChannelDeclaration& channel) {
                                                   return channel.name == total.name;
                                               });
            const bool is_mean = declared != stage_catalogue.channels.end() && declared->step_mean;
            if (!is_mean && readsStepMean(stage_catalogue, total.identity)) {
                totals.push_back(total);
                totals.back().identity.replaces = true;
            }
        }
        systems::deriveChannels(totals, table, {});
    }
    own.values = systems::rowFromValues<RecordValue>(stage_catalogue, table);
    for (auto& row : own.boundaries) {
        RecordValues boundary;
        systems::setRowValues(boundary, stage_catalogue, row.values, {}, "");
        for (const std::size_t j : systems::catalogueRowChannels(stage_catalogue, true)) {
            const auto& channel = stage_catalogue.channels[j];
            if (channel.step_mean) {
                (void)mean(boundary, RecordValues::instanceText(channel.name, std::string_view{}), channel,
                           row.marker);
            }
        }
        row.values = systems::rowFromValues<RecordValue>(stage_catalogue, boundary, {}, "");
    }
}

/// Whether the declared quantity @p quantity of @p evaluation writes a channel of @p catalogue declared a step mean:
/// a table channel of the group's quantities, or for a per-boundary quantity an instance channel of its passes.
bool quantityWritesStepMean(const FunctionalGroupEvaluation& evaluation, const RecordCatalogue& catalogue,
                            std::string_view quantity, bool per_boundary)
{
    const auto step_mean = [&](const std::string& name) {
        return std::any_of(catalogue.channels.begin(), catalogue.channels.end(),
                           [&](const systems::ChannelDeclaration& channel) {
                               return channel.step_mean && channel.name == name;
                           });
    };
    const auto writes = [&](const DeclaredQuantityChannels& entry) {
        return entry.quantity == quantity && std::any_of(entry.channels.begin(), entry.channels.end(), step_mean);
    };
    if (!per_boundary) {
        return std::any_of(evaluation.quantities.begin(), evaluation.quantities.end(), writes);
    }
    return std::any_of(evaluation.boundary_passes.begin(), evaluation.boundary_passes.end(),
                       [&](const auto& pass) { return std::any_of(pass.begin(), pass.end(), writes); });
}

/// The absolute mass of the step mean of the declared functional of @p own under @p law: sum_t |c_t| m_t over the
/// pairing terms (lawSampleSum's magnitude), with m_t @p own's mass where the term reads the record's own value
/// (termReadsOwnValue) and the mass of the same functional (name and boundary) in the block of @p points at the
/// term's stage fraction otherwise (kNoTermValue when there is none).
Real stepMeanMass(const timestepping::DiscreteEnergyLaw& law, double step_start_time, const LawSamplePoints& points,
                  const DeclaredFunctionalMass& own)
{
    Real magnitude = 0.0;
    (void)analysis::lawSampleSum(
        law, step_start_time, analysis::LawSampleWeighting::StepMean,
        [&](const timestepping::EnergyPairingTerm& term, double) {
            if (termReadsOwnValue(points, termIndex(law, term))) {
                return own.absolute_mass;
            }
            const auto* block = blockAtFraction(points.blocks, term.time_fraction);
            if (block != nullptr) {
                for (const auto& mass : block->declared_functional_masses) {
                    if (mass.name == own.name && mass.boundary == own.boundary) {
                        return mass.absolute_mass;
                    }
                }
            }
            throw std::logic_error(kNoTermValue);
        },
        &magnitude);
    return magnitude;
}

/// The absolute masses of the declared functionals a record evaluated.
using DeclaredMasses = std::vector<DeclaredFunctionalMass>;

/// The terms of an attempt's energy law on the declared quadratic quantity, on the installed geometry
/// (EndpointDifferenceGroup): the quantity on the state one lag back and on the newest state, and the law's terms
/// with the mass stated by q = 2K.
struct LawQuadraticTerms {
    systems::FunctionalFormValue before{};
    systems::FunctionalFormValue after{};
    analysis::EnergyIdentityStep identity{};
    /// sum over the law's remainder terms of |weight| times the absolute mass of q at the term's combination.
    Real remainder_mass{0.0};
};

/// The terms of @p law at the newest step of @p levels on the declared quadratic quantity @p form, each
/// evaluation at (@p time, @p dt) (the state one lag back at @p before_time) on the system's cut context, the quantity
/// on the newest state only when @p newest_too (collective).
LawQuadraticTerms lawQuadraticTerms(const systems::FESystem& system, const forms::FormExpr& form,
                                    const timestepping::DiscreteEnergyLaw& law,
                                    const analysis::EnergyStateSequence& levels, Real time, Real before_time, Real dt,
                                    const systems::CollectiveCommunicator& comm, bool newest_too)
{
    const auto value_at = [&](std::span<const Real> state, Real at) {
        return systems::evaluateFunctionalFormsOnState(system, std::vector<forms::FormExpr>{form}, state, at, dt, comm)
            .front();
    };
    if (levels.states.size() < 2u) {
        throw std::logic_error(
            "The terms of an energy law on a declared quadratic quantity need at least two recorded states.");
    }
    const int step = static_cast<int>(levels.states.size()) - 2;
    const auto& newest = levels.states.back();
    const auto& previous = levels.states[levels.states.size() - 2u];
    LawQuadraticTerms terms;
    terms.before = value_at(previous, before_time);
    if (newest_too) {
        terms.after = value_at(newest, time);
    }
    const analysis::SymmetricQuadraticForm q = [&](std::span<const Real> x) {
        return Real{2.0} * value_at(x, time).value;
    };
    terms.identity = analysis::evaluateEnergyIdentity(law, levels, step, q);
    for (const auto& term : law.remainder) {
        const auto combination = analysis::combineLevels(term.combination, levels, step);
        terms.remainder_mass += std::abs(term.weight) * Real{2.0} * value_at(combination, time).absolute_mass;
    }
    return terms;
}

/// Enters the law's terms @p terms of the group @p group in @p table: the quantity on the previous state and, when
/// @p after_too, on the newest state, the law's energy after and before, remainder and pairing halves.
void enterLawQuadraticTerms(RecordValues& table, const EndpointDifferenceGroup& group, const LawQuadraticTerms& terms,
                            bool after_too)
{
    table.set(group.previous_value, terms.before.value);
    if (after_too) {
        table.set(group.after_value, terms.after.value);
    }
    table.set(group.energy_after, terms.identity.energy_after)
        .set(group.energy_before, terms.identity.energy_before)
        .set(group.remainder, terms.identity.algorithmic_remainder)
        .set(group.pairing_sum_square, terms.identity.pairing_sum_square)
        .set(group.pairing_difference_square, terms.identity.pairing_difference_square);
}

/// The text of a record whose law's own stage, off the attempt's end state, has no law-sample block with the
/// law's terms on the declared quadratic quantity.
constexpr const char* kNoQuadraticTermsBlock =
    "The terms of an attempt's energy law on the declared quadratic quantity have no law-sample block at the "
    "law's own stage.";

/// The record's declared quantities: each declared functional "<prefix><quantity>" evaluated on the record's snapshot
/// at (@p time, @p dt) on @p state into its channels, the endpoint-difference group's quantity on @p previous and on
/// the difference of the states, the step means under @p law when given (the record's own values at the points of
/// @p level that are its own state, its law-sample blocks elsewhere) with the absolute masses of the means, and the
/// derive rows (collective).  Returns each record's absolute masses.  With @p step_mean_quantities_only, only the
/// quantities that write a channel declared a step mean (quantityWritesStepMean) are evaluated and written, and the
/// record's own checks of required quantities and its derive rows are left to the record at its own state: the
/// values of a law sample.
std::vector<DeclaredMasses> evaluateDeclaredQuantities(const systems::FESystem& system,
                                                       const FunctionalGroupEvaluation& evaluation,
                                                       std::span<const Real> state, std::span<const Real> previous,
                                                       std::span<FunctionalGroupRecord> records, Real time, Real dt,
                                                       const timestepping::DiscreteEnergyLaw* law,
                                                       double step_start_time,
                                                       const systems::OperatorStageMeasurementMetadata* level,
                                                       const analysis::EnergyStateSequence* law_levels = nullptr,
                                                       bool step_mean_quantities_only = false)
{
    std::vector<DeclaredMasses> out;
    const auto declared = systems::functionalForms(system);
    if (records.empty()) {
        return out;
    }
    const auto& texts = evaluation.texts;
    const auto& difference = evaluation.endpoint_difference;
    const auto comm = systems::activeCollectiveCommunicator(system);
    const auto* context = system.cutIntegrationContext();
    for (auto& record : records) {
        const auto& declaration = record.declaration;
        const auto& catalogue = catalogueOf(declaration);
        const std::string& prefix = declaration.prefix;
        const auto marker = markerText(declaration.interface.interface_marker);
        std::vector<forms::FormExpr> forms;
        std::vector<std::string> names;
        // The boundary and quantity of each per-boundary form (none for the group's own functionals).
        std::vector<std::optional<std::pair<int, std::string>>> boundary_of;
        const systems::FunctionalFormDeclaration* difference_form = nullptr;
        std::optional<std::size_t> difference_index;
        for (const auto& functional : declared) {
            if (functional.name.compare(0, prefix.size(), prefix) != 0) {
                continue;
            }
            const std::string_view quantity = std::string_view(functional.name).substr(prefix.size());
            const bool at_stage = std::any_of(
                evaluation.stage_quantity_suffixes.begin(), evaluation.stage_quantity_suffixes.end(),
                [&](const std::string& suffix) {
                    return quantity.size() >= suffix.size() && quantity.substr(quantity.size() - suffix.size()) == suffix;
                });
            if (at_stage) {
                continue;
            }
            if (state.empty() && post::collectFieldReads(*functional.form.node()).any()) {
                continue;
            }
            if (step_mean_quantities_only && !quantityWritesStepMean(evaluation, catalogue, quantity, false)) {
                continue;
            }
            if (quantity == difference.quantity) {
                difference_form = &functional;
                difference_index = names.size();
            }
            names.push_back(functional.name);
            forms.push_back(functional.form);
            boundary_of.emplace_back();
        }
        for (const auto& required : evaluation.required_quantities) {
            if (step_mean_quantities_only ||
                (!required.when_present.empty() && !holdsChannel(record, required.when_present))) {
                continue;
            }
            const bool found = std::any_of(names.begin(), names.end(), [&](const std::string& name) {
                return std::string_view(name).substr(prefix.size()) == required.quantity;
            });
            if (!found) {
                throw std::runtime_error(filled(texts.quantity_missing, {marker, prefix + required.quantity}));
            }
        }
        // The per-boundary quantities over the snapshot's domains of the record's boundaries, pass by pass.
        const auto snapshot =
            context != nullptr ? context->levelSetGeometrySnapshotForRevision(record.geometry_revision.snapshot_revision_key)
                               : nullptr;
        if (snapshot != nullptr) {
            std::vector<int> boundaries;
            for (const auto& row : record.boundaries) {
                boundaries.push_back(row.marker);
            }
            for (const auto& pass : evaluation.boundary_passes) {
                std::vector<std::string_view> quantities;
                for (const auto& entry : pass) {
                    if (!entry.channels.empty() && boundaryRowsHold(record, entry.channels.front()) &&
                        (!step_mean_quantities_only ||
                         quantityWritesStepMean(evaluation, catalogue, entry.quantity, true))) {
                        quantities.push_back(entry.quantity);
                    }
                }
                if (quantities.empty()) {
                    continue;
                }
                for (auto& form : systems::declaredBoundaryFunctionalForms(system, prefix, *snapshot, boundaries,
                                                                           declaration.active_side, quantities)) {
                    names.push_back(std::move(form.name));
                    forms.push_back(std::move(form.form));
                    boundary_of.emplace_back(std::pair<int, std::string>{form.boundary, form.quantity});
                }
                // A required per-boundary quantity on each boundary the interface meets.
                const auto& contact_domains = snapshot->contactDomains();
                for (const auto& row : record.boundaries) {
                    if (step_mean_quantities_only) {
                        break;
                    }
                    const bool meets = std::any_of(contact_domains.begin(), contact_domains.end(),
                                                   [&](const auto& domain) { return domain.boundaryMarker() == row.marker; });
                    if (!meets) {
                        continue;
                    }
                    for (const auto& required : evaluation.required_boundary_quantities) {
                        if (std::find(quantities.begin(), quantities.end(), required.quantity) == quantities.end() ||
                            (required.declared_only && declaredBoundary(declaration, row.marker) == nullptr)) {
                            continue;
                        }
                        const std::pair<int, std::string> wanted{row.marker, required.quantity};
                        if (std::find(boundary_of.begin(), boundary_of.end(), wanted) == boundary_of.end()) {
                            throw std::runtime_error(filled(texts.boundary_quantity_missing,
                                                            {marker, prefix, std::to_string(row.marker),
                                                             required.quantity}));
                        }
                    }
                }
            }
        }
        // The evaluation is collective: every rank must state the same forms.
        const auto values = evaluateGroupFunctionals(system, forms, state, GroupFunctionalPoint{.time = time, .step = dt},
                                                     comm, filled(texts.forms_differ, {marker}));

        // The record's values by name: its table row, each boundary row under "row.<i>.", the name list
        // boundary_rows and the declaration's values, which the derive rows read.
        RecordValues table;
        systems::setRowValues(table, catalogue, record.values);
        std::vector<std::string> instances;
        std::map<int, std::string> instance_of;
        for (std::size_t i = 0; i < record.boundaries.size(); ++i) {
            instances.push_back(rowInstance(i));
            instance_of.emplace(record.boundaries[i].marker, instances.back());
            systems::setRowValues(table, catalogue, record.boundaries[i].values, {}, instances.back());
        }
        table.setNames("boundary_rows", instances);
        enterDeclaredGroupValues(table, declaration.switches, declaration.coefficients, catalogue);
        const auto write = [&](const std::string& name, Real value) {
            if (const auto* current = table.find(name); current != nullptr && present(*current)) {
                table.set(name, value);
            }
        };
        DeclaredMasses masses;
        for (std::size_t k = 0; k < names.size(); ++k) {
            if (boundary_of[k].has_value()) {
                const auto& [boundary, quantity] = *boundary_of[k];
                const auto instance = instance_of.find(boundary);
                for (const auto& pass : evaluation.boundary_passes) {
                    for (const auto& channels : pass) {
                        if (channels.quantity != quantity || instance == instance_of.end()) {
                            continue;
                        }
                        for (const auto& channel : channels.channels) {
                            write(RecordValues::instanceText(channel, instance->second), values[k].value);
                        }
                    }
                }
                masses.push_back(DeclaredFunctionalMass{.name = names[k], .boundary = boundary, .quantity = quantity,
                                                        .absolute_mass = values[k].absolute_mass});
                continue;
            }
            const std::string_view quantity = std::string_view(names[k]).substr(prefix.size());
            for (const auto& channels : evaluation.quantities) {
                if (channels.quantity != quantity) {
                    continue;
                }
                for (const auto& channel : channels.channels) {
                    write(channel, values[k].value);
                }
            }
            masses.push_back(groupMass(prefix, names[k], values[k].absolute_mass));
        }
        const bool difference_present = holdsChannel(record, difference.previous_revision);
        const bool law_terms = law != nullptr && level != nullptr;
        if (difference_present && difference_form != nullptr && previous.size() == state.size() && !previous.empty() &&
            law_terms) {
            // The attempt's law's terms on the declared quadratic quantity at the level's own stage (its own sample,
            // when it lists samples, has the level's state time and fraction), on that stage's geometry.
            if (timestepping::timeLevelStateIsAttemptEnd(*level)) {
                // At the record's own state, on its snapshot: the record's own value is the newest state's.
                analysis::EnergyStateSequence two_states;
                if (law_levels == nullptr) {
                    two_states.states = {std::vector<Real>(previous.begin(), previous.end()),
                                         std::vector<Real>(state.begin(), state.end())};
                }
                const auto terms = lawQuadraticTerms(system, difference_form->form, *law,
                                                     law_levels != nullptr ? *law_levels : two_states, time,
                                                     time - dt, dt, comm, /*newest_too=*/false);
                enterLawQuadraticTerms(table, difference, terms, /*after_too=*/false);
                table.set(difference.after_value, values.at(*difference_index).value);
                const auto count_position = rowPosition(catalogue, difference.point_count, false);
                table.set(difference.sample_point_count, record.values.at(count_position));
                masses.push_back(groupMass(prefix, prefix + difference.previous_mass, terms.before.absolute_mass));
                masses.push_back(groupMass(prefix, prefix + difference.difference_mass, terms.remainder_mass));
            } else {
                // Off the end state: the law-sample block of the own stage holds them.
                const auto* block = blockAtFraction(record.law_samples, level->stage_fraction);
                if (block == nullptr) {
                    throw std::logic_error(kNoQuadraticTermsBlock);
                }
                for (const auto* name : {&difference.previous_value, &difference.after_value, &difference.energy_after,
                                         &difference.energy_before, &difference.remainder,
                                         &difference.pairing_sum_square, &difference.pairing_difference_square,
                                         &difference.sample_point_count}) {
                    const auto& value = block->values.at(rowPosition(catalogue, *name, false));
                    if (!present(value)) {
                        throw std::logic_error(kNoQuadraticTermsBlock);
                    }
                    table.set(*name, value);
                }
                for (const auto* mass_name : {&difference.previous_mass, &difference.difference_mass}) {
                    const auto mass = std::find_if(
                        block->declared_functional_masses.begin(), block->declared_functional_masses.end(),
                        [&](const DeclaredFunctionalMass& candidate) { return candidate.name == prefix + *mass_name; });
                    if (mass == block->declared_functional_masses.end()) {
                        throw std::logic_error(kNoQuadraticTermsBlock);
                    }
                    masses.push_back(*mass);
                }
            }
        } else if (difference_present && difference_form != nullptr && previous.size() == state.size() &&
                   !previous.empty()) {
            // Without a law (a state that no attempt produced): the quantity on the previous state and on the
            // difference of the states.
            std::vector<Real> change(state.size());
            for (std::size_t i = 0; i < change.size(); ++i) {
                change[i] = state[i] - previous[i];
            }
            const std::vector<forms::FormExpr> form{difference_form->form};
            const auto before = systems::evaluateFunctionalFormsOnState(system, form, previous, time - dt, dt, comm);
            const auto loss = systems::evaluateFunctionalFormsOnState(system, form, change, time, dt, comm);
            table.set(difference.previous_value, before.front().value);
            table.set(difference.difference_value, loss.front().value);
            masses.push_back(groupMass(prefix, prefix + difference.previous_mass, before.front().absolute_mass));
            masses.push_back(groupMass(prefix, prefix + difference.difference_mass, loss.front().absolute_mass));
        }
        if (law != nullptr) {
            const LawSamplePoints points{.level = level, .blocks = record.law_samples};
            enterStepMeans(table, catalogue, std::nullopt, std::nullopt, *law, step_start_time, points);
            for (std::size_t i = 0; i < instances.size(); ++i) {
                enterStepMeans(table, catalogue, instances[i], record.boundaries[i].marker, *law, step_start_time,
                               points);
            }
            for (auto& mass : masses) {
                if (quantityWritesStepMean(evaluation, catalogue, mass.quantity, mass.boundary.has_value())) {
                    mass.absolute_mass = stepMeanMass(*law, step_start_time, points, mass);
                }
            }
        }
        const std::vector<std::string_view> instance_names(instances.begin(), instances.end());
        // The derive rows may select on the record's step length, as its checks do.
        table.set("step_length", dt);
        if (!step_mean_quantities_only) {
            systems::deriveChannels(evaluation.derives, table, instance_names);
            for (const auto& group : evaluation.channel_groups) {
                if (!group.derives.empty() && !group.channels.empty() &&
                    holdsChannel(record, group.channels.front())) {
                    systems::deriveChannels(group.derives, table, instance_names);
                }
            }
            if (difference_present) {
                systems::deriveChannels(difference.derives, table, instance_names);
            }
        }
        record.values = systems::rowFromValues<RecordValue>(catalogue, table);
        for (std::size_t i = 0; i < record.boundaries.size(); ++i) {
            record.boundaries[i].values = systems::rowFromValues<RecordValue>(catalogue, table, {}, instances[i]);
        }
        out.push_back(std::move(masses));
    }
    return out;
}

/// Prints the absolute masses of each record (FunctionalGroupEvaluation::mass_layout) with those of its own stage
/// block's declared functionals.
void printDeclaredMasses(const FunctionalGroupEvaluation& evaluation, std::uint64_t accepted_step,
                         std::span<const FunctionalGroupRecord> records, std::span<const DeclaredMasses> masses)
{
    for (std::size_t r = 0; r < masses.size(); ++r) {
        const auto& record = records[r];
        const int interface_marker = record.declaration.interface.interface_marker;
        RecordValues line;
        line.set("accepted_step", accepted_step).set("interface_marker", interface_marker);
        std::vector<std::string> quantities;
        std::vector<std::pair<int, DeclaredMasses>> boundaries;
        const auto add = [&](const DeclaredFunctionalMass& mass) {
            if (!mass.boundary.has_value()) {
                line.set("mass." + mass.quantity, mass.absolute_mass);
                quantities.push_back(mass.quantity);
                return;
            }
            auto entry = std::find_if(boundaries.begin(), boundaries.end(),
                                      [&](const auto& candidate) { return candidate.first == *mass.boundary; });
            if (entry == boundaries.end()) {
                boundaries.emplace_back(*mass.boundary, DeclaredMasses{});
                entry = std::prev(boundaries.end());
            }
            entry->second.push_back(mass);
        };
        for (const auto& mass : masses[r]) {
            add(mass);
        }
        // Then the declared functionals the record's own stage block evaluated.
        for (const auto& candidate : records) {
            const auto* own = ownStage(candidate);
            if (candidate.declaration.interface.interface_marker == interface_marker && own != nullptr) {
                for (const auto& mass : own->declared_functional_masses) {
                    add(mass);
                }
            }
        }
        line.setNames("quantities", std::move(quantities));
        for (const auto& [boundary, boundary_masses] : boundaries) {
            auto& row = line.addRow("boundaries");
            row.set("boundary", std::to_string(boundary));
            std::vector<std::string> names;
            for (const auto& mass : boundary_masses) {
                row.set("mass." + mass.quantity, mass.absolute_mass);
                names.push_back(mass.quantity);
            }
            row.setNames("quantities", std::move(names));
        }
        logRecord(renderRecord(evaluation.mass_layout, line));
    }
}

/// Whether @p record's endpoint-difference group reads the revision channel @p name, and its value.
const std::uint64_t* groupRevision(const FunctionalGroupRecord& record, std::string_view name)
{
    const auto& catalogue = catalogueOf(record.declaration);
    const auto position = rowPosition(catalogue, name, false);
    return position < record.values.size() ? std::get_if<std::uint64_t>(&record.values[position]) : nullptr;
}

/// @p row, one row form of @p catalogue (the instance row when @p instance_row), with every channel that is not
/// declared a step mean absent.
std::vector<RecordValue> stepMeanChannelsOf(const RecordCatalogue& catalogue, std::vector<RecordValue> row,
                                            bool instance_row)
{
    const auto positions = systems::catalogueRowChannels(catalogue, instance_row);
    for (std::size_t i = 0; i < positions.size() && i < row.size(); ++i) {
        if (!catalogue.channels[positions[i]].step_mean) {
            row[i] = RecordValue{};
        }
    }
    return row;
}

/// Each record of @p records whose declaration is one of @p declarations at the same position, taken from the
/// stage-only records @p stage_records (one per declaration, declaration order): its law-sample blocks, which name
/// its interface.  A list of another shape, or a block of another interface, is a defect of the caller.
void takeLawSampleBlocks(std::span<FunctionalGroupRecord> records,
                         std::span<const FunctionalGroupDeclaration> declarations,
                         std::span<const FunctionalGroupRecord> stage_records)
{
    const bool any = std::any_of(stage_records.begin(), stage_records.end(),
                                 [](const FunctionalGroupRecord& record) { return !record.law_samples.empty(); });
    if (!any) {
        return;
    }
    if (stage_records.size() != declarations.size() || records.size() != declarations.size()) {
        throw std::logic_error("The law-sample blocks of an attempt are not one stage-only record per declaration.");
    }
    for (std::size_t i = 0; i < declarations.size(); ++i) {
        for (const auto& block : stage_records[i].law_samples) {
            if (block.geometry_revision.interface_marker != declarations[i].interface.interface_marker) {
                throw std::logic_error("A law-sample block names another interface than its declaration's.");
            }
        }
        records[i].law_samples = stage_records[i].law_samples;
    }
}

void evaluateLawSampleBlocksAtPoint(const systems::FESystem& system,
                                    std::span<const FunctionalGroupDeclaration> declarations,
                                    const timestepping::AttemptStageState& point, Real step_length,
                                    std::uint64_t previous_state_revision, std::uint64_t endpoint_state_revision,
                                    const InterfaceStageLawSampling& sampling, const InterfaceStageLawLevels* law_levels,
                                    std::vector<InterfaceStageBlocks>& blocks)
{
    const auto& evaluation = ownerData(system).evaluation;
    // The records of the installed geometry, laid out and attached at the point's state as a record is at its own.
    auto records = layoutsOf(system, evaluation.texts);
    if (records.size() != declarations.size()) {
        throw std::logic_error("The law-sample blocks are asked of declarations the system does not hold.");
    }
    for (const auto& group : evaluation.channel_groups) {
        attachChannelGroup(system, group, point.state, records, declarations);
    }
    std::vector<std::size_t> sampled;
    std::vector<FunctionalGroupRecord> sampled_records;
    for (std::size_t i = 0; i < declarations.size(); ++i) {
        if (interfaceStageCaptureNeed(declarations[i], sampling, &evaluation).law_samples) {
            sampled.push_back(i);
            sampled_records.push_back(std::move(records[i]));
        }
    }
    const auto masses = evaluateDeclaredQuantities(system, evaluation, point.state, {}, sampled_records,
                                                   point.level.state_time, step_length, nullptr, 0.0, nullptr,
                                                   nullptr, /*step_mean_quantities_only=*/true);
    for (std::size_t k = 0; k < sampled.size(); ++k) {
        const auto& record = sampled_records[k];
        const auto& catalogue = catalogueOf(declarations[sampled[k]]);
        AcceptedInterfaceStage block;
        static_cast<systems::AcceptedStageProvenance&>(block) = systems::AcceptedStageProvenance{
            .stage_level = point.level,
            .sample_index = point.sample_index,
            .previous_state_revision = previous_state_revision,
            .endpoint_state_revision = endpoint_state_revision,
            .stage_state_revision = systems::acceptedStageRevision(previous_state_revision, endpoint_state_revision,
                                                                   record.geometry_revision.snapshot_revision_key,
                                                                   point.level, point.state),
            .geometry_revision = record.geometry_revision,
        };
        block.values = stepMeanChannelsOf(catalogue, record.values, false);
        for (const auto& row : record.boundaries) {
            block.boundaries.push_back(
                GroupBoundaryRow{.marker = row.marker, .values = stepMeanChannelsOf(catalogue, row.values, true)});
        }
        block.declared_functional_masses = masses[k];
        // At the law's own stage, the law's terms on the declared quadratic quantity on this point's geometry, for a
        // record that carries the group.
        const auto& declaration = declarations[sampled[k]];
        const auto& difference = evaluation.endpoint_difference;
        if (law_levels != nullptr && law_levels->law != nullptr &&
            switchSet(declaration, evaluation.channel_groups.at(difference.group).switch_name)) {
            const auto form = systems::functionalForm(system, declaration.prefix, difference.quantity);
            if (!form.has_value()) {
                throw std::logic_error(
                    "The law-sample block of a record with the law's terms has no declared quadratic quantity.");
            }
            const auto terms = lawQuadraticTerms(system, *form, *law_levels->law, law_levels->levels,
                                                 point.level.state_time, point.level.step_start_time, step_length,
                                                 systems::activeCollectiveCommunicator(system), /*newest_too=*/true);
            RecordValues table;
            enterLawQuadraticTerms(table, difference, terms, /*after_too=*/true);
            const auto& owner_group = evaluation.channel_groups.at(difference.group);
            table.set(difference.sample_point_count,
                      record.values.at(rowPosition(catalogue, owner_group.point_count, false)));
            for (const auto* name : {&difference.previous_value, &difference.after_value, &difference.energy_after,
                                     &difference.energy_before, &difference.remainder, &difference.pairing_sum_square,
                                     &difference.pairing_difference_square, &difference.sample_point_count}) {
                block.values.at(rowPosition(catalogue, *name, false)) = *table.find(*name);
            }
            block.declared_functional_masses.push_back(
                groupMass(declaration.prefix, declaration.prefix + difference.previous_mass,
                          terms.before.absolute_mass));
            block.declared_functional_masses.push_back(
                groupMass(declaration.prefix, declaration.prefix + difference.difference_mass, terms.remainder_mass));
        }
        blocks[sampled[k]].law_samples.push_back(std::move(block));
    }
}

} // namespace

std::vector<FunctionalGroupRecord> functionalGroupLayouts(const systems::FESystem& system)
{
    if (functionalGroupHistory(system).declarations().empty()) {
        // No owner's data on this rank: only the count is agreed.
        FunctionalGroupEvaluationTexts texts;
        texts.declarations_differ = "The declared functional groups differ across the communicator.";
        return layoutsOf(system, texts);
    }
    return layoutsOf(system, ownerData(system).evaluation.texts);
}

std::vector<FunctionalGroupRecord> evaluateFunctionalGroups(const systems::FESystem& system,
                                                            std::span<const Real> state, Real time, Real dt,
                                                            const timestepping::DiscreteEnergyLaw* law,
                                                            const systems::OperatorStageMeasurementMetadata* level)
{
    auto records = functionalGroupLayouts(system);
    if (records.empty()) {
        return records;
    }
    const auto& evaluation = ownerData(system).evaluation;
    const auto declarations = functionalGroupHistory(system).declarations();
    if (!state.empty()) {
        for (const auto& group : evaluation.channel_groups) {
            attachChannelGroup(system, group, state, records, declarations);
        }
    }
    const bool law_evaluated = law != nullptr && level != nullptr &&
                               timestepping::energyLawMatchesTimeLevel(*law, *level) && law->step == dt;
    if (law_evaluated) {
        // The records are at the attempt's end state or a maintenance edit of it: a term at the end state reads the
        // value at @p state, every other term the attempt's law-sample block.
        takeLawSampleBlocks(records, declarations, functionalGroupHistory(system).pendingStages());
    }
    (void)evaluateDeclaredQuantities(system, evaluation, state, {}, records, time, dt, law_evaluated ? law : nullptr,
                                     law_evaluated ? level->step_start_time : time - dt,
                                     law_evaluated ? level : nullptr);
    return records;
}

std::string endpointWorkBindingFailure(std::uint64_t accepted_step, Real dt,
                                       std::span<const FunctionalGroupRecord> accepted_records,
                                       std::span<const FunctionalGroupRecord> history,
                                       std::span<const FunctionalGroupDeclaration> declarations,
                                       const EndpointDifferenceGroup& group, const EndpointWorkBindingTexts& texts)
{
    const auto previous_revision = [&](const FunctionalGroupRecord& record) {
        return groupRevision(record, group.previous_revision);
    };
    const auto endpoint_revision = [&](const FunctionalGroupRecord& record) {
        return groupRevision(record, group.endpoint_revision);
    };
    const bool any_group = std::any_of(accepted_records.begin(), accepted_records.end(), [&](const auto& record) {
        return previous_revision(record) != nullptr;
    });
    std::string failure;
    if (!any_group) {
        return failure;
    }
    if (dt == Real{0.0}) {
        for (const auto& record : accepted_records) {
            const auto* previous = previous_revision(record);
            if (previous == nullptr) {
                continue;
            }
            const auto* endpoint = endpoint_revision(record);
            if (endpoint == nullptr || *previous != *endpoint) {
                failure = texts.zero_duration_revisions_differ;
            }
        }
    } else if (history.empty()) {
        failure = texts.no_previous_group;
    } else if (accepted_step > history.back().stamp.step) {
        if (history.size() < declarations.size()) {
            failure = texts.incomplete_history;
        } else {
            const auto begin = history.size() - declarations.size();
            const auto latest_step = history[begin].stamp.step;
            const auto latest_time = history[begin].stamp.time;
            for (std::size_t i = 0; i < accepted_records.size(); ++i) {
                const auto* current = previous_revision(accepted_records[i]);
                if (current == nullptr) {
                    continue;
                }
                const auto& latest = history[begin + i];
                const auto* recorded_endpoint = endpoint_revision(latest);
                if (latest.stamp.step != latest_step || latest.stamp.time != latest_time ||
                    functionalGroupContentKey(latest.declaration) != functionalGroupContentKey(declarations[i])) {
                    failure = texts.latest_group_misaligned;
                } else if (previous_revision(latest) == nullptr) {
                    failure = texts.previous_without_group;
                } else if (recorded_endpoint == nullptr || *current != *recorded_endpoint) {
                    failure = texts.previous_revision_differs;
                }
            }
        }
    }
    return failure;
}

RecordValues endpointWorkBindingValues(std::uint64_t accepted_step, const std::string& failure)
{
    RecordValues values;
    values.set("accepted_step", accepted_step);
    if (failure.empty()) {
        values.setAbsent("reason");
    } else {
        values.set("reason", failure);
    }
    return values;
}

std::vector<FunctionalGroupRecord> recordAcceptedFunctionalGroups(
    systems::FESystem& system, const FunctionalGroupEndpoint& endpoint,
    std::span<const FunctionalGroupRecord> stage_records, std::span<const Real> endpoint_state,
    std::span<const Real> previous_state, const systems::DeclarationCoverageTexts& coverage_texts,
    bool* endpoint_work_bound)
{
    FE_ASSERT(endpoint.law == nullptr || endpoint.level != nullptr);
    if (endpoint_work_bound != nullptr) {
        *endpoint_work_bound = true;
    }
    const auto declarations = functionalGroupHistory(std::as_const(system)).declarations();
    const auto comm = systems::activeCollectiveCommunicator(system);
    const auto coverage = requireFunctionalGroupCoverage(declarations, comm, coverage_texts);
    // The stage-only records that carry a stage, in record order.
    std::vector<const FunctionalGroupRecord*> staged;
    for (const auto& stage_record : stage_records) {
        if (ownStage(stage_record) != nullptr) {
            staged.push_back(&stage_record);
        }
    }
    if (!coverage.has_group) {
        if (!staged.empty()) {
            throw std::runtime_error("Stage blocks were supplied to a system without declared functional groups.");
        }
        return {};
    }
    const auto& owner = ownerData(system);
    const auto& evaluation = owner.evaluation;
    const auto& texts = evaluation.texts;
    const auto pre_maintenance = endpoint.pre_maintenance_state_revision;
    const auto [minimum_pre_maintenance, maximum_pre_maintenance] = collectiveMinMaxUint64(pre_maintenance, comm);
    if (pre_maintenance == 0u || minimum_pre_maintenance != maximum_pre_maintenance) {
        throw std::runtime_error(texts.pre_maintenance_revision);
    }
    const auto [minimum_state, maximum_state] = collectiveMinMaxUint64(endpoint.state_revision, comm);
    if (endpoint.state_revision == 0u || minimum_state != maximum_state) {
        throw std::runtime_error(texts.state_revision);
    }
    const auto staged_count = static_cast<Real>(staged.size());
    systems::requireCoefficientWordConsensus(std::span<const Real>(&staged_count, 1u), comm,
                                             texts.stage_coverage_differs);
    std::map<int, const FunctionalGroupRecord*> stage_by_marker;
    bool local_stages_valid = true;
    for (const auto* stage_record : staged) {
        const auto& stage = *ownStage(*stage_record);
        const int marker = stage.geometry_revision.interface_marker;
        const auto local_marker = static_cast<double>(marker);
        if (collectiveMinDouble(local_marker, comm) != collectiveMaxDouble(local_marker, comm)) {
            local_stages_valid = false;
        }
        local_stages_valid = marker >= 0 && stage.endpoint_state_revision == pre_maintenance &&
                             stage_by_marker.emplace(marker, stage_record).second && local_stages_valid;
    }
    if (collectiveMinDouble(local_stages_valid ? 1.0 : 0.0, comm) != 1.0) {
        throw std::runtime_error(texts.stage_markers);
    }
    auto records = layoutsOf(system, texts);
    for (const auto& group : evaluation.channel_groups) {
        attachChannelGroup(system, group, endpoint_state, records, declarations);
    }
    const auto history = functionalGroupHistory(std::as_const(system)).history();
    // The endpoint-difference group's gate: the attempt's law sampled where the attempt's level states, or no
    // attempt level (the previous state alone decides).
    const bool law_evaluated = endpoint.law != nullptr && endpoint.level != nullptr &&
                               timestepping::energyLawMatchesTimeLevel(*endpoint.law, *endpoint.level);
    const std::span<const Real> previous =
        endpoint.level == nullptr || law_evaluated ? previous_state : std::span<const Real>{};
    attachEndpointDifference(system, evaluation, previous, endpoint_state, records, declarations);
    const double step_start_time = endpoint.level != nullptr ? endpoint.level->step_start_time : 0.0;
    // The law-sample blocks of the attempt, which the records' step means read.
    takeLawSampleBlocks(records, declarations, stage_records);
    const auto masses =
        evaluateDeclaredQuantities(system, evaluation, endpoint_state, previous, records, endpoint.stamp.time,
                                   endpoint.stamp.dt, law_evaluated ? endpoint.law : nullptr, step_start_time,
                                   endpoint.level, law_evaluated ? endpoint.law_levels : nullptr);
    const auto failure = endpointWorkBindingFailure(endpoint.stamp.step, endpoint.stamp.dt, records, history,
                                                    declarations, evaluation.endpoint_difference, evaluation.binding);
    const bool bound = collectiveMinDouble(failure.empty() ? 1.0 : 0.0, comm) == 1.0;
    if (endpoint_work_bound != nullptr) {
        *endpoint_work_bound = bound;
    }
    if (!bound) {
        logRecord(renderRecord(evaluation.binding_layout, endpointWorkBindingValues(endpoint.stamp.step, failure),
                               /*root_only=*/true));
    }
    const auto* context = system.cutIntegrationContext();
    if (collectiveMinDouble(context != nullptr ? 1.0 : 0.0, comm) != 1.0) {
        throw std::runtime_error(texts.record_context_missing);
    }
    std::size_t stage_groups = 0u;
    for (std::size_t i = 0; i < declarations.size(); ++i) {
        const auto& declaration = declarations[i];
        auto& record = records[i];
        const auto snapshot = context->levelSetGeometrySnapshotForRevision(record.geometry_revision.snapshot_revision_key);
        if (collectiveMinDouble(snapshot != nullptr ? 1.0 : 0.0, comm) != 1.0) {
            throw std::runtime_error(texts.record_snapshot_missing);
        }
        record.cut_topology_revision = snapshotOwnedRuleTopologyRevision(*snapshot, comm);
        const auto stage = stage_by_marker.find(declaration.interface.interface_marker);
        const bool stage_declared = hasStageBoundary(declaration);
        stage_groups += stage_declared ? 1u : 0u;
        if (stage_declared != (stage != stage_by_marker.end())) {
            throw std::runtime_error(
                filled(texts.stage_coverage_mismatch, {markerText(declaration.interface.interface_marker)}));
        }
        if (stage != stage_by_marker.end()) {
            record.stages = stage->second->stages;
            if (law_evaluated) {
                enterStageStepMeans(record, *endpoint.law, step_start_time);
            }
        }
    }
    if (stage_by_marker.size() != stage_groups) {
        throw std::runtime_error(texts.undeclared_stage);
    }
    if (!history.empty()) {
        bool local_latest_valid = systems::acceptedGroupCount(history.size(), declarations.size()).value_or(0u) != 0u;
        std::size_t begin = 0u;
        if (local_latest_valid) {
            begin = history.size() - declarations.size();
            const auto& latest = history[begin];
            for (std::size_t i = 0; i < declarations.size(); ++i) {
                const auto& row = history[begin + i];
                local_latest_valid = row.stamp.step == latest.stamp.step && row.stamp.time == latest.stamp.time &&
                                     row.stamp.dt == latest.stamp.dt &&
                                     row.pre_maintenance_state_revision == latest.pre_maintenance_state_revision &&
                                     row.state_revision == latest.state_revision &&
                                     row.extension_map_revision == latest.extension_map_revision &&
                                     functionalGroupContentKey(row.declaration) ==
                                         functionalGroupContentKey(declarations[i]) &&
                                     local_latest_valid;
            }
        }
        if (collectiveMinDouble(local_latest_valid ? 1.0 : 0.0, comm) != 1.0) {
            throw std::runtime_error(texts.latest_group);
        }
        const auto& latest = history[begin];
        const std::array<std::uint64_t, 4> latest_words{latest.stamp.step, latest.pre_maintenance_state_revision,
                                                        latest.state_revision,
                                                        latest.extension_map_revision.value_or(0u)};
        systems::requireWordConsensus(latest_words, comm, texts.latest_provenance);
        const std::array<Real, 3> latest_values{latest.stamp.time, latest.stamp.dt,
                                                latest.extension_map_revision.has_value() ? 1.0 : 0.0};
        systems::requireCoefficientWordConsensus(latest_values, comm, texts.latest_provenance);
        for (std::size_t i = 0; i < records.size(); ++i) {
            auto& record = records[i];
            const auto* own = ownStage(record);
            if (own == nullptr) {
                continue;
            }
            const auto& previous_record = history[begin + i];
            if (endpoint.stamp.step == latest.stamp.step) {
                record.centroid_secants = previous_record.centroid_secants;
            } else if (endpoint.stamp.step > latest.stamp.step) {
                record.centroid_secants = functionalGroupCentroidSecants(previous_record, endpoint.stamp.step, *own,
                                                                         declarations[i], owner.secant_channels);
            }
        }
    }
    functionalGroupHistory(system).record(endpoint, records);
    printDeclaredMasses(evaluation, endpoint.stamp.step, records, masses);
    return records;
}

void recordInitialFunctionalGroups(systems::FESystem& system, std::uint64_t step, Real time,
                                   std::span<const Real> state, bool endpoint_work_baseline,
                                   std::optional<std::uint64_t> extension_map_revision,
                                   const systems::DeclarationCoverageTexts& coverage_texts)
{
    const auto revision = systems::collectiveStateRevision(state, systems::activeCollectiveCommunicator(system),
                                                           kMaintenanceAlgebraicRevisionDivergenceText);
    // The initial state is no attempt's stage: its level is the endpoint level of the initial time, with no step.
    const auto declarations = functionalGroupHistory(std::as_const(system)).declarations();
    const timestepping::AttemptStageState initial_point{
        .level = timestepping::endpointTimeLevel(time),
        .state = std::vector<Real>(state.begin(), state.end())};
    const auto stage_records = stageOnlyRecords(
        declarations,
        evaluateAcceptedInterfaceStages(system, declarations, std::span(&initial_point, 1u),
                                        /*transaction=*/nullptr, Real{0.0}, revision, revision, {}),
        {});
    (void)recordAcceptedFunctionalGroups(
        system,
        FunctionalGroupEndpoint{.stamp = {.step = step, .time = time, .dt = Real{0.0}},
                                .pre_maintenance_state_revision = revision,
                                .state_revision = revision,
                                .extension_map_revision = extension_map_revision},
        stage_records, state, endpoint_work_baseline ? state : std::span<const Real>{}, coverage_texts);
}

std::vector<InterfaceChannelValues> interfaceChannelValuesOf(const systems::FESystem& system,
                                                              std::span<const FunctionalGroupRecord> records,
                                                              const MaintenanceLedgerSchema& schema)
{
    std::vector<InterfaceChannelValues> values;
    if (records.empty()) {
        return values;
    }
    const auto& texts = ownerData(system).evaluation.texts;
    const auto declarations = functionalGroupHistory(system).declarations();
    const auto comm = systems::activeCollectiveCommunicator(system);
    const auto* context = system.cutIntegrationContext();
    values.reserve(records.size());
    for (std::size_t i = 0; i < records.size(); ++i) {
        const auto& record = records[i];
        const int marker = record.declaration.interface.interface_marker;
        const auto local_marker = static_cast<Real>(marker);
        systems::requireCoefficientWordConsensus(std::span<const Real>(&local_marker, 1u), comm,
                                                 texts.maintenance_order_differs);
        const auto found = context != nullptr
                               ? context->levelSetGeometrySnapshotForRevision(record.geometry_revision.snapshot_revision_key)
                               : nullptr;
        if (collectiveMinDouble(found != nullptr ? 1.0 : 0.0, comm) != 1.0) {
            throw std::runtime_error(texts.maintenance_snapshot_missing);
        }
        InterfaceChannelValues value{
            .interface_marker = marker,
            .snapshot_revision = record.geometry_revision.snapshot_revision_key,
            .mesh_topology_revision = record.geometry_revision.mesh_topology_revision,
            .cut_topology_revision = snapshotOwnedRuleTopologyRevision(*found, comm),
            .values = std::vector<std::optional<Real>>(schema.interface_channels.channels.size()),
        };
        const auto& declaration = declarations[i];
        auto named = functionalGroupRecordValues(record, declaration, catalogueOf(declaration));
        systems::deriveChannels(schema.record_source.channels, named);
        std::vector<std::vector<std::optional<Real>>> rows;
        rows.push_back(systems::rowFromValues<std::optional<Real>>(schema.record_source, named));
        systems::readChannels(schema.interface_channels, schema.record_source, rows, value.values);
        values.push_back(std::move(value));
    }
    std::sort(values.begin(), values.end(),
              [](const auto& a, const auto& b) { return a.interface_marker < b.interface_marker; });
    return values;
}

} // namespace level_set
} // namespace FE
} // namespace svmp
