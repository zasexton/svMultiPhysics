/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/EnergyBalanceStepParticipant.h"

#include "Core/LogRecord.h"
#include "Core/WordDigest.h"

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#include "Analysis/DiscreteEnergyIdentity.h"
#include "Constraints/SmallCutAggregationConstraint.h"
#include "Core/FEConfig.h"
#include "Core/RankLog.h"
#include "LevelSet/LevelSetConservativePhaseWorkflow.h"
#include "LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h"
#include "Systems/AcceptedStageRecords.h"
#include "Systems/MeshBoundaryRecordSupport.h"
#include "Systems/SummationRounding.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemState.h"
#include "Systems/TransientSystem.h"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace svmp {
namespace FE {
namespace level_set {

namespace {

using Reduction = systems::ChannelReadout::Reduction;
using Row = std::vector<std::optional<Real>>;

const systems::RecordCatalogue& sourceCatalogue(const systems::RecordCatalogue* catalogue)
{
    if (catalogue == nullptr) {
        throw std::logic_error("An energy balance step source names no catalogue.");
    }
    return *catalogue;
}

/// Whether @p channel reads @p source by @p reduction without a row filter.
bool readsWithoutFilter(const systems::ChannelDeclaration& channel,
                        const systems::RecordCatalogue& source,
                        Reduction reduction)
{
    return channel.readout.has_value() && channel.readout->record == source.subject &&
           channel.readout->reduction == reduction && channel.readout->rows_with.empty();
}

/// The position of the channel named @p name in @p catalogue (systems::catalogueChannelPosition); a name it does not
/// declare is a defect of the data.
std::size_t channelPosition(const systems::RecordCatalogue& catalogue, std::string_view name)
{
    if (const auto position = systems::catalogueChannelPosition(catalogue, name)) {
        return *position;
    }
    throw std::logic_error("The energy balance step data names the channel '" + std::string(name) +
                           "', which the record '" + catalogue.subject + "' does not declare.");
}

/// Whether @p row holds a finite value at each of @p positions.
bool holdsFinite(const Row& row, std::span<const std::size_t> positions)
{
    return std::all_of(positions.begin(), positions.end(), [&](std::size_t position) {
        return row[position].has_value() && std::isfinite(*row[position]);
    });
}

/// One source row per record of @p records: its named values, @p source's derive rows, the row by @p source's names.
std::vector<Row> groupSourceRows(std::span<const FunctionalGroupRecord> records, const systems::RecordCatalogue& source)
{
    std::vector<Row> rows;
    rows.reserve(records.size());
    for (const auto& record : records) {
        if (!record.declaration.catalogue) {
            throw std::logic_error("An accepted group record carries no catalogue.");
        }
        auto named = functionalGroupRecordValues(record, record.declaration, *record.declaration.catalogue);
        systems::deriveChannels(source.channels, named);
        rows.push_back(systems::rowFromValues<std::optional<Real>>(source, named));
    }
    return rows;
}

/// The revision-set digests (revisionSetDigest) of each record's (interface marker, snapshot / mesh-topology /
/// cut-topology revision) in record order, entered in @p endpoint, and whether any record was pruned.
void setGroupRevisionSets(std::span<const FunctionalGroupRecord> records, systems::EnergyBalanceEndpoint& endpoint)
{
    std::vector<std::pair<std::uint64_t, std::uint64_t>> snapshot_set;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> mesh_topology_set;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> cut_topology_set;
    snapshot_set.reserve(records.size());
    mesh_topology_set.reserve(records.size());
    cut_topology_set.reserve(records.size());
    for (const auto& record : records) {
        const auto key = static_cast<std::uint64_t>(record.declaration.interface.interface_marker);
        snapshot_set.emplace_back(key, record.geometry_revision.snapshot_revision_key);
        mesh_topology_set.emplace_back(key, record.geometry_revision.mesh_topology_revision);
        cut_topology_set.emplace_back(key, record.cut_topology_revision);
        endpoint.pruning_occurred = endpoint.pruning_occurred || record.geometry_pruning_occurred;
    }
    endpoint.snapshot_set_revision = revisionSetDigest(snapshot_set);
    endpoint.mesh_topology_set_revision = revisionSetDigest(mesh_topology_set);
    endpoint.cut_topology_set_revision = revisionSetDigest(cut_topology_set);
}

} // namespace

systems::EnergyBalanceEndpoint acceptedGroupBalanceEndpoint(std::span<const FunctionalGroupRecord> records,
                                                            const EnergyBalanceStepSources& sources,
                                                            std::vector<std::optional<Real>>& endpoint_row,
                                                            std::vector<std::optional<Real>>& endpoint_work_row)
{
    const auto& texts = sources.texts;
    if (records.empty()) {
        throw std::invalid_argument(texts.empty_group);
    }
    const auto& source = sourceCatalogue(sources.group_source);
    const auto& endpoint_record = sourceCatalogue(sources.endpoint_record);
    const auto& endpoint_work_record = sourceCatalogue(sources.endpoint_work_record);
    const auto& first = records.front();
    systems::EnergyBalanceEndpoint endpoint{
        .accepted_step = first.stamp.step,
        .accepted_time = static_cast<double>(first.stamp.time),
        .dt = static_cast<double>(first.stamp.dt),
        .pre_maintenance_endpoint_state_revision = first.pre_maintenance_state_revision,
        .state_revision = first.state_revision,
        .extension_map_revision = first.extension_map_revision,
    };

    // One source row per record: its named values, the source's derive rows, the row by name.
    const auto rows = groupSourceRows(records, source);

    // The provenance of every record, before any channel is read.
    std::vector<std::size_t> summed;
    for (const auto& channel : endpoint_record.channels) {
        if (!readsWithoutFilter(channel, source, Reduction::SumOverRows)) {
            continue;
        }
        if (const auto position = systems::catalogueChannelPosition(source, channel.readout->channel)) {
            summed.push_back(*position);
        }
    }
    for (std::size_t r = 0; r < records.size(); ++r) {
        const auto& record = records[r];
        const bool summed_values_finite = holdsFinite(rows[r], summed);
        if (record.stamp.step != endpoint.accepted_step ||
            static_cast<double>(record.stamp.time) != endpoint.accepted_time ||
            static_cast<double>(record.stamp.dt) != endpoint.dt ||
            record.pre_maintenance_state_revision != endpoint.pre_maintenance_endpoint_state_revision ||
            record.state_revision != endpoint.state_revision ||
            record.extension_map_revision != endpoint.extension_map_revision ||
            record.geometry_revision.snapshot_revision_key == 0u || record.cut_topology_revision == 0u ||
            !summed_values_finite) {
            throw std::invalid_argument(texts.inconsistent_record);
        }
    }

    // The endpoint rows by their readouts; a sum that is not finite is an inadmissible value.
    endpoint_row.assign(endpoint_record.channels.size(), std::nullopt);
    endpoint_work_row.assign(endpoint_work_record.channels.size(), std::nullopt);
    try {
        systems::readChannels(endpoint_record, source, rows, endpoint_row);
        systems::readChannels(endpoint_work_record, source, rows, endpoint_work_row);
    } catch (const std::overflow_error& error) {
        throw std::invalid_argument(error.what());
    }
    for (std::size_t j = 0; j < endpoint_record.channels.size(); ++j) {
        const auto& channel = endpoint_record.channels[j];
        if (readsWithoutFilter(channel, source, Reduction::OwnerValue) && !endpoint_row[j].has_value()) {
            throw std::invalid_argument(channel.readout->failure);
        }
    }
    RecordValues values;
    systems::setRowValues(values, endpoint_record, endpoint_row);
    if (const auto failure =
            systems::firstChannelCheckFailure(endpoint_record.channels, {}, values, texts.inadmissible_value)) {
        throw std::invalid_argument(std::string(*failure));
    }

    // The revision sets of the group, and its pruning.
    setGroupRevisionSets(records, endpoint);
    return endpoint;
}

void logAccountEndpointChannels(const EnergyBalanceStepSources& sources,
                                const MaintenanceStepAccount& account,
                                RecordValues channels,
                                const systems::EnergyBalanceEndpoint& preceding,
                                std::size_t preceding_record_count)
{
    if (!account.post_transport.has_value()) {
        throw std::logic_error(sources.texts.endpoint_channels_unavailable);
    }
    channels.set("preceding_accepted_step", preceding.accepted_step)
        .set("preceding_accepted_time", preceding.accepted_time)
        .set("preceding_state_revision", preceding.state_revision)
        .set("preceding_snapshot_set_revision", preceding.snapshot_set_revision)
        .set("preceding_mesh_topology_set_revision", preceding.mesh_topology_set_revision)
        .set("preceding_cut_topology_set_revision", preceding.cut_topology_set_revision)
        .set("preceding_extension_map_revision", preceding.extension_map_revision)
        .set("preceding_functional_count", preceding_record_count);
    logRecord(renderRecord(*sources.layouts.account_endpoint_channels, channels, true));
}

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH

namespace {

/// The view name of the constrained-row zeroing's null-view failure (backends::zeroVectorEntries).
constexpr std::string_view kResidualProjectionViewName =
    "EnergyBalanceStepParticipant: residual constraint projection view";

/// The aggregation classification under the names the balance's layouts read.
void setAggregationValues(RecordValues& values, const constraints::AcceptedAggregationProjection& aggregation)
{
    values.set("aggregation_present", aggregation.present)
        .set("aggregation_neutral", aggregation.neutral)
        .set("aggregation_rootless", aggregation.rootless)
        .set("aggregation_rooted_row_count", aggregation.rooted_row_count)
        .set("aggregation_installed_pin_count", aggregation.installed_pin_count)
        .set("aggregation_maximum_constraint_residual", aggregation.maximum_constraint_residual);
}

/// The positions in @p source of the channels @p names lists.
std::vector<std::size_t> channelPositions(const systems::RecordCatalogue& source, std::span<const std::string> names)
{
    std::vector<std::size_t> positions;
    positions.reserve(names.size());
    for (const auto& name : names) {
        positions.push_back(channelPosition(source, name));
    }
    return positions;
}

/// The positions in @p source of the owner channels of @p reader: the channels its OwnerValue readouts read
/// without a row filter.
std::vector<std::size_t> ownerPositions(const systems::RecordCatalogue& reader, const systems::RecordCatalogue& source)
{
    std::vector<std::size_t> positions;
    for (const auto& channel : reader.channels) {
        if (readsWithoutFilter(channel, source, Reduction::OwnerValue)) {
            positions.push_back(channelPosition(source, channel.readout->channel));
        }
    }
    return positions;
}

/// Whether @p row holds a value at every one of @p positions, which are not empty.
bool holdsAll(const Row& row, std::span<const std::size_t> positions)
{
    return !positions.empty() && std::all_of(positions.begin(), positions.end(),
                                             [&](std::size_t position) { return row[position].has_value(); });
}

/// The row of @p reader read from @p rows (systems::readChannels), with its derive rows (its channels without a
/// readout) evaluated, in declared order, over the values read.
Row readGroup(const systems::RecordCatalogue& reader, const systems::RecordCatalogue& source,
              std::span<const Row> rows)
{
    Row row(reader.channels.size());
    systems::readChannels(reader, source, rows, row);
    RecordValues values;
    bool derives = false;
    for (std::size_t j = 0; j < reader.channels.size(); ++j) {
        if (reader.channels[j].readout.has_value()) {
            values.set(reader.channels[j].name, row[j]);
        } else {
            derives = true;
        }
    }
    if (derives) {
        systems::deriveChannels(reader.channels, values);
        for (std::size_t j = 0; j < reader.channels.size(); ++j) {
            if (!reader.channels[j].readout.has_value()) {
                row[j] = values.real(reader.channels[j].name);
            }
        }
    }
    return row;
}

/// The text of the first channel of @p reader read by a readout whose value in @p row fails its flags
/// (@p failure, or the channel's own text); empty when all hold.
std::optional<std::string> readFlagsFailure(const systems::RecordCatalogue& reader, const Row& row,
                                            std::string_view failure)
{
    std::vector<systems::ChannelDeclaration> read;
    RecordValues values;
    for (std::size_t j = 0; j < reader.channels.size(); ++j) {
        if (reader.channels[j].readout.has_value()) {
            read.push_back(reader.channels[j]);
            values.set(reader.channels[j].name, row[j]);
        }
    }
    if (const auto text = systems::firstChannelCheckFailure(read, {}, values, failure)) {
        return std::string(*text);
    }
    return std::nullopt;
}

} // namespace

EnergyBalanceStepParticipant::EnergyBalanceStepParticipant(const timestepping::StepContext& context,
                                                           const EnergyBalanceStepSources& sources)
    : ledger(*sources.catalogue),
      boundary_coverage(functionalGroupHistory(std::as_const(*context.sim.fe_system)).externalWorkCoverage()),
      context_(context),
      sources_(sources)
{
    const auto& texts = sources_.texts;
    const auto& comm = context_.active_comm;
    for (const auto& channel : sourceCatalogue(sources_.residual_work_record).channels) {
        residual_work_names_.push_back(channel.name);
    }
    declarations = functionalGroupHistory(std::as_const(*context_.sim.fe_system)).declarations();
    const auto* const evaluation = functionalGroupHistory(std::as_const(*context_.sim.fe_system)).evaluation();
    {
        // The run fact: the row part first, then the history, then the source, then the geometry of the points off
        // an attempt's end state that the declarations would evaluate.
        const auto& scheme = context_.transient_scheme;
        const timestepping::TimeHistory* const history = context_.sim.time_history.get();
        bool law_issued = false;
        if (scheme.stage_capabilities.observation_available && history != nullptr) {
            const auto absence = scheme.integration_source.energyLaw(*history).absence;
            law_issued = absence == timestepping::EnergyLawAbsence::None ||
                         absence == timestepping::EnergyLawAbsence::StepChange;
        }
        // A point off the end state is evaluated on its own geometry, which the transaction installs from the
        // point's state; a host that stages the cut context regenerates no such geometry.
        const bool sample_geometry_installable =
            !context_.cut_context_staged_externally ||
            !interfaceStageCaptureNeed(declarations,
                                       interfaceStageLawSampling(scheme.stage_capabilities, scheme.integration_source,
                                                                 true),
                                       evaluation)
                 .law_samples;
        energy_law_evaluated = law_issued && sample_geometry_installable;
        // Why a run with residual work evaluates none: its geometry, or the integrator's law or observation.
        unevaluated_run_reason_ = law_issued && !sample_geometry_installable ? "sample_geometry" : "law_or_observation";
    }
    interface_stage_need_ = interfaceStageCaptureNeed(
        declarations,
        interfaceStageLawSampling(context_.transient_scheme.stage_capabilities,
                                  context_.transient_scheme.integration_source, energy_law_evaluated),
        evaluation);
    coverage = requireFunctionalGroupCoverage(declarations, comm, *sources_.coverage_texts);
    has_functional = coverage.has_group;
    has_stage_evaluated_group = coverage.has_stage_group;
    residual_work_declarations = functionalGroupHistory(std::as_const(*context_.sim.fe_system)).residualWork();
    const auto residual_work_count = static_cast<std::uint64_t>(residual_work_declarations.size());
    systems::requireWordConsensus(std::span<const std::uint64_t>(&residual_work_count, 1u), comm,
                                  texts.residual_count_differs);
    if (residual_work_count != 0u && residual_work_count != residual_work_names_.size()) {
        throw std::runtime_error(texts.residual_count_invalid);
    }
    // The words of each declaration: its position in the residual-work record's channels, 0 when produced and 1
    // otherwise, its operator tag and its owner.
    std::uint64_t residual_work_fingerprint = 14695981039346656037ull;
    for (const auto& declaration : residual_work_declarations) {
        mixConservativePhaseArtifactFingerprint(
            residual_work_fingerprint,
            static_cast<std::uint8_t>(
                std::find(residual_work_names_.begin(), residual_work_names_.end(), declaration.channel) -
                residual_work_names_.begin()));
        mixConservativePhaseArtifactFingerprint(
            residual_work_fingerprint,
            static_cast<std::uint8_t>(
                declaration.source.applicability == systems::EnergyChannelApplicability::Produced ? 0u : 1u));
        mixConservativePhaseArtifactFingerprint(residual_work_fingerprint, declaration.operator_tag);
        mixConservativePhaseArtifactFingerprint(residual_work_fingerprint, declaration.source.owner);
    }
    systems::requireWordConsensus(std::span<const std::uint64_t>(&residual_work_fingerprint, 1u), comm,
                                  texts.residual_declarations_differ);
    const std::uint64_t coverage_present = boundary_coverage.has_value() ? 1u : 0u;
    systems::requireWordConsensus(std::span<const std::uint64_t>(&coverage_present, 1u), comm,
                                  texts.coverage_presence_differs);
    // The words of the coverage the balance reads: 1 for each required inapplicable channel that is NotApplicable
    // and 0 otherwise, each required fact, and the owner.
    std::uint64_t coverage_fingerprint = 14695981039346656037ull;
    if (boundary_coverage.has_value()) {
        const auto& declared = *boundary_coverage;
        for (const auto& required : sources_.requirements->inapplicable_coverage) {
            mixConservativePhaseArtifactFingerprint(
                coverage_fingerprint,
                static_cast<std::uint8_t>(declared.applicability(required.first) ==
                                                  systems::EnergyChannelApplicability::NotApplicable
                                              ? 1u
                                              : 0u));
        }
        for (const auto& required : sources_.requirements->coverage_facts) {
            mixConservativePhaseArtifactFingerprint(coverage_fingerprint, declared.fact(required.first));
        }
        mixConservativePhaseArtifactFingerprint(coverage_fingerprint, declared.owner);
    }
    systems::requireWordConsensus(std::span<const std::uint64_t>(&coverage_fingerprint, 1u), comm,
                                  texts.coverage_differs);
    evaluate_residual_work = residual_work_count != 0u && energy_law_evaluated;
    complete_balance_available = has_functional && evaluate_residual_work && boundary_coverage.has_value();
    if (evaluate_residual_work) {
        // For the support the host holds now; a support installed for an attempt marks it stale
        // (onSupportInstalled).
        residual_work_scratch =
            context_.sim.backend->createVector(context_.sim.fe_system->dofHandler().getNumDofs());
        if (!residual_work_scratch) {
            throw std::runtime_error(texts.scratch_allocation);
        }
    } else if (residual_work_count != 0u) {
        RecordValues values;
        values.set("scheme", context_.transient_scheme.canonical_name)
            .set("temporal_order", context_.sim.fe_system->temporalOrder())
            .set("unevaluated_run", std::string(unevaluated_run_reason_));
        logRecord(renderRecord(*sources_.layouts.residual_work_not_evaluated, values, true));
    }
    initial_baseline_recorded = !has_functional;
}

timestepping::StepHook EnergyBalanceStepParticipant::hooks() const noexcept
{
    if (evaluate_residual_work) {
        return timestepping::StepHook::CandidateStage | timestepping::StepHook::SupportInstalled;
    }
    // Without an endpoint stage the attempt's level is the observed one.
    if (energy_law_evaluated && !context_.transient_scheme.stage_capabilities.endpoint_stage) {
        return timestepping::StepHook::CandidateStage;
    }
    return timestepping::StepHook::None;
}

bool EnergyBalanceStepParticipant::attemptEvaluated() const noexcept
{
    return evaluate_residual_work && attempt_energy_law.has_value();
}

void EnergyBalanceStepParticipant::onSupportInstalled(const timestepping::SupportInstallation&)
{
    residual_work_scratch_stale_ = true;
}

void EnergyBalanceStepParticipant::onCandidateStage(const timestepping::CandidateStageObservation& observation)
{
    const auto& texts = sources_.texts;
    const auto& comm = context_.active_comm;
    auto& system = *context_.sim.fe_system;
    auto& history = *context_.sim.time_history;
    const auto& scheme = context_.transient_scheme;
    const auto& level = observation.time_level;
    // An integrator without an endpoint stage issues the attempt's level at its observation: the converged
    // operator's stage.  The time loop numbers the attempts of a step from zero, the participant from one.
    if (attempt_energy_law.has_value() && attempt_time_level.has_value() &&
        attempt_time_level->status != timestepping::AttemptTimeLevelStatus::Resolved) {
        attempt_time_level = timestepping::resolveAttemptTimeLevel(
            scheme.stage_capabilities, scheme.stage_record_name, system.temporalOrder(), history,
            static_cast<int>(attempt) - 1, &level);
        if (attempt_time_level->status != timestepping::AttemptTimeLevelStatus::Resolved) {
            throw std::logic_error("EnergyBalanceStepParticipant: the observed level is not the level of the "
                                   "attempt the participant counts.");
        }
    }
    // The start rate the stage read, which the law's terms on the declared quadratic quantity read at the step's
    // start.
    attempt_start_rate_.clear();
    if (attempt_energy_law.has_value() && observation.start_rate_vector != nullptr) {
        systems::SystemStateView start_rate;
        start_rate.u_vector = observation.start_rate_vector;
        attempt_start_rate_ = systems::captureFeOrderedVectorCollectively(start_rate, comm);
    }
    // An attempt for which the integrator issues no law is not evaluated (recorded at its start).
    if (!attemptEvaluated()) {
        return;
    }
    const auto expected_size = system.dofHandler().getNumDofs();
    if (residual_work_scratch_stale_) {
        // A support installed for the attempt replaced the layout the scratch is sized to, even when the new layout
        // happens to have the same size.
        std::exception_ptr failure;
        try {
            residual_work_scratch = context_.sim.backend->createVector(expected_size);
        } catch (...) {
            failure = std::current_exception();
        }
        systems::requireCollectivePhasePreparation(failure, comm, texts.stage_scratch_phase);
        residual_work_scratch_stale_ = false;
    }
    // The attempt's energy law is sampled where the level the integrator issued states the operator evaluated; the
    // observation holds the state, the rate and the stage stamp.  A level that lists evaluation samples is assembled
    // per sample with the sample's integrator, each sample's state rebuilt from the attempt's start state and the
    // observed end state, so its own stage must be the attempt's end state.
    const auto& samples = level.evaluation_samples;
    const bool integration_ready =
        attempt_integration.has_value() &&
        (samples.empty() ? attempt_integration->integrator != nullptr
                         : attempt_integration->sample_integrators.size() == samples.size() &&
                               timestepping::timeLevelStateIsAttemptEnd(level));
    const bool local_stage_ready =
        integration_ready && timestepping::energyLawMatchesTimeLevel(*attempt_energy_law, level) &&
        timestepping::candidateStageIssuedLevelReady(observation, expected_size, scheme.stage_capabilities) &&
        systems::record_support::operatorStageBaseGeometryMatches(*level.expected_stage_geometry,
                                                                  system.meshAccess()) &&
        residual_work_scratch != nullptr && residual_work_scratch->size() == expected_size &&
        !pending_residual_work.has_value();
    if (systems::collectiveAnyTrue(!local_stage_ready, comm)) {
        if (!local_stage_ready) {
            throw std::runtime_error(texts.stage_not_ready);
        }
        throw std::runtime_error(texts.stage_not_ready_elsewhere);
    }

    // The view the attempt's operator was solved at, as the observation states it.
    const timestepping::CandidateStageStateView stage_view(observation, history, system);
    const systems::SystemStateView& stage_state = stage_view.view();

    // The pairing of one declared operator's residual, assembled through @p transient at @p view, with @p state
    // (collective).
    const auto constrained_dofs = system.constraints().getConstrainedDofs();
    const auto pairing_at = [&](const systems::ResidualWorkDeclaration& declaration,
                                systems::TransientSystem& transient, const systems::SystemStateView& view,
                                const backends::GenericVector& state) {
        std::exception_ptr local_assembly_failure;
        try {
            residual_work_scratch->zero();
            auto residual_view = residual_work_scratch->createAssemblyView();
            if (!residual_view) {
                throw std::runtime_error(texts.assembly_view);
            }
            systems::AssemblyRequest request;
            request.op = declaration.operator_tag;
            request.want_vector = true;
            request.suppress_constraint_inhomogeneity = true;
            request.suppress_auxiliary_coupling_assembly = true;
            request.is_nonlinear_iteration = true;
            const auto assembled = transient.assemble(request, view, nullptr, residual_view.get());
            if (!assembled.success) {
                throw std::runtime_error(texts.operator_assembly + " '" + declaration.operator_tag +
                                         "' failed assembly: " + assembled.error_message);
            }
            backends::zeroVectorEntries(constrained_dofs, *residual_work_scratch, kResidualProjectionViewName);
        } catch (...) {
            local_assembly_failure = std::current_exception();
        }
        systems::requireCollectivePhasePreparation(local_assembly_failure, comm, texts.assembly_phase);

        double pairing = 0.0;
        std::exception_ptr local_pairing_failure;
        try {
            pairing = static_cast<double>(residual_work_scratch->dot(state));
            if (!std::isfinite(pairing)) {
                throw std::overflow_error(texts.pairing_not_finite);
            }
        } catch (...) {
            local_pairing_failure = std::current_exception();
        }
        systems::requireCollectivePhasePreparation(local_pairing_failure, comm, texts.pairing_phase);
        systems::requireCoefficientWordConsensus(std::span<const Real>(&pairing, 1u), comm, texts.pairing_differs);
        return pairing;
    };

    const auto& law = *attempt_energy_law;
    std::vector<systems::ResidualWorkPairing> pairings;
    pairings.reserve(residual_work_declarations.size());
    if (samples.empty()) {
        // Each residual is assembled with the attempt's integrator at the observed level's own stage.
        systems::TransientSystem attempt_transient(system, attempt_integration->integrator);
        for (const auto& declaration : residual_work_declarations) {
            const bool produced = declaration.source.applicability == systems::EnergyChannelApplicability::Produced;
            double residual_state_pairing = 0.0;
            if (produced) {
                // The pairing's step mean under the attempt's energy law: each pairing term reads the pairing at its
                // stage; this attempt computed it at the observed level's own stage.
                const double stage_pairing =
                    pairing_at(declaration, attempt_transient, stage_state, *observation.state_vector);
                residual_state_pairing = analysis::lawSampleSum(
                    law, level.step_start_time, analysis::LawSampleWeighting::StepMean,
                    [&](const timestepping::EnergyPairingTerm& term, double) {
                        if (std::bit_cast<std::uint64_t>(term.time_fraction) !=
                            std::bit_cast<std::uint64_t>(level.stage_fraction)) {
                            throw std::logic_error("lawSampleSum: no value for a pairing term of the attempt's law");
                        }
                        return stage_pairing;
                    });
            }
            pairings.push_back(systems::ResidualWorkPairing{
                .declaration = declaration,
                .residual_state_pairing = residual_state_pairing,
            });
        }
    } else {
        // Each sample's residual as the solve adds it: assembled with the sample's integrator, whose time-derivative
        // and other terms carry the sample's stage weights, at the sample's state, and paired with that state.  The
        // other-term weight of a sample is the law's step-mean weight of its pairing term
        // (timestepping::energyLawMatchesTimeLevel), so the step mean is the sum of the samples' pairings in sample
        // order.  A sample other than the own stage takes the state operatorStageStateAtStage rebuilds from the
        // attempt's start state and the observed end state, and the bordered values the same way from the committed
        // and the observed ones.
        const auto own = systems::ownStageSampleIndex(level);
        std::vector<std::unique_ptr<backends::GenericVector>> sample_states(samples.size());
        std::vector<std::vector<Real>> sample_bordered(samples.size());
        std::exception_ptr local_sample_failure;
        try {
            for (std::size_t k = 0; k < samples.size(); ++k) {
                if (own.has_value() && *own == k) {
                    continue;
                }
                const auto sample_level = systems::operatorStageSampleLevel(level, k);
                auto sample_state = context_.sim.backend->createVector(expected_size);
                if (!sample_state) {
                    throw std::runtime_error(texts.scratch_allocation);
                }
                timestepping::operatorStageStateAtStage(sample_level, history.uPrevSpan(),
                                                        observation.state_vector->localSpan(),
                                                        sample_state->localSpan());
                sample_states[k] = std::move(sample_state);
                sample_bordered[k].resize(observation.bordered_stage_values.size());
                timestepping::operatorStageStateAtStage(sample_level, system.borderedGlobalCommittedValues(),
                                                        observation.bordered_stage_values, sample_bordered[k]);
            }
        } catch (...) {
            local_sample_failure = std::current_exception();
        }
        systems::requireCollectivePhasePreparation(local_sample_failure, comm, texts.assembly_phase);
        std::vector<std::vector<double>> sample_pairings(residual_work_declarations.size());
        for (std::size_t k = 0; k < samples.size(); ++k) {
            const bool own_stage = own.has_value() && *own == k;
            std::optional<timestepping::CandidateStageStateView> sample_view;
            if (!own_stage) {
                sample_view.emplace(observation, k, *sample_states[k], sample_bordered[k], history, system);
            }
            const auto& view = own_stage ? stage_state : sample_view->view();
            const auto& state = own_stage ? *observation.state_vector : *sample_states[k];
            systems::TransientSystem sample_transient(system, attempt_integration->sample_integrators[k]);
            for (std::size_t d = 0; d < residual_work_declarations.size(); ++d) {
                const auto& declaration = residual_work_declarations[d];
                if (declaration.source.applicability == systems::EnergyChannelApplicability::Produced) {
                    sample_pairings[d].push_back(pairing_at(declaration, sample_transient, view, state));
                }
            }
        }
        for (std::size_t d = 0; d < residual_work_declarations.size(); ++d) {
            const auto& declaration = residual_work_declarations[d];
            const bool produced = declaration.source.applicability == systems::EnergyChannelApplicability::Produced;
            pairings.push_back(systems::ResidualWorkPairing{
                .declaration = declaration,
                .residual_state_pairing = produced ? systems::sumInOrder(sample_pairings[d]) : 0.0,
            });
        }
    }

    // Where the level's state is the attempt's end state, the residuals were evaluated on the live converged state;
    // a captured stage is the converged operator's state, which the integrator maps to the end state afterwards, so
    // the work is bound to the end state when it is accepted (bindAcceptedEndpoint).
    const bool at_end_state = timestepping::timeLevelStateIsAttemptEnd(level);
    const auto candidate_solution = systems::captureFeOrderedVectorCollectively(stage_state, comm);
    std::vector<Real> live_solution;
    if (at_end_state) {
        live_solution = systems::captureFeOrderedVectorCollectively(history.u(), comm);
    }
    const auto candidate_state_revision = collectiveLevelSetMaintenanceAlgebraicRevision(candidate_solution, comm);
    if (at_end_state) {
        systems::requireEndpointUnchanged(candidate_state_revision, live_solution, comm,
                                          kMaintenanceAlgebraicRevisionDivergenceText, texts.stage_not_live.c_str());
    }
    const auto& residual_work_record = *sources_.residual_work_record;
    const auto works =
        systems::evaluateResidualStepWork(pairings, residual_work_names_, level.dt, residual_work_record.subject);
    pending_residual_work.emplace(StagedResidualWork{
        .step = level.prospective_accepted_step,
        .attempt_index = static_cast<int>(level.prospective_attempt),
        .time = level.step_end_time,
        .dt = level.dt,
        .algebraic_state_revision = candidate_state_revision,
        .endpoint_state_revision = at_end_state ? candidate_state_revision : 0u,
        .pairings = std::move(pairings),
        .channels = Row(works.begin(), works.end()),
        .time_level = level,
    });
    const auto& staged = *pending_residual_work;
    rank_log::setRecordConsolePrecision();
    RecordValues values;
    values.set("step", staged.step)
        .set("attempt_index", staged.attempt_index)
        .set("time", staged.time)
        .set("dt", staged.dt)
        .set("algebraic_state_revision", staged.algebraic_state_revision);
    auto names = residualWorkValueNames(*sources_.maintenance);
    for (std::size_t i = 0; i < names.size(); ++i) {
        values.set(names[i], *staged.channels[i]);
    }
    values.setNames(sources_.maintenance->residual_work_list, std::move(names));
    logRecord(renderRecord(*sources_.layouts.residual_work_staged, values, true));
}

namespace {

/// The FE-ordered values of @p vector on every rank (collective).
std::vector<Real> feOrdered(const backends::GenericVector& vector, const systems::CollectiveCommunicator& comm)
{
    systems::SystemStateView view;
    view.u_vector = &vector;
    return systems::captureFeOrderedVectorCollectively(view, comm);
}

/// @p law's levels from @p state_at(L) for states lag 0..deepest and, when the law reads rates, @p rate_at(L) for
/// rates lag 0..deepest (an unavailable rate an empty vector), the newest last.
template <class StateAt, class RateAt>
analysis::EnergyStateSequence lawLevels(const timestepping::DiscreteEnergyLaw& law, const StateAt& state_at,
                                        const RateAt& rate_at)
{
    const int state_lag = std::max(1, law.deepestLag(timestepping::EnergyLevelKind::State));
    const int rate_lag = law.deepestLag(timestepping::EnergyLevelKind::Rate);
    const int deepest = std::max(state_lag, rate_lag);
    analysis::EnergyStateSequence levels;
    levels.states.resize(static_cast<std::size_t>(deepest) + 1u);
    for (int lag = 0; lag <= state_lag; ++lag) {
        levels.states[static_cast<std::size_t>(deepest - lag)] = state_at(lag);
    }
    if (rate_lag >= 0) {
        levels.rates.resize(levels.states.size());
        for (int lag = 0; lag <= rate_lag; ++lag) {
            levels.rates[static_cast<std::size_t>(deepest - lag)] = rate_at(lag);
        }
    }
    return levels;
}

} // namespace

InterfaceStageLawLevels EnergyBalanceStepParticipant::candidateLawLevels(const timestepping::TimeHistory& h) const
{
    InterfaceStageLawLevels out;
    if (!attempt_energy_law.has_value()) {
        return out;
    }
    const auto& comm = context_.active_comm;
    out.law = &*attempt_energy_law;
    out.levels = lawLevels(
        *attempt_energy_law,
        [&](int lag) { return feOrdered(lag == 0 ? h.u() : h.uPrevK(lag), comm); },
        [&](int lag) {
            if (lag == 0) {
                return feOrdered(h.uDot(), comm);
            }
            return lag == 1 ? attempt_start_rate_ : std::vector<Real>{};
        });
    return out;
}

analysis::EnergyStateSequence EnergyBalanceStepParticipant::acceptedLawLevels(const timestepping::TimeHistory& h) const
{
    const auto& comm = context_.active_comm;
    return lawLevels(
        *attempt_energy_law,
        [&](int lag) { return feOrdered(lag == 0 ? h.u() : h.uPrevK(lag + 1), comm); },
        [&](int lag) {
            if (lag == 0) {
                return feOrdered(h.uDot(), comm);
            }
            return lag == 1 ? attempt_start_rate_ : std::vector<Real>{};
        });
}

void EnergyBalanceStepParticipant::requireNoResidualWorkStageAtStepStart() const
{
    if (evaluate_residual_work && pending_residual_work.has_value()) {
        throw std::logic_error(sources_.texts.stage_survived_attempt);
    }
}

void EnergyBalanceStepParticipant::beginAttempt(const timestepping::TimeHistory& h)
{
    if (!attempt_step.has_value() || *attempt_step != h.stepIndex()) {
        attempt_step = h.stepIndex();
        attempt = 1u;
    } else {
        if (attempt == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error(sources_.texts.attempt_overflow);
        }
        ++attempt;
    }
    const auto& scheme = context_.transient_scheme;
    attempt_energy_law.reset();
    if (energy_law_evaluated) {
        auto issued = scheme.integration_source.energyLaw(h);
        attempt_energy_law = std::move(issued.law);
        if (evaluate_residual_work && !attempt_energy_law.has_value()) {
            // The attempt is not evaluated: it stages no residual work and begins no balance, and the next balance
            // reports the broken chain.
            rank_log::setRecordConsolePrecision();
            RecordValues values;
            values.set("step", h.stepIndex() + 1)
                .set("attempt", attempt)
                .set("energy_law_absence", std::string(timestepping::energyLawAbsenceName(issued.absence)));
            logRecord(renderRecord(*sources_.layouts.residual_work_not_evaluated_attempt, values, true));
        }
    }
    if (attemptEvaluated()) {
        // A step whose levels list evaluation samples has no one integrator: the solve assembles the residual it adds
        // at each sample with that sample's integrator.
        const auto& source = scheme.integration_source;
        attempt_integration =
            source.listsSamples(h.stepIndex()) ? source.sampleIntegration(h.stepIndex()) : source.integration(h);
    } else {
        attempt_integration.reset();
    }
    attempt_time_level = timestepping::resolveAttemptTimeLevel(scheme.stage_capabilities, scheme.stage_record_name,
                                                               context_.sim.fe_system->temporalOrder(), h,
                                                               static_cast<int>(attempt), nullptr);
}

void EnergyBalanceStepParticipant::recordInitialBaseline(timestepping::TimeHistory& h)
{
    if (!initial_baseline_recorded) {
        if (h.stepIndex() < 0) {
            throw std::runtime_error(sources_.texts.baseline_step_negative);
        }
        const auto initial_solution = systems::captureFeOrderedVectorCollectively(h.u(), context_.active_comm);
        recordInitialFunctionalGroups(*context_.sim.fe_system, static_cast<std::uint64_t>(h.stepIndex()),
                                      static_cast<Real>(h.time()),
                                      std::span<const Real>(initial_solution.data(), initial_solution.size()),
                                      energy_law_evaluated, context_.current_extension_map_revision(),
                                      *sources_.coverage_texts);
        initial_baseline_recorded = true;
    }
}

void EnergyBalanceStepParticipant::requireStagedResidualWorkForAcceptance(const timestepping::TimeHistory& h,
                                                                          std::uint64_t step_acceptance_attempt)
{
    if (attemptEvaluated()) {
        const auto [minimum_stage_present, maximum_stage_present] =
            systems::collectiveMinMaxUint64(pending_residual_work.has_value() ? 1u : 0u, context_.active_comm);
        if (minimum_stage_present != 1u || maximum_stage_present != 1u) {
            throw std::runtime_error(sources_.texts.acceptance_stage_missing);
        }
        const auto& stage = *pending_residual_work;
        if (stage.step != static_cast<std::uint64_t>(h.stepIndex() + 1) || stage.attempt_index < 0 ||
            static_cast<std::uint64_t>(stage.attempt_index + 1) != step_acceptance_attempt ||
            stage.time != h.attemptEndTime() || stage.dt != h.dt() || stage.algebraic_state_revision == 0u) {
            throw std::logic_error(sources_.texts.acceptance_stage_mismatch);
        }
    }
}

void EnergyBalanceStepParticipant::requireStagedResidualWorkAtCommitReady(const timestepping::TimeHistory& h,
                                                                          std::uint64_t step_acceptance_attempt)
{
    if (attemptEvaluated()) {
        const auto [minimum_stage_present, maximum_stage_present] =
            systems::collectiveMinMaxUint64(pending_residual_work.has_value() ? 1u : 0u, context_.active_comm);
        if (minimum_stage_present != 1u || maximum_stage_present != 1u ||
            pending_residual_work->step != static_cast<std::uint64_t>(h.stepIndex() + 1) ||
            static_cast<std::uint64_t>(pending_residual_work->attempt_index + 1) != step_acceptance_attempt) {
            throw std::logic_error(sources_.texts.commit_ready_stage_mismatch);
        }
    }
}

void EnergyBalanceStepParticipant::discardCandidate()
{
    if (pending_residual_work.has_value()) {
        rank_log::setRecordConsolePrecision();
        RecordValues values;
        values.set("step", pending_residual_work->step).set("attempt_index", pending_residual_work->attempt_index);
        values.setNames(sources_.maintenance->residual_work_list, residualWorkValueNames(*sources_.maintenance));
        logRecord(renderRecord(*sources_.layouts.residual_work_discarded, values, true));
        pending_residual_work.reset();
    }
}

void EnergyBalanceStepParticipant::requireAcceptedResidualWorkStage(const timestepping::TimeHistory& h)
{
    if (attemptEvaluated()) {
        const auto [minimum_stage_present, maximum_stage_present] =
            systems::collectiveMinMaxUint64(pending_residual_work.has_value() ? 1u : 0u, context_.active_comm);
        if (minimum_stage_present != 1u || maximum_stage_present != 1u ||
            pending_residual_work->step != static_cast<std::uint64_t>(h.stepIndex()) ||
            pending_residual_work->time != h.time() || pending_residual_work->dt != h.dt()) {
            throw std::logic_error(sources_.texts.accepted_stage_mismatch);
        }
    }
}

void EnergyBalanceStepParticipant::bindAcceptedEndpoint(timestepping::TimeHistory& h)
{
    if (has_functional) {
        const auto& comm = context_.active_comm;
        const auto endpoint_solution = systems::captureFeOrderedVectorCollectively(h.u(), comm);
        pending_pre_maintenance_endpoint_state_revision =
            collectiveLevelSetMaintenanceAlgebraicRevision(endpoint_solution, comm);
        // A residual work evaluated at a stage off the attempt's end state belongs to this end state.
        if (pending_residual_work.has_value() && pending_residual_work->endpoint_state_revision == 0u) {
            pending_residual_work->endpoint_state_revision = pending_pre_maintenance_endpoint_state_revision;
        }
        // The accepted attempt's step: the one beginAttempt held (acceptStep has advanced the history's index).
        const int attempt_step_index = attempt_step.has_value() ? *attempt_step : h.stepIndex() - 1;
        const bool attempt_evaluated = interfaceStageEvaluatedAtStep(
            interface_stage_need_, context_.transient_scheme.stage_capabilities,
            context_.transient_scheme.integration_source, attempt_step_index);
        functionalGroupHistory(*context_.sim.fe_system)
            .bindPendingStagesToEndpoint(endpoint_solution, pending_pre_maintenance_endpoint_state_revision, comm,
                                         attempt_evaluated);
    }
}

void EnergyBalanceStepParticipant::recordAcceptedStepMaintenanceAccount(
    const timestepping::TimeHistory& h, const MaintenanceSubstageLedger& maintenance_ledger,
    std::size_t pending_accepted_attempt_begin, std::size_t pending_accepted_row_begin,
    std::uint64_t step_acceptance_attempt)
{
    if (!has_functional) {
        return;
    }
    const auto& texts = sources_.texts;
    const auto& schema = *sources_.maintenance;
    const auto& accepted_attempts = maintenance_ledger.acceptedAttempts();
    if (pending_accepted_attempt_begin > accepted_attempts.size()) {
        throw std::logic_error(texts.account_attempts_outside);
    }
    const auto& accepted_rows = maintenance_ledger.acceptedRows();
    if (pending_accepted_row_begin > accepted_rows.size()) {
        throw std::logic_error(texts.account_rows_outside);
    }
    pending_step_account = accumulateMaintenanceStepAccount(
        schema, std::span<const MaintenanceLedgerAttempt>(accepted_attempts).subspan(pending_accepted_attempt_begin),
        std::span<const MaintenanceSubstageRow>(accepted_rows).subspan(pending_accepted_row_begin));
    if (!pending_step_account.has_value()) {
        return;
    }
    const auto& account = *pending_step_account;
    if (account.step != static_cast<std::uint64_t>(h.stepIndex()) ||
        account.attempt != std::max<std::uint64_t>(1u, step_acceptance_attempt) || account.time != h.time() ||
        account.dt != h.dt()) {
        throw std::logic_error(texts.account_mismatch);
    }
    logMaintenanceStepAccount(schema, account);
    if (!account.post_transport.has_value()) {
        return;
    }
    const auto records = functionalGroupHistory(std::as_const(*context_.sim.fe_system)).history();
    const auto declaration_count = declarations.size();
    if (declaration_count == 0u || records.size() < declaration_count || h.stepIndex() <= 0) {
        throw std::logic_error(texts.preceding_group_incomplete);
    }
    // The preceding accepted group: its provenance, each record against its declaration, then its values by the
    // preceding group's readouts.
    const auto group = records.last(declaration_count);
    const auto& front = group.front();
    systems::EnergyBalanceEndpoint preceding{
        .accepted_step = front.stamp.step,
        .accepted_time = static_cast<double>(front.stamp.time),
        .state_revision = front.state_revision,
        .extension_map_revision = front.extension_map_revision,
    };
    if (preceding.accepted_step != static_cast<std::uint64_t>(h.stepIndex() - 1) || preceding.state_revision == 0u ||
        !systems::finiteValuesAgree(preceding.accepted_time, account.time - account.dt, 64.0)) {
        throw std::logic_error(texts.preceding_interval_mismatch);
    }
    const auto& source = sourceCatalogue(sources_.group_source);
    const auto& reader = sourceCatalogue(sources_.preceding_group);
    const auto rows = groupSourceRows(group, source);
    const auto required = channelPositions(source, sources_.group_record_channels);
    const auto owners = ownerPositions(reader, source);
    for (std::size_t index = 0u; index < declaration_count; ++index) {
        const auto& record = group[index];
        const auto& declaration = declarations[index];
        if (record.stamp.step != preceding.accepted_step || record.stamp.time != front.stamp.time ||
            record.state_revision != preceding.state_revision ||
            record.extension_map_revision != preceding.extension_map_revision ||
            record.declaration.interface.interface_marker != declaration.interface.interface_marker ||
            functionalGroupContentKey(record.declaration) != functionalGroupContentKey(declaration) ||
            !holdsFinite(rows[index], required) || record.geometry_revision.snapshot_revision_key == 0u ||
            record.cut_topology_revision == 0u ||
            holdsAll(rows[index], owners) != ((declaration.switches & sources_.owner_switch) != 0u)) {
            throw std::logic_error(texts.preceding_record_inconsistent);
        }
    }
    Row preceding_row;
    try {
        preceding_row = readGroup(reader, source, rows);
    } catch (const std::invalid_argument& error) {
        throw std::logic_error(error.what());
    }
    if (const auto failure = readFlagsFailure(reader, preceding_row, texts.preceding_owner)) {
        throw std::logic_error(*failure);
    }
    std::optional<int> owner_marker;
    for (std::size_t index = 0u; index < declaration_count && !owners.empty(); ++index) {
        if (rows[index][owners.front()].has_value()) {
            owner_marker = group[index].declaration.interface.interface_marker;
            break;
        }
    }
    setGroupRevisionSets(group, preceding);
    std::vector<std::pair<std::string, std::optional<Real>>> preceding_values;
    preceding_values.reserve(reader.channels.size());
    for (std::size_t j = 0; j < reader.channels.size(); ++j) {
        preceding_values.emplace_back(reader.channels[j].name, preceding_row[j]);
    }
    pending_step_endpoint_channels = maintenanceStepEndpointChannels(schema, account, preceding_values);
    auto& endpoint_channels = *pending_step_endpoint_channels;
    endpoint_channels.set("owner_interface_marker", owner_marker);
    if (attemptEvaluated()) {
        if (!pending_residual_work.has_value() || !account.maintenance_start.has_value()) {
            throw std::logic_error(texts.residual_chain_missing);
        }
        const auto& stage = *pending_residual_work;
        if (stage.step != account.step || stage.attempt_index < 0 ||
            static_cast<std::uint64_t>(stage.attempt_index + 1) != account.attempt || stage.time != account.time ||
            stage.dt != account.dt ||
            stage.endpoint_state_revision != account.maintenance_start->algebraic_state_revision) {
            throw std::logic_error(texts.residual_chain_mismatch);
        }
        // The residual works by name, in the order of the residual-work record's channels.
        const auto names = endpoint_channels.names(schema.residual_work_list);
        for (std::size_t index = 0u; index < names.size(); ++index) {
            endpoint_channels.set(names[index], stage.channels[index]);
        }
    }
    logAccountEndpointChannels(sources_, account, endpoint_channels, preceding, declaration_count);
}

void EnergyBalanceStepParticipant::publishAcceptedEnergy(timestepping::TimeHistory& h)
{
    const auto& texts = sources_.texts;
    const auto& comm = context_.active_comm;
    auto& system = *context_.sim.fe_system;
    bool accepted_balance_connected = false;
    if (has_functional) {
        const auto accepted_extension_map_revision = context_.current_extension_map_revision();
        const auto accepted_state_solution = systems::captureFeOrderedVectorCollectively(h.u(), comm);
        std::vector<Real> previous_endpoint_solution;
        std::optional<analysis::EnergyStateSequence> law_levels;
        if (attempt_energy_law.has_value()) {
            // The state one lag back (after acceptance, lag L is history slot L + 1); the history must hold the
            // law's deepest state.
            const int deepest = attempt_energy_law->deepestLag(timestepping::EnergyLevelKind::State) + 1;
            if (h.historyDepth() < deepest) {
                throw std::runtime_error(texts.previous_state_missing);
            }
            previous_endpoint_solution = systems::captureFeOrderedVectorCollectively(h.uPrevK(2), comm);
            // A law that reads more than the two newest states, or rates, at a level whose own stage is the
            // attempt's end state reads its recorded levels; the two newest states are the record's default.
            const bool own_stage_at_end = attempt_time_level.has_value() &&
                                          attempt_time_level->status == timestepping::AttemptTimeLevelStatus::Resolved &&
                                          timestepping::timeLevelStateIsAttemptEnd(attempt_time_level->level);
            if (own_stage_at_end &&
                (deepest > 2 || attempt_energy_law->deepestLag(timestepping::EnergyLevelKind::Rate) >= 0)) {
                law_levels = acceptedLawLevels(h);
            }
        }
        const auto accepted_state_revision =
            collectiveLevelSetMaintenanceAlgebraicRevision(accepted_state_solution, comm);
        if (pending_step_account.has_value()) {
            const auto& account = *pending_step_account;
            const bool maintenance_endpoint_available = account.maintenance_end.has_value();
            const auto maintenance_endpoint_revision =
                maintenance_endpoint_available ? account.maintenance_end->algebraic_state_revision : 0u;
            const bool matches =
                maintenance_endpoint_available && maintenance_endpoint_revision == accepted_state_revision;
            rank_log::setRecordConsolePrecision();
            RecordValues values;
            values.set("step", h.stepIndex())
                .set("attempt", account.attempt)
                .set("maintenance_endpoint_available", maintenance_endpoint_available)
                .set("maintenance_endpoint_algebraic_state_revision", maintenance_endpoint_revision)
                .set("accepted_endpoint_algebraic_state_revision", accepted_state_revision)
                .set("accepted_endpoint_matches_maintenance_end", matches)
                .set("subsequent_state_change_requires_separate_work", maintenance_endpoint_available && !matches);
            logRecord(renderRecord(*sources_.layouts.endpoint_connection, values, true));
        }
        bool endpoint_difference_work_bound = true;
        // The accepted attempt's level, and its energy law where the participant holds one: the level must be
        // resolved where the endpoint-difference gate reads it, beside a held law.
        FE_ASSERT(!attempt_energy_law ||
                  (attempt_time_level.has_value() &&
                   attempt_time_level->status == timestepping::AttemptTimeLevelStatus::Resolved));
        const auto accepted_records = recordAcceptedFunctionalGroups(
            system,
            FunctionalGroupEndpoint{
                .stamp = {.step = static_cast<std::uint64_t>(h.stepIndex()), .time = h.time(), .dt = h.dt()},
                .pre_maintenance_state_revision = pending_pre_maintenance_endpoint_state_revision,
                .state_revision = accepted_state_revision,
                .extension_map_revision = accepted_extension_map_revision,
                .level = attempt_time_level.has_value() ? &attempt_time_level->level : nullptr,
                .law = attempt_energy_law ? &*attempt_energy_law : nullptr,
                .law_levels = law_levels.has_value() ? &*law_levels : nullptr},
            functionalGroupHistory(system).pendingStages(),
            std::span<const Real>(accepted_state_solution.data(), accepted_state_solution.size()),
            std::span<const Real>(previous_endpoint_solution.data(), previous_endpoint_solution.size()),
            *sources_.coverage_texts, &endpoint_difference_work_bound);
        if (!endpoint_difference_work_bound) {
            // The ledger cannot telescope across an unbound endpoint-difference work record; it reports every later
            // record as lacking a complete preceding history.
            history_contiguous = false;
        }
        if (pending_step_account.has_value() && pending_step_account->maintenance_end.has_value()) {
            const auto declaration_count = declarations.size();
            if (declaration_count == 0u || accepted_records.size() != declaration_count) {
                throw std::logic_error(texts.current_group_incomplete);
            }
            const auto& maintenance_end = *pending_step_account->maintenance_end;
            const auto& schema = *sources_.maintenance;
            const auto& source = sourceCatalogue(sources_.group_source);
            const auto& reader = sourceCatalogue(sources_.current_group);
            const auto rows = groupSourceRows(accepted_records, source);
            const auto required = channelPositions(source, sources_.group_record_channels);
            const auto owners = ownerPositions(reader, source);
            for (std::size_t index = 0u; index < declaration_count; ++index) {
                const auto& record = accepted_records[index];
                const auto& declaration = declarations[index];
                if (record.declaration.interface.interface_marker != declaration.interface.interface_marker ||
                    !holdsFinite(rows[index], required) || record.cut_topology_revision == 0u ||
                    holdsAll(rows[index], owners) != ((declaration.switches & sources_.owner_switch) != 0u)) {
                    throw std::logic_error(texts.current_record_unpaired);
                }
            }
            Row current;
            try {
                current = readGroup(reader, source, rows);
            } catch (const std::invalid_argument& error) {
                throw std::logic_error(error.what());
            } catch (const std::overflow_error& error) {
                throw std::logic_error(error.what());
            }
            if (const auto failure = readFlagsFailure(reader, current, texts.current_owner)) {
                throw std::logic_error(*failure);
            }
            // Each channel against the maintenance end's channel of the same name.
            const std::size_t channel_count = reader.channels.size();
            Row maintained(channel_count);
            for (std::size_t j = 0; j < channel_count; ++j) {
                maintained[j] = maintenance_end.values[channelPosition(schema.endpoint, reader.channels[j].name)];
                if (current[j].has_value() != maintained[j].has_value()) {
                    throw std::logic_error(texts.current_coverage_inconsistent);
                }
            }
            std::vector<double> changes(channel_count, 0.0);
            std::vector<bool> available(channel_count, false);
            for (std::size_t j = 0; j < channel_count; ++j) {
                available[j] = current[j].has_value() && maintained[j].has_value();
                changes[j] = available[j] ? *current[j] - *maintained[j] : 0.0;
            }
            if (!std::all_of(changes.begin(), changes.end(), [](double value) { return std::isfinite(value); })) {
                throw std::overflow_error(texts.current_change_not_finite);
            }
            systems::EnergyBalanceEndpoint current_endpoint{};
            setGroupRevisionSets(accepted_records, current_endpoint);
            const bool algebraic_revision_matches =
                maintenance_end.algebraic_state_revision == accepted_state_revision;
            const bool snapshot_revision_matches =
                maintenance_end.snapshot_set_revision == current_endpoint.snapshot_set_revision;
            const bool mesh_topology_revision_matches =
                maintenance_end.mesh_topology_set_revision == current_endpoint.mesh_topology_set_revision;
            const bool cut_topology_revision_matches =
                maintenance_end.cut_topology_set_revision == current_endpoint.cut_topology_set_revision;
            const bool extension_revision_matches =
                maintenance_end.extension_map_revision == accepted_extension_map_revision;
            // A match needs every change, and the change of every channel read by a readout zero (a derived
            // channel's change is left to its sum's rounding).
            const bool match_available =
                std::all_of(available.begin(), available.end(), [](bool present) { return present; });
            bool component_match = match_available;
            for (std::size_t j = 0; j < channel_count; ++j) {
                if (reader.channels[j].readout.has_value() && changes[j] != 0.0) {
                    component_match = false;
                }
            }
            const bool match = match_available && algebraic_revision_matches && snapshot_revision_matches &&
                               mesh_topology_revision_matches && cut_topology_revision_matches &&
                               extension_revision_matches && component_match;
            rank_log::setRecordConsolePrecision();
            RecordValues values;
            values.set("step", h.stepIndex())
                .set("attempt", pending_step_account->attempt)
                .set("maintenance_algebraic_state_revision", maintenance_end.algebraic_state_revision)
                .set("current_algebraic_state_revision", accepted_state_revision)
                .set("algebraic_revision_matches", algebraic_revision_matches)
                .set("maintenance_snapshot_set_revision", maintenance_end.snapshot_set_revision)
                .set("current_snapshot_set_revision", current_endpoint.snapshot_set_revision)
                .set("snapshot_revision_matches", snapshot_revision_matches)
                .set("maintenance_mesh_topology_set_revision", maintenance_end.mesh_topology_set_revision)
                .set("current_mesh_topology_set_revision", current_endpoint.mesh_topology_set_revision)
                .set("mesh_topology_revision_matches", mesh_topology_revision_matches)
                .set("maintenance_cut_topology_set_revision", maintenance_end.cut_topology_set_revision)
                .set("current_cut_topology_set_revision", current_endpoint.cut_topology_set_revision)
                .set("cut_topology_revision_matches", cut_topology_revision_matches)
                .set("maintenance_extension_map_revision", maintenance_end.extension_map_revision)
                .set("current_extension_map_revision", accepted_extension_map_revision)
                .set("extension_revision_matches", extension_revision_matches)
                .set("unclassified_post_maintenance_work_required", !match)
                .set("stored_energy_endpoint_match_available", match_available)
                .set("stored_energy_endpoint_match", match);
            for (std::size_t j = 0; j < channel_count; ++j) {
                values.set(reader.channels[j].name + "_change_available", static_cast<bool>(available[j]))
                    .set(reader.channels[j].name + "_change", changes[j]);
            }
            logRecord(renderRecord(*sources_.layouts.current_endpoint, values, true));
        }

        systems::EnergyBalanceCandidateBuilder build(ledger.catalogue());
        std::optional<systems::EnergyBalanceCandidate> candidate;
        const auto aggregation_prolongations = system.finalizedSmallCutAggregationProlongations();
        const auto aggregation_refresh_reports = system.completedSmallCutAggregationRefreshReports();
        const auto aggregation = constraints::classifyAcceptedAggregationProjection(
            aggregation_prolongations, aggregation_refresh_reports,
            std::span<const Real>(accepted_state_solution.data(), accepted_state_solution.size()),
            *sources_.aggregation_texts);
        const std::array<std::uint64_t, 5> aggregation_words{
            aggregation.present ? 1u : 0u, aggregation.neutral ? 1u : 0u, aggregation.rootless ? 1u : 0u,
            static_cast<std::uint64_t>(aggregation.rooted_row_count),
            static_cast<std::uint64_t>(aggregation.installed_pin_count)};
        systems::requireWordConsensus(aggregation_words, comm, texts.aggregation_differs);
        const std::array<Real, 1> aggregation_residual{aggregation.maximum_constraint_residual};
        systems::requireCoefficientWordConsensus(aggregation_residual, comm, texts.aggregation_differs);

        const auto records = functionalGroupHistory(std::as_const(system)).history();
        const auto declaration_count = declarations.size();
        const bool history_aligned =
            systems::acceptedGroupCount(records.size(), declaration_count).value_or(0u) >= 2u;
        build.require(history_aligned, "two_complete_accepted_functional_endpoints");
        if (history_aligned) {
            const auto previous_group_begin = records.size() - 2u * declaration_count;
            const auto current_group_begin = records.size() - declaration_count;
            std::array<Row, 1> before_rows;
            std::array<Row, 1> before_work_rows;
            std::array<Row, 1> after_rows;
            std::array<Row, 1> after_work_rows;
            const auto before = acceptedGroupBalanceEndpoint(records.subspan(previous_group_begin, declaration_count),
                                                             sources_, before_rows[0], before_work_rows[0]);
            const auto after = acceptedGroupBalanceEndpoint(records.subspan(current_group_begin, declaration_count),
                                                            sources_, after_rows[0], after_work_rows[0]);
            const auto& residual_work_record = *sources_.residual_work_record;
            std::array<Row, 1> residual_work_rows{Row(residual_work_record.channels.size())};
            systems::EndpointBalanceFacts facts{
                .transaction_id = transaction_sequence + 1u,
                .attempt = attempt,
                .preceding_history_complete = history_contiguous,
                .numerical_maintenance_absent =
                    !pending_step_account.has_value() ||
                    pending_step_account->modeled_energy_breakdown.numerical_maintenance_total.row_count == 0u,
                .aggregation_neutral = aggregation.neutral,
                .aggregation_rootless = aggregation.rootless,
            };
            if (pending_residual_work.has_value()) {
                residual_work_rows[0] = pending_residual_work->channels;
                facts.residual_work_state_revision = pending_residual_work->endpoint_state_revision;
                facts.residual_work_level = pending_residual_work->time_level;
                if (attempt_energy_law.has_value()) {
                    facts.evaluation_samples =
                        timestepping::energyLawEvaluationSamples(*attempt_energy_law, facts.residual_work_level);
                }
            }
            using State = systems::EnergyBalanceRecordState;
            const std::array<systems::EndpointRecordRead, 5> reads{{
                {State::Before, sources_.endpoint_record, before_rows},
                {State::PhysicalEndpoint, sources_.endpoint_record, after_rows},
                {State::After, sources_.endpoint_record, after_rows},
                {State::PhysicalEndpoint, sources_.endpoint_work_record, after_work_rows},
                {State::PhysicalEndpoint, &residual_work_record, residual_work_rows},
            }};
            RecordValues source_facts;
            source_facts.set(kStageEvaluatedGroupFact, has_stage_evaluated_group)
                .set(kAggregationPresentFact, aggregation.present);
            candidate = build.endpointBalance(*sources_.requirements, facts, before, after, reads, residual_work_record,
                                              residual_work_declarations, boundary_coverage, source_facts);
        }

        if (!candidate.has_value()) {
            const bool preceding_history_complete = history_contiguous;
            history_contiguous = false;
            const auto missing = build.missingRequirements();
            std::ostringstream missing_requirements;
            for (std::size_t index = 0; index < missing.size(); ++index) {
                if (index != 0u) {
                    missing_requirements << ',';
                }
                missing_requirements << missing[index];
            }
            rank_log::setRecordConsolePrecision();
            RecordValues values;
            values.set("step", h.stepIndex())
                .set("attempt", attempt)
                .set("preceding_history_complete", preceding_history_complete)
                .set("missing_requirement_count", missing.size())
                .set("missing_requirements", missing_requirements.str());
            setAggregationValues(values, aggregation);
            logRecord(renderRecord(*sources_.layouts.balance_unpublished, values, true));
        } else {
            auto balance = std::move(*candidate);
            const auto transaction_id = balance.metadata.transaction_id;
            ledger.beginAttempt(balance.metadata);
            ledger.stageBalance(std::move(balance.values), std::move(balance.sources), balance.inputs);
            ledger.commitAttempt();
            transaction_sequence = transaction_id;
            accepted_balance_connected = true;
            const auto& record = ledger.acceptedAttempts().back();
            rank_log::setRecordConsolePrecision();
            auto values = systems::energyBalanceRecordValues(ledger.catalogue(), record);
            setAggregationValues(values, aggregation);
            logRecord(renderRecord(*sources_.layouts.balance_accepted, values, true));
            logRecord(renderRecord(*sources_.layouts.balance_sources, values, true));
        }
    }
    if (pending_residual_work.has_value()) {
        const auto& stage = *pending_residual_work;
        const bool chain_start_available =
            pending_step_account.has_value() && pending_step_account->maintenance_start.has_value();
        const bool chain_start_matches =
            chain_start_available &&
            pending_step_account->maintenance_start->algebraic_state_revision == stage.endpoint_state_revision;
        const auto& endpoint_channels = pending_step_endpoint_channels;
        const auto& list = sources_.maintenance->residual_work_list;
        const bool endpoint_channels_complete =
            endpoint_channels.has_value() &&
            std::ranges::all_of(endpoint_channels->names(list), [&](const std::string& name) {
                return endpoint_channels->real(name).has_value();
            });
        rank_log::setRecordConsolePrecision();
        RecordValues values;
        values.set("step", stage.step)
            .set("attempt_index", stage.attempt_index)
            .set("time", stage.time)
            .set("dt", stage.dt)
            .set("algebraic_state_revision", stage.algebraic_state_revision)
            .set("maintenance_chain_start_available", chain_start_available)
            .set("maintenance_chain_start_matches", chain_start_matches)
            .set("physical_channel_connection_complete", endpoint_channels_complete)
            .set("complete_energy_record_connected", accepted_balance_connected);
        auto names = residualWorkValueNames(*sources_.maintenance);
        for (std::size_t i = 0; i < names.size(); ++i) {
            values.set(names[i], *stage.channels[i]);
        }
        values.setNames(list, std::move(names));
        logRecord(renderRecord(*sources_.layouts.residual_work_accepted, values, true));
        pending_residual_work.reset();
    }
}

void EnergyBalanceStepParticipant::recordRejectedAttempt(const timestepping::TimeHistory& h,
                                                         timestepping::StepRejectReason reason)
{
    const auto& texts = sources_.texts;
    if (complete_balance_available && history_contiguous) {
        const auto records = functionalGroupHistory(std::as_const(*context_.sim.fe_system)).history();
        const auto declaration_count = declarations.size();
        if (h.stepIndex() < 0 || systems::acceptedGroupCount(records.size(), declaration_count).value_or(0u) == 0u) {
            throw std::logic_error(texts.rejected_endpoint_missing);
        }
        Row before_row;
        Row before_work_row;
        const auto before =
            acceptedGroupBalanceEndpoint(records.last(declaration_count), sources_, before_row, before_work_row);
        const auto accepted_step = static_cast<std::uint64_t>(h.stepIndex());
        if (before.accepted_step != accepted_step ||
            !systems::finiteValuesAgree(before.accepted_time, h.time(), 64.0) || !attempt_step.has_value() ||
            *attempt_step != h.stepIndex() || attempt == 0u) {
            throw std::logic_error(texts.rejected_provenance);
        }
        if (transaction_sequence == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error(texts.transaction_overflow);
        }
        const auto ledger_reason = timestepping::energyBalanceRejectionReason(reason);
        if (!ledger_reason.has_value()) {
            throw std::invalid_argument(texts.rejection_reason_unknown);
        }
        // The time level of the rejected attempt; the time loop numbers the attempts of a step from zero, the ledger
        // from one.
        const auto& scheme = context_.transient_scheme;
        const auto attempt_level = timestepping::endpointTimeLevel(
            scheme.stage_capabilities, scheme.stage_record_name, context_.sim.fe_system->temporalOrder(), h,
            static_cast<int>(attempt - 1u));
        auto metadata = systems::unstagedAttemptMetadata(ledger.catalogue(), transaction_sequence + 1u, attempt,
                                                         attempt_level, before);
        const auto transaction_id = metadata.transaction_id;
        ledger.beginAttempt(std::move(metadata));
        ledger.rejectUnstagedAttempt(*ledger_reason);
        transaction_sequence = transaction_id;
        const auto& record = ledger.rejectedAttempts().back();
        rank_log::setRecordConsolePrecision();
        auto values = systems::energyBalanceRecordValues(ledger.catalogue(), record);
        values.set("time_loop_rejection_reason", timestepping::stepRejectReasonName(reason))
            .set("topology_change_mapped_to_preaccept", reason == timestepping::StepRejectReason::CutTopologyChanged);
        logRecord(renderRecord(*sources_.layouts.balance_rejected, values, true));
    } else if (complete_balance_available) {
        RecordValues values;
        values.set("step", h.stepIndex() + 1)
            .set("attempt", attempt)
            .set("time_loop_rejection_reason", timestepping::stepRejectReasonName(reason));
        logRecord(renderRecord(*sources_.layouts.rejection_unpublished, values, true));
    }
}

void EnergyBalanceStepParticipant::clearPendingAccount() noexcept
{
    pending_pre_maintenance_endpoint_state_revision = 0u;
    pending_step_account.reset();
    pending_step_endpoint_channels.reset();
}

#endif

} // namespace level_set
} // namespace FE
} // namespace svmp
