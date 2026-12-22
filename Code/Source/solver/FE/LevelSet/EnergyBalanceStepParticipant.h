/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_LEVELSET_ENERGYBALANCESTEPPARTICIPANT_H
#define SVMP_FE_LEVELSET_ENERGYBALANCESTEPPARTICIPANT_H

/**
 * @file EnergyBalanceStepParticipant.h
 * @brief The endpoint of an energy balance at an accepted group of declared
 *        interface records.
 *
 * An accepted group (one FunctionalGroupRecord per declaration, appended
 * together) is one endpoint of a balance of the energy-balance ledger
 * (systems::EnergyBalanceLedger).  acceptedGroupBalanceEndpoint reads it:
 * the endpoint's step, time and revisions from the records' provenance, and
 * the rows of the formulation's endpoint records from the records' named
 * values by readouts (systems::readChannels) over one source catalogue.  The
 * catalogues and texts are the formulation's data (EnergyBalanceStepSources).
 * The names of the run facts a balance's declared sources key on are
 * declared here, for the data that names them.
 */

#include "Core/Types.h"
#include "LevelSet/AcceptedInterfaceRecords.h"
#include "Systems/EnergyBalanceLedger.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace svmp {
namespace FE {
namespace level_set {

/// The run fact "the run declares a group evaluated at a stage"
/// (systems::DeclaredChannelSource::fact).
inline constexpr std::string_view kStageEvaluatedGroupFact = "stage_evaluated_group";
/// The run fact "the accepted state carries an aggregation projection".
inline constexpr std::string_view kAggregationPresentFact = "aggregation_present";

/// The texts of an accepted group's balance endpoint (data).
struct EnergyBalanceStepTexts {
    /// std::invalid_argument: the group has no record.
    std::string empty_group{};
    /// std::invalid_argument: a record is not at the first record's endpoint,
    /// lacks a snapshot or cut-topology revision, or lacks a finite value the
    /// endpoint sums over every record.
    std::string inconsistent_record{};
    /// std::invalid_argument: a sum is not finite or a channel of the endpoint
    /// record does not hold its flags.
    std::string inadmissible_value{};
};

/**
 * @brief The catalogues and texts of an energy balance step (data).
 *
 * - @p group_source: the channels read from one record of a group (one row
 *   per record), by name from its named values (functionalGroupRecordValues)
 *   after its derive rows;
 * - @p endpoint_record, @p endpoint_work_record: one row each per group,
 *   every channel read from @p group_source by its readout.
 */
struct EnergyBalanceStepSources {
    const systems::RecordCatalogue* group_source{nullptr};
    const systems::RecordCatalogue* endpoint_record{nullptr};
    const systems::RecordCatalogue* endpoint_work_record{nullptr};
    EnergyBalanceStepTexts texts{};
};

/**
 * @brief The balance endpoint of the accepted group @p records, with the rows
 *        of the endpoint record (@p endpoint_row) and the endpoint-work record
 *        (@p endpoint_work_row).
 *
 * Precondition: a record holds the value of an owner channel (a channel an
 * OwnerValue readout of the endpoint record reads without a row filter)
 * exactly when its declaration declares it, as the record family requires
 * when a record is staged.
 *
 * In order: an empty group throws texts.empty_group.  Each record's source row
 * is its named values (functionalGroupRecordValues with its declaration),
 * with group_source's derive rows entered, read by group_source's names.  Then
 * every record must have the first record's step, time, step length, state
 * revisions and extension revision, nonzero snapshot and cut-topology
 * revisions, and a finite value of each channel a SumOverRows readout of the
 * endpoint record reads; otherwise texts.inconsistent_record.  Then the two
 * rows are read (systems::readChannels; a second owner row throws the
 * readout's failure, and a sum that is not finite throws the readout's
 * non-finite text, as std::invalid_argument).  Then each owner value
 * read without a row filter must be present (otherwise its readout's
 * failure), and the endpoint row must hold the flags of the endpoint record's
 * channels (texts.inadmissible_value).  The endpoint takes the first record's
 * provenance, the revision-set digests (revisionSetDigest) of each record's
 * (interface marker, snapshot / mesh-topology / cut-topology revision) in
 * record order, and whether any record was pruned.
 */
[[nodiscard]] systems::EnergyBalanceEndpoint acceptedGroupBalanceEndpoint(
    std::span<const FunctionalGroupRecord> records,
    const EnergyBalanceStepSources& sources,
    std::vector<std::optional<Real>>& endpoint_row,
    std::vector<std::optional<Real>>& endpoint_work_row);

} // namespace level_set
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_LEVELSET_ENERGYBALANCESTEPPARTICIPANT_H
