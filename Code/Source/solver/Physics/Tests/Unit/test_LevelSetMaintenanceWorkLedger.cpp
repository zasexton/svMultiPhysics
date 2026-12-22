/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "FE/LevelSet/Maintenance/MaintenanceSubstageLedger.h"
#include "Physics/Formulations/NavierStokes/NavierStokesPostProcessing.h"

#include "FE/Core/LogRecord.h"
#include "FE/Core/RankLog.h"
#include "FE/Systems/SystemCollectives.h"
#include "FE/Tests/Support/CapturedLogLines.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ledger = svmp::FE::level_set;
namespace post = svmp::Physics::formulations::navier_stokes::post;

namespace {

using ledger::InterfaceChannelValues;
using ledger::LevelSetMaintenanceScheduleStage;
using ledger::MaintenanceSubstageLedger;
using svmp::FE::systems::EnergyBalanceAttemptStatus;
using ledger::MaintenanceLedgerTransaction;
using Substage = svmp::FE::level_set::MaintenanceSubstage;
using Interface = post::MaintenanceLedgerInterfaceChannel;
using Endpoint = post::MaintenanceLedgerEndpointChannel;
using Row = std::vector<std::optional<double>>;

/// The schema the free-surface formulation declares for the ledger.
const ledger::MaintenanceLedgerSchema& ledgerSchema()
{
    return *post::maintenanceLedgerSchema();
}

/// One interface with surface energy 3 and Young-wall energy -0.25 unless
/// given, and the volume-constraint potential that closes the total.
InterfaceChannelValues functionalValue(
    double total_potential,
    std::uint64_t snapshot_revision,
    int interface_marker = 407,
    double surface_energy = 3.0,
    double young_wall_energy = -0.25)
{
    InterfaceChannelValues value{.values = Row(Interface::count)};
    value.interface_marker = interface_marker;
    value.snapshot_revision = snapshot_revision;
    value.mesh_topology_revision = 19u;
    value.cut_topology_revision = 23u;
    value.values[Interface::active_measure] = 1.25;
    value.values[Interface::liquid_gas_area] = 2.5;
    value.values[Interface::wetted_wall_area] = 0.75;
    value.values[Interface::contact_measure] = 0.5;
    value.values[Interface::surface_energy] = surface_energy;
    value.values[Interface::young_wall_energy] = young_wall_energy;
    value.values[Interface::volume_constraint_potential] =
        total_potential - (surface_energy + young_wall_energy);
    value.values[Interface::total_potential] = total_potential;
    return value;
}

/// As functionalValue, and the owner of the active-volume energies.
InterfaceChannelValues ownerValue(
    double total_potential,
    std::uint64_t snapshot_revision,
    double kinetic_energy,
    double gravitational_energy,
    int interface_marker = 407,
    double surface_energy = 3.0,
    double young_wall_energy = -0.25)
{
    auto value = functionalValue(total_potential, snapshot_revision,
                                 interface_marker, surface_energy,
                                 young_wall_energy);
    value.values[Interface::kinetic_energy] = kinetic_energy;
    value.values[Interface::gravitational_energy] = gravitational_energy;
    value.values[Interface::gravitational_potential_power] = -0.5;
    value.values[Interface::modeled_stored_energy] = kinetic_energy + gravitational_energy +
                                  value.values[Interface::surface_energy].value() +
                                  value.values[Interface::young_wall_energy].value();
    return value;
}

MaintenanceLedgerTransaction transaction(
    std::uint64_t transaction_id,
    LevelSetMaintenanceScheduleStage stage =
        LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep)
{
    MaintenanceLedgerTransaction result;
    result.transaction_id = transaction_id;
    result.step = 8u;
    result.attempt = 2u;
    result.time = 0.4;
    result.dt = 0.05;
    result.declared_stage = stage;
    result.extension_map_revision = 313u;
    return result;
}

} // namespace

TEST(LevelSetMaintenanceWorkLedger, CommitPublishesTrialRowsWithTheirWork)
{
    MaintenanceSubstageLedger ledger{post::maintenanceLedgerSchema()};
    const auto before = ledger.mark();
    ledger.beginTransaction(transaction(101u));
    EXPECT_TRUE(ledger.transactionActive());
    ledger.stageRow(Substage::Reinitialization, 1001u, 1002u,
                    {functionalValue(2.0, 501u)},
                    {functionalValue(2.125, 502u)});
    ASSERT_EQ(ledger.trialRows().size(), 1u);
    EXPECT_EQ(ledger.trialRows().front().status,
              EnergyBalanceAttemptStatus::Trial);
    EXPECT_DOUBLE_EQ(ledger.trialRows().front().numerical_work, 0.125);
    EXPECT_DOUBLE_EQ(ledger.trialRows().front().accepted_numerical_work, 0.0);

    ledger.commitTransaction();
    EXPECT_FALSE(ledger.transactionActive());
    EXPECT_TRUE(ledger.trialRows().empty());
    ASSERT_EQ(ledger.acceptedRows().size(), 1u);
    const auto& row = ledger.acceptedRows().front();
    EXPECT_EQ(row.status, EnergyBalanceAttemptStatus::Accepted);
    EXPECT_EQ(row.step, 8u);
    EXPECT_EQ(row.attempt, 2u);
    EXPECT_EQ(row.extension_map_revision_before, std::optional<std::uint64_t>{313u});
    EXPECT_EQ(row.extension_map_revision_after, std::optional<std::uint64_t>{313u});
    EXPECT_DOUBLE_EQ(row.accepted_numerical_work, 0.125);
    ASSERT_EQ(ledger.acceptedAttempts().size(), 1u);
    EXPECT_EQ(ledger.acceptedAttempts().front().row_count, 1u);
    EXPECT_DOUBLE_EQ(ledger.acceptedAttempts().front().accepted_numerical_work,
                     0.125);

    const auto after = ledger.mark();
    EXPECT_EQ(after.accepted_rows, before.accepted_rows + 1u);
    EXPECT_EQ(after.accepted_attempts, before.accepted_attempts + 1u);
    EXPECT_EQ(after.rejected_rows, before.rejected_rows);
    EXPECT_EQ(after.rejected_attempts, before.rejected_attempts);
}

TEST(LevelSetMaintenanceWorkLedger, RejectionPublishesZeroAcceptedWork)
{
    MaintenanceSubstageLedger ledger{post::maintenanceLedgerSchema()};
    ledger.beginTransaction(transaction(102u));
    ledger.stageRow(Substage::GeometryReconciliation, 2001u, 2002u,
                    {functionalValue(3.0, 601u)},
                    {functionalValue(3.25, 602u)});
    ledger.rejectTransaction();
    EXPECT_TRUE(ledger.acceptedRows().empty());
    ASSERT_EQ(ledger.rejectedRows().size(), 1u);
    EXPECT_EQ(ledger.rejectedRows().front().status,
              EnergyBalanceAttemptStatus::Rejected);
    EXPECT_DOUBLE_EQ(ledger.rejectedRows().front().numerical_work, 0.25);
    EXPECT_DOUBLE_EQ(ledger.rejectedRows().front().accepted_numerical_work, 0.0);
    ASSERT_EQ(ledger.rejectedAttempts().size(), 1u);
    EXPECT_DOUBLE_EQ(ledger.rejectedAttempts().front().numerical_work, 0.25);
    EXPECT_DOUBLE_EQ(ledger.rejectedAttempts().front().accepted_numerical_work,
                     0.0);

    // Identifiers increase; a second active transaction is refused.
    EXPECT_THROW(ledger.beginTransaction(transaction(102u)),
                 std::invalid_argument);
    ledger.beginTransaction(transaction(103u));
    EXPECT_THROW(ledger.beginTransaction(transaction(104u)), std::logic_error);
    ledger.rejectTransaction();
    EXPECT_THROW(ledger.commitTransaction(), std::logic_error);
}

TEST(LevelSetMaintenanceWorkLedger, RowsMustChainAndValuesMustCloseTheirIdentities)
{
    MaintenanceSubstageLedger ledger{post::maintenanceLedgerSchema()};
    ledger.beginTransaction(transaction(105u));
    ledger.stageRow(Substage::Reinitialization, 3001u, 3002u,
                    {functionalValue(3.0, 701u)},
                    {functionalValue(3.5, 702u)});
    // A row that does not start where the previous one ended.
    EXPECT_THROW(ledger.stageRow(Substage::GlobalCorrection, 3005u, 3006u,
                                 {functionalValue(3.5, 702u)},
                                 {functionalValue(3.25, 703u)}),
                 std::invalid_argument);
    EXPECT_THROW(ledger.stageRow(Substage::GlobalCorrection, 3002u, 3003u,
                                 {functionalValue(3.4, 702u)},
                                 {functionalValue(3.25, 703u)}),
                 std::invalid_argument);
    EXPECT_EQ(ledger.trialRows().size(), 1u);

    auto negative_measure = functionalValue(3.25, 703u);
    negative_measure.values[Interface::active_measure] = -0.25;
    EXPECT_THROW(ledger.stageRow(Substage::GlobalCorrection, 3002u, 3003u,
                                 {functionalValue(3.5, 702u)},
                                 {negative_measure}),
                 std::invalid_argument);
    auto open_potential = functionalValue(3.25, 703u);
    open_potential.values[Interface::total_potential].value() += 0.125;
    EXPECT_THROW(ledger.stageRow(Substage::GlobalCorrection, 3002u, 3003u,
                                 {functionalValue(3.5, 702u)},
                                 {open_potential}),
                 std::invalid_argument);
    auto no_cut_topology = functionalValue(3.25, 703u);
    no_cut_topology.cut_topology_revision = 0u;
    EXPECT_THROW(ledger.stageRow(Substage::GlobalCorrection, 3002u, 3003u,
                                 {functionalValue(3.5, 702u)},
                                 {no_cut_topology}),
                 std::invalid_argument);
    EXPECT_THROW(ledger.stageRow(static_cast<Substage>(255u), 3002u, 3003u,
                                 {functionalValue(3.5, 702u)},
                                 {functionalValue(3.25, 703u)}),
                 std::invalid_argument);
    EXPECT_EQ(ledger.trialRows().size(), 1u);

    ledger.stageRow(Substage::GlobalCorrection, 3002u, 3003u,
                    {functionalValue(3.5, 702u)},
                    {functionalValue(3.25, 703u)});
    ledger.commitTransaction();
    ASSERT_EQ(ledger.acceptedRows().size(), 2u);
    EXPECT_EQ(ledger.acceptedRows()[0].after, ledger.acceptedRows()[1].before);
    EXPECT_DOUBLE_EQ(ledger.acceptedAttempts().front().numerical_work, 0.25);
}

TEST(LevelSetMaintenanceWorkLedger, ValuesRejectAnOverflowedIdentitySum)
{
    // Every operand of each identity is finite, but the sum it is compared
    // with overflows: the total potential's (surface + Young wall) + volume
    // constraint, and the modeled stored energy's ((kinetic + gravitational) +
    // surface) + Young wall.  The catalogue's identity rows compare through
    // finiteValuesAgree, so each value is refused with its identity's text
    // (OD-F3-3 (b); until this commit both were accepted).
    auto overflowed_total = functionalValue(1e308, 701u, 407, 1e308, 1e308);
    overflowed_total.values[Interface::volume_constraint_potential] = 0.0;
    auto overflowed_owner = ownerValue(0.0, 703u, 1e308, 0.0, 409, 1e308, -1e308);
    overflowed_owner.values[Interface::modeled_stored_energy] = 1e308;

    const auto refusal = [](const InterfaceChannelValues& value) -> std::string {
        MaintenanceSubstageLedger ledger{post::maintenanceLedgerSchema()};
        ledger.beginTransaction(transaction(121u));
        try {
            ledger.stageRow(Substage::Reinitialization, 2001u, 2002u, {value}, {value});
        } catch (const std::invalid_argument& error) {
            EXPECT_TRUE(ledger.trialRows().empty());
            return error.what();
        }
        return "staged";
    };
    EXPECT_EQ(refusal(overflowed_total),
              "Level-set maintenance total potential must equal the surface, Young-wall, and volume-constraint "
              "contributions.");
    EXPECT_EQ(refusal(overflowed_owner),
              "Level-set maintenance modeled stored-energy channels are invalid or inconsistent.");
}

TEST(LevelSetMaintenanceWorkLedger, ModeledEnergyCountsOneActiveVolumeOwnerAcrossInterfaces)
{
    MaintenanceSubstageLedger ledger{post::maintenanceLedgerSchema()};
    ledger.beginTransaction(transaction(106u));
    // The owner's kinetic and gravitational energies plus the surface and
    // wall energies of both interfaces: 1 + 2 + 2 * 2.75 before, 1.5 + 1.8 +
    // 2 * 2.75 after.
    ledger.stageRow(Substage::Reinitialization, 4001u, 4002u,
                    {ownerValue(4.0, 801u, 1.0, 2.0, 407),
                     functionalValue(5.0, 811u, 409)},
                    {functionalValue(5.0, 812u, 409),
                     ownerValue(4.0, 802u, 1.5, 1.8, 407)});
    ASSERT_EQ(ledger.trialRows().size(), 1u);
    const auto& row = ledger.trialRows().front();
    // Values are kept in marker order.
    ASSERT_EQ(row.after.size(), 2u);
    EXPECT_EQ(row.after[0].interface_marker, 407);
    EXPECT_EQ(row.after[1].interface_marker, 409);
    EXPECT_DOUBLE_EQ(row.numerical_work, 0.0);
    ASSERT_TRUE(row.modeled_energy_numerical_work.has_value());
    EXPECT_NEAR(*row.modeled_energy_numerical_work, 0.3, 1.0e-15);

    // Two owners in one functional set.
    EXPECT_THROW(ledger.stageRow(Substage::GlobalCorrection, 4002u, 4003u,
                                 {ownerValue(4.0, 802u, 1.5, 1.8, 407),
                                  functionalValue(5.0, 812u, 409)},
                                 {ownerValue(4.0, 803u, 1.5, 1.8, 407),
                                  ownerValue(5.0, 813u, 0.5, 0.5, 409)}),
                 std::invalid_argument);
    ledger.rejectTransaction();
}

TEST(LevelSetMaintenanceWorkLedger, AccountKeepsPhysicalTransportApartFromNumericalMaintenance)
{
    MaintenanceSubstageLedger ledger{post::maintenanceLedgerSchema()};
    ledger.beginTransaction(transaction(
        107u, LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint));
    const auto start = ownerValue(4.0, 901u, 1.0, 2.0);
    const auto transported = ownerValue(4.0, 902u, 1.4, 1.8);
    const auto corrected = ownerValue(4.5, 903u, 1.4, 1.8);
    ledger.stageRow(Substage::Transport, 5001u, 5002u, {start}, {transported});
    ledger.stageRow(Substage::GlobalCorrection, 5002u, 5003u, {transported},
                    {corrected});
    ledger.commitTransaction();

    const auto account = ledger::accumulateMaintenanceStepAccount(
        ledgerSchema(),
        ledger.acceptedAttempts(), ledger.acceptedRows());
    ASSERT_TRUE(account.has_value());
    EXPECT_EQ(account->transaction_count, 1u);
    EXPECT_EQ(account->row_count, 2u);
    const auto& breakdown = account->modeled_energy_breakdown;
    EXPECT_EQ(breakdown.transport.row_count, 1u);
    EXPECT_EQ(breakdown.global_correction.row_count, 1u);
    EXPECT_EQ(breakdown.numerical_maintenance_total.row_count, 1u);
    ASSERT_TRUE(breakdown.transport.accepted_modeled_energy_change.has_value());
    EXPECT_NEAR(*breakdown.transport.accepted_modeled_energy_change, 0.2,
                1.0e-15);
    ASSERT_TRUE(
        breakdown.numerical_maintenance_total.accepted_modeled_energy_change
            .has_value());
    EXPECT_DOUBLE_EQ(
        *breakdown.numerical_maintenance_total.accepted_modeled_energy_change,
        0.0);
    ASSERT_TRUE(account->maintenance_start.has_value());
    ASSERT_TRUE(account->post_transport.has_value());
    ASSERT_TRUE(account->maintenance_end.has_value());
    EXPECT_EQ(account->post_transport->algebraic_state_revision, 5002u);
    EXPECT_EQ(account->maintenance_end->algebraic_state_revision, 5003u);
    EXPECT_DOUBLE_EQ(account->post_transport->values[Endpoint::liquid_gas_surface_energy].value(), 3.0);
    EXPECT_DOUBLE_EQ(account->post_transport->values[Endpoint::solid_liquid_wall_energy].value(), -0.25);
    ASSERT_TRUE(account->physical_transport_endpoint_residual.has_value());
    EXPECT_NEAR(*account->physical_transport_endpoint_residual, 0.0, 1.0e-15);

    // No published transaction, no account; rows without an attempt fail.
    EXPECT_FALSE(ledger::accumulateMaintenanceStepAccount(ledgerSchema(), {}, {})
                     .has_value());
    EXPECT_THROW((void)ledger::accumulateMaintenanceStepAccount(
                     ledgerSchema(),
                     {}, ledger.acceptedRows()),
                 std::invalid_argument);
    // A rejected attempt is not part of an accepted-step account.
    MaintenanceSubstageLedger rejected{post::maintenanceLedgerSchema()};
    rejected.beginTransaction(transaction(108u));
    rejected.rejectTransaction();
    EXPECT_THROW((void)ledger::accumulateMaintenanceStepAccount(
                     ledgerSchema(),
                     rejected.rejectedAttempts(), {}),
                 std::invalid_argument);
}

TEST(LevelSetMaintenanceWorkLedger, StageObserverRowEvaluatesTheAfterStateAndAdvances)
{
    MaintenanceSubstageLedger ledger{post::maintenanceLedgerSchema()};
    ledger.beginTransaction(transaction(109u));
    std::vector<std::string> calls;
    ledger::MaintenanceRowSource source;
    source.functional_values = [&](std::span<const svmp::FE::Real> state) {
        calls.push_back("functionals");
        return std::vector<InterfaceChannelValues>{
            functionalValue(state.front(),
                            static_cast<std::uint64_t>(state.back()))};
    };
    source.algebraic_state_revision = [&](std::span<const svmp::FE::Real> state) {
        calls.push_back("revision");
        return static_cast<std::uint64_t>(state.back()) + 1000u;
    };
    source.extension_map_revision = [&]() -> std::optional<std::uint64_t> {
        calls.push_back("extension");
        return 314u;
    };
    std::vector<InterfaceChannelValues> current{
        functionalValue(2.0, 11u)};
    const std::vector<svmp::FE::Real> before{2.0, 11.0};
    const std::vector<svmp::FE::Real> after{2.5, 12.0};
    ledger::stageMaintenanceSubstageRow(
        ledger, source, current, Substage::GeometryReconciliation, before,
        after);
    EXPECT_EQ(calls, (std::vector<std::string>{"functionals", "revision",
                                               "revision", "extension"}));
    ASSERT_EQ(current.size(), 1u);
    EXPECT_EQ(current.front(), functionalValue(2.5, 12u));
    ASSERT_EQ(ledger.trialRows().size(), 1u);
    const auto& row = ledger.trialRows().front();
    EXPECT_EQ(row.substage, Substage::GeometryReconciliation);
    EXPECT_EQ(row.algebraic_state_revision_before, 1011u);
    EXPECT_EQ(row.algebraic_state_revision_after, 1012u);
    EXPECT_EQ(row.extension_map_revision_before, std::optional<std::uint64_t>{313u});
    EXPECT_EQ(row.extension_map_revision_after, std::optional<std::uint64_t>{314u});
    EXPECT_DOUBLE_EQ(row.numerical_work, 0.5);

    // A rejected row leaves the current values in place.
    std::vector<InterfaceChannelValues> stale{
        functionalValue(9.0, 99u)};
    EXPECT_THROW(ledger::stageMaintenanceSubstageRow(
                     ledger, source, stale, Substage::GlobalCorrection, after,
                     before),
                 std::invalid_argument);
    EXPECT_EQ(stale.front(), functionalValue(9.0, 99u));

    ledger::MaintenanceRowSource incomplete;
    EXPECT_THROW(ledger::stageMaintenanceSubstageRow(
                     ledger, incomplete, current, Substage::GlobalCorrection,
                     after, after),
                 std::invalid_argument);
    ledger.rejectTransaction();
}

TEST(LevelSetMaintenanceWorkLedger, PublicationLogsNameOnlyTheNewOutcome)
{
    MaintenanceSubstageLedger ledger{post::maintenanceLedgerSchema()};
    ledger.beginTransaction(transaction(110u));
    ledger.stageRow(Substage::Reinitialization, 6001u, 6002u,
                    {functionalValue(2.0, 31u)}, {functionalValue(2.25, 32u)});
    ledger.commitTransaction();
    const auto mark = ledger.mark();
    ledger.beginTransaction(transaction(111u));
    ledger.stageRow(Substage::Reinitialization, 6002u, 6003u,
                    {functionalValue(2.25, 32u)}, {functionalValue(2.5, 33u)});
    ledger.commitTransaction();

    testing::internal::CaptureStdout();
    ledger::logMaintenancePublishedSince(
        ledger, mark, EnergyBalanceAttemptStatus::Accepted);
    ledger::logMaintenancePublishedSince(
        ledger, mark, EnergyBalanceAttemptStatus::Rejected);
    const auto output = testing::internal::GetCapturedStdout();
    if (output.empty()) {
        GTEST_SKIP() << "This rank does not log.";
    }
    EXPECT_EQ(output.find("transaction_id=110"), std::string::npos);
    // The log records of map entries R2.143 and R2.144.
    const auto attempt = output.find(
        "LevelSetMaintenanceWorkLedger: work attempt "
        "diagnostic=level_set_maintenance_work_attempt transaction_id=111 "
        "status=accepted");
    const auto row = output.find(
        "LevelSetMaintenanceWorkLedger: work row "
        "diagnostic=level_set_maintenance_work transaction_id=111 "
        "status=accepted substage=reinitialization");
    ASSERT_NE(attempt, std::string::npos);
    ASSERT_NE(row, std::string::npos);
    EXPECT_LT(attempt, row);
    EXPECT_THROW(ledger::logMaintenancePublishedSince(
                     ledger, mark, EnergyBalanceAttemptStatus::Trial),
                 std::invalid_argument);
}

// A row of two interfaces is one record and one child line per interface
// (map entry R2.144): every key once per line, the row's identifying keys
// on each child.  No gate deck has two interfaces, so the text is checked
// here.
TEST(LevelSetMaintenanceWorkLedger, RowRecordHasOneChildLinePerInterface)
{
    ledger::MaintenanceSubstageRow row;
    row.transaction_id = 121u;
    row.status = EnergyBalanceAttemptStatus::Accepted;
    row.substage = Substage::Reinitialization;
    row.step = 8u;
    row.attempt = 2u;
    row.time = 0.4;
    row.dt = 0.05;
    row.algebraic_state_revision_before = 7001u;
    row.algebraic_state_revision_after = 7002u;
    row.snapshot_set_revision_before = 5001u;
    row.snapshot_set_revision_after = 5002u;
    row.mesh_topology_set_revision_before = 19u;
    row.mesh_topology_set_revision_after = 19u;
    row.cut_topology_set_revision_before = 6001u;
    row.cut_topology_set_revision_after = 6002u;
    row.extension_map_revision_before = 313u;
    row.extension_map_revision_after = 313u;
    row.declared_stage = LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep;
    row.before = {functionalValue(2.0, 41u, 407), ownerValue(1.5, 43u, 0.5, 0.25, 409)};
    row.after = {functionalValue(2.125, 42u, 407), ownerValue(1.75, 44u, 0.75, 0.25, 409)};
    row.numerical_work = 0.375;
    row.accepted_numerical_work = 0.375;

    const auto lines = ledger::maintenanceSubstageRowRecord(ledgerSchema(), row).lines();
    const std::string head = "LevelSetMaintenanceWorkLedger: work row ";
    const std::string row_keys = "transaction_id=121 substage=reinitialization step=8 attempt=2 ";
    const std::vector<std::string> expected{
        head + "diagnostic=level_set_maintenance_work transaction_id=121 status=accepted "
               "substage=reinitialization step=8 attempt=2 time=0.4 dt=0.05 "
               "declared_stage=accepted_endpoint_post_step algebraic_state_revision_before=7001 "
               "algebraic_state_revision_after=7002 snapshot_set_revision_before=5001 "
               "snapshot_set_revision_after=5002 mesh_topology_set_revision_before=19 "
               "mesh_topology_set_revision_after=19 cut_topology_set_revision_before=6001 "
               "cut_topology_set_revision_after=6002 extension_map_revision_before=313 "
               "extension_map_revision_after=313 authoritative_functional_count=2 "
               "numerical_work_sign=potential_after_minus_before numerical_work=0.375 "
               "accepted_numerical_work=0.375 modeled_energy_work_available=false "
               "modeled_energy_numerical_work=0 accepted_modeled_energy_numerical_work=0 "
               "modeled_energy_classification=numerical_maintenance_change "
               "legacy_account_scope=maintenance_surface_wall_volume_potential "
               "modeled_account_scope=kinetic_gravitational_surface_young_wall "
               "complete_time_discrete_energy_identity=false",
        head + "diagnostic=level_set_maintenance_work_interface " + row_keys +
            "interface_marker=407 before_snapshot_revision=41 after_snapshot_revision=42 "
            "before_mesh_topology_revision=19 after_mesh_topology_revision=19 "
            "before_cut_topology_revision=23 after_cut_topology_revision=23 "
            "before_liquid_volume=1.25 after_liquid_volume=1.25 before_liquid_gas_area=2.5 "
            "after_liquid_gas_area=2.5 before_wetted_wall_area=0.75 after_wetted_wall_area=0.75 "
            "before_contact_measure=0.5 after_contact_measure=0.5 before_surface_energy=3 "
            "after_surface_energy=3 before_young_wall_energy=-0.25 after_young_wall_energy=-0.25 "
            "before_volume_constraint_potential=-0.75 after_volume_constraint_potential=-0.625 "
            "before_total_potential=2 after_total_potential=2.125",
        head + "diagnostic=level_set_maintenance_work_interface " + row_keys +
            "interface_marker=409 before_snapshot_revision=43 after_snapshot_revision=44 "
            "before_mesh_topology_revision=19 after_mesh_topology_revision=19 "
            "before_cut_topology_revision=23 after_cut_topology_revision=23 "
            "before_liquid_volume=1.25 after_liquid_volume=1.25 before_liquid_gas_area=2.5 "
            "after_liquid_gas_area=2.5 before_wetted_wall_area=0.75 after_wetted_wall_area=0.75 "
            "before_contact_measure=0.5 after_contact_measure=0.5 before_surface_energy=3 "
            "after_surface_energy=3 before_young_wall_energy=-0.25 after_young_wall_energy=-0.25 "
            "before_volume_constraint_potential=-1.25 after_volume_constraint_potential=-1 "
            "before_total_potential=1.5 after_total_potential=1.75 before_kinetic_energy=0.5 "
            "after_kinetic_energy=0.75 before_gravitational_energy=0.25 after_gravitational_energy=0.25 "
            "before_gravitational_potential_power=-0.5 after_gravitational_potential_power=-0.5 "
            "before_modeled_stored_energy=3.5 after_modeled_stored_energy=3.75",
    };
    EXPECT_EQ(lines, expected);
    EXPECT_TRUE(ledger::maintenanceSubstageRowRecord(ledgerSchema(), row).isRootOnly());
}

namespace {

using svmp::FE::test::kConsoleLineAfterPrecisionChange;

/// The values of interface 407 at three states of one accepted step: it owns
/// the active-volume energies and carries every optional power channel.
InterfaceChannelValues goldenOwnerValue(
    double total_potential,
    std::uint64_t snapshot_revision,
    double kinetic_energy,
    double gravitational_energy)
{
  auto value = ownerValue(total_potential, snapshot_revision, kinetic_energy,
                          gravitational_energy, 407);
  value.values[Interface::surface_wall_potential_power] = 0.1;
  value.values[Interface::volume_constraint_potential_power] = -0.2;
  value.values[Interface::bulk_viscous_dissipation_rate] = 0.3;
  value.values[Interface::external_pressure_power] = -0.7;
  return value;
}

/// One accepted transaction (transport, then global correction) of the
/// owner interface 407 and the plain interface 409, and one rejected
/// transaction of interface 409 alone (no modeled energy).
struct GoldenLedger {
  MaintenanceSubstageLedger ledger{post::maintenanceLedgerSchema()};
  ledger::MaintenanceLedgerMark before_accepted{};
  ledger::MaintenanceLedgerMark before_rejected{};

  GoldenLedger()
  {
    before_accepted = ledger.mark();
    ledger.beginTransaction(transaction(
        201u, LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint));
    ledger.stageRow(Substage::Transport, 8001u, 8002u,
                    {goldenOwnerValue(4.0, 911u, 1.0, 2.0),
                     functionalValue(5.0, 921u, 409)},
                    {goldenOwnerValue(4.0, 912u, 1.1, 1.8),
                     functionalValue(5.0, 922u, 409)});
    ledger.stageRow(Substage::GlobalCorrection, 8002u, 8003u,
                    {goldenOwnerValue(4.0, 912u, 1.1, 1.8),
                     functionalValue(5.0, 922u, 409)},
                    {goldenOwnerValue(4.1, 913u, 1.1, 1.8),
                     functionalValue(5.3, 923u, 409)},
                    314u);
    ledger.commitTransaction();

    before_rejected = ledger.mark();
    auto rejected = transaction(202u);
    rejected.extension_map_revision.reset();
    ledger.beginTransaction(rejected);
    ledger.stageRow(Substage::Reinitialization, 8101u, 8102u,
                    {functionalValue(5.3, 931u, 409)},
                    {functionalValue(5.2, 932u, 409)});
    ledger.rejectTransaction();
  }
};

/// The lines of GoldenLedger's accepted transaction 201: the attempt (map
/// entry R2.143), then each row (R2.144) with one child line per interface.
std::vector<std::string> acceptedTransactionGoldenLines()
{
  return {
      "[INFO] LevelSetMaintenanceWorkLedger: work attempt diagnostic=level_set_maintenance_work_attempt "
          "transaction_id=201 status=accepted step=8 attempt=2 time=0.4 dt=0.05 "
          "declared_stage=prospective_accepted_endpoint extension_map_revision=313 row_count=2 "
          "numerical_work=0.39999999999999947 accepted_numerical_work=0.39999999999999947 "
          "modeled_energy_work_available=true modeled_energy_numerical_work=-0.09999999999999964 "
          "accepted_modeled_energy_numerical_work=-0.09999999999999964 "
          "accepted_account_publication=accepted_rows "
          "physical_transport_excluded_from_numerical_maintenance=true transport_row_count=1 "
          "transport_modeled_energy_available=true transport_modeled_energy_change=-0.09999999999999964 "
          "accepted_transport_modeled_energy_change=-0.09999999999999964 limiting_row_count=0 "
          "limiting_modeled_energy_available=false limiting_modeled_energy_change=0 "
          "accepted_limiting_modeled_energy_change=0 reinitialization_row_count=0 "
          "reinitialization_modeled_energy_available=false reinitialization_modeled_energy_change=0 "
          "accepted_reinitialization_modeled_energy_change=0 geometry_reconciliation_row_count=0 "
          "geometry_reconciliation_modeled_energy_available=false "
          "geometry_reconciliation_modeled_energy_change=0 "
          "accepted_geometry_reconciliation_modeled_energy_change=0 global_correction_row_count=1 "
          "global_correction_modeled_energy_available=true global_correction_modeled_energy_change=0 "
          "accepted_global_correction_modeled_energy_change=0 numerical_maintenance_total_row_count=1 "
          "numerical_maintenance_total_modeled_energy_available=true "
          "numerical_maintenance_total_modeled_energy_change=0 "
          "accepted_numerical_maintenance_total_modeled_energy_change=0 "
          "complete_time_discrete_energy_identity=false",
      "[INFO] LevelSetMaintenanceWorkLedger: work row diagnostic=level_set_maintenance_work "
          "transaction_id=201 status=accepted substage=transport step=8 attempt=2 time=0.4 dt=0.05 "
          "declared_stage=prospective_accepted_endpoint algebraic_state_revision_before=8001 "
          "algebraic_state_revision_after=8002 snapshot_set_revision_before=6105708879319257535 "
          "snapshot_set_revision_after=16897186350157905815 "
          "mesh_topology_set_revision_before=9748798096823555161 "
          "mesh_topology_set_revision_after=9748798096823555161 "
          "cut_topology_set_revision_before=7986772438989898577 "
          "cut_topology_set_revision_after=7986772438989898577 extension_map_revision_before=313 "
          "extension_map_revision_after=313 authoritative_functional_count=2 "
          "numerical_work_sign=potential_after_minus_before numerical_work=0 accepted_numerical_work=0 "
          "modeled_energy_work_available=true modeled_energy_numerical_work=-0.09999999999999964 "
          "accepted_modeled_energy_numerical_work=-0.09999999999999964 "
          "modeled_energy_classification=physical_transport_change "
          "legacy_account_scope=maintenance_surface_wall_volume_potential "
          "modeled_account_scope=kinetic_gravitational_surface_young_wall "
          "complete_time_discrete_energy_identity=false",
      "[INFO] LevelSetMaintenanceWorkLedger: work row diagnostic=level_set_maintenance_work_interface "
          "transaction_id=201 substage=transport step=8 attempt=2 interface_marker=407 "
          "before_snapshot_revision=911 after_snapshot_revision=912 before_mesh_topology_revision=19 "
          "after_mesh_topology_revision=19 before_cut_topology_revision=23 after_cut_topology_revision=23 "
          "before_liquid_volume=1.25 after_liquid_volume=1.25 before_liquid_gas_area=2.5 "
          "after_liquid_gas_area=2.5 before_wetted_wall_area=0.75 after_wetted_wall_area=0.75 "
          "before_contact_measure=0.5 after_contact_measure=0.5 before_surface_energy=3 after_surface_energy=3 "
          "before_young_wall_energy=-0.25 after_young_wall_energy=-0.25 "
          "before_volume_constraint_potential=1.25 after_volume_constraint_potential=1.25 "
          "before_total_potential=4 after_total_potential=4 before_kinetic_energy=1 after_kinetic_energy=1.1 "
          "before_gravitational_energy=2 after_gravitational_energy=1.8 "
          "before_gravitational_potential_power=-0.5 after_gravitational_potential_power=-0.5 "
          "before_modeled_stored_energy=5.75 after_modeled_stored_energy=5.65 "
          "before_surface_wall_potential_power=0.1 after_surface_wall_potential_power=0.1 "
          "before_volume_constraint_potential_power=-0.2 after_volume_constraint_potential_power=-0.2 "
          "before_bulk_viscous_dissipation_rate=0.3 after_bulk_viscous_dissipation_rate=0.3 "
          "before_external_pressure_power=-0.7 after_external_pressure_power=-0.7",
      "[INFO] LevelSetMaintenanceWorkLedger: work row diagnostic=level_set_maintenance_work_interface "
          "transaction_id=201 substage=transport step=8 attempt=2 interface_marker=409 "
          "before_snapshot_revision=921 after_snapshot_revision=922 before_mesh_topology_revision=19 "
          "after_mesh_topology_revision=19 before_cut_topology_revision=23 after_cut_topology_revision=23 "
          "before_liquid_volume=1.25 after_liquid_volume=1.25 before_liquid_gas_area=2.5 "
          "after_liquid_gas_area=2.5 before_wetted_wall_area=0.75 after_wetted_wall_area=0.75 "
          "before_contact_measure=0.5 after_contact_measure=0.5 before_surface_energy=3 after_surface_energy=3 "
          "before_young_wall_energy=-0.25 after_young_wall_energy=-0.25 "
          "before_volume_constraint_potential=2.25 after_volume_constraint_potential=2.25 "
          "before_total_potential=5 after_total_potential=5",
      "[INFO] LevelSetMaintenanceWorkLedger: work row diagnostic=level_set_maintenance_work "
          "transaction_id=201 status=accepted substage=global_correction step=8 attempt=2 time=0.4 dt=0.05 "
          "declared_stage=prospective_accepted_endpoint algebraic_state_revision_before=8002 "
          "algebraic_state_revision_after=8003 snapshot_set_revision_before=16897186350157905815 "
          "snapshot_set_revision_after=4078410903775549939 "
          "mesh_topology_set_revision_before=9748798096823555161 "
          "mesh_topology_set_revision_after=9748798096823555161 "
          "cut_topology_set_revision_before=7986772438989898577 "
          "cut_topology_set_revision_after=7986772438989898577 extension_map_revision_before=313 "
          "extension_map_revision_after=314 authoritative_functional_count=2 "
          "numerical_work_sign=potential_after_minus_before numerical_work=0.39999999999999947 "
          "accepted_numerical_work=0.39999999999999947 modeled_energy_work_available=true "
          "modeled_energy_numerical_work=0 accepted_modeled_energy_numerical_work=0 "
          "modeled_energy_classification=numerical_maintenance_change "
          "legacy_account_scope=maintenance_surface_wall_volume_potential "
          "modeled_account_scope=kinetic_gravitational_surface_young_wall "
          "complete_time_discrete_energy_identity=false",
      "[INFO] LevelSetMaintenanceWorkLedger: work row diagnostic=level_set_maintenance_work_interface "
          "transaction_id=201 substage=global_correction step=8 attempt=2 interface_marker=407 "
          "before_snapshot_revision=912 after_snapshot_revision=913 before_mesh_topology_revision=19 "
          "after_mesh_topology_revision=19 before_cut_topology_revision=23 after_cut_topology_revision=23 "
          "before_liquid_volume=1.25 after_liquid_volume=1.25 before_liquid_gas_area=2.5 "
          "after_liquid_gas_area=2.5 before_wetted_wall_area=0.75 after_wetted_wall_area=0.75 "
          "before_contact_measure=0.5 after_contact_measure=0.5 before_surface_energy=3 after_surface_energy=3 "
          "before_young_wall_energy=-0.25 after_young_wall_energy=-0.25 "
          "before_volume_constraint_potential=1.25 after_volume_constraint_potential=1.3499999999999996 "
          "before_total_potential=4 after_total_potential=4.1 before_kinetic_energy=1.1 "
          "after_kinetic_energy=1.1 before_gravitational_energy=1.8 after_gravitational_energy=1.8 "
          "before_gravitational_potential_power=-0.5 after_gravitational_potential_power=-0.5 "
          "before_modeled_stored_energy=5.65 after_modeled_stored_energy=5.65 "
          "before_surface_wall_potential_power=0.1 after_surface_wall_potential_power=0.1 "
          "before_volume_constraint_potential_power=-0.2 after_volume_constraint_potential_power=-0.2 "
          "before_bulk_viscous_dissipation_rate=0.3 after_bulk_viscous_dissipation_rate=0.3 "
          "before_external_pressure_power=-0.7 after_external_pressure_power=-0.7",
      "[INFO] LevelSetMaintenanceWorkLedger: work row diagnostic=level_set_maintenance_work_interface "
          "transaction_id=201 substage=global_correction step=8 attempt=2 interface_marker=409 "
          "before_snapshot_revision=922 after_snapshot_revision=923 before_mesh_topology_revision=19 "
          "after_mesh_topology_revision=19 before_cut_topology_revision=23 after_cut_topology_revision=23 "
          "before_liquid_volume=1.25 after_liquid_volume=1.25 before_liquid_gas_area=2.5 "
          "after_liquid_gas_area=2.5 before_wetted_wall_area=0.75 after_wetted_wall_area=0.75 "
          "before_contact_measure=0.5 after_contact_measure=0.5 before_surface_energy=3 after_surface_energy=3 "
          "before_young_wall_energy=-0.25 after_young_wall_energy=-0.25 "
          "before_volume_constraint_potential=2.25 after_volume_constraint_potential=2.55 "
          "before_total_potential=5 after_total_potential=5.3",
  };
}

/// The lines of GoldenLedger's rejected transaction 202: status=rejected and
/// zero accepted work, no modeled energy (interface 409 has no owner).
std::vector<std::string> rejectedTransactionGoldenLines()
{
  return {
      "[INFO] LevelSetMaintenanceWorkLedger: work attempt diagnostic=level_set_maintenance_work_attempt "
          "transaction_id=202 status=rejected step=8 attempt=2 time=0.4 dt=0.05 "
          "declared_stage=accepted_endpoint_post_step extension_map_revision=0 row_count=1 "
          "numerical_work=-0.09999999999999964 accepted_numerical_work=0 modeled_energy_work_available=false "
          "modeled_energy_numerical_work=0 accepted_modeled_energy_numerical_work=0 "
          "accepted_account_publication=zero_for_rejection "
          "physical_transport_excluded_from_numerical_maintenance=true transport_row_count=0 "
          "transport_modeled_energy_available=false transport_modeled_energy_change=0 "
          "accepted_transport_modeled_energy_change=0 limiting_row_count=0 "
          "limiting_modeled_energy_available=false limiting_modeled_energy_change=0 "
          "accepted_limiting_modeled_energy_change=0 reinitialization_row_count=1 "
          "reinitialization_modeled_energy_available=false reinitialization_modeled_energy_change=0 "
          "accepted_reinitialization_modeled_energy_change=0 geometry_reconciliation_row_count=0 "
          "geometry_reconciliation_modeled_energy_available=false "
          "geometry_reconciliation_modeled_energy_change=0 "
          "accepted_geometry_reconciliation_modeled_energy_change=0 global_correction_row_count=0 "
          "global_correction_modeled_energy_available=false global_correction_modeled_energy_change=0 "
          "accepted_global_correction_modeled_energy_change=0 numerical_maintenance_total_row_count=1 "
          "numerical_maintenance_total_modeled_energy_available=false "
          "numerical_maintenance_total_modeled_energy_change=0 "
          "accepted_numerical_maintenance_total_modeled_energy_change=0 "
          "complete_time_discrete_energy_identity=false",
      "[INFO] LevelSetMaintenanceWorkLedger: work row diagnostic=level_set_maintenance_work "
          "transaction_id=202 status=rejected substage=reinitialization step=8 attempt=2 time=0.4 dt=0.05 "
          "declared_stage=accepted_endpoint_post_step algebraic_state_revision_before=8101 "
          "algebraic_state_revision_after=8102 snapshot_set_revision_before=6232807200525908347 "
          "snapshot_set_revision_after=3527592697965830432 "
          "mesh_topology_set_revision_before=10239717385950682598 "
          "mesh_topology_set_revision_after=10239717385950682598 "
          "cut_topology_set_revision_before=1310455758080324962 "
          "cut_topology_set_revision_after=1310455758080324962 extension_map_revision_before=0 "
          "extension_map_revision_after=0 authoritative_functional_count=1 "
          "numerical_work_sign=potential_after_minus_before numerical_work=-0.09999999999999964 "
          "accepted_numerical_work=0 modeled_energy_work_available=false modeled_energy_numerical_work=0 "
          "accepted_modeled_energy_numerical_work=0 modeled_energy_classification=numerical_maintenance_change "
          "legacy_account_scope=maintenance_surface_wall_volume_potential "
          "modeled_account_scope=kinetic_gravitational_surface_young_wall "
          "complete_time_discrete_energy_identity=false",
      "[INFO] LevelSetMaintenanceWorkLedger: work row diagnostic=level_set_maintenance_work_interface "
          "transaction_id=202 substage=reinitialization step=8 attempt=2 interface_marker=409 "
          "before_snapshot_revision=931 after_snapshot_revision=932 before_mesh_topology_revision=19 "
          "after_mesh_topology_revision=19 before_cut_topology_revision=23 after_cut_topology_revision=23 "
          "before_liquid_volume=1.25 after_liquid_volume=1.25 before_liquid_gas_area=2.5 "
          "after_liquid_gas_area=2.5 before_wetted_wall_area=0.75 after_wetted_wall_area=0.75 "
          "before_contact_measure=0.5 after_contact_measure=0.5 before_surface_energy=3 after_surface_energy=3 "
          "before_young_wall_energy=-0.25 after_young_wall_energy=-0.25 "
          "before_volume_constraint_potential=2.55 after_volume_constraint_potential=2.45 "
          "before_total_potential=5.3 after_total_potential=5.2",
  };
}

/// The accepted-step account (map entry R2.135) of the accepted transaction:
/// three endpoints, both residuals, transport apart from maintenance.
std::string acceptedStepAccountGoldenLine()
{
  return
      "[INFO] LevelSetMaintenanceWorkLedger: accepted-step energy account "
          "diagnostic=level_set_maintenance_accepted_step_energy step=8 attempt=2 time=0.4 dt=0.05 "
          "transaction_count=1 row_count=2 physical_transport_excluded_from_numerical_maintenance=true "
          "transport_row_count=1 transport_modeled_energy_available=true "
          "accepted_transport_modeled_energy_change=-0.09999999999999964 limiting_row_count=0 "
          "limiting_modeled_energy_available=false accepted_limiting_modeled_energy_change=0 "
          "reinitialization_row_count=0 reinitialization_modeled_energy_available=false "
          "accepted_reinitialization_modeled_energy_change=0 geometry_reconciliation_row_count=0 "
          "geometry_reconciliation_modeled_energy_available=false "
          "accepted_geometry_reconciliation_modeled_energy_change=0 global_correction_row_count=1 "
          "global_correction_modeled_energy_available=true accepted_global_correction_modeled_energy_change=0 "
          "numerical_maintenance_total_row_count=1 numerical_maintenance_total_modeled_energy_available=true "
          "accepted_numerical_maintenance_total_modeled_energy_change=0 maintenance_start_available=true "
          "maintenance_start_algebraic_state_revision=8001 "
          "maintenance_start_snapshot_set_revision=6105708879319257535 "
          "maintenance_start_mesh_topology_set_revision=9748798096823555161 "
          "maintenance_start_cut_topology_set_revision=7986772438989898577 "
          "maintenance_start_extension_map_revision=313 maintenance_start_modeled_energy_available=true "
          "maintenance_start_gravitational_potential_power_available=true "
          "maintenance_start_surface_wall_potential_power_available=false "
          "maintenance_start_bulk_viscous_dissipation_available=true "
          "maintenance_start_external_pressure_power_available=false maintenance_start_kinetic_energy=1 "
          "maintenance_start_gravitational_energy=2 maintenance_start_gravitational_potential_power=-0.5 "
          "maintenance_start_liquid_gas_surface_energy=6 maintenance_start_solid_liquid_wall_energy=-0.5 "
          "maintenance_start_surface_wall_potential_power=0 "
          "maintenance_start_volume_constraint_potential_power=0 "
          "maintenance_start_bulk_viscous_dissipation_rate=0.3 maintenance_start_external_pressure_power=0 "
          "maintenance_start_modeled_stored_energy=8.5 post_transport_available=true "
          "post_transport_algebraic_state_revision=8002 "
          "post_transport_snapshot_set_revision=16897186350157905815 "
          "post_transport_mesh_topology_set_revision=9748798096823555161 "
          "post_transport_cut_topology_set_revision=7986772438989898577 "
          "post_transport_extension_map_revision=313 post_transport_modeled_energy_available=true "
          "post_transport_gravitational_potential_power_available=true "
          "post_transport_surface_wall_potential_power_available=false "
          "post_transport_bulk_viscous_dissipation_available=true "
          "post_transport_external_pressure_power_available=false post_transport_kinetic_energy=1.1 "
          "post_transport_gravitational_energy=1.8 post_transport_gravitational_potential_power=-0.5 "
          "post_transport_liquid_gas_surface_energy=6 post_transport_solid_liquid_wall_energy=-0.5 "
          "post_transport_surface_wall_potential_power=0 post_transport_volume_constraint_potential_power=0 "
          "post_transport_bulk_viscous_dissipation_rate=0.3 post_transport_external_pressure_power=0 "
          "post_transport_modeled_stored_energy=8.4 maintenance_end_available=true "
          "maintenance_end_algebraic_state_revision=8003 "
          "maintenance_end_snapshot_set_revision=4078410903775549939 "
          "maintenance_end_mesh_topology_set_revision=9748798096823555161 "
          "maintenance_end_cut_topology_set_revision=7986772438989898577 "
          "maintenance_end_extension_map_revision=314 maintenance_end_modeled_energy_available=true "
          "maintenance_end_gravitational_potential_power_available=true "
          "maintenance_end_surface_wall_potential_power_available=false "
          "maintenance_end_bulk_viscous_dissipation_available=true "
          "maintenance_end_external_pressure_power_available=false maintenance_end_kinetic_energy=1.1 "
          "maintenance_end_gravitational_energy=1.8 maintenance_end_gravitational_potential_power=-0.5 "
          "maintenance_end_liquid_gas_surface_energy=6 maintenance_end_solid_liquid_wall_energy=-0.5 "
          "maintenance_end_surface_wall_potential_power=0 maintenance_end_volume_constraint_potential_power=0 "
          "maintenance_end_bulk_viscous_dissipation_rate=0.3 maintenance_end_external_pressure_power=0 "
          "maintenance_end_modeled_stored_energy=8.4 physical_transport_endpoint_residual_available=true "
          "physical_transport_endpoint_residual=0 numerical_maintenance_endpoint_residual_available=true "
          "numerical_maintenance_endpoint_residual=0 complete_time_discrete_energy_identity=false";
}

/// The account of an accepted transaction without rows: the endpoints and
/// residuals are absent, so only their availability keys print.
std::string emptyAccountGoldenLine()
{
  return
      "[INFO] LevelSetMaintenanceWorkLedger: accepted-step energy account "
          "diagnostic=level_set_maintenance_accepted_step_energy step=8 attempt=2 time=0.4 dt=0.05 "
          "transaction_count=1 row_count=0 physical_transport_excluded_from_numerical_maintenance=true "
          "transport_row_count=0 transport_modeled_energy_available=false "
          "accepted_transport_modeled_energy_change=0 limiting_row_count=0 "
          "limiting_modeled_energy_available=false accepted_limiting_modeled_energy_change=0 "
          "reinitialization_row_count=0 reinitialization_modeled_energy_available=false "
          "accepted_reinitialization_modeled_energy_change=0 geometry_reconciliation_row_count=0 "
          "geometry_reconciliation_modeled_energy_available=false "
          "accepted_geometry_reconciliation_modeled_energy_change=0 global_correction_row_count=0 "
          "global_correction_modeled_energy_available=false accepted_global_correction_modeled_energy_change=0 "
          "numerical_maintenance_total_row_count=0 numerical_maintenance_total_modeled_energy_available=false "
          "accepted_numerical_maintenance_total_modeled_energy_change=0 maintenance_start_available=false "
          "post_transport_available=false maintenance_end_available=false "
          "physical_transport_endpoint_residual_available=false physical_transport_endpoint_residual=0 "
          "numerical_maintenance_endpoint_residual_available=false numerical_maintenance_endpoint_residual=0 "
          "complete_time_discrete_energy_identity=false";
}

} // namespace

// Byte goldens of map entries R2.143 (attempt) and R2.144 (row and its
// per-interface child lines), whole lines as printed (F0.4).  An accepted
// transaction prints its attempt, then its rows, with the accepted work; a
// discarded (rejected) one prints the same records with status=rejected and
// zero accepted work.  A publication log names only what was published since
// its mark, so the accepted transaction is not printed again.  Interface 409
// has no active-volume energy and no power channel, so its child lines carry
// none of those keys, and the rejected attempt has no modeled energy.  The
// console line after the records keeps the precision set before them.
TEST(LevelSetMaintenanceWorkLedger, PublishedAttemptAndRowRecordsKeepTheirBytes)
{
  GoldenLedger golden;
  const auto lines =
      svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        ledger::logMaintenancePublishedSince(
            golden.ledger, golden.before_accepted,
            EnergyBalanceAttemptStatus::Accepted);
        ledger::logMaintenancePublishedSince(
            golden.ledger, golden.before_rejected,
            EnergyBalanceAttemptStatus::Rejected);
        ledger::logMaintenancePublishedSince(
            golden.ledger, golden.before_rejected,
            EnergyBalanceAttemptStatus::Accepted);
      });
  if (!svmp::FE::rank_log::oopShouldLog()) {
    EXPECT_TRUE(lines.empty());
    return;
  }
  auto expected = acceptedTransactionGoldenLines();
  for (auto& line : rejectedTransactionGoldenLines()) {
    expected.push_back(std::move(line));
  }
  expected.emplace_back(kConsoleLineAfterPrecisionChange);
  EXPECT_EQ(lines, expected);
}

// Byte golden of map entry R2.135, whole lines as printed (F0.4): the account
// of the accepted transaction above, with all three endpoints, both residuals
// and the transport kept apart from the numerical maintenance; and the
// account of an accepted transaction without rows, whose endpoints and
// residuals are absent (only their availability keys print).
TEST(LevelSetMaintenanceWorkLedger, AcceptedStepAccountRecordKeepsItsBytes)
{
  GoldenLedger golden;
  const auto account =
      ledger::accumulateMaintenanceStepAccount(
          ledgerSchema(),
          golden.ledger.acceptedAttempts(), golden.ledger.acceptedRows());
  ASSERT_TRUE(account.has_value());

  MaintenanceSubstageLedger empty{post::maintenanceLedgerSchema()};
  empty.beginTransaction(transaction(203u));
  empty.commitTransaction();
  const auto empty_account =
      ledger::accumulateMaintenanceStepAccount(
          ledgerSchema(),
          empty.acceptedAttempts(), empty.acceptedRows());
  ASSERT_TRUE(empty_account.has_value());

  const auto lines =
      svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        ledger::logMaintenanceStepAccount(ledgerSchema(), *account);
        ledger::logMaintenanceStepAccount(ledgerSchema(),
            *empty_account);
      });
  if (!svmp::FE::rank_log::oopShouldLog()) {
    EXPECT_TRUE(lines.empty());
    return;
  }
  const std::vector<std::string> expected{acceptedStepAccountGoldenLine(),
                                          emptyAccountGoldenLine(),
                                          kConsoleLineAfterPrecisionChange};
  EXPECT_EQ(lines, expected);
}

// The work records are printed by the communicator root only (map scope
// "root"): the printing rank prints the bytes of the serial goldens and then
// the console line, every other rank prints nothing.  A rank whose lines
// differ fails the test on every rank, so rank 0 reports it.  Registered at
// 2 ranks in Physics_Tests_MPI_2.
TEST(LevelSetMaintenanceWorkLedgerMPI, OnlyTheRootPrintsTheWorkRecords)
{
  if (svmp::FE::rank_log::oopTraceEnabled()) {
    GTEST_SKIP() << "SVMP_OOP_SOLVER_TRACE makes every rank print the root's records.";
  }
  GoldenLedger golden;
  const auto account =
      ledger::accumulateMaintenanceStepAccount(
          ledgerSchema(),
          golden.ledger.acceptedAttempts(), golden.ledger.acceptedRows());
  ASSERT_TRUE(account.has_value());
  const auto lines =
      svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        ledger::logMaintenancePublishedSince(
            golden.ledger, golden.before_rejected,
            EnergyBalanceAttemptStatus::Rejected);
        ledger::logMaintenanceStepAccount(ledgerSchema(), *account);
      });
  std::vector<std::string> expected;
  if (svmp::FE::rank_log::oopShouldLog()) {
    expected = rejectedTransactionGoldenLines();
    expected.push_back(acceptedStepAccountGoldenLine());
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

namespace {

/// Surface energy 2^53 and Young-wall energy -(2^53 - 1): each of two
/// interfaces has surface + wall exactly 1, while their sums per channel
/// round.
constexpr double kCancellingSurface = 0x1p53;
constexpr double kCancellingWall = -(0x1p53 - 1.0);
/// The owner's gravitational energy, which a third interface's Young-wall
/// energy offsets.
constexpr double kOffsetEnergy = 0x1p54;

/// Interfaces 407 and 409 cancel at 2^53 (surface + wall 1 each); 409 also
/// owns the active-volume energies, with gravitational energy 2^54, and
/// interface 411 has no surface energy and Young-wall energy -2^54.  The
/// transport changes the owner's kinetic energy from 1 to 3.
std::vector<InterfaceChannelValues> cancellingValues(bool after)
{
    return {functionalValue(1.0, after ? 942u : 941u, 407, kCancellingSurface, kCancellingWall),
            ownerValue(1.0, after ? 952u : 951u, after ? 3.0 : 1.0, kOffsetEnergy, 409, kCancellingSurface,
                       kCancellingWall),
            functionalValue(-kOffsetEnergy, after ? 962u : 961u, 411, 0.0, -kOffsetEnergy)};
}

} // namespace

// Summation order of the modeled stored energy (F0.5).  With k and g the
// owner's kinetic and gravitational energies and ri = si + wi the surface +
// wall of interface i, the ledger computes (k + g) + ((r407 + r409) + r411):
// it completes each interface's surface + wall, sums them over the
// interfaces in marker order, and only then adds the owner's k + g, whatever
// the owner's position.  Here r407 = r409 = 1, r411 = -2^54 and g = 2^54
// (interface 409 owns k and g), so k + g rounds to 2^54 for k = 1 and to
// 2^54 + 4 for k = 3, while the interface sum 2 - 2^54 is exact: the modeled
// energy is 2 before the transport and 6 after it.  Every other order of the
// same terms gives other bits: the owner's energies first (the fold seeded
// with k + g, or k + g added at the owner's row), 0 and 4; k + (g + S), 3
// and 5; per channel, ((k + g) + sum of s) + sum of w, 0 and 0.  The
// endpoints' surface and wall energies are sums per channel, so they print
// 2^54 and the rounded -2^55.  Whole lines of the published attempt and row
// (map entries R2.143 and R2.144) and of the account (R2.135).
TEST(LevelSetMaintenanceWorkLedger, CancellingInterfacesSumSurfaceAndWallBeforeTheOwnerEnergies)
{
    MaintenanceSubstageLedger ledger{post::maintenanceLedgerSchema()};
    const auto mark = ledger.mark();
    ledger.beginTransaction(transaction(301u, LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint));
    ledger.stageRow(Substage::Transport, 9001u, 9002u, cancellingValues(false), cancellingValues(true));
    ledger.commitTransaction();
    const auto account =
        ledger::accumulateMaintenanceStepAccount(ledgerSchema(), ledger.acceptedAttempts(), ledger.acceptedRows());
    ASSERT_TRUE(account.has_value());
    ASSERT_TRUE(account->maintenance_start.has_value());
    ASSERT_TRUE(account->post_transport.has_value());
    const auto& start = *account->maintenance_start;
    const auto& post = *account->post_transport;
    ASSERT_TRUE(start.values[Endpoint::modeled_stored_energy].has_value());
    ASSERT_TRUE(post.values[Endpoint::modeled_stored_energy].has_value());
    EXPECT_EQ(*start.values[Endpoint::modeled_stored_energy], 2.0);
    EXPECT_EQ(*post.values[Endpoint::modeled_stored_energy], 6.0);
    EXPECT_EQ(post.values[Endpoint::liquid_gas_surface_energy].value(), 0x1p54);
    EXPECT_EQ(post.values[Endpoint::solid_liquid_wall_energy].value(), -0x1p55);
    // The other orders of the same terms, before (k = 1) and after (k = 3)
    // the transport; per channel with the endpoints' channel sums, which the
    // transport leaves unchanged.
    const double g = kOffsetEnergy;
    const double r = kCancellingSurface + kCancellingWall;
    const double r411 = -kOffsetEnergy;
    ASSERT_EQ(r, 1.0);
    struct OtherOrders {
        double k;
        double owner_first;
        double k_last;
    };
    for (const auto& other : {OtherOrders{1.0, 0.0, 3.0}, OtherOrders{3.0, 4.0, 5.0}}) {
        SCOPED_TRACE(other.k);
        const double k = other.k;
        EXPECT_EQ((((k + g) + r) + r) + r411, other.owner_first);
        EXPECT_EQ((r + ((k + g) + r)) + r411, other.owner_first);
        EXPECT_EQ(k + (g + ((r + r) + r411)), other.k_last);
        EXPECT_EQ(((k + g) + post.values[Endpoint::liquid_gas_surface_energy].value()) + post.values[Endpoint::solid_liquid_wall_energy].value(), 0.0);
    }
    ASSERT_EQ(ledger.acceptedRows().size(), 1u);
    EXPECT_EQ(ledger.acceptedRows().front().modeled_energy_numerical_work, std::optional<double>{4.0});
    EXPECT_EQ(ledger.acceptedRows().front().numerical_work, 0.0);

    const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        ledger::logMaintenancePublishedSince(ledger, mark, EnergyBalanceAttemptStatus::Accepted);
        ledger::logMaintenanceStepAccount(ledgerSchema(), *account);
    });
    if (!svmp::FE::rank_log::oopShouldLog()) {
        EXPECT_TRUE(lines.empty());
        return;
    }
    const std::vector<std::string> expected{
        "[INFO] LevelSetMaintenanceWorkLedger: work attempt diagnostic=level_set_maintenance_work_attempt "
            "transaction_id=301 status=accepted step=8 attempt=2 time=0.4 dt=0.05 "
            "declared_stage=prospective_accepted_endpoint extension_map_revision=313 row_count=1 numerical_work=0 "
            "accepted_numerical_work=0 modeled_energy_work_available=true modeled_energy_numerical_work=4 "
            "accepted_modeled_energy_numerical_work=4 accepted_account_publication=accepted_rows "
            "physical_transport_excluded_from_numerical_maintenance=true transport_row_count=1 "
            "transport_modeled_energy_available=true transport_modeled_energy_change=4 "
            "accepted_transport_modeled_energy_change=4 limiting_row_count=0 limiting_modeled_energy_available=false "
            "limiting_modeled_energy_change=0 accepted_limiting_modeled_energy_change=0 reinitialization_row_count=0 "
            "reinitialization_modeled_energy_available=false reinitialization_modeled_energy_change=0 "
            "accepted_reinitialization_modeled_energy_change=0 geometry_reconciliation_row_count=0 "
            "geometry_reconciliation_modeled_energy_available=false geometry_reconciliation_modeled_energy_change=0 "
            "accepted_geometry_reconciliation_modeled_energy_change=0 global_correction_row_count=0 "
            "global_correction_modeled_energy_available=false global_correction_modeled_energy_change=0 "
            "accepted_global_correction_modeled_energy_change=0 numerical_maintenance_total_row_count=0 "
            "numerical_maintenance_total_modeled_energy_available=false "
            "numerical_maintenance_total_modeled_energy_change=0 "
            "accepted_numerical_maintenance_total_modeled_energy_change=0 "
            "complete_time_discrete_energy_identity=false",
        "[INFO] LevelSetMaintenanceWorkLedger: work row diagnostic=level_set_maintenance_work transaction_id=301 "
            "status=accepted substage=transport step=8 attempt=2 time=0.4 dt=0.05 "
            "declared_stage=prospective_accepted_endpoint algebraic_state_revision_before=9001 "
            "algebraic_state_revision_after=9002 snapshot_set_revision_before=8304456906091426375 "
            "snapshot_set_revision_after=16279132475958288808 mesh_topology_set_revision_before=10941881397471517070 "
            "mesh_topology_set_revision_after=10941881397471517070 "
            "cut_topology_set_revision_before=3372245254459270706 "
            "cut_topology_set_revision_after=3372245254459270706 extension_map_revision_before=313 "
            "extension_map_revision_after=313 authoritative_functional_count=3 "
            "numerical_work_sign=potential_after_minus_before numerical_work=0 accepted_numerical_work=0 "
            "modeled_energy_work_available=true modeled_energy_numerical_work=4 "
            "accepted_modeled_energy_numerical_work=4 modeled_energy_classification=physical_transport_change "
            "legacy_account_scope=maintenance_surface_wall_volume_potential "
            "modeled_account_scope=kinetic_gravitational_surface_young_wall "
            "complete_time_discrete_energy_identity=false",
        "[INFO] LevelSetMaintenanceWorkLedger: work row diagnostic=level_set_maintenance_work_interface "
            "transaction_id=301 substage=transport step=8 attempt=2 interface_marker=407 "
            "before_snapshot_revision=941 after_snapshot_revision=942 before_mesh_topology_revision=19 "
            "after_mesh_topology_revision=19 before_cut_topology_revision=23 after_cut_topology_revision=23 "
            "before_liquid_volume=1.25 after_liquid_volume=1.25 before_liquid_gas_area=2.5 after_liquid_gas_area=2.5 "
            "before_wetted_wall_area=0.75 after_wetted_wall_area=0.75 before_contact_measure=0.5 "
            "after_contact_measure=0.5 before_surface_energy=9007199254740992 after_surface_energy=9007199254740992 "
            "before_young_wall_energy=-9007199254740991 after_young_wall_energy=-9007199254740991 "
            "before_volume_constraint_potential=0 after_volume_constraint_potential=0 before_total_potential=1 "
            "after_total_potential=1",
        "[INFO] LevelSetMaintenanceWorkLedger: work row diagnostic=level_set_maintenance_work_interface "
            "transaction_id=301 substage=transport step=8 attempt=2 interface_marker=409 "
            "before_snapshot_revision=951 after_snapshot_revision=952 before_mesh_topology_revision=19 "
            "after_mesh_topology_revision=19 before_cut_topology_revision=23 after_cut_topology_revision=23 "
            "before_liquid_volume=1.25 after_liquid_volume=1.25 before_liquid_gas_area=2.5 after_liquid_gas_area=2.5 "
            "before_wetted_wall_area=0.75 after_wetted_wall_area=0.75 before_contact_measure=0.5 "
            "after_contact_measure=0.5 before_surface_energy=9007199254740992 after_surface_energy=9007199254740992 "
            "before_young_wall_energy=-9007199254740991 after_young_wall_energy=-9007199254740991 "
            "before_volume_constraint_potential=0 after_volume_constraint_potential=0 before_total_potential=1 "
            "after_total_potential=1 before_kinetic_energy=1 after_kinetic_energy=3 "
            "before_gravitational_energy=18014398509481984 after_gravitational_energy=18014398509481984 "
            "before_gravitational_potential_power=-0.5 after_gravitational_potential_power=-0.5 "
            "before_modeled_stored_energy=18014398509481984 after_modeled_stored_energy=18014398509481988",
        "[INFO] LevelSetMaintenanceWorkLedger: work row diagnostic=level_set_maintenance_work_interface "
            "transaction_id=301 substage=transport step=8 attempt=2 interface_marker=411 "
            "before_snapshot_revision=961 after_snapshot_revision=962 before_mesh_topology_revision=19 "
            "after_mesh_topology_revision=19 before_cut_topology_revision=23 after_cut_topology_revision=23 "
            "before_liquid_volume=1.25 after_liquid_volume=1.25 before_liquid_gas_area=2.5 after_liquid_gas_area=2.5 "
            "before_wetted_wall_area=0.75 after_wetted_wall_area=0.75 before_contact_measure=0.5 "
            "after_contact_measure=0.5 before_surface_energy=0 after_surface_energy=0 "
            "before_young_wall_energy=-18014398509481984 after_young_wall_energy=-18014398509481984 "
            "before_volume_constraint_potential=0 after_volume_constraint_potential=0 "
            "before_total_potential=-18014398509481984 after_total_potential=-18014398509481984",
        "[INFO] LevelSetMaintenanceWorkLedger: accepted-step energy account "
            "diagnostic=level_set_maintenance_accepted_step_energy step=8 attempt=2 time=0.4 dt=0.05 "
            "transaction_count=1 row_count=1 physical_transport_excluded_from_numerical_maintenance=true "
            "transport_row_count=1 transport_modeled_energy_available=true "
            "accepted_transport_modeled_energy_change=4 limiting_row_count=0 limiting_modeled_energy_available=false "
            "accepted_limiting_modeled_energy_change=0 reinitialization_row_count=0 "
            "reinitialization_modeled_energy_available=false accepted_reinitialization_modeled_energy_change=0 "
            "geometry_reconciliation_row_count=0 geometry_reconciliation_modeled_energy_available=false "
            "accepted_geometry_reconciliation_modeled_energy_change=0 global_correction_row_count=0 "
            "global_correction_modeled_energy_available=false accepted_global_correction_modeled_energy_change=0 "
            "numerical_maintenance_total_row_count=0 numerical_maintenance_total_modeled_energy_available=false "
            "accepted_numerical_maintenance_total_modeled_energy_change=0 maintenance_start_available=true "
            "maintenance_start_algebraic_state_revision=9001 "
            "maintenance_start_snapshot_set_revision=8304456906091426375 "
            "maintenance_start_mesh_topology_set_revision=10941881397471517070 "
            "maintenance_start_cut_topology_set_revision=3372245254459270706 "
            "maintenance_start_extension_map_revision=313 maintenance_start_modeled_energy_available=true "
            "maintenance_start_gravitational_potential_power_available=true "
            "maintenance_start_surface_wall_potential_power_available=false "
            "maintenance_start_bulk_viscous_dissipation_available=false "
            "maintenance_start_external_pressure_power_available=false maintenance_start_kinetic_energy=1 "
            "maintenance_start_gravitational_energy=18014398509481984 "
            "maintenance_start_gravitational_potential_power=-0.5 "
            "maintenance_start_liquid_gas_surface_energy=18014398509481984 "
            "maintenance_start_solid_liquid_wall_energy=-36028797018963968 "
            "maintenance_start_surface_wall_potential_power=0 maintenance_start_volume_constraint_potential_power=0 "
            "maintenance_start_bulk_viscous_dissipation_rate=0 maintenance_start_external_pressure_power=0 "
            "maintenance_start_modeled_stored_energy=2 post_transport_available=true "
            "post_transport_algebraic_state_revision=9002 post_transport_snapshot_set_revision=16279132475958288808 "
            "post_transport_mesh_topology_set_revision=10941881397471517070 "
            "post_transport_cut_topology_set_revision=3372245254459270706 post_transport_extension_map_revision=313 "
            "post_transport_modeled_energy_available=true "
            "post_transport_gravitational_potential_power_available=true "
            "post_transport_surface_wall_potential_power_available=false "
            "post_transport_bulk_viscous_dissipation_available=false "
            "post_transport_external_pressure_power_available=false post_transport_kinetic_energy=3 "
            "post_transport_gravitational_energy=18014398509481984 post_transport_gravitational_potential_power=-0.5 "
            "post_transport_liquid_gas_surface_energy=18014398509481984 "
            "post_transport_solid_liquid_wall_energy=-36028797018963968 "
            "post_transport_surface_wall_potential_power=0 post_transport_volume_constraint_potential_power=0 "
            "post_transport_bulk_viscous_dissipation_rate=0 post_transport_external_pressure_power=0 "
            "post_transport_modeled_stored_energy=6 maintenance_end_available=true "
            "maintenance_end_algebraic_state_revision=9002 "
            "maintenance_end_snapshot_set_revision=16279132475958288808 "
            "maintenance_end_mesh_topology_set_revision=10941881397471517070 "
            "maintenance_end_cut_topology_set_revision=3372245254459270706 "
            "maintenance_end_extension_map_revision=313 maintenance_end_modeled_energy_available=true "
            "maintenance_end_gravitational_potential_power_available=true "
            "maintenance_end_surface_wall_potential_power_available=false "
            "maintenance_end_bulk_viscous_dissipation_available=false "
            "maintenance_end_external_pressure_power_available=false maintenance_end_kinetic_energy=3 "
            "maintenance_end_gravitational_energy=18014398509481984 "
            "maintenance_end_gravitational_potential_power=-0.5 "
            "maintenance_end_liquid_gas_surface_energy=18014398509481984 "
            "maintenance_end_solid_liquid_wall_energy=-36028797018963968 "
            "maintenance_end_surface_wall_potential_power=0 maintenance_end_volume_constraint_potential_power=0 "
            "maintenance_end_bulk_viscous_dissipation_rate=0 maintenance_end_external_pressure_power=0 "
            "maintenance_end_modeled_stored_energy=6 physical_transport_endpoint_residual_available=true "
            "physical_transport_endpoint_residual=0 numerical_maintenance_endpoint_residual_available=false "
            "numerical_maintenance_endpoint_residual=0 complete_time_discrete_energy_identity=false",
        kConsoleLineAfterPrecisionChange,
    };
    EXPECT_EQ(lines, expected);
}

namespace {

/// An interface whose every value is its own: revisions revision_base + 1, 2,
/// 3 and reals real_base + 0.25, 1.25, ..., 15.25, with every optional value
/// present.
InterfaceChannelValues distinctFunctionalValue(
    int interface_marker, std::uint64_t revision_base, double real_base)
{
    InterfaceChannelValues value{.values = Row(Interface::count)};
    value.interface_marker = interface_marker;
    value.snapshot_revision = revision_base + 1u;
    value.mesh_topology_revision = revision_base + 2u;
    value.cut_topology_revision = revision_base + 3u;
    value.values[Interface::active_measure] = real_base + 0.25;
    value.values[Interface::liquid_gas_area] = real_base + 1.25;
    value.values[Interface::wetted_wall_area] = real_base + 2.25;
    value.values[Interface::contact_measure] = real_base + 3.25;
    value.values[Interface::surface_energy] = real_base + 4.25;
    value.values[Interface::young_wall_energy] = real_base + 5.25;
    value.values[Interface::volume_constraint_potential] = real_base + 6.25;
    value.values[Interface::total_potential] = real_base + 7.25;
    value.values[Interface::kinetic_energy] = real_base + 8.25;
    value.values[Interface::gravitational_energy] = real_base + 9.25;
    value.values[Interface::gravitational_potential_power] = real_base + 10.25;
    value.values[Interface::surface_wall_potential_power] = real_base + 11.25;
    value.values[Interface::volume_constraint_potential_power] = real_base + 12.25;
    value.values[Interface::bulk_viscous_dissipation_rate] = real_base + 13.25;
    value.values[Interface::external_pressure_power] = real_base + 14.25;
    value.values[Interface::modeled_stored_energy] = real_base + 15.25;
    return value;
}

/// Substages with row counts row_base + 1, ..., 6 and their own changes,
/// in every presence pattern of the change and its accepted part.
ledger::SubstageAccountBreakdown distinctBreakdown(
    std::size_t row_base, double real_base)
{
    using ModeledSubstage = ledger::SubstageAccountChange;
    return {
        .transport = ModeledSubstage{.row_count = row_base + 1u,
                                     .modeled_energy_change = real_base + 0.5,
                                     .accepted_modeled_energy_change = real_base + 1.5},
        .limiting = ModeledSubstage{.row_count = row_base + 2u,
                                    .modeled_energy_change = real_base + 2.5,
                                    .accepted_modeled_energy_change = std::nullopt},
        .reinitialization = ModeledSubstage{.row_count = row_base + 3u,
                                            .modeled_energy_change = std::nullopt,
                                            .accepted_modeled_energy_change = real_base + 3.5},
        .geometry_reconciliation = ModeledSubstage{.row_count = row_base + 4u,
                                                   .modeled_energy_change = std::nullopt,
                                                   .accepted_modeled_energy_change = std::nullopt},
        .global_correction = ModeledSubstage{.row_count = row_base + 5u,
                                             .modeled_energy_change = real_base + 4.5,
                                             .accepted_modeled_energy_change = real_base + 5.5},
        .numerical_maintenance_total = ModeledSubstage{.row_count = row_base + 6u,
                                                       .modeled_energy_change = real_base + 6.5,
                                                       .accepted_modeled_energy_change = real_base + 7.5},
    };
}

/// An account endpoint whose every value is its own: revisions
/// revision_base + 1, ..., 5 and reals real_base + 0.75, ..., 9.75, with
/// every optional value present.
ledger::MaintenanceStepAccount::Endpoint distinctEndpoint(
    std::uint64_t revision_base, double real_base)
{
    ledger::MaintenanceStepAccount::Endpoint endpoint{.values = Row(Endpoint::count)};
    endpoint.algebraic_state_revision = revision_base + 1u;
    endpoint.snapshot_set_revision = revision_base + 2u;
    endpoint.mesh_topology_set_revision = revision_base + 3u;
    endpoint.cut_topology_set_revision = revision_base + 4u;
    endpoint.extension_map_revision = revision_base + 5u;
    endpoint.values[Endpoint::kinetic_energy] = real_base + 0.75;
    endpoint.values[Endpoint::gravitational_energy] = real_base + 1.75;
    endpoint.values[Endpoint::gravitational_potential_power] = real_base + 2.75;
    endpoint.values[Endpoint::liquid_gas_surface_energy] = real_base + 3.75;
    endpoint.values[Endpoint::solid_liquid_wall_energy] = real_base + 4.75;
    endpoint.values[Endpoint::surface_wall_potential_power] = real_base + 5.75;
    endpoint.values[Endpoint::volume_constraint_potential_power] = real_base + 6.75;
    endpoint.values[Endpoint::bulk_viscous_dissipation_rate] = real_base + 7.75;
    endpoint.values[Endpoint::external_pressure_power] = real_base + 8.75;
    endpoint.values[Endpoint::modeled_stored_energy] = real_base + 9.75;
    return endpoint;
}

} // namespace

// Every field of the maintenance work records (map entries R2.144, R2.143,
// R2.135) prints its own value here, so a record that printed one field from
// another field's value fails; the goldens above repeat values across fields.
// The printers do not validate, so the values need not close the ledger's
// identities.  Each optional value is printed present and absent; across the
// three account endpoints each optional value has its own presence pattern
// (present at start, post-transport, end: kinetic yes/yes/yes, modeled
// yes/yes/no, gravitational potential power yes/no/yes, surface-wall power
// no/yes/yes, bulk dissipation yes/no/no, external power no/no/yes,
// gravitational energy no/yes/no, volume-constraint power yes/no/yes,
// extension revision no/yes/yes), so each availability key reads its own
// value.  A before/after group of an interface line prints only when both
// sides hold its value: interface 502 has one side of each group but the
// dissipation.  Whole lines as printed.
TEST(LevelSetMaintenanceWorkLedger, WorkRecordsPrintEachFieldFromItsOwnValue)
{
    ledger::MaintenanceSubstageRow row;
    row.transaction_id = 7101u;
    row.status = EnergyBalanceAttemptStatus::Trial;
    row.substage = Substage::GeometryReconciliation;
    row.step = 7102u;
    row.attempt = 7103u;
    row.time = 0.125;
    row.dt = 0.0625;
    row.algebraic_state_revision_before = 7201u;
    row.algebraic_state_revision_after = 7202u;
    row.snapshot_set_revision_before = 7203u;
    row.snapshot_set_revision_after = 7204u;
    row.mesh_topology_set_revision_before = 7205u;
    row.mesh_topology_set_revision_after = 7206u;
    row.cut_topology_set_revision_before = 7207u;
    row.cut_topology_set_revision_after = 7208u;
    row.extension_map_revision_before = 7209u;
    row.declared_stage = LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint;
    row.before = {distinctFunctionalValue(501, 1000u, 100.0), distinctFunctionalValue(502, 3000u, 300.0)};
    row.after = {distinctFunctionalValue(501, 2000u, 200.0), distinctFunctionalValue(502, 4000u, 400.0)};
    auto& before_502 = row.before[1];
    auto& after_502 = row.after[1];
    after_502.values[Interface::kinetic_energy].reset();
    after_502.values[Interface::gravitational_energy].reset();
    after_502.values[Interface::gravitational_potential_power].reset();
    after_502.values[Interface::modeled_stored_energy].reset();
    before_502.values[Interface::surface_wall_potential_power].reset();
    before_502.values[Interface::volume_constraint_potential_power].reset();
    after_502.values[Interface::external_pressure_power].reset();
    row.numerical_work = 16.5;
    row.accepted_numerical_work = 17.5;
    row.accepted_modeled_energy_numerical_work = 18.5;

    ledger::MaintenanceLedgerAttempt attempt;
    attempt.transaction_id = 7301u;
    attempt.status = EnergyBalanceAttemptStatus::Trial;
    attempt.step = 7302u;
    attempt.attempt = 7303u;
    attempt.time = 0.375;
    attempt.dt = 0.1875;
    attempt.declared_stage = LevelSetMaintenanceScheduleStage::AcceptedEndpointPostStep;
    attempt.extension_map_revision = 7304u;
    attempt.row_count = 7305u;
    attempt.numerical_work = 19.5;
    attempt.accepted_numerical_work = 20.5;
    attempt.modeled_energy_numerical_work = 21.5;
    attempt.modeled_energy_breakdown = distinctBreakdown(10u, 30.0);

    ledger::MaintenanceStepAccount account;
    account.step = 7401u;
    account.attempt = 7402u;
    account.time = 0.625;
    account.dt = 0.3125;
    account.transaction_count = 7403u;
    account.row_count = 7404u;
    account.modeled_energy_breakdown = distinctBreakdown(20u, 40.0);
    auto start = distinctEndpoint(7500u, 50.0);
    start.values[Endpoint::surface_wall_potential_power].reset();
    start.values[Endpoint::external_pressure_power].reset();
    start.values[Endpoint::gravitational_energy].reset();
    start.extension_map_revision.reset();
    auto post = distinctEndpoint(7600u, 60.0);
    post.values[Endpoint::gravitational_potential_power].reset();
    post.values[Endpoint::bulk_viscous_dissipation_rate].reset();
    post.values[Endpoint::external_pressure_power].reset();
    post.values[Endpoint::volume_constraint_potential_power].reset();
    auto end = distinctEndpoint(7700u, 70.0);
    end.values[Endpoint::modeled_stored_energy].reset();
    end.values[Endpoint::bulk_viscous_dissipation_rate].reset();
    end.values[Endpoint::gravitational_energy].reset();
    account.maintenance_start = start;
    account.post_transport = post;
    account.maintenance_end = end;
    account.numerical_maintenance_endpoint_residual = 81.5;

    const auto record = ledger::maintenanceSubstageRowRecord(ledgerSchema(), row);
    const std::string head = "LevelSetMaintenanceWorkLedger: work row ";
    const std::string row_keys =
        "diagnostic=level_set_maintenance_work_interface transaction_id=7101 substage=geometry_reconciliation "
        "step=7102 attempt=7103 ";
    const std::vector<std::string> expected_row{
        head + "diagnostic=level_set_maintenance_work transaction_id=7101 status=trial "
               "substage=geometry_reconciliation step=7102 attempt=7103 time=0.125 dt=0.0625 "
               "declared_stage=prospective_accepted_endpoint algebraic_state_revision_before=7201 "
               "algebraic_state_revision_after=7202 snapshot_set_revision_before=7203 "
               "snapshot_set_revision_after=7204 mesh_topology_set_revision_before=7205 "
               "mesh_topology_set_revision_after=7206 cut_topology_set_revision_before=7207 "
               "cut_topology_set_revision_after=7208 extension_map_revision_before=7209 "
               "extension_map_revision_after=0 authoritative_functional_count=2 "
               "numerical_work_sign=potential_after_minus_before numerical_work=16.5 accepted_numerical_work=17.5 "
               "modeled_energy_work_available=false modeled_energy_numerical_work=0 "
               "accepted_modeled_energy_numerical_work=18.5 modeled_energy_classification=numerical_maintenance_change "
               "legacy_account_scope=maintenance_surface_wall_volume_potential "
               "modeled_account_scope=kinetic_gravitational_surface_young_wall "
               "complete_time_discrete_energy_identity=false",
        head + row_keys +
            "interface_marker=501 before_snapshot_revision=1001 after_snapshot_revision=2001 "
            "before_mesh_topology_revision=1002 after_mesh_topology_revision=2002 before_cut_topology_revision=1003 "
            "after_cut_topology_revision=2003 before_liquid_volume=100.25 after_liquid_volume=200.25 "
            "before_liquid_gas_area=101.25 after_liquid_gas_area=201.25 before_wetted_wall_area=102.25 "
            "after_wetted_wall_area=202.25 before_contact_measure=103.25 after_contact_measure=203.25 "
            "before_surface_energy=104.25 after_surface_energy=204.25 before_young_wall_energy=105.25 "
            "after_young_wall_energy=205.25 before_volume_constraint_potential=106.25 "
            "after_volume_constraint_potential=206.25 before_total_potential=107.25 after_total_potential=207.25 "
            "before_kinetic_energy=108.25 after_kinetic_energy=208.25 before_gravitational_energy=109.25 "
            "after_gravitational_energy=209.25 before_gravitational_potential_power=110.25 "
            "after_gravitational_potential_power=210.25 before_modeled_stored_energy=115.25 "
            "after_modeled_stored_energy=215.25 before_surface_wall_potential_power=111.25 "
            "after_surface_wall_potential_power=211.25 before_volume_constraint_potential_power=112.25 "
            "after_volume_constraint_potential_power=212.25 before_bulk_viscous_dissipation_rate=113.25 "
            "after_bulk_viscous_dissipation_rate=213.25 before_external_pressure_power=114.25 "
            "after_external_pressure_power=214.25",
        head + row_keys +
            "interface_marker=502 before_snapshot_revision=3001 after_snapshot_revision=4001 "
            "before_mesh_topology_revision=3002 after_mesh_topology_revision=4002 before_cut_topology_revision=3003 "
            "after_cut_topology_revision=4003 before_liquid_volume=300.25 after_liquid_volume=400.25 "
            "before_liquid_gas_area=301.25 after_liquid_gas_area=401.25 before_wetted_wall_area=302.25 "
            "after_wetted_wall_area=402.25 before_contact_measure=303.25 after_contact_measure=403.25 "
            "before_surface_energy=304.25 after_surface_energy=404.25 before_young_wall_energy=305.25 "
            "after_young_wall_energy=405.25 before_volume_constraint_potential=306.25 "
            "after_volume_constraint_potential=406.25 before_total_potential=307.25 after_total_potential=407.25 "
            "before_bulk_viscous_dissipation_rate=313.25 after_bulk_viscous_dissipation_rate=413.25",
    };
    EXPECT_EQ(record.lines(), expected_row);
    EXPECT_TRUE(record.isRootOnly());
    ASSERT_EQ(record.children().size(), 2u);
    for (const auto& child : record.children()) {
        EXPECT_TRUE(child.isRootOnly());
    }

    const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        ledger::logMaintenanceLedgerAttempts(ledgerSchema(),
            std::span<const ledger::MaintenanceLedgerAttempt>(&attempt, 1u));
        ledger::logMaintenanceStepAccount(ledgerSchema(), account);
    });
    if (!svmp::FE::rank_log::oopShouldLog()) {
        EXPECT_TRUE(lines.empty());
        return;
    }
    const std::vector<std::string> expected{
        "[INFO] LevelSetMaintenanceWorkLedger: work attempt diagnostic=level_set_maintenance_work_attempt "
            "transaction_id=7301 status=trial step=7302 attempt=7303 time=0.375 dt=0.1875 "
            "declared_stage=accepted_endpoint_post_step extension_map_revision=7304 row_count=7305 "
            "numerical_work=19.5 accepted_numerical_work=20.5 modeled_energy_work_available=true "
            "modeled_energy_numerical_work=21.5 accepted_modeled_energy_numerical_work=0 "
            "accepted_account_publication=zero_for_rejection "
            "physical_transport_excluded_from_numerical_maintenance=true transport_row_count=11 "
            "transport_modeled_energy_available=true transport_modeled_energy_change=30.5 "
            "accepted_transport_modeled_energy_change=31.5 limiting_row_count=12 "
            "limiting_modeled_energy_available=true limiting_modeled_energy_change=32.5 "
            "accepted_limiting_modeled_energy_change=0 reinitialization_row_count=13 "
            "reinitialization_modeled_energy_available=false reinitialization_modeled_energy_change=0 "
            "accepted_reinitialization_modeled_energy_change=33.5 geometry_reconciliation_row_count=14 "
            "geometry_reconciliation_modeled_energy_available=false geometry_reconciliation_modeled_energy_change=0 "
            "accepted_geometry_reconciliation_modeled_energy_change=0 global_correction_row_count=15 "
            "global_correction_modeled_energy_available=true global_correction_modeled_energy_change=34.5 "
            "accepted_global_correction_modeled_energy_change=35.5 numerical_maintenance_total_row_count=16 "
            "numerical_maintenance_total_modeled_energy_available=true "
            "numerical_maintenance_total_modeled_energy_change=36.5 "
            "accepted_numerical_maintenance_total_modeled_energy_change=37.5 "
            "complete_time_discrete_energy_identity=false",
        "[INFO] LevelSetMaintenanceWorkLedger: accepted-step energy account "
            "diagnostic=level_set_maintenance_accepted_step_energy step=7401 attempt=7402 time=0.625 dt=0.3125 "
            "transaction_count=7403 row_count=7404 physical_transport_excluded_from_numerical_maintenance=true "
            "transport_row_count=21 transport_modeled_energy_available=true "
            "accepted_transport_modeled_energy_change=41.5 limiting_row_count=22 "
            "limiting_modeled_energy_available=false accepted_limiting_modeled_energy_change=0 "
            "reinitialization_row_count=23 reinitialization_modeled_energy_available=true "
            "accepted_reinitialization_modeled_energy_change=43.5 geometry_reconciliation_row_count=24 "
            "geometry_reconciliation_modeled_energy_available=false "
            "accepted_geometry_reconciliation_modeled_energy_change=0 global_correction_row_count=25 "
            "global_correction_modeled_energy_available=true accepted_global_correction_modeled_energy_change=45.5 "
            "numerical_maintenance_total_row_count=26 numerical_maintenance_total_modeled_energy_available=true "
            "accepted_numerical_maintenance_total_modeled_energy_change=47.5 maintenance_start_available=true "
            "maintenance_start_algebraic_state_revision=7501 maintenance_start_snapshot_set_revision=7502 "
            "maintenance_start_mesh_topology_set_revision=7503 maintenance_start_cut_topology_set_revision=7504 "
            "maintenance_start_extension_map_revision=0 maintenance_start_modeled_energy_available=true "
            "maintenance_start_gravitational_potential_power_available=true "
            "maintenance_start_surface_wall_potential_power_available=false "
            "maintenance_start_bulk_viscous_dissipation_available=true "
            "maintenance_start_external_pressure_power_available=false maintenance_start_kinetic_energy=50.75 "
            "maintenance_start_gravitational_energy=0 maintenance_start_gravitational_potential_power=52.75 "
            "maintenance_start_liquid_gas_surface_energy=53.75 maintenance_start_solid_liquid_wall_energy=54.75 "
            "maintenance_start_surface_wall_potential_power=0 "
            "maintenance_start_volume_constraint_potential_power=56.75 "
            "maintenance_start_bulk_viscous_dissipation_rate=57.75 maintenance_start_external_pressure_power=0 "
            "maintenance_start_modeled_stored_energy=59.75 post_transport_available=true "
            "post_transport_algebraic_state_revision=7601 post_transport_snapshot_set_revision=7602 "
            "post_transport_mesh_topology_set_revision=7603 post_transport_cut_topology_set_revision=7604 "
            "post_transport_extension_map_revision=7605 post_transport_modeled_energy_available=true "
            "post_transport_gravitational_potential_power_available=false "
            "post_transport_surface_wall_potential_power_available=true "
            "post_transport_bulk_viscous_dissipation_available=false "
            "post_transport_external_pressure_power_available=false post_transport_kinetic_energy=60.75 "
            "post_transport_gravitational_energy=61.75 post_transport_gravitational_potential_power=0 "
            "post_transport_liquid_gas_surface_energy=63.75 post_transport_solid_liquid_wall_energy=64.75 "
            "post_transport_surface_wall_potential_power=65.75 post_transport_volume_constraint_potential_power=0 "
            "post_transport_bulk_viscous_dissipation_rate=0 post_transport_external_pressure_power=0 "
            "post_transport_modeled_stored_energy=69.75 maintenance_end_available=true "
            "maintenance_end_algebraic_state_revision=7701 maintenance_end_snapshot_set_revision=7702 "
            "maintenance_end_mesh_topology_set_revision=7703 maintenance_end_cut_topology_set_revision=7704 "
            "maintenance_end_extension_map_revision=7705 maintenance_end_modeled_energy_available=false "
            "maintenance_end_gravitational_potential_power_available=true "
            "maintenance_end_surface_wall_potential_power_available=true "
            "maintenance_end_bulk_viscous_dissipation_available=false "
            "maintenance_end_external_pressure_power_available=true maintenance_end_kinetic_energy=70.75 "
            "maintenance_end_gravitational_energy=0 maintenance_end_gravitational_potential_power=72.75 "
            "maintenance_end_liquid_gas_surface_energy=73.75 maintenance_end_solid_liquid_wall_energy=74.75 "
            "maintenance_end_surface_wall_potential_power=75.75 "
            "maintenance_end_volume_constraint_potential_power=76.75 "
            "maintenance_end_bulk_viscous_dissipation_rate=0 maintenance_end_external_pressure_power=78.75 "
            "maintenance_end_modeled_stored_energy=0 physical_transport_endpoint_residual_available=false "
            "physical_transport_endpoint_residual=0 numerical_maintenance_endpoint_residual_available=true "
            "numerical_maintenance_endpoint_residual=81.5 complete_time_discrete_energy_identity=false",
        kConsoleLineAfterPrecisionChange,
    };
    EXPECT_EQ(lines, expected);
}

TEST(LevelSetMaintenanceWorkLedger, ChannelPositionsNameTheirCatalogueRows)
{
    const auto& schema = ledgerSchema();
    const auto expect_position = [](const svmp::FE::systems::RecordCatalogue& catalogue, std::size_t position,
                                    const char* name) {
        ASSERT_LT(position, catalogue.channels.size()) << name;
        EXPECT_EQ(catalogue.channels.at(position).name, name) << catalogue.subject;
    };
    const auto& interface = schema.interface_channels;
    EXPECT_EQ(interface.channels.size(), std::size_t{Interface::count});
    expect_position(interface, Interface::active_measure, "active_measure");
    expect_position(interface, Interface::liquid_gas_area, "liquid_gas_area");
    expect_position(interface, Interface::wetted_wall_area, "wetted_wall_area");
    expect_position(interface, Interface::contact_measure, "contact_measure");
    expect_position(interface, Interface::surface_energy, "surface_energy");
    expect_position(interface, Interface::young_wall_energy, "young_wall_energy");
    expect_position(interface, Interface::volume_constraint_potential, "volume_constraint_potential");
    expect_position(interface, Interface::total_potential, "total_potential");
    expect_position(interface, Interface::kinetic_energy, "kinetic_energy");
    expect_position(interface, Interface::gravitational_energy, "gravitational_energy");
    expect_position(interface, Interface::gravitational_potential_power, "gravitational_potential_power");
    expect_position(interface, Interface::surface_wall_potential_power, "surface_wall_potential_power");
    expect_position(interface, Interface::volume_constraint_potential_power, "volume_constraint_potential_power");
    expect_position(interface, Interface::bulk_viscous_dissipation_rate, "bulk_viscous_dissipation_rate");
    expect_position(interface, Interface::external_pressure_power, "external_pressure_power");
    expect_position(interface, Interface::modeled_stored_energy, "modeled_stored_energy");
    const auto& endpoint = schema.endpoint;
    EXPECT_EQ(endpoint.channels.size(), std::size_t{Endpoint::count});
    expect_position(endpoint, Endpoint::liquid_gas_surface_energy, "liquid_gas_surface_energy");
    expect_position(endpoint, Endpoint::solid_liquid_wall_energy, "solid_liquid_wall_energy");
    expect_position(endpoint, Endpoint::kinetic_energy, "kinetic_energy");
    expect_position(endpoint, Endpoint::gravitational_energy, "gravitational_energy");
    expect_position(endpoint, Endpoint::gravitational_potential_power, "gravitational_potential_power");
    expect_position(endpoint, Endpoint::surface_wall_potential_power, "surface_wall_potential_power");
    expect_position(endpoint, Endpoint::volume_constraint_potential_power, "volume_constraint_potential_power");
    expect_position(endpoint, Endpoint::external_pressure_power, "external_pressure_power");
    expect_position(endpoint, Endpoint::bulk_viscous_dissipation_rate, "bulk_viscous_dissipation_rate");
    expect_position(endpoint, Endpoint::modeled_stored_energy, "modeled_stored_energy");

    // The energy balance's records: the accepted group's energy endpoint, its kinetic work and the residual work,
    // whose positions are the residual-work enumerators (the one name table).
    using EnergyEndpoint = post::FreeSurfaceEnergyEndpointRecordChannel;
    const auto& energy = post::freeSurfaceEnergyEndpointRecord();
    EXPECT_EQ(energy.channels.size(), std::size_t{EnergyEndpoint::count});
    expect_position(energy, EnergyEndpoint::kinetic_energy, "kinetic_energy");
    expect_position(energy, EnergyEndpoint::gravitational_energy, "gravitational_energy");
    expect_position(energy, EnergyEndpoint::gravitational_potential_power, "gravitational_potential_power");
    expect_position(energy, EnergyEndpoint::liquid_gas_surface_energy, "liquid_gas_surface_energy");
    expect_position(energy, EnergyEndpoint::solid_liquid_wall_energy, "solid_liquid_wall_energy");
    expect_position(energy, EnergyEndpoint::surface_wall_potential_power, "surface_wall_potential_power");
    expect_position(energy, EnergyEndpoint::bulk_viscous_dissipation_rate, "bulk_viscous_dissipation_rate");
    expect_position(energy, EnergyEndpoint::external_pressure_power, "external_pressure_power");
    expect_position(energy, EnergyEndpoint::navier_slip_dissipation_rate, "navier_slip_dissipation_rate");
    expect_position(energy, EnergyEndpoint::line_friction_dissipation_rate, "line_friction_dissipation_rate");
    using KineticWork = post::FreeSurfaceKineticWorkRecordChannel;
    const auto& kinetic_work = post::freeSurfaceKineticWorkRecord();
    EXPECT_EQ(kinetic_work.channels.size(), std::size_t{KineticWork::count});
    expect_position(kinetic_work, KineticWork::kinetic_energy_before_on_endpoint_domain,
                    "kinetic_energy_before_on_endpoint_domain");
    expect_position(kinetic_work, KineticWork::time_discretization_loss, "time_discretization_loss");
    namespace free_surface = svmp::Physics::formulations::navier_stokes::free_surface;
    using Residual = free_surface::FreeSurfaceResidualWorkChannel;
    const auto& residual = post::freeSurfaceResidualWorkRecord();
    EXPECT_EQ(residual.channels.size(), free_surface::residualWorkChannelNames.size());
    for (const auto channel : {Residual::Convection, Residual::PressureContinuity, Residual::NonconservativeBodyForce,
                               Residual::WeakBoundary, Residual::VmsPspg, Residual::CutStabilization,
                               Residual::GhostPenalty}) {
        const auto position = static_cast<std::size_t>(channel);
        expect_position(residual, position, std::string(free_surface::residualWorkChannelNames[position]).c_str());
    }
}

/// The text of the first refusal of staging @p value, or "staged".
std::string stagingRefusal(const InterfaceChannelValues& value)
{
    MaintenanceSubstageLedger ledger{post::maintenanceLedgerSchema()};
    ledger.beginTransaction(transaction(131u));
    try {
        ledger.stageRow(Substage::Reinitialization, 3001u, 3002u, {value}, {value});
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    return "staged";
}

TEST(LevelSetMaintenanceWorkLedger, ValueChecksRunInTodaysTextOrder)
{
    const std::string text1 = post::kMaintenanceLedgerValuesInvalid;
    const std::string text2 = "Level-set maintenance total potential must equal the surface, Young-wall, and "
                              "volume-constraint contributions.";
    const std::string text3 = "Level-set maintenance active-volume energy channels must be supplied together.";
    const std::string text4 = "Level-set maintenance modeled stored-energy channels are invalid or inconsistent.";
    const std::string text5 = "Level-set maintenance endpoint power or dissipation channels are invalid.";
    const std::string text6 =
        "Level-set maintenance endpoint functional-power channels must be supplied together.";
    const auto owner = ownerValue(2.0, 501u, 4.0, 1.5);
    EXPECT_EQ(stagingRefusal(owner), "staged");

    // 1 before 2: a negative measure and an open total potential.
    auto v = owner;
    v.values[Interface::active_measure] = -1.0;
    v.values[Interface::total_potential].value() += 1.0;
    EXPECT_EQ(stagingRefusal(v), text1);
    // 2 before 3: an open total potential and an owner channel without the owner.
    v = owner;
    v.values[Interface::total_potential].value() += 1.0;
    v.values[Interface::gravitational_energy].reset();
    EXPECT_EQ(stagingRefusal(v), text2);
    // 3 before 4: an owner channel without the owner and a negative kinetic energy.
    v = owner;
    v.values[Interface::gravitational_energy].reset();
    v.values[Interface::kinetic_energy] = -1.0;
    EXPECT_EQ(stagingRefusal(v), text3);
    // 4 before 6: an open modeled stored energy and one functional power alone.
    v = owner;
    v.values[Interface::modeled_stored_energy].value() += 1.0;
    v.values[Interface::surface_wall_potential_power] = 0.25;
    EXPECT_EQ(stagingRefusal(v), text4);
    // 6 before 5: one functional power alone and a negative dissipation.
    v = owner;
    v.values[Interface::surface_wall_potential_power] = 0.25;
    v.values[Interface::bulk_viscous_dissipation_rate] = -1.0;
    EXPECT_EQ(stagingRefusal(v), text6);
    // A negative kinetic energy alone is the owner channels' text, not text 1.
    v = owner;
    v.values[Interface::kinetic_energy] = -1.0;
    EXPECT_EQ(stagingRefusal(v), text4);
    // An absent kinetic energy with a present gravitational energy: text 3 before the owner channels' step.
    v = functionalValue(2.0, 501u);
    v.values[Interface::gravitational_energy] = 1.0;
    EXPECT_EQ(stagingRefusal(v), text3);
    // A modeled stored energy that is not finite, with the owner present: text 4.
    v = owner;
    v.values[Interface::modeled_stored_energy] = std::numeric_limits<double>::infinity();
    EXPECT_EQ(stagingRefusal(v), text4);
    // The powers' flags alone: text 5.
    v = owner;
    v.values[Interface::bulk_viscous_dissipation_rate] = -1.0;
    EXPECT_EQ(stagingRefusal(v), text5);
}

namespace {

/// The text of the refusal to account for one accepted row that stages @p values on both sides, or "accepted".
std::string accountRefusal(const std::vector<InterfaceChannelValues>& values)
{
    MaintenanceSubstageLedger ledger{post::maintenanceLedgerSchema()};
    ledger.beginTransaction(transaction(141u));
    ledger.stageRow(Substage::Reinitialization, 3101u, 3102u, values, values);
    ledger.commitTransaction();
    try {
        (void)ledger::accumulateMaintenanceStepAccount(ledgerSchema(), ledger.acceptedAttempts(),
                                                       ledger.acceptedRows());
    } catch (const std::invalid_argument& error) {
        return std::string("invalid_argument: ") + error.what();
    } catch (const std::overflow_error& error) {
        return std::string("overflow_error: ") + error.what();
    }
    return "accepted";
}

} // namespace

TEST(LevelSetMaintenanceWorkLedger, EndpointRefusalsKeepTheirTexts)
{
    // The values' checks do not count dissipation owners: two interfaces may each hold one.
    auto first = functionalValue(2.0, 601u, 407);
    auto second = functionalValue(5.0, 611u, 409);
    first.values[Interface::bulk_viscous_dissipation_rate] = 0.25;
    second.values[Interface::bulk_viscous_dissipation_rate] = 0.5;
    EXPECT_EQ(accountRefusal({first, second}),
              "invalid_argument: An accepted-step maintenance endpoint has more than one bulk-dissipation owner.");

    // No active-volume owner, so no modeled stored energy is summed, and the surface energies sum past the
    // largest real.
    constexpr double kLargest = std::numeric_limits<double>::max();
    const auto large_first = functionalValue(kLargest, 601u, 407, kLargest, 0.0);
    const auto large_second = functionalValue(kLargest, 611u, 409, kLargest, 0.0);
    EXPECT_EQ(accountRefusal({large_first, large_second}),
              "overflow_error: Accepted-step maintenance endpoint energy sums are not finite.");
}
