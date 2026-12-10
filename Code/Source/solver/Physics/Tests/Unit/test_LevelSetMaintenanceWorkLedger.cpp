/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Physics/Formulations/NavierStokes/FreeSurface/LevelSetMaintenanceWorkLedger.h"

#include "FE/Core/LogRecord.h"
#include "FE/Core/RankLog.h"
#include "FE/Systems/SystemCollectives.h"
#include "FE/Tests/Support/CapturedLogLines.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ledger = svmp::Physics::formulations::navier_stokes::free_surface;

namespace {

using ledger::LevelSetAuthoritativeFunctionalValue;
using ledger::LevelSetMaintenanceDeclaredStage;
using ledger::LevelSetMaintenanceWorkLedger;
using ledger::LevelSetMaintenanceWorkStatus;
using ledger::LevelSetMaintenanceWorkTransaction;
using Substage = svmp::FE::level_set::MaintenanceSubstage;

/// One interface with surface energy 3 and Young-wall energy -0.25 unless
/// given, and the volume-constraint potential that closes the total.
LevelSetAuthoritativeFunctionalValue functionalValue(
    double total_potential,
    std::uint64_t snapshot_revision,
    int interface_marker = 407,
    double surface_energy = 3.0,
    double young_wall_energy = -0.25)
{
    LevelSetAuthoritativeFunctionalValue value;
    value.interface_marker = interface_marker;
    value.snapshot_revision = snapshot_revision;
    value.mesh_topology_revision = 19u;
    value.cut_topology_revision = 23u;
    value.active_measure = 1.25;
    value.liquid_gas_area = 2.5;
    value.wetted_wall_area = 0.75;
    value.contact_measure = 0.5;
    value.surface_energy = surface_energy;
    value.young_wall_energy = young_wall_energy;
    value.volume_constraint_potential =
        total_potential - (surface_energy + young_wall_energy);
    value.total_potential = total_potential;
    return value;
}

/// As functionalValue, and the owner of the active-volume energies.
LevelSetAuthoritativeFunctionalValue ownerValue(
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
    value.kinetic_energy = kinetic_energy;
    value.gravitational_energy = gravitational_energy;
    value.gravitational_potential_power = -0.5;
    value.modeled_stored_energy = kinetic_energy + gravitational_energy +
                                  value.surface_energy +
                                  value.young_wall_energy;
    return value;
}

LevelSetMaintenanceWorkTransaction transaction(
    std::uint64_t transaction_id,
    LevelSetMaintenanceDeclaredStage stage =
        LevelSetMaintenanceDeclaredStage::AcceptedEndpointPostStep)
{
    LevelSetMaintenanceWorkTransaction result;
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
    LevelSetMaintenanceWorkLedger ledger;
    const auto before = ledger.mark();
    ledger.beginTransaction(transaction(101u));
    EXPECT_TRUE(ledger.transactionActive());
    ledger.stageRow(Substage::Reinitialization, 1001u, 1002u,
                    {functionalValue(2.0, 501u)},
                    {functionalValue(2.125, 502u)});
    ASSERT_EQ(ledger.trialRows().size(), 1u);
    EXPECT_EQ(ledger.trialRows().front().status,
              LevelSetMaintenanceWorkStatus::Trial);
    EXPECT_DOUBLE_EQ(ledger.trialRows().front().numerical_work, 0.125);
    EXPECT_DOUBLE_EQ(ledger.trialRows().front().accepted_numerical_work, 0.0);

    ledger.commitTransaction();
    EXPECT_FALSE(ledger.transactionActive());
    EXPECT_TRUE(ledger.trialRows().empty());
    ASSERT_EQ(ledger.acceptedRows().size(), 1u);
    const auto& row = ledger.acceptedRows().front();
    EXPECT_EQ(row.status, LevelSetMaintenanceWorkStatus::Accepted);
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
    LevelSetMaintenanceWorkLedger ledger;
    ledger.beginTransaction(transaction(102u));
    ledger.stageRow(Substage::GeometryReconciliation, 2001u, 2002u,
                    {functionalValue(3.0, 601u)},
                    {functionalValue(3.25, 602u)});
    ledger.rejectTransaction();
    EXPECT_TRUE(ledger.acceptedRows().empty());
    ASSERT_EQ(ledger.rejectedRows().size(), 1u);
    EXPECT_EQ(ledger.rejectedRows().front().status,
              LevelSetMaintenanceWorkStatus::Rejected);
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
    LevelSetMaintenanceWorkLedger ledger;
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
    negative_measure.active_measure = -0.25;
    EXPECT_THROW(ledger.stageRow(Substage::GlobalCorrection, 3002u, 3003u,
                                 {functionalValue(3.5, 702u)},
                                 {negative_measure}),
                 std::invalid_argument);
    auto open_potential = functionalValue(3.25, 703u);
    open_potential.total_potential += 0.125;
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

TEST(LevelSetMaintenanceWorkLedger, ModeledEnergyCountsOneActiveVolumeOwnerAcrossInterfaces)
{
    LevelSetMaintenanceWorkLedger ledger;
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
    LevelSetMaintenanceWorkLedger ledger;
    ledger.beginTransaction(transaction(
        107u, LevelSetMaintenanceDeclaredStage::ProspectiveAcceptedEndpoint));
    const auto start = ownerValue(4.0, 901u, 1.0, 2.0);
    const auto transported = ownerValue(4.0, 902u, 1.4, 1.8);
    const auto corrected = ownerValue(4.5, 903u, 1.4, 1.8);
    ledger.stageRow(Substage::Transport, 5001u, 5002u, {start}, {transported});
    ledger.stageRow(Substage::GlobalCorrection, 5002u, 5003u, {transported},
                    {corrected});
    ledger.commitTransaction();

    const auto account = ledger::aggregateLevelSetMaintenanceAcceptedStepEnergy(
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
    EXPECT_DOUBLE_EQ(account->post_transport->liquid_gas_surface_energy, 3.0);
    EXPECT_DOUBLE_EQ(account->post_transport->solid_liquid_wall_energy, -0.25);
    ASSERT_TRUE(account->physical_transport_endpoint_residual.has_value());
    EXPECT_NEAR(*account->physical_transport_endpoint_residual, 0.0, 1.0e-15);

    // No published transaction, no account; rows without an attempt fail.
    EXPECT_FALSE(ledger::aggregateLevelSetMaintenanceAcceptedStepEnergy({}, {})
                     .has_value());
    EXPECT_THROW((void)ledger::aggregateLevelSetMaintenanceAcceptedStepEnergy(
                     {}, ledger.acceptedRows()),
                 std::invalid_argument);
    // A rejected attempt is not part of an accepted-step account.
    LevelSetMaintenanceWorkLedger rejected;
    rejected.beginTransaction(transaction(108u));
    rejected.rejectTransaction();
    EXPECT_THROW((void)ledger::aggregateLevelSetMaintenanceAcceptedStepEnergy(
                     rejected.rejectedAttempts(), {}),
                 std::invalid_argument);
}

TEST(LevelSetMaintenanceWorkLedger, StageObserverRowEvaluatesTheAfterStateAndAdvances)
{
    LevelSetMaintenanceWorkLedger ledger;
    ledger.beginTransaction(transaction(109u));
    std::vector<std::string> calls;
    ledger::LevelSetMaintenanceWorkRowSource source;
    source.functional_values = [&](std::span<const svmp::FE::Real> state) {
        calls.push_back("functionals");
        return std::vector<LevelSetAuthoritativeFunctionalValue>{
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
    std::vector<LevelSetAuthoritativeFunctionalValue> current{
        functionalValue(2.0, 11u)};
    const std::vector<svmp::FE::Real> before{2.0, 11.0};
    const std::vector<svmp::FE::Real> after{2.5, 12.0};
    ledger::stageLevelSetMaintenanceWorkRow(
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
    std::vector<LevelSetAuthoritativeFunctionalValue> stale{
        functionalValue(9.0, 99u)};
    EXPECT_THROW(ledger::stageLevelSetMaintenanceWorkRow(
                     ledger, source, stale, Substage::GlobalCorrection, after,
                     before),
                 std::invalid_argument);
    EXPECT_EQ(stale.front(), functionalValue(9.0, 99u));

    ledger::LevelSetMaintenanceWorkRowSource incomplete;
    EXPECT_THROW(ledger::stageLevelSetMaintenanceWorkRow(
                     ledger, incomplete, current, Substage::GlobalCorrection,
                     after, after),
                 std::invalid_argument);
    ledger.rejectTransaction();
}

TEST(LevelSetMaintenanceWorkLedger, PublicationLogsNameOnlyTheNewOutcome)
{
    LevelSetMaintenanceWorkLedger ledger;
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
    ledger::logLevelSetMaintenanceWorkPublishedSince(
        ledger, mark, LevelSetMaintenanceWorkStatus::Accepted);
    ledger::logLevelSetMaintenanceWorkPublishedSince(
        ledger, mark, LevelSetMaintenanceWorkStatus::Rejected);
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
    EXPECT_THROW(ledger::logLevelSetMaintenanceWorkPublishedSince(
                     ledger, mark, LevelSetMaintenanceWorkStatus::Trial),
                 std::invalid_argument);
}

// A row of two interfaces is one record and one child line per interface
// (map entry R2.144): every key once per line, the row's identifying keys
// on each child.  No gate deck has two interfaces, so the text is checked
// here.
TEST(LevelSetMaintenanceWorkLedger, RowRecordHasOneChildLinePerInterface)
{
    ledger::LevelSetMaintenanceWorkRow row;
    row.transaction_id = 121u;
    row.status = LevelSetMaintenanceWorkStatus::Accepted;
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
    row.declared_stage = LevelSetMaintenanceDeclaredStage::AcceptedEndpointPostStep;
    row.before = {functionalValue(2.0, 41u, 407), ownerValue(1.5, 43u, 0.5, 0.25, 409)};
    row.after = {functionalValue(2.125, 42u, 407), ownerValue(1.75, 44u, 0.75, 0.25, 409)};
    row.numerical_work = 0.375;
    row.accepted_numerical_work = 0.375;

    const auto lines = ledger::levelSetMaintenanceWorkRowRecord(row).lines();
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
    EXPECT_TRUE(ledger::levelSetMaintenanceWorkRowRecord(row).isRootOnly());
}

namespace {

using svmp::FE::test::kConsoleLineAfterPrecisionChange;

/// The values of interface 407 at three states of one accepted step: it owns
/// the active-volume energies and carries every optional power channel.
LevelSetAuthoritativeFunctionalValue goldenOwnerValue(
    double total_potential,
    std::uint64_t snapshot_revision,
    double kinetic_energy,
    double gravitational_energy)
{
  auto value = ownerValue(total_potential, snapshot_revision, kinetic_energy,
                          gravitational_energy, 407);
  value.surface_wall_potential_power = 0.1;
  value.volume_constraint_potential_power = -0.2;
  value.bulk_viscous_dissipation_rate = 0.3;
  value.external_pressure_power = -0.7;
  return value;
}

/// One accepted transaction (transport, then global correction) of the
/// owner interface 407 and the plain interface 409, and one rejected
/// transaction of interface 409 alone (no modeled energy).
struct GoldenLedger {
  LevelSetMaintenanceWorkLedger ledger;
  ledger::LevelSetMaintenanceWorkMark before_accepted{};
  ledger::LevelSetMaintenanceWorkMark before_rejected{};

  GoldenLedger()
  {
    before_accepted = ledger.mark();
    ledger.beginTransaction(transaction(
        201u, LevelSetMaintenanceDeclaredStage::ProspectiveAcceptedEndpoint));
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
        ledger::logLevelSetMaintenanceWorkPublishedSince(
            golden.ledger, golden.before_accepted,
            LevelSetMaintenanceWorkStatus::Accepted);
        ledger::logLevelSetMaintenanceWorkPublishedSince(
            golden.ledger, golden.before_rejected,
            LevelSetMaintenanceWorkStatus::Rejected);
        ledger::logLevelSetMaintenanceWorkPublishedSince(
            golden.ledger, golden.before_rejected,
            LevelSetMaintenanceWorkStatus::Accepted);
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
      ledger::aggregateLevelSetMaintenanceAcceptedStepEnergy(
          golden.ledger.acceptedAttempts(), golden.ledger.acceptedRows());
  ASSERT_TRUE(account.has_value());

  LevelSetMaintenanceWorkLedger empty;
  empty.beginTransaction(transaction(203u));
  empty.commitTransaction();
  const auto empty_account =
      ledger::aggregateLevelSetMaintenanceAcceptedStepEnergy(
          empty.acceptedAttempts(), empty.acceptedRows());
  ASSERT_TRUE(empty_account.has_value());

  const auto lines =
      svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        ledger::logLevelSetMaintenanceAcceptedStepEnergyAccount(*account);
        ledger::logLevelSetMaintenanceAcceptedStepEnergyAccount(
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
      ledger::aggregateLevelSetMaintenanceAcceptedStepEnergy(
          golden.ledger.acceptedAttempts(), golden.ledger.acceptedRows());
  ASSERT_TRUE(account.has_value());
  const auto lines =
      svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        ledger::logLevelSetMaintenanceWorkPublishedSince(
            golden.ledger, golden.before_rejected,
            LevelSetMaintenanceWorkStatus::Rejected);
        ledger::logLevelSetMaintenanceAcceptedStepEnergyAccount(*account);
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
std::vector<LevelSetAuthoritativeFunctionalValue> cancellingValues(bool after)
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
    LevelSetMaintenanceWorkLedger ledger;
    const auto mark = ledger.mark();
    ledger.beginTransaction(transaction(301u, LevelSetMaintenanceDeclaredStage::ProspectiveAcceptedEndpoint));
    ledger.stageRow(Substage::Transport, 9001u, 9002u, cancellingValues(false), cancellingValues(true));
    ledger.commitTransaction();
    const auto account =
        ledger::aggregateLevelSetMaintenanceAcceptedStepEnergy(ledger.acceptedAttempts(), ledger.acceptedRows());
    ASSERT_TRUE(account.has_value());
    ASSERT_TRUE(account->maintenance_start.has_value());
    ASSERT_TRUE(account->post_transport.has_value());
    const auto& start = *account->maintenance_start;
    const auto& post = *account->post_transport;
    ASSERT_TRUE(start.modeled_stored_energy.has_value());
    ASSERT_TRUE(post.modeled_stored_energy.has_value());
    EXPECT_EQ(*start.modeled_stored_energy, 2.0);
    EXPECT_EQ(*post.modeled_stored_energy, 6.0);
    EXPECT_EQ(post.liquid_gas_surface_energy, 0x1p54);
    EXPECT_EQ(post.solid_liquid_wall_energy, -0x1p55);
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
        EXPECT_EQ(((k + g) + post.liquid_gas_surface_energy) + post.solid_liquid_wall_energy, 0.0);
    }
    ASSERT_EQ(ledger.acceptedRows().size(), 1u);
    EXPECT_EQ(ledger.acceptedRows().front().modeled_energy_numerical_work, std::optional<double>{4.0});
    EXPECT_EQ(ledger.acceptedRows().front().numerical_work, 0.0);

    const auto lines = svmp::FE::test::capturedLogLinesAfterPrecisionChange([&] {
        ledger::logLevelSetMaintenanceWorkPublishedSince(ledger, mark, LevelSetMaintenanceWorkStatus::Accepted);
        ledger::logLevelSetMaintenanceAcceptedStepEnergyAccount(*account);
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
