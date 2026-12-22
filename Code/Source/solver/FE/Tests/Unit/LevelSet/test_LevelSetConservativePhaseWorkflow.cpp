/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/LevelSetConservativePhaseWorkflow.h"
#include "LevelSet/LevelSetGeometry.h"
#include "LevelSet/LevelSetMaintenanceSchedule.h"
#include "LevelSet/LevelSetPhaseGeometryReconciliation.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace ls = svmp::FE::level_set;
using svmp::FE::Real;

/// A transaction that only counts refreshes.
class CountingTransaction final : public ls::ConservativePhaseGeometryTransaction {
public:
    ls::ConservativePhaseGeometryRefresh refresh(std::span<const Real>) override
    {
        ++refreshes;
        return {};
    }
    bool active() const noexcept override { return true; }
    bool publicationStarted() const noexcept override { return false; }
    void commit() override {}
    void rollback() override {}

    int refreshes{0};
};

TEST(LevelSetConservativePhaseWorkflow, MomentMismatchIsTargetMinusCurrent)
{
    const std::vector<Real> current{1.0, 2.0, 3.0};
    const std::vector<Real> target{1.5, 1.0, 3.0};
    const auto mismatch = ls::conservativePhaseMomentMismatch(current, target);
    EXPECT_EQ(mismatch.maximum_nodal_residual, 1.0);
    EXPECT_EQ(mismatch.residual_norm, std::sqrt(Real{1.25}));
    EXPECT_EQ(mismatch.total_residual, -0.5);

    EXPECT_THROW((void)ls::conservativePhaseMomentMismatch(
                     current, std::vector<Real>(2, 0.0)),
                 std::runtime_error);
    const std::vector<Real> infinite{
        std::numeric_limits<Real>::infinity(), 2.0, 3.0};
    EXPECT_THROW((void)ls::conservativePhaseMomentMismatch(current, infinite),
                 std::runtime_error);
}

TEST(LevelSetConservativePhaseWorkflow, StageRealsCompareByBitPattern)
{
    EXPECT_TRUE(ls::sameConservativePhaseStageRealBits(0.25, 0.25));
    EXPECT_FALSE(ls::sameConservativePhaseStageRealBits(0.0, -0.0));
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(ls::sameConservativePhaseStageRealBits(nan, nan));
}

TEST(LevelSetConservativePhaseWorkflow, ArtifactFingerprintMixesStringsByContent)
{
    std::uint64_t from_string = 14695981039346656037ull;
    std::uint64_t from_view = 14695981039346656037ull;
    std::uint64_t other = 14695981039346656037ull;
    ls::mixConservativePhaseArtifactFingerprint(from_string, std::string("phase"));
    ls::mixConservativePhaseArtifactFingerprint(from_view, std::string_view("phase"));
    ls::mixConservativePhaseArtifactFingerprint(other, std::string_view("phasf"));
    EXPECT_EQ(from_string, from_view);
    EXPECT_NE(from_view, other);
}

TEST(LevelSetConservativePhaseWorkflow, MaintenanceScheduleWordsAreCanonical)
{
    std::vector<std::uint64_t> words;
    svmp::FE::appendCanonicalBool(words, true);
    svmp::FE::appendCanonicalSignExtended(words, -1);
    svmp::FE::appendCanonicalReal(words, 1.0);
    svmp::FE::appendCanonicalString(words, "ab");
    svmp::FE::appendCanonicalSignExtended(words, ls::MaintenanceSubstage::Limiting);
    const std::vector<std::uint64_t> expected{
        1u, ~std::uint64_t{0}, 0x3ff0000000000000ull, 2u, 97u, 98u, 1u};
    EXPECT_EQ(words, expected);
    EXPECT_TRUE(ls::collectiveLevelSetMaintenanceCanonicalWordsAgree(
        words, svmp::FE::systems::CollectiveCommunicator{}));
}

TEST(LevelSetConservativePhaseWorkflow, WithoutAnFESystemTheWorkflowDoesNotTouchItsRequests)
{
    const ls::LevelSetTransportOptions transport{};
    const std::optional<ls::ActiveCutVolumeRequest> volume_cut_request{};
    bool initialized = false;
    std::optional<ls::LevelSetP1PhaseTransportGraph> graph{};
    const ls::ConservativePhaseRequest::Configuration configuration{
        transport, volume_cut_request, 0.0};
    std::vector<ls::ConservativePhaseRequest> requests{
        ls::ConservativePhaseRequest{&configuration, {initialized, graph}}};
    const ls::ConservativePhaseWorkflowHost host{};

    ls::initializeConservativePhaseStates(host, requests);
    EXPECT_FALSE(initialized);
    EXPECT_FALSE(graph.has_value());

    std::vector<Real> candidate{0.0, 1.0};
    CountingTransaction transaction;
    const auto reconciliation = ls::reconcileConservativePhaseGeometry(
        host, requests.front(), {}, candidate, transaction);
    EXPECT_FALSE(reconciliation.success);
    EXPECT_EQ(reconciliation.diagnostic,
              "Conservative phase geometry reconciliation requires an FE system");
    EXPECT_EQ(transaction.refreshes, 0);
    EXPECT_EQ(candidate, (std::vector<Real>{0.0, 1.0}));
}

// ---------------------------------------------------------------------------
// Phase-integral audit of a maintenance step
// ---------------------------------------------------------------------------

using Side = svmp::FE::geometry::CutIntegrationSide;

/// The audit texts of these tests: each names its check.
constexpr ls::PhaseIntegralAuditTexts kAuditTexts{
    .invalid_side_states = "invalid side states",
    .side_invalid = "side invalid",
    .delta_inconsistent = "delta inconsistent",
    .side_gate_inconsistent = "side gate inconsistent",
    .provenance_invalid = "provenance invalid",
    .metadata_invalid = "metadata invalid",
    .verdict_inconsistent = "verdict inconsistent"};

/// The complete geometry revision of interface 71 at value revision @p value
/// and snapshot @p snapshot.
svmp::FE::interfaces::LevelSetGeometryRevision auditedGeometry(std::uint64_t value,
                                                               std::uint64_t snapshot)
{
    svmp::FE::interfaces::LevelSetGeometryRevision revision;
    revision.source_id = "field:0";
    revision.domain_id = "interface";
    revision.interface_marker = 71;
    revision.source_value_revision = value;
    revision.snapshot_revision_key = snapshot;
    return revision;
}

/// A state of interface 71 evaluated on the snapshot of value revision
/// @p value: the negative side has coefficient 1000, measure 0.2 and integral
/// (100, -50, 0), the positive side coefficient 1, measure 0.8 and integral
/// (0.4, -0.2, 0); the field's largest pointwise norm is 0 on both.
ls::PhaseIntegralState auditedState(std::uint64_t value, std::uint64_t snapshot,
                                    std::uint64_t algebraic_revision)
{
    return {.geometry_revision = auditedGeometry(value, snapshot),
            .evaluated_snapshot_revision_key = snapshot,
            .algebraic_revision = algebraic_revision,
            .sides = {ls::PhaseIntegralSideState{.side = Side::Negative,
                                                 .coefficient = 1000.0,
                                                 .measure = 0.2,
                                                 .weighted_measure = 200.0,
                                                 .integral = {100.0, -50.0, 0.0}},
                      ls::PhaseIntegralSideState{.side = Side::Positive,
                                                 .coefficient = 1.0,
                                                 .measure = 0.8,
                                                 .weighted_measure = 0.8,
                                                 .integral = {0.4, -0.2, 0.0}}}};
}

/// The text of the std::invalid_argument @p call throws; empty when it
/// throws none.
template <class Call>
std::string invalidArgumentText(Call&& call)
{
    try {
        call();
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    return {};
}

TEST(PhaseIntegralAudit, AcceptsAnUnchangedIntegralOverAnUnchangedMeasure)
{
    const auto raw = auditedState(11u, 101u, 201u);
    const auto corrected = auditedState(12u, 102u, 202u);
    const auto audit = ls::auditPhaseIntegral(71, raw, corrected, 1.0e-12, kAuditTexts);
    EXPECT_TRUE(audit.satisfied);
    EXPECT_FALSE(audit.field_update_applied);
    EXPECT_EQ(audit.interface_marker, 71);
    EXPECT_EQ(audit.raw_algebraic_revision, 201u);
    EXPECT_EQ(audit.corrected_algebraic_revision, 202u);
    EXPECT_EQ(audit.raw_geometry_revision.snapshot_revision_key, 101u);
    EXPECT_EQ(audit.corrected_geometry_revision.snapshot_revision_key, 102u);
    EXPECT_EQ(audit.relative_tolerance, 1.0e-12);
    for (std::size_t index = 0; index < 2u; ++index) {
        const auto& side = audit.sides[index];
        EXPECT_EQ(side.side, raw.sides[index].side);
        EXPECT_EQ(side.coefficient, raw.sides[index].coefficient);
        EXPECT_EQ(side.raw_measure, raw.sides[index].measure);
        EXPECT_EQ(side.corrected_weighted_measure, corrected.sides[index].weighted_measure);
        EXPECT_EQ(side.raw_integral, raw.sides[index].integral);
        EXPECT_EQ(side.delta, (std::array<Real, 3>{0.0, 0.0, 0.0}));
        EXPECT_EQ(side.delta_norm, 0.0);
        EXPECT_TRUE(side.satisfied);
    }
    // The reference norm is the larger integral norm, here |(100, -50, 0)|.
    EXPECT_EQ(audit.sides[0].reference_norm, std::sqrt(Real{12500.0}));
    EXPECT_NO_THROW(ls::requireConsistentPhaseIntegralAudit(audit, kAuditTexts));
}

// A field near zero has an integral near zero.  A move of the level set that
// moves measure between the sides moves the field's integral over that
// measure with it, and the audit admits that change; an untracked change of
// the same side is not admitted.
TEST(PhaseIntegralAudit, AdmitsTheIntegralAMovedMeasureCarries)
{
    auto raw = auditedState(31u, 501u, 601u);
    raw.sides[0].integral = {1.0e-9, 0.0, 0.0};
    raw.sides[0].maximum_pointwise_norm = 1.0e-3;
    raw.sides[1].integral = {0.0, 0.0, 0.0};
    raw.sides[1].maximum_pointwise_norm = 1.0e-3;
    auto corrected = raw;
    corrected.geometry_revision = auditedGeometry(32u, 502u);
    corrected.evaluated_snapshot_revision_key = 502u;
    corrected.algebraic_revision = 602u;
    constexpr Real moved = 1.0e-10;
    corrected.sides[0].measure += moved;
    corrected.sides[0].weighted_measure = corrected.sides[0].coefficient * corrected.sides[0].measure;
    corrected.sides[1].measure -= moved;
    corrected.sides[1].weighted_measure = corrected.sides[1].coefficient * corrected.sides[1].measure;
    // What the moved measure carries: coefficient * norm * moved = 1e-10.
    corrected.sides[0].integral[0] += Real{1000.0} * Real{1.0e-3} * moved;

    const auto audit = ls::auditPhaseIntegral(71, raw, corrected, 1.0e-10, kAuditTexts);
    EXPECT_TRUE(audit.sides[0].satisfied)
        << audit.sides[0].delta_norm << " > " << audit.sides[0].allowed_delta;
    EXPECT_TRUE(audit.satisfied);
    EXPECT_EQ(audit.sides[0].maximum_pointwise_norm, 1.0e-3);
    EXPECT_EQ(audit.sides[0].integral_scale, corrected.sides[0].weighted_measure * Real{1.0e-3});
    EXPECT_NO_THROW(ls::requireConsistentPhaseIntegralAudit(audit, kAuditTexts));

    // A change a hundred times larger is not carried by the moved measure.
    auto untracked = corrected;
    untracked.sides[0].integral[0] = raw.sides[0].integral[0] + Real{1.0e-8};
    untracked.algebraic_revision = 603u;
    const auto rejected = ls::auditPhaseIntegral(71, raw, untracked, 1.0e-10, kAuditTexts);
    EXPECT_FALSE(rejected.sides[0].satisfied);
    EXPECT_FALSE(rejected.satisfied);
    EXPECT_NO_THROW(ls::requireConsistentPhaseIntegralAudit(rejected, kAuditTexts));
}

TEST(PhaseIntegralAudit, RejectsAnUntrackedChangeOfOneSideIntegral)
{
    const auto raw = auditedState(21u, 301u, 401u);
    auto corrected = auditedState(22u, 302u, 402u);
    corrected.sides[0].integral[0] += Real{0.1};
    const auto audit = ls::auditPhaseIntegral(71, raw, corrected, 1.0e-6, kAuditTexts);
    EXPECT_FALSE(audit.satisfied);
    EXPECT_FALSE(audit.sides[0].satisfied);
    EXPECT_TRUE(audit.sides[1].satisfied);
    EXPECT_GT(audit.sides[0].delta_norm, audit.sides[0].allowed_delta);
    EXPECT_EQ(audit.sides[0].delta[0], corrected.sides[0].integral[0] - raw.sides[0].integral[0]);
    // The rejected audit is consistent: rejection is its verdict, not a refusal.
    EXPECT_NO_THROW(ls::requireConsistentPhaseIntegralAudit(audit, kAuditTexts));
}

// Every refusal throws std::invalid_argument with the text of its check, the
// inputs' provenance before the side states, and the audit's own provenance
// before its sides, each side's members before its delta and its gate, and
// the sides before the verdict.
TEST(PhaseIntegralAudit, RefusesEachInconsistencyWithTheTextOfItsCheck)
{
    const auto raw = auditedState(11u, 101u, 201u);
    const auto corrected = auditedState(12u, 102u, 202u);
    const auto audited = [&](int marker, const ls::PhaseIntegralState& a,
                             const ls::PhaseIntegralState& b, Real tolerance) {
        return invalidArgumentText(
            [&] { (void)ls::auditPhaseIntegral(marker, a, b, tolerance, kAuditTexts); });
    };
    EXPECT_EQ(audited(71, raw, corrected, 1.0e-12), "");

    // The inputs' provenance.
    EXPECT_EQ(audited(-1, raw, corrected, 1.0e-12), "provenance invalid");
    EXPECT_EQ(audited(71, raw, corrected, 0.0), "provenance invalid");
    EXPECT_EQ(audited(71, raw, corrected, std::numeric_limits<Real>::infinity()),
              "provenance invalid");
    auto changed = corrected;
    changed.algebraic_revision = 0u;
    EXPECT_EQ(audited(71, raw, changed, 1.0e-12), "provenance invalid");
    changed = corrected;
    changed.evaluated_snapshot_revision_key = 103u;
    EXPECT_EQ(audited(71, raw, changed, 1.0e-12), "provenance invalid");
    changed = corrected;
    changed.geometry_revision.interface_marker = 72;
    EXPECT_EQ(audited(71, raw, changed, 1.0e-12), "provenance invalid");
    changed = corrected;
    changed.geometry_revision.mesh_topology_revision = 5u;
    EXPECT_EQ(audited(71, raw, changed, 1.0e-12), "provenance invalid");
    changed = corrected;
    changed.geometry_revision.source_id.clear();
    EXPECT_EQ(audited(71, raw, changed, 1.0e-12), "provenance invalid");
    // A source value revision may differ: maintenance moved the level set.
    changed = corrected;
    changed.geometry_revision.source_value_revision = 99u;
    EXPECT_EQ(audited(71, raw, changed, 1.0e-12), "");

    // The side states, after the provenance.
    changed = corrected;
    changed.sides[0].side = Side::Positive;
    EXPECT_EQ(audited(71, raw, changed, 1.0e-12), "invalid side states");
    EXPECT_EQ(audited(-1, raw, changed, 1.0e-12), "provenance invalid");
    changed = corrected;
    changed.sides[1].coefficient = 2.0;
    EXPECT_EQ(audited(71, raw, changed, 1.0e-12), "invalid side states");
    changed = corrected;
    changed.sides[0].measure = -0.2;
    EXPECT_EQ(audited(71, raw, changed, 1.0e-12), "invalid side states");
    changed = corrected;
    changed.sides[0].weighted_measure = 201.0;
    EXPECT_EQ(audited(71, raw, changed, 1.0e-12), "invalid side states");
    changed = corrected;
    changed.sides[1].integral[2] = std::numeric_limits<Real>::quiet_NaN();
    EXPECT_EQ(audited(71, raw, changed, 1.0e-12), "invalid side states");
    auto nonpositive = raw;
    nonpositive.sides[1].coefficient = 0.0;
    nonpositive.sides[1].weighted_measure = 0.0;
    changed = corrected;
    changed.sides[1].coefficient = 0.0;
    changed.sides[1].weighted_measure = 0.0;
    EXPECT_EQ(audited(71, nonpositive, changed, 1.0e-12), "invalid side states");

    // The audit's own checks.
    const auto audit = ls::auditPhaseIntegral(71, raw, corrected, 1.0e-12, kAuditTexts);
    const auto required = [&](const ls::PhaseIntegralAudit& candidate) {
        return invalidArgumentText(
            [&] { ls::requireConsistentPhaseIntegralAudit(candidate, kAuditTexts); });
    };
    auto edited = audit;
    edited.field_update_applied = true;
    EXPECT_EQ(required(edited), "metadata invalid");
    edited = audit;
    edited.corrected_geometry_revision.quadrature_policy_key = 7u;
    EXPECT_EQ(required(edited), "metadata invalid");
    edited = audit;
    edited.sides[1].side = Side::Negative;
    EXPECT_EQ(required(edited), "side invalid");
    edited.field_update_applied = true;
    EXPECT_EQ(required(edited), "metadata invalid");
    edited = audit;
    edited.sides[0].allowed_delta = -1.0;
    EXPECT_EQ(required(edited), "side invalid");
    edited = audit;
    edited.sides[1].delta[1] = 1.0;
    EXPECT_EQ(required(edited), "delta inconsistent");
    edited = audit;
    edited.sides[0].reference_norm = 2.0;
    EXPECT_EQ(required(edited), "side gate inconsistent");
    edited = audit;
    edited.sides[1].satisfied = false;
    EXPECT_EQ(required(edited), "side gate inconsistent");
    edited = audit;
    edited.satisfied = false;
    EXPECT_EQ(required(edited), "verdict inconsistent");
}

// OD-F3-3 (b): the audit's identities compare through finiteValuesAgree, so
// an identity whose expected value overflows is refused, where the earlier
// comparison |a - e| <= 64 eps max(1, |a|, |e|) accepted it.  Each class of
// identity: the weighted measure of a side state (coefficient * measure
// overflows), the same identity of an audit's side, a side's delta
// (corrected - raw integral overflows) and its gate (the allowed delta
// overflows).
TEST(PhaseIntegralAudit, RefusesAnIdentityWhoseExpectedValueOverflows)
{
    auto raw = auditedState(41u, 701u, 801u);
    raw.sides[0].coefficient = 1.0e300;
    raw.sides[0].measure = 1.0e10;
    raw.sides[0].weighted_measure = 1.0e300;
    auto corrected = raw;
    corrected.geometry_revision = auditedGeometry(42u, 702u);
    corrected.evaluated_snapshot_revision_key = 702u;
    corrected.algebraic_revision = 802u;
    ASSERT_TRUE(std::isinf(raw.sides[0].coefficient * raw.sides[0].measure));
    EXPECT_EQ(invalidArgumentText([&] {
                  (void)ls::auditPhaseIntegral(71, raw, corrected, 1.0e-10, kAuditTexts);
              }),
              "invalid side states");

    const auto audit = ls::auditPhaseIntegral(71, auditedState(41u, 701u, 801u),
                                              auditedState(42u, 702u, 802u), 1.0e-10,
                                              kAuditTexts);
    const auto required = [&](const ls::PhaseIntegralAudit& candidate) {
        return invalidArgumentText(
            [&] { ls::requireConsistentPhaseIntegralAudit(candidate, kAuditTexts); });
    };
    auto overflowed = audit;
    overflowed.sides[0].coefficient = 1.0e300;
    overflowed.sides[0].raw_measure = 1.0e10;
    overflowed.sides[0].corrected_measure = 1.0e10;
    overflowed.sides[0].raw_weighted_measure = 1.0e300;
    overflowed.sides[0].corrected_weighted_measure = 1.0e300;
    EXPECT_EQ(required(overflowed), "side invalid");

    // Every other member agrees with the overflowed delta as the earlier
    // comparison read it: the delta norm and the reference norm 1e308, the
    // allowed delta 1e-10 * 1e308 and a rejected side.
    overflowed = audit;
    overflowed.sides[1].raw_integral = {-1.0e308, 0.0, 0.0};
    overflowed.sides[1].corrected_integral = {1.0e308, 0.0, 0.0};
    overflowed.sides[1].delta = {1.0e308, 0.0, 0.0};
    overflowed.sides[1].delta_norm = 1.0e308;
    overflowed.sides[1].reference_norm = 1.0e308;
    overflowed.sides[1].allowed_delta = Real{1.0e-10} * Real{1.0e308};
    overflowed.sides[1].satisfied = false;
    overflowed.satisfied = false;
    ASSERT_TRUE(std::isinf(overflowed.sides[1].corrected_integral[0] -
                           overflowed.sides[1].raw_integral[0]));
    EXPECT_EQ(required(overflowed), "delta inconsistent");

    overflowed = audit;
    auto& side = overflowed.sides[1];
    side.maximum_pointwise_norm = 1.0e300;
    side.coefficient = 1.0e300;
    side.raw_measure = 1.0e-10;
    side.corrected_measure = 2.0e-10;
    side.raw_weighted_measure = side.coefficient * side.raw_measure;
    side.corrected_weighted_measure = side.coefficient * side.corrected_measure;
    side.raw_integral = {0.0, 0.0, 0.0};
    side.corrected_integral = {0.0, 0.0, 0.0};
    side.delta = {0.0, 0.0, 0.0};
    side.delta_norm = 0.0;
    side.integral_scale = 0.0;
    side.reference_norm = 0.0;
    side.allowed_delta = 1.0e308;
    side.satisfied = true;
    ASSERT_TRUE(std::isinf(side.coefficient * side.maximum_pointwise_norm *
                           std::abs(side.corrected_measure - side.raw_measure)));
    EXPECT_EQ(required(overflowed), "side gate inconsistent");
}

/// A conservative-phase request's configuration: transport enabled with
/// geometry reconciliation on the level set "phi" at isovalue 0, advected by
/// the phase pair of interface 71.
struct MaintainingConfiguration {
    MaintainingConfiguration()
    {
        transport.conservative_phase.enabled = true;
        transport.conservative_phase.reconcile_geometry = true;
        transport.level_set.field_name = "phi";
        transport.advection.source = ls::LevelSetAdvectionSource::MaterialInterfacePhasePair;
        transport.advection.material_interface_marker = 71;
    }

    ls::LevelSetTransportOptions transport{};
    std::optional<ls::ActiveCutVolumeRequest> volume_cut_request{};
    Real isovalue{0.0};
    bool initialized{false};
    std::optional<ls::LevelSetP1PhaseTransportGraph> graph{};
    std::optional<ls::ConservativePhaseRequest::Configuration> configuration{};

    [[nodiscard]] ls::ConservativePhaseRequest request()
    {
        configuration.emplace(ls::ConservativePhaseRequest::Configuration{
            transport, volume_cut_request, isovalue});
        return ls::ConservativePhaseRequest{&*configuration, {initialized, graph}};
    }
};

// A request maintains an interface when every term holds: conservative
// transport enabled, geometry reconciliation on, the interface's level-set
// field and isovalue, and phase-pair advection of its marker.  The matcher
// counts every such request and returns the first.
TEST(PhaseIntegralAudit, MatchesTheRequestsThatMaintainAnInterface)
{
    ls::LevelSetGeometryDeclaration interface;
    interface.isovalue = 0.0;
    interface.interface_marker = 71;

    std::array<MaintainingConfiguration, 8> configurations{};
    configurations[1].transport.conservative_phase.enabled = false;
    configurations[2].transport.conservative_phase.reconcile_geometry = false;
    configurations[3].transport.level_set.field_name = "psi";
    configurations[4].isovalue = 0.5;
    configurations[5].transport.advection.source = ls::LevelSetAdvectionSource::CoupledField;
    configurations[6].transport.advection.material_interface_marker = 72;
    std::vector<ls::ConservativePhaseRequest> requests;
    for (std::size_t index = 1; index < 7u; ++index) {
        requests.push_back(configurations[index].request());
    }
    std::size_t count = 99u;
    EXPECT_EQ(ls::matchingConservativePhaseRequest(requests, interface, "phi", count), nullptr);
    EXPECT_EQ(count, 0u);

    requests.push_back(configurations[0].request());
    EXPECT_EQ(ls::matchingConservativePhaseRequest(requests, interface, "phi", count),
              &requests.back());
    EXPECT_EQ(count, 1u);
    // The level-set field is the one named: for "psi" only the request of
    // field "psi" maintains the interface.
    EXPECT_EQ(ls::matchingConservativePhaseRequest(requests, interface, "psi", count), &requests[2]);
    EXPECT_EQ(count, 1u);

    requests.push_back(configurations[7].request());
    EXPECT_EQ(ls::matchingConservativePhaseRequest(requests, interface, "phi", count),
              &requests[requests.size() - 2u]);
    EXPECT_EQ(count, 2u);

    EXPECT_EQ(ls::matchingConservativePhaseRequest({}, interface, "phi", count), nullptr);
    EXPECT_EQ(count, 0u);
}

} // namespace
