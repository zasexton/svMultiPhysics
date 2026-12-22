/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Assembly/CutIntegrationContext.h"
#include "LevelSet/AcceptedInterfaceRecords.h"
#include "LevelSet/Maintenance/LevelSetWallAwareMaintenance.h"
#include "Systems/FESystem.h"
#include "Systems/SystemCollectives.h"
#include "Tests/Support/QuadCutSnapshotFixture.h"

#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace svmp::FE::level_set::test {
namespace {

namespace quad_cut = svmp::FE::testing::quad_cut;

/// One generated interface's snapshot on its one-cell mesh, installed in the
/// cut integration context of a system on that mesh.
struct SnapshotSystem {
    std::shared_ptr<quad_cut::SingleQuadBoundaryMesh> mesh{};
    std::shared_ptr<const interfaces::LevelSetGeometrySnapshot> snapshot{};
    std::unique_ptr<systems::FESystem> system{};
    int interface_marker{-1};
    int boundary_marker{-1};

    [[nodiscard]] std::uint64_t revision() const { return snapshot->revision().snapshot_revision_key; }
};

void install(SnapshotSystem& s)
{
    ASSERT_TRUE(s.snapshot);
    s.system = std::make_unique<systems::FESystem>(s.mesh);
    auto context = std::make_shared<assembly::CutIntegrationContext>();
    context->addLevelSetGeometrySnapshot(s.snapshot);
    s.system->setCutIntegrationContext(context);
}

/// The vertical cut of one quadrilateral, meeting its boundary 13 at one point.
SnapshotSystem quadSystem()
{
    SnapshotSystem s;
    s.interface_marker = 107;
    s.boundary_marker = 13;
    s.mesh = std::make_shared<quad_cut::SingleQuadBoundaryMesh>(s.boundary_marker);
    s.mesh->enableRevisionTracking();
    s.snapshot = quad_cut::verticalCutSnapshot(*s.mesh, s.interface_marker, s.boundary_marker);
    install(s);
    return s;
}

/// The cut y = 1/2 of the reference triangle, meeting its boundary 17 (the
/// faces y = 0 and x = 0) at (0, 1/2).
SnapshotSystem triangleSystem()
{
    SnapshotSystem s;
    s.interface_marker = 151;
    s.boundary_marker = 17;
    s.mesh = std::make_shared<quad_cut::SingleQuadBoundaryMesh>(
        s.boundary_marker, 0, 1, 0, true, ElementType::Triangle3,
        std::vector<std::array<Real, 3>>{{{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}},
        /*expose_opposite_face=*/true);
    s.mesh->enableRevisionTracking();
    s.snapshot = quad_cut::triangleCutSnapshot(*s.mesh, s.interface_marker, s.boundary_marker, {{-0.5, -0.5, 0.5}});
    install(s);
    return s;
}

using ConstraintTuple = std::tuple<int, int, GlobalIndex, std::uint64_t>;

std::vector<ConstraintTuple> tuples(const std::vector<LevelSetContactCellConstraint>& constraints)
{
    std::vector<ConstraintTuple> out;
    for (const auto& c : constraints) {
        out.emplace_back(c.interface_marker, c.boundary_marker, c.parent_cell_global_id, c.geometry_revision);
    }
    return out;
}

template <class Act>
std::string runtimeErrorText(Act&& act)
{
    try {
        act();
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return "accepted";
}

/// The walls of one interface, all taking their cells from the endpoint snapshot.
LevelSetWallAwareMaintenanceInput endpointInput(int interface_marker, std::vector<int> walls)
{
    LevelSetWallAwareMaintenanceInput input;
    auto& field_interface = input.interfaces.emplace_back();
    field_interface.interface_marker = interface_marker;
    for (const int marker : walls) {
        LevelSetWallAwareWall entry;
        entry.boundary_marker = marker;
        field_interface.walls.push_back(entry);
    }
    return input;
}

// The endpoint-snapshot walls of boundary-aware maintenance take the owned,
// retained contact rules of their interface's current snapshot: one canonical
// constraint per parent cell, interface and boundary.  A boundary the
// interface does not meet adds none, an interface without walls is skipped,
// and a missing or stale snapshot is refused with its text.  On a simplex and
// on a quadrilateral parent (pinned before the rule loop was shared with the
// accepted-stage capture).
TEST(LevelSetWallAwareMaintenance, EndpointSnapshotWallsTakeTheOwnedContactRulesOfTheirInterface)
{
    const auto check = [](SnapshotSystem s) {
        ASSERT_TRUE(s.system);
        const auto& system = *s.system;
        EXPECT_TRUE(resolveLevelSetWallContactConstraints(system, {}, {}).empty());

        // Boundary 99 has no face on the mesh; interface 500 has no walls.
        auto input = endpointInput(s.interface_marker, {s.boundary_marker, 99});
        input.interfaces.emplace_back().interface_marker = 500;
        const auto constraints = resolveLevelSetWallContactConstraints(system, input, {});
        const std::vector<ConstraintTuple> expected{
            {s.interface_marker, s.boundary_marker, GlobalIndex{0}, s.revision()}};
        EXPECT_EQ(tuples(constraints), expected);
        EXPECT_NE(s.revision(), 0u);
        EXPECT_TRUE(resolveLevelSetWallContactConstraints(system, endpointInput(s.interface_marker, {99}), {}).empty());

        const int absent = s.interface_marker + 1000;
        EXPECT_EQ(runtimeErrorText([&] {
                      (void)resolveLevelSetWallContactConstraints(system, endpointInput(absent, {s.boundary_marker}), {});
                  }),
                  "[svMultiPhysics::Application] Wall-aware level-set maintenance is missing the authoritative "
                  "snapshot for interface marker " +
                      std::to_string(absent) + ".");
        // The mesh moved after the snapshot was built.
        s.mesh->enableRevisionTracking(99u, 98u, 97u, 96u);
        EXPECT_EQ(runtimeErrorText([&] {
                      (void)resolveLevelSetWallContactConstraints(
                          system, endpointInput(s.interface_marker, {s.boundary_marker}), {});
                  }),
                  "[svMultiPhysics::Application] Wall-aware level-set maintenance rejected a stale geometry snapshot "
                  "for interface marker " +
                      std::to_string(s.interface_marker) + ".");
    };
    {
        SCOPED_TRACE("Quad4");
        check(quadSystem());
    }
    {
        SCOPED_TRACE("Triangle3");
        check(triangleSystem());
    }
}

constexpr ContactRuleConstraintTexts kRuleTexts{
    .parent_identity = "a rule has no parent identity",
    .stale_rule = "a rule is stale",
    .canonical_source = "Test rules",
};

// The shared rule loop: the owned retained contact rules of a snapshot on the
// selected boundaries, one canonical constraint per parent cell, interface and
// boundary; boundaries the interface does not meet select nothing, and the
// selection comes before the revision check.  A revision key other than the
// snapshot's refuses each selected rule with the loop's text and the rule's
// own refusal.  The endpoint-snapshot boundaries of maintenance are this loop
// on one boundary.  On a simplex and on a quadrilateral parent.
TEST(LevelSetWallAwareMaintenance, SnapshotContactRulesOfSelectedBoundariesBecomeCanonicalConstraints)
{
    const systems::CollectiveCommunicator serial;
    const auto check = [&](const SnapshotSystem& s) {
        ASSERT_TRUE(s.system);
        const auto& snapshot = *s.snapshot;
        const int b = s.boundary_marker;
        const auto rules = [&](std::vector<int> boundaries, std::uint64_t revision) {
            return snapshotContactRuleConstraints(snapshot, s.interface_marker, boundaries, revision, serial,
                                                  kRuleTexts);
        };
        const std::vector<ConstraintTuple> expected{{s.interface_marker, b, GlobalIndex{0}, s.revision()}};
        EXPECT_EQ(tuples(rules({b}, s.revision())), expected);
        EXPECT_EQ(tuples(rules({b - 1, b, b + 5}, s.revision())), expected);
        EXPECT_TRUE(rules({}, s.revision()).empty());
        EXPECT_TRUE(rules({b - 1, b + 5}, s.revision()).empty());
        EXPECT_TRUE(rules({b + 5}, s.revision() + 1u).empty());

        EXPECT_EQ(runtimeErrorText([&] { (void)rules({b}, s.revision() + 1u); }),
                  "a rule is stale: [svMultiPhysics::Application] Accepted contact geometry cannot provide a "
                  "wall-contact constraint for interface marker " +
                      std::to_string(s.interface_marker) + ", boundary marker " + std::to_string(b) +
                      ": the retained rule has incomplete or stale provenance.");
        EXPECT_EQ(runtimeErrorText([&] { (void)rules({b}, 0u); }).rfind("a rule is stale: ", 0), 0u);

        EXPECT_EQ(tuples(resolveLevelSetWallContactConstraints(*s.system, endpointInput(s.interface_marker, {b}), {})),
                  tuples(rules({b}, s.revision())));
    };
    {
        SCOPED_TRACE("Quad4");
        check(quadSystem());
    }
    {
        SCOPED_TRACE("Triangle3");
        check(triangleSystem());
    }
}

constexpr std::uint32_t kEvaluated = 1u << 0;
constexpr std::uint32_t kConstrained = 1u << 1;

constexpr StageBoundaryConstraintData kStageData{
    .boundary_tags = kConstrained,
    .context_missing = "no context",
    .snapshot_stale = "a stale snapshot",
    .stage_markers = "stage markers",
    .stage_missing = "no stage for {}",
    .stage_snapshot_missing = "no stage snapshot for {}",
    .stage_snapshot_provenance = "stage provenance",
    .rules = kRuleTexts,
};

void giveOwnerData(systems::FESystem& system)
{
    FunctionalGroupTexts texts;
    texts.stage_constraints = kStageData;
    system.attachment<FunctionalGroupStore>().texts = std::move(texts);
}

FunctionalGroupDeclaration group(int interface_marker, std::vector<std::pair<int, std::uint32_t>> boundaries)
{
    FunctionalGroupDeclaration declaration;
    declaration.interface.interface_marker = interface_marker;
    for (const auto& [marker, tags] : boundaries) {
        declaration.boundaries.push_back(GroupBoundaryDeclaration{.marker = marker, .tags = tags});
    }
    return declaration;
}

FunctionalGroupRecord stageRecord(const interfaces::LevelSetGeometryRevision& revision)
{
    FunctionalGroupRecord record;
    record.stages.emplace_back().geometry_revision = revision;
    return record;
}

// The accepted-stage boundaries: per group with a constrained boundary (a
// tag word holding an owner's bit), the owned retained contact rules of its
// own stage block's snapshot on those boundaries, through the shared rule
// loop.  A group without a constrained boundary needs no stage block, and the
// own stage is a record's last block.  Each refusal comes with the owner's
// text, in the documented order; without the owner's data the call is a
// defect.  On a simplex and on a quadrilateral parent.
TEST(LevelSetWallAwareMaintenance, AcceptedStageBoundariesTakeTheOwnedContactRulesOfTheirOwnStageSnapshot)
{
    const systems::CollectiveCommunicator serial;
    const auto check = [&](SnapshotSystem s) {
        ASSERT_TRUE(s.system);
        const auto& system = *s.system;
        const int i = s.interface_marker;
        const int b = s.boundary_marker;
        const auto revision = s.snapshot->revision();
        const auto capture = [&](const std::vector<FunctionalGroupDeclaration>& declarations,
                                 const std::vector<FunctionalGroupRecord>& records) {
            return captureAcceptedStageBoundaryConstraints(system, declarations, records);
        };
        const std::vector<FunctionalGroupDeclaration> constrained{group(i, {{b, kEvaluated | kConstrained}})};
        const std::vector<FunctionalGroupRecord> own{stageRecord(revision)};
        EXPECT_THROW((void)capture(constrained, own), std::invalid_argument);
        giveOwnerData(*s.system);

        // Boundary 99 has no face on the mesh; interface 500 has no
        // constrained boundary and no stage block.
        const std::vector<FunctionalGroupDeclaration> groups{
            group(i, {{b, kEvaluated | kConstrained}, {99, kEvaluated | kConstrained}}), group(500, {{b, kEvaluated}})};
        const std::vector<FunctionalGroupRecord> records{stageRecord(revision), FunctionalGroupRecord{}};
        const std::vector<ConstraintTuple> expected{{i, b, GlobalIndex{0}, s.revision()}};
        EXPECT_EQ(tuples(capture(groups, records)), expected);
        EXPECT_EQ(tuples(capture(groups, records)),
                  tuples(snapshotContactRuleConstraints(*s.snapshot, i, std::vector<int>{b, 99}, s.revision(), serial,
                                                        kRuleTexts)));
        EXPECT_EQ(tuples(capture(constrained, own)),
                  tuples(resolveLevelSetWallContactConstraints(system, endpointInput(i, {b}), {})));
        EXPECT_EQ(tuples(capture({group(i, {{b, kConstrained}})}, own)), expected);
        EXPECT_TRUE(capture({group(i, {{b, kEvaluated}})}, own).empty());
        auto two_blocks = stageRecord(revision);
        two_blocks.stages.insert(two_blocks.stages.begin(), two_blocks.stages.front());
        two_blocks.stages.front().geometry_revision.snapshot_revision_key += 1u;
        EXPECT_EQ(tuples(capture(constrained, {two_blocks})), expected);

        const auto marker = std::to_string(i);
        EXPECT_EQ(runtimeErrorText([&] { (void)capture(constrained, {FunctionalGroupRecord{}}); }),
                  "no stage for " + marker);
        auto other_key = revision;
        other_key.snapshot_revision_key += 1u;
        EXPECT_EQ(runtimeErrorText([&] { (void)capture(constrained, {stageRecord(other_key)}); }),
                  "no stage snapshot for " + marker);
        auto incomplete = revision;
        incomplete.source_id.clear();
        EXPECT_EQ(runtimeErrorText([&] { (void)capture(constrained, {stageRecord(incomplete)}); }),
                  "stage provenance");
        EXPECT_EQ(runtimeErrorText([&] {
                      (void)capture({constrained.front(), group(500, {{b, kEvaluated}})}, {own.front(), own.front()});
                  }),
                  "stage markers");
        auto negative = revision;
        negative.interface_marker = -1;
        EXPECT_EQ(runtimeErrorText([&] { (void)capture(constrained, {stageRecord(negative)}); }), "stage markers");

        systems::FESystem bare(s.mesh);
        giveOwnerData(bare);
        EXPECT_EQ(runtimeErrorText([&] { (void)captureAcceptedStageBoundaryConstraints(bare, constrained, own); }),
                  "no context");
        // The mesh moved after the snapshot was built.
        s.mesh->enableRevisionTracking(99u, 98u, 97u, 96u);
        EXPECT_EQ(runtimeErrorText([&] { (void)capture(constrained, own); }), "a stale snapshot");
    };
    {
        SCOPED_TRACE("Quad4");
        check(quadSystem());
    }
    {
        SCOPED_TRACE("Triangle3");
        check(triangleSystem());
    }
}

} // namespace
} // namespace svmp::FE::level_set::test
