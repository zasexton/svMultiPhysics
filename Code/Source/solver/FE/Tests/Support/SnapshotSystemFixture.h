/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_TESTS_SUPPORT_SNAPSHOT_SYSTEM_FIXTURE_H
#define SVMP_FE_TESTS_SUPPORT_SNAPSHOT_SYSTEM_FIXTURE_H

/**
 * @file SnapshotSystemFixture.h
 * @brief A system on a one-cell mesh whose cut integration context holds one
 *        generated interface's snapshot, a geometry transaction that counts
 *        its refreshes, and a conservative-phase request that maintains an
 *        interface.
 *
 * quadSystem and triangleSystem cover a tensor-product and a simplex parent,
 * tetraSystem a simplex parent in three dimensions
 * (QuadCutSnapshotFixture.h).  A test that needs fields or declarations on
 * the system adds them, and sets the system up, in the callback it passes;
 * the context is installed after the callback.
 */

#include "Assembly/CutIntegrationContext.h"
#include "LevelSet/LevelSetConservativePhaseWorkflow.h"
#include "Systems/FESystem.h"
#include "Tests/Support/QuadCutSnapshotFixture.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace svmp::FE::test {

/// A geometry transaction that counts its refreshes and keeps the candidate of
/// each, in order; @p on_refresh, when set, runs at each refresh (installing a
/// cut context, for example).  Always active; commit and rollback do nothing.
class CountingTransaction final : public level_set::ConservativePhaseGeometryTransaction {
public:
    level_set::ConservativePhaseGeometryRefresh refresh(std::span<const Real> candidate) override
    {
        ++refreshes;
        candidates.emplace_back(candidate.begin(), candidate.end());
        if (on_refresh) {
            on_refresh();
        }
        return {};
    }
    bool active() const noexcept override { return true; }
    bool publicationStarted() const noexcept override { return false; }
    void commit() override {}
    void rollback() override {}

    int refreshes{0};
    std::vector<std::vector<Real>> candidates{};
    std::function<void()> on_refresh{};
};

/// A conservative-phase request's configuration: transport enabled with
/// geometry reconciliation on the level set "phi" at isovalue 0, advected by
/// the phase pair of interface @p marker (71 by default).  request() holds a
/// view of it.
struct MaintainingConfiguration {
    MaintainingConfiguration() : MaintainingConfiguration(71) {}
    explicit MaintainingConfiguration(int marker)
    {
        transport.conservative_phase.enabled = true;
        transport.conservative_phase.reconcile_geometry = true;
        transport.level_set.field_name = "phi";
        transport.advection.source = level_set::LevelSetAdvectionSource::MaterialInterfacePhasePair;
        transport.advection.material_interface_marker = marker;
    }

    level_set::LevelSetTransportOptions transport{};
    std::optional<level_set::ActiveCutVolumeRequest> volume_cut_request{};
    Real isovalue{0.0};
    bool initialized{false};
    std::optional<level_set::LevelSetP1PhaseTransportGraph> graph{};
    std::optional<level_set::ConservativePhaseRequest::Configuration> configuration{};

    [[nodiscard]] level_set::ConservativePhaseRequest request()
    {
        configuration.emplace(level_set::ConservativePhaseRequest::Configuration{
            transport, volume_cut_request, isovalue});
        return level_set::ConservativePhaseRequest{&*configuration, {initialized, graph}};
    }
};

} // namespace svmp::FE::test

namespace svmp::FE::testing::quad_cut {

/// One generated interface's snapshot on its one-cell mesh, installed in the
/// cut integration context of a system on that mesh.
struct SnapshotSystem {
    std::shared_ptr<SingleQuadBoundaryMesh> mesh{};
    std::shared_ptr<const interfaces::LevelSetGeometrySnapshot> snapshot{};
    std::unique_ptr<FE::systems::FESystem> system{};
    int interface_marker{-1};
    int boundary_marker{-1};

    [[nodiscard]] std::uint64_t revision() const { return snapshot->revision().snapshot_revision_key; }

    /// Installs a new cut integration context that holds the snapshot.
    void installContext() const
    {
        auto context = std::make_shared<FE::assembly::CutIntegrationContext>();
        context->addLevelSetGeometrySnapshot(snapshot);
        system->setCutIntegrationContext(context);
    }
};

/// What a test adds to a snapshot system before its context is installed:
/// fields and declarations, then the setup.
using SnapshotSystemPreparation = std::function<void(FE::systems::FESystem&)>;

/// Builds the system of @p s on its mesh, runs @p prepare on it when given,
/// then installs the context.
inline void install(SnapshotSystem& s, const SnapshotSystemPreparation& prepare = {})
{
    ASSERT_TRUE(s.snapshot);
    s.system = std::make_unique<FE::systems::FESystem>(s.mesh);
    if (prepare) {
        prepare(*s.system);
    }
    s.installContext();
}

/// The vertical cut of one quadrilateral, meeting its boundary 13 at one point.
inline SnapshotSystem quadSystem(const SnapshotSystemPreparation& prepare = {})
{
    SnapshotSystem s;
    s.interface_marker = 107;
    s.boundary_marker = 13;
    s.mesh = std::make_shared<SingleQuadBoundaryMesh>(s.boundary_marker);
    s.mesh->enableRevisionTracking();
    s.snapshot = verticalCutSnapshot(*s.mesh, s.interface_marker, s.boundary_marker);
    install(s, prepare);
    return s;
}

/// The cut of the reference triangle by the linear level set with the corner
/// values @p values at (0,0), (1,0), (0,1) (triangleCutSnapshot), its boundary
/// 17 being the faces y = 0 and x = 0.
inline SnapshotSystem triangleSystemCutBy(const std::array<FE::Real, 3>& values,
                                          const SnapshotSystemPreparation& prepare = {})
{
    SnapshotSystem s;
    s.interface_marker = 151;
    s.boundary_marker = 17;
    s.mesh = std::make_shared<SingleQuadBoundaryMesh>(
        s.boundary_marker, 0, 1, 0, true, FE::ElementType::Triangle3,
        std::vector<std::array<FE::Real, 3>>{{{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}},
        /*expose_opposite_face=*/true);
    s.mesh->enableRevisionTracking();
    s.snapshot = triangleCutSnapshot(*s.mesh, s.interface_marker, s.boundary_marker, values);
    install(s, prepare);
    return s;
}

/// The cut y = 1/2 of the reference triangle, meeting its boundary 17 (the
/// faces y = 0 and x = 0) at (0, 1/2).
inline SnapshotSystem triangleSystem(const SnapshotSystemPreparation& prepare = {})
{
    return triangleSystemCutBy({{-0.5, -0.5, 0.5}}, prepare);
}

/// The cut of the reference tetrahedron by the linear level set with the corner
/// values @p values at (0,0,0), (1,0,0), (0,1,0), (0,0,1) (tetraCutSnapshot),
/// its boundary 19 being the faces z = 0 and x + y + z = 1.
inline SnapshotSystem tetraSystemCutBy(const std::array<FE::Real, 4>& values,
                                       const SnapshotSystemPreparation& prepare = {})
{
    SnapshotSystem s;
    s.interface_marker = 173;
    s.boundary_marker = 19;
    s.mesh = std::make_shared<SingleQuadBoundaryMesh>(
        s.boundary_marker, 0, 1, 0, true, FE::ElementType::Tetra4,
        std::vector<std::array<FE::Real, 3>>{
            {{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}, {{0.0, 0.0, 1.0}}},
        /*expose_opposite_face=*/true);
    s.mesh->enableRevisionTracking();
    s.snapshot = tetraCutSnapshot(*s.mesh, s.interface_marker, s.boundary_marker, values);
    install(s, prepare);
    return s;
}

/// The cut x + y + z = 1/2 of the reference tetrahedron, meeting its boundary
/// 19 in the segment x + y = 1/2 of the face z = 0.
inline SnapshotSystem tetraSystem(const SnapshotSystemPreparation& prepare = {})
{
    return tetraSystemCutBy({{-0.5, 0.5, 0.5, 0.5}}, prepare);
}

} // namespace svmp::FE::testing::quad_cut

#endif // SVMP_FE_TESTS_SUPPORT_SNAPSHOT_SYSTEM_FIXTURE_H
