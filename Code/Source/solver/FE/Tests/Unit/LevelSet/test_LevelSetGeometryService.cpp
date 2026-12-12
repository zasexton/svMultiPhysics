/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#include "Core/FEConfig.h"

#if SVMP_FE_WITH_MESH

#include "Backends/Interfaces/BackendFactory.h"
#include "Core/EnvironmentNames.h"
#include "Backends/Interfaces/BackendKind.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "LevelSet/LevelSetGeometryService.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemState.h"
#include "TimeStepping/GeneratedState.h"
#include "TimeStepping/StepParticipants.h"
#include "TimeStepping/TimeHistory.h"

#include <cstdlib>
#include <map>
#include <optional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ls = svmp::FE::level_set;

struct HostStorage {
  std::unique_ptr<svmp::FE::interfaces::LevelSetGeometrySnapshotCache>
      snapshot_cache{};
  std::map<std::string,
           std::unique_ptr<
               svmp::FE::interfaces::LevelSetGeometrySnapshotReuseCache>>
      reuse_caches{};

  ls::LevelSetGeometryHost host()
  {
    return ls::LevelSetGeometryHost{
        .fe_system = nullptr,
        .primary_mesh = nullptr,
        .level_set_geometry_snapshot_cache = snapshot_cache,
        .level_set_geometry_snapshot_reuse_caches = reuse_caches,
    };
  }
};

} // namespace

TEST(LevelSetGeometryService, RefreshWithoutAnFESystemRejectsConfiguredRequests)
{
  HostStorage storage;
  ls::LevelSetGeneratedInterfaceLifecycle lifecycle;
  const auto report = ls::refreshActiveCutIntegrationContextFromSolution(
      storage.host(), {}, {}, lifecycle, "test");
  EXPECT_FALSE(report.refreshed);
  EXPECT_EQ(report.request_policy_key, 0u);

  const std::vector<ls::ActiveCutVolumeRequest> requests(1u);
  EXPECT_THROW((void)ls::refreshActiveCutIntegrationContextFromSolution(
                   storage.host(), requests, {}, lifecycle, "test"),
               std::runtime_error);
  ls::ActiveCutContextRefreshCache cache;
  EXPECT_THROW((void)ls::refreshActiveCutIntegrationContextFromSolutionCached(
                   storage.host(), requests, {}, lifecycle, cache, "test"),
               std::runtime_error);
  EXPECT_FALSE(ls::activeCutContextRefreshSignature(
                   storage.host(), requests, std::span<const svmp::FE::Real>{})
                   .has_value());
}

TEST(LevelSetGeometryService, RestoreRetentionArmsAndReleases)
{
  ls::ActiveCutContextRefreshCache cache;
  using Pin = ls::ActiveCutContextRefreshCache::RestorePinState;
  cache.reinstall_window_open = true;
  ls::armActiveCutRestoreRetention(cache);
  EXPECT_EQ(cache.restore_pin_state, Pin::Armed);
  EXPECT_FALSE(cache.reinstall_window_open);
  EXPECT_FALSE(cache.retained_restore_context.has_value());
  ls::releaseActiveCutRestoreRetention(cache);
  EXPECT_EQ(cache.restore_pin_state, Pin::Idle);

  cache.topology_key = 7u;
  cache.evaluated_state_source_revisions[3] = 11u;
  cache.reinstall_window_open = true;
  cache.invalidateGeneratedState();
  EXPECT_FALSE(cache.topology_key.has_value());
  EXPECT_TRUE(cache.evaluated_state_source_revisions.empty());
  EXPECT_FALSE(cache.reinstall_window_open);
  EXPECT_EQ(cache.restore_pin_state, Pin::Idle);
}

TEST(LevelSetGeometryService, SignaturesCompareLayoutCountersOnlyForValueRevisions)
{
  ls::ActiveCutContextRefreshSignature a;
  a.solution_signature_kind = ls::ActiveCutContextRefreshSignature::
      SolutionSignatureKind::LevelSetFieldByteHash;
  a.solution_hash = 5u;
  auto b = a;
  b.system_dof_layout_revision += 1u;
  EXPECT_TRUE(a == b);
  a.solution_signature_kind = ls::ActiveCutContextRefreshSignature::
      SolutionSignatureKind::VectorValueRevision;
  b.solution_signature_kind = a.solution_signature_kind;
  EXPECT_FALSE(a == b);
  b.system_dof_layout_revision = a.system_dof_layout_revision;
  EXPECT_TRUE(a == b);
  b.mesh_field_layout_revision += 1u;
  EXPECT_FALSE(a == b);
}

TEST(LevelSetGeometryService, SerialCollectivesReturnTheLocalValue)
{
  const svmp::FE::systems::CollectiveCommunicator serial;
  EXPECT_EQ(svmp::FE::systems::collectiveSumDouble(2.5, serial), 2.5);
  const auto timing = svmp::FE::systems::collectiveTimingStatistics(1.25, serial);
  EXPECT_EQ(timing.local, 1.25);
  EXPECT_EQ(timing.min, 1.25);
  EXPECT_EQ(timing.mean, 1.25);
  EXPECT_EQ(timing.max, 1.25);
}

TEST(LevelSetGeometryService, NamesTheSupportAndFactorizationByTheirGeometry)
{
    const auto& records = svmp::FE::level_set::defaultLevelSetRecordLabels;
    EXPECT_STREQ(records.support_refresh_diagnostic, "active_support_constraint_refresh");
    EXPECT_STREQ(records.support_refresh_heading, "active support constraint refresh");
    EXPECT_STREQ(records.extension_factorization_source, "InactiveRegionMumps");
}

// The full-cell point retention switch is on for a value that does not
// start with '0' (not the flag words of EnvironmentNameRegistry::enabled),
// under the canonical spelling and under a further spelling a catalogue
// extension declares.
TEST(LevelSetGeometryService, FullCellPointsAreRequestedByAValueThatDoesNotStartWithZero)
{
    namespace environment = svmp::FE::environment;
    constexpr environment::NameDeclaration further[] = {
        {"SVMP_TEST_KEEP_CELL_POINTS_ALIAS", environment::NameKind::Performance, "test",
         environment::ValueType::Flag, "off", environment::RunStatus::Reference,
         "second spelling of SVMP_KEEP_FULL_CELL_POINTS"}};
    const environment::EnvironmentNameRegistry names(environment::EnvironmentNameRegistry::solver(), further);
    const char* name = further[0].name;
    ::unsetenv(name);
    EXPECT_FALSE(ls::fullCellPointsRequested(names, name));
    for (const char* off : {"", "0", "01"}) {
        ::setenv(name, off, 1);
        EXPECT_FALSE(ls::fullCellPointsRequested(names, name)) << "value '" << off << "'";
    }
    for (const char* on : {"1", "yes", "false", " 0"}) {
        ::setenv(name, on, 1);
        EXPECT_TRUE(ls::fullCellPointsRequested(names, name)) << "value '" << on << "'";
    }
    ::unsetenv(name);
    const auto& solver = environment::EnvironmentNameRegistry::solver();
    EXPECT_THROW((void)ls::fullCellPointsRequested(solver, name), std::logic_error);
    EXPECT_EQ(ls::fullCellPointsRequested(solver, "SVMP_KEEP_FULL_CELL_POINTS"),
              ls::fullCellPointsRequested(names, "SVMP_KEEP_FULL_CELL_POINTS"));
}

TEST(LevelSetGeometryService, ActiveSideNames)
{
  EXPECT_STREQ(ls::activeSideName(ls::LevelSetActiveSide::Negative),
               "LevelSetNegative");
  EXPECT_STREQ(ls::activeSideName(ls::LevelSetActiveSide::Positive),
               "LevelSetPositive");
}

TEST(LevelSetGeometryService, ServiceKeepsTheRunRequestsAndTracksTopology)
{
  HostStorage storage;
  std::vector<ls::ActiveCutVolumeRequest> requests(1u);
  requests.front().domain_id = "service_test";
  ls::LevelSetGeometryService service(storage.host(), requests);
  ASSERT_EQ(service.requests().size(), 1u);
  EXPECT_EQ(service.requests().front().domain_id, "service_test");
  EXPECT_EQ(service.host().fe_system, nullptr);

  // Without an FE system a state-view refresh does nothing and a
  // transaction cannot begin.
  svmp::FE::systems::SystemStateView state;
  EXPECT_FALSE(service.refreshCached(state, "test").refreshed);
  EXPECT_THROW((void)service.beginTransaction(), std::runtime_error);

  // The attempt tracker observes every refresh reported through the cache.
  service.trackTopology();
  service.topologyTracker().beginAttempt();
  ls::ActiveCutContextRefreshReport report;
  report.refreshed = true;
  report.topology_key = 5u;
  ls::observeActiveCutContextRefresh(
      service.refreshCache(), report, "before_physics_solve");
  EXPECT_EQ(service.topologyTracker().acceptedTopologyKey(),
            std::optional<std::uint64_t>(5u));
  EXPECT_FALSE(service.lastLoggedTopologyKey().has_value());
}

TEST(LevelSetGeometryService, ParticipantPreparesTheCacheAsEachSolveDid)
{
  namespace ts = svmp::FE::timestepping;
  using Point = ts::NewtonOptions::StateSynchronizationPoint;
  HostStorage storage;
  auto service = std::make_shared<ls::LevelSetGeometryService>(
      storage.host(), std::vector<ls::ActiveCutVolumeRequest>{});
  auto& cache = service->refreshCache();
  const auto fill = [&cache] {
    cache.last_signature = ls::ActiveCutContextRefreshSignature{};
    cache.last_vector_signature = ls::ActiveCutContextRefreshSignature{};
    cache.reinstall_window_open = true;
    cache.reinstall_candidate.reset();
  };
  const auto sync_at = [](Point point) {
    ts::GeneratedStateSync sync;
    sync.point = point;
    sync.restoring_generated_state =
        point == Point::RestoredOuterFixedPointState ||
        point == Point::RestoredTimeStepState;
    sync.restoring_time_step_state =
        ts::restoresAcceptedTimeStepGeneratedState(point);
    return sync;
  };

  // Steady: both signatures are reset at a restored outer fixed point only.
  ls::LevelSetGeometryParticipant steady(
      service, {.solve = ts::GeneratedStateSolve::Steady});
  EXPECT_EQ(steady.role(), ts::GeneratedStateRole::Geometry);
  EXPECT_EQ(steady.name(), "level_set_geometry");
  EXPECT_FALSE(steady.providesEpochs());
  fill();
  steady.prepare(sync_at(Point::RestoredTimeStepState));
  EXPECT_TRUE(cache.last_signature.has_value());
  EXPECT_TRUE(cache.last_vector_signature.has_value());
  steady.prepare(sync_at(Point::RestoredOuterFixedPointState));
  EXPECT_FALSE(cache.last_signature.has_value());
  EXPECT_FALSE(cache.last_vector_signature.has_value());
  EXPECT_TRUE(cache.reinstall_window_open);

  // Transient: a restore resets the vector signature and closes the
  // reinstall window; the endpoint opens it when configured.
  ls::LevelSetGeometryParticipant transient(
      service, {.solve = ts::GeneratedStateSolve::Transient});
  fill();
  transient.prepare(sync_at(Point::RestoredTimeStepState));
  EXPECT_TRUE(cache.last_signature.has_value());
  EXPECT_FALSE(cache.last_vector_signature.has_value());
  EXPECT_FALSE(cache.reinstall_window_open);
  transient.prepare(sync_at(Point::EndpointCandidateState));
  EXPECT_FALSE(cache.reinstall_window_open);
  ls::LevelSetGeometryParticipant contact(
      service,
      {.solve = ts::GeneratedStateSolve::Transient,
       .reinstall_after_contact_stage_endpoint = true});
  contact.prepare(sync_at(Point::ProjectedEndpointCandidateState));
  EXPECT_FALSE(cache.reinstall_window_open);
  contact.prepare(sync_at(Point::EndpointCandidateState));
  EXPECT_TRUE(cache.reinstall_window_open);

  // invalidate() drops the generated state of the cache.
  cache.topology_key = 3u;
  transient.invalidate();
  EXPECT_FALSE(cache.topology_key.has_value());
  EXPECT_FALSE(cache.reinstall_window_open);

  // Without an FE system a synchronization publishes no revisions.
  auto sync = sync_at(Point::OuterFixedPointState);
  sync.evaluated_state_source_revisions[1] = 2u;
  transient.synchronize(svmp::FE::systems::SystemStateView{}, sync);
  EXPECT_TRUE(sync.evaluated_state_source_revisions.empty());
  sync.evaluated_state_source_revisions[1] = 2u;
  steady.synchronize(svmp::FE::systems::SystemStateView{}, sync);
  EXPECT_TRUE(sync.evaluated_state_source_revisions.empty());

  EXPECT_THROW((void)ls::LevelSetGeometryParticipant(nullptr, {}),
               std::invalid_argument);
}

TEST(LevelSetGeometryService, ParticipantEpochsFollowTheAttemptTracker)
{
  namespace ts = svmp::FE::timestepping;
  using Point = ts::NewtonOptions::StateSynchronizationPoint;
  HostStorage storage;
  auto service = std::make_shared<ls::LevelSetGeometryService>(
      storage.host(), std::vector<ls::ActiveCutVolumeRequest>{});
  ls::LevelSetGeometryParticipant untracked(
      service, {.solve = ts::GeneratedStateSolve::Transient});
  EXPECT_FALSE(untracked.providesEpochs());
  ls::LevelSetGeometryParticipant tracked(
      service,
      {.solve = ts::GeneratedStateSolve::Transient, .track_topology = true});
  EXPECT_TRUE(tracked.providesEpochs());
  ls::LevelSetGeometryParticipant steady(
      service,
      {.solve = ts::GeneratedStateSolve::Steady, .track_topology = true});
  EXPECT_FALSE(steady.providesEpochs());

  // A fresh tracker has no tainted attempt and no pending revisit.
  EXPECT_FALSE(tracked.epochDiscontinuity(Point::OuterFixedPointState));
  EXPECT_FALSE(tracked.epochRevisited(Point::OuterFixedPointState));
  EXPECT_FALSE(tracked.epochDiscontinuity(Point::EndpointCandidateState));
  EXPECT_THROW(tracked.acknowledgeEpochDiscontinuity(
                   Point::EndpointCandidateState),
               std::logic_error);

  // The registry installs the participant's hooks for a transient outer
  // fixed point.
  auto registry = std::make_shared<ts::GeneratedStateRegistry>(
      ts::GeneratedStatePolicy{.solve = ts::GeneratedStateSolve::Transient,
                               .outer_fixed_point = true});
  registry->add(std::make_shared<ls::LevelSetGeometryParticipant>(
      service,
      ls::LevelSetGeometryParticipant::Options{
          .solve = ts::GeneratedStateSolve::Transient,
          .track_topology = true}));
  ts::NewtonOptions options;
  registry->bind(options);
  ASSERT_TRUE(static_cast<bool>(options.external_state_discontinuity));
  EXPECT_FALSE(options.external_state_discontinuity(Point::OuterFixedPointState));
  ASSERT_TRUE(static_cast<bool>(options.external_state_epoch_revisited));
  EXPECT_FALSE(options.external_state_epoch_revisited(Point::OuterFixedPointState));
}

TEST(LevelSetGeometryService, ParticipantIsPresentIffItHasRequests)
{
  namespace ts = svmp::FE::timestepping;
  HostStorage storage;
  ls::LevelSetGeometryParticipant empty(
      std::make_shared<ls::LevelSetGeometryService>(
          storage.host(), std::vector<ls::ActiveCutVolumeRequest>{}),
      {.solve = ts::GeneratedStateSolve::Transient});
  const auto none = empty.describe(ts::GeneratedStatePurpose::TransientAttempt);
  EXPECT_FALSE(none.present);
  EXPECT_EQ(none.enablement, ts::OuterEnablement::RequiredWhenPresent);
  EXPECT_TRUE(none.writes.empty());

  // Without an FE system the requests name no field or domain to declare.
  ls::LevelSetGeometryParticipant requested(
      std::make_shared<ls::LevelSetGeometryService>(
          storage.host(), std::vector<ls::ActiveCutVolumeRequest>(1u)),
      {.solve = ts::GeneratedStateSolve::Transient});
  const auto present = requested.describe(ts::GeneratedStatePurpose::TransientAttempt);
  EXPECT_TRUE(present.present);
  EXPECT_TRUE(present.reads.empty());
  EXPECT_TRUE(present.writes.empty());
}

TEST(LevelSetGeometryService, StepParticipantDeclaresTheHooksOfEachPart)
{
  namespace ts = svmp::FE::timestepping;
  using Part = ls::LevelSetGeometryStepParticipant::Part;
  HostStorage storage;
  auto service = std::make_shared<ls::LevelSetGeometryService>(
      storage.host(), std::vector<ls::ActiveCutVolumeRequest>{});
  const ls::LevelSetGeometryStepParticipant tracked_entry(
      service, Part::Entry, {.track_topology = true});
  const ls::LevelSetGeometryStepParticipant tracked_exit(
      service, Part::Exit, {.track_topology = true});
  EXPECT_EQ(tracked_entry.hooks(), ts::StepHook::StepStart |
                                       ts::StepHook::BeforePhysicsSolve |
                                       ts::StepHook::Accepted);
  EXPECT_EQ(tracked_exit.hooks(),
            ts::StepHook::CandidateDiscarded | ts::StepHook::CommitReady);
  // Without tracking the attempt hooks go away.
  const ls::LevelSetGeometryStepParticipant entry(service, Part::Entry, {});
  const ls::LevelSetGeometryStepParticipant exit_part(service, Part::Exit, {});
  EXPECT_EQ(entry.hooks(),
            ts::StepHook::BeforePhysicsSolve | ts::StepHook::Accepted);
  EXPECT_EQ(exit_part.hooks(), ts::StepHook::CandidateDiscarded);
  EXPECT_THROW((void)ls::LevelSetGeometryStepParticipant(nullptr, Part::Entry, {}),
               std::invalid_argument);
}

TEST(LevelSetGeometryService, StepParticipantRunsTheAttemptProtocolAroundTheCallbacks)
{
#if !(defined(FE_HAS_EIGEN) && FE_HAS_EIGEN)
  GTEST_SKIP() << "the attempt-entry refresh needs a time history (Eigen backend)";
#else
  namespace ts = svmp::FE::timestepping;
  using Pin = ls::ActiveCutContextRefreshCache::RestorePinState;
  HostStorage storage;
  auto service = std::make_shared<ls::LevelSetGeometryService>(
      storage.host(), std::vector<ls::ActiveCutVolumeRequest>{});
  service->trackTopology();
  auto& cache = service->refreshCache();
  auto& tracker = service->topologyTracker();

  // The callbacks record what they see of the cut geometry.
  std::vector<std::string> calls;
  ts::TimeLoopCallbacks base;
  base.on_step_start = [&](const ts::TimeHistory&) {
    calls.push_back(tracker.attemptActive() ? "start:attempt" : "start:none");
  };
  base.on_before_physics_solve = [&](ts::TimeHistory&, double, double) {
    calls.push_back(cache.restore_pin_state == Pin::Armed ? "solve:armed"
                                                          : "solve:idle");
    return true;
  };
  base.on_step_candidate_discarded = [&](ts::TimeHistory&) {
    calls.push_back(tracker.attemptActive() || cache.reinstall_window_open
                        ? "discard:open"
                        : "discard:closed");
  };
  base.on_step_commit_ready = [&](ts::TimeHistory&) {
    calls.push_back(tracker.attemptActive() ? "commit:attempt" : "commit:none");
  };
  base.on_step_accepted = [&](ts::TimeHistory&) {
    calls.push_back(cache.restore_pin_state == Pin::Idle ? "accepted:released"
                                                         : "accepted:armed");
  };
  ts::StepParticipantList list;
  const auto entry = ls::LevelSetGeometryStepParticipant::addTo(
      list, service, {.track_topology = true});
  ASSERT_EQ(list.size(), 2u);
  ASSERT_TRUE(entry);
  const auto composed = list.callbacks(base);

  auto factory = svmp::FE::backends::BackendFactory::create(
      svmp::FE::backends::BackendKind::Eigen);
  ASSERT_TRUE(factory);
  auto history = ts::TimeHistory::allocate(*factory, 1);

  // Step start begins the attempt before the callback.
  composed.on_step_start(history);
  EXPECT_TRUE(tracker.attemptActive());

  // Without an FE system the attempt-entry refresh seeds no baseline, so the
  // baseline check stops the hook before the callback.
  EXPECT_THROW((void)composed.on_before_physics_solve(history, 0.0, 1.0),
               std::runtime_error);
  EXPECT_EQ(cache.restore_pin_state, Pin::Armed);
  EXPECT_FALSE(entry->attemptEntryReport().refreshed);
  ls::releaseActiveCutRestoreRetention(cache);

  // Once a before_physics_solve refresh has seeded the baseline, the hook
  // arms the retention before the callback.
  ls::ActiveCutContextRefreshReport report;
  report.refreshed = true;
  report.topology_key = 5u;
  ls::observeActiveCutContextRefresh(cache, report, "before_physics_solve");
  ASSERT_EQ(tracker.acceptedTopologyKey(), std::optional<std::uint64_t>(5u));
  EXPECT_TRUE(composed.on_before_physics_solve(history, 0.0, 1.0));

  // Commit ready completes the attempt after the callback.
  ls::observeActiveCutContextRefresh(cache, report, "final_candidate_topology_gate");
  cache.topology_key = 5u;
  composed.on_step_commit_ready(history);
  EXPECT_FALSE(tracker.attemptActive());
  EXPECT_EQ(tracker.acceptedTopologyKey(), std::optional<std::uint64_t>(5u));

  // Step accepted releases the retention before the callback.
  composed.on_step_accepted(history);

  // A discarded candidate closes the reinstall window and discards the
  // attempt before the callback, and so before the caller's rollback.
  composed.on_step_start(history);
  cache.reinstall_window_open = true;
  composed.on_step_candidate_discarded(history);
  EXPECT_FALSE(tracker.attemptActive());
  EXPECT_FALSE(cache.reinstall_window_open);

  EXPECT_EQ(calls, (std::vector<std::string>{"start:attempt", "solve:armed",
                                             "commit:attempt", "accepted:released",
                                             "start:attempt", "discard:closed"}));
#endif
}

#endif // SVMP_FE_WITH_MESH
