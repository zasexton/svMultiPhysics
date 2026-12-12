/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "LevelSet/Maintenance/LevelSetMaintenanceRequestSchedule.h"

#include "Systems/SystemCollectives.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace level_set = svmp::FE::level_set;

namespace {

constexpr std::uint64_t bit(unsigned index) { return 1ull << index; }

} // namespace

TEST(LevelSetMaintenanceRequestSchedule, ActionBitsNameTheConfiguredAndDueActions)
{
    level_set::LevelSetMaintenanceConfiguration configuration{};
    // A field velocity and the default conservative geometry reconciliation
    // flag; nothing is due.
    EXPECT_EQ(level_set::levelSetMaintenanceRequestActionBits(configuration, 3),
              bit(4u) | bit(10u));

    configuration.transport.advection.source =
        level_set::LevelSetAdvectionSource::ConstantVector;
    configuration.transport.conservative_phase.reconcile_geometry = false;
    EXPECT_EQ(level_set::levelSetMaintenanceRequestActionBits(configuration, 3),
              bit(3u));

    // An enabled kinematic reconciliation is due after a completed step.
    configuration.transport.kinematic_reconciliation.enabled = true;
    EXPECT_EQ(level_set::levelSetMaintenanceRequestActionBits(configuration, 3),
              bit(3u) | bit(8u) | bit(12u));

    // The conservative phase writes its flux artifact every second step.
    level_set::LevelSetMaintenanceConfiguration conservative{};
    conservative.transport.conservative_phase.enabled = true;
    conservative.transport.conservative_phase.write_flux_artifacts = true;
    conservative.transport.conservative_phase.flux_artifact_cadence_steps = 2;
    const auto even =
        level_set::levelSetMaintenanceRequestActionBits(conservative, 4);
    const auto odd =
        level_set::levelSetMaintenanceRequestActionBits(conservative, 5);
    EXPECT_EQ(even, bit(0u) | bit(4u) | bit(8u) | bit(9u) | bit(10u));
    EXPECT_EQ(odd, even & ~bit(9u));

    // Bit 11 is left to the application; retired bits stay unused.
    for (const auto bits : {even, odd}) {
        EXPECT_EQ(bits & (bit(1u) | bit(2u) | bit(5u) | bit(6u) | bit(7u) |
                          bit(11u)),
                  0u);
    }
}

TEST(LevelSetMaintenanceRequestSchedule, HeaderAndConfigurationWordsAreCanonical)
{
    std::vector<std::uint64_t> header;
    level_set::appendLevelSetMaintenanceScheduleHeader(
        header,
        level_set::LevelSetMaintenanceScheduleStage::ProspectiveAcceptedEndpoint,
        7, 2u, bit(4u));
    EXPECT_EQ(header, (std::vector<std::uint64_t>{4u, 3u, 7u, 2u, bit(4u)}));

    const level_set::LevelSetMaintenanceConfiguration configuration{};
    std::vector<std::uint64_t> first;
    std::vector<std::uint64_t> second;
    EXPECT_TRUE(level_set::appendLevelSetMaintenanceConfigurationScheduleWords(
        first, configuration));
    EXPECT_TRUE(level_set::appendLevelSetMaintenanceConfigurationScheduleWords(
        second, configuration));
    EXPECT_FALSE(first.empty());
    EXPECT_EQ(first, second);

    auto shifted = configuration;
    shifted.isovalue = 0.25;
    std::vector<std::uint64_t> shifted_words;
    EXPECT_TRUE(level_set::appendLevelSetMaintenanceConfigurationScheduleWords(
        shifted_words, shifted));
    EXPECT_EQ(shifted_words.size(), first.size());
    EXPECT_NE(shifted_words, first);
}

// The configuration words as literals, for a configuration with one fixed-flux
// region, two open boundaries (one with a literal incoming value, one
// without) and a volume-cut request with one quadrature order set and two
// absent.  Captured before the schedule shared its word entries with the rest
// of FE.
TEST(LevelSetMaintenanceRequestSchedule, ConfigurationWordsKeepTheirOrderAndForms)
{
    level_set::LevelSetMaintenanceConfiguration configuration{};
    configuration.isovalue = 0.125;
    configuration.transport.conservative_phase.fixed_flux_regions.push_back(
        {.name = "box", .kind = "observer", .minimum = {-1.0, 0.0, 0.5}, .maximum = {1.0, 2.0, 0.75}});
    configuration.open_boundaries.push_back(
        {.face_name = "left", .incoming = true, .literal_incoming_value = -0.5});
    configuration.open_boundaries.push_back({.face_name = "right", .incoming = false});
    svmp::FE::level_set::ActiveCutVolumeRequest request{};
    request.equation_type = "\xe9q";
    request.requested_interface_marker = -1;
    request.interface_quadrature_order = 3;
    configuration.volume_cut_request = request;

    std::vector<std::uint64_t> words;
    EXPECT_TRUE(level_set::appendLevelSetMaintenanceConfigurationScheduleWords(words, configuration));
    const std::vector<std::uint64_t> expected{
        0x0000000000000009ull, 0x000000000000006cull, 0x0000000000000065ull, 0x0000000000000076ull,
        0x0000000000000065ull, 0x000000000000006cull, 0x000000000000005full, 0x0000000000000073ull,
        0x0000000000000065ull, 0x0000000000000074ull, 0x3fc0000000000000ull, 0x0000000000000000ull,
        0x0000000000000008ull, 0x0000000000000056ull, 0x0000000000000065ull, 0x000000000000006cull,
        0x000000000000006full, 0x0000000000000063ull, 0x0000000000000069ull, 0x0000000000000074ull,
        0x0000000000000079ull, 0x0000000000000000ull, 0x0000000000000000ull, 0x0000000000000000ull,
        0x0000000000000000ull, 0x0000000000000000ull, 0x0000000000000000ull, 0x0000000000000000ull,
        0xffffffffffffffffull, 0x0000000000000000ull, 0x000000000000000full, 0x0000000000000070ull,
        0x0000000000000068ull, 0x0000000000000061ull, 0x0000000000000073ull, 0x0000000000000065ull,
        0x000000000000005full, 0x0000000000000069ull, 0x000000000000006eull, 0x0000000000000064ull,
        0x0000000000000069ull, 0x0000000000000063ull, 0x0000000000000061ull, 0x0000000000000074ull,
        0x000000000000006full, 0x0000000000000072ull, 0x0000000000000000ull, 0x0000000000000001ull,
        0x0000000000000000ull, 0x3d719799812dea11ull, 0x3e45798ee2308c3aull, 0x3ff0000000000000ull,
        0x0000000000000001ull, 0x0000000000000001ull, 0x3ddb7cdfd9d7bdbbull, 0x0000000000000000ull,
        0x0000000000000001ull, 0x0000000000000000ull, 0x0000000000000000ull, 0x0000000000000001ull,
        0x0000000000000003ull, 0x0000000000000062ull, 0x000000000000006full, 0x0000000000000078ull,
        0x0000000000000008ull, 0x000000000000006full, 0x0000000000000062ull, 0x0000000000000073ull,
        0x0000000000000065ull, 0x0000000000000072ull, 0x0000000000000076ull, 0x0000000000000065ull,
        0x0000000000000072ull, 0xbff0000000000000ull, 0x0000000000000000ull, 0x3fe0000000000000ull,
        0x3ff0000000000000ull, 0x4000000000000000ull, 0x3fe8000000000000ull, 0x3ddb7cdfd9d7bdbbull,
        0x0000000000000000ull, 0x0000000000000001ull, 0x3ddb7cdfd9d7bdbbull, 0x0000000000000032ull,
        0x3fb999999999999aull, 0x0000000000000002ull, 0x0000000000000004ull, 0x000000000000006cull,
        0x0000000000000065ull, 0x0000000000000066ull, 0x0000000000000074ull, 0x0000000000000001ull,
        0x0000000000000001ull, 0xbfe0000000000000ull, 0x0000000000000005ull, 0x0000000000000072ull,
        0x0000000000000069ull, 0x0000000000000067ull, 0x0000000000000068ull, 0x0000000000000074ull,
        0x0000000000000000ull, 0x0000000000000000ull, 0x0000000000000000ull, 0x0000000000000000ull,
        0x0000000000000000ull, 0x0000000000000001ull, 0x0000000000000009ull, 0x000000000000006cull,
        0x0000000000000065ull, 0x0000000000000076ull, 0x0000000000000065ull, 0x000000000000006cull,
        0x000000000000005full, 0x0000000000000073ull, 0x0000000000000065ull, 0x0000000000000074ull,
        0x0000000000000009ull, 0x0000000000000069ull, 0x000000000000006eull, 0x0000000000000074ull,
        0x0000000000000065ull, 0x0000000000000072ull, 0x0000000000000066ull, 0x0000000000000061ull,
        0x0000000000000063ull, 0x0000000000000065ull, 0x0000000000000002ull, 0x00000000000000e9ull,
        0x0000000000000071ull, 0x0000000000000000ull, 0xffffffffffffffffull, 0x0000000000000000ull,
        0x0000000000000000ull, 0x0000000000000000ull, 0x0000000000000001ull, 0x0000000000000003ull,
        0x0000000000000000ull, 0x0000000000000000ull, 0x0000000000000000ull, 0x0000000000000000ull,
        0x0000000000000000ull, 0x0000000000000000ull, 0x0000000000000000ull, 0x3ddb7cdfd9d7bdbbull,
        0x3d719799812dea11ull, 0x0000000000000030ull, 0x0000000000000010ull, 0x0000000000000000ull,
        0x0000000000000000ull, 0x0000000000000000ull, 0x0000000000000000ull, 0x0000000000000000ull};
    EXPECT_EQ(words, expected);
}

TEST(LevelSetMaintenanceRequestSchedule, SingleRankAgreementRequiresASupportedSchedule)
{
    const svmp::FE::systems::CollectiveCommunicator self{};
    level_set::CanonicalLevelSetMaintenanceSchedule schedule{};
    schedule.words = {4u, 1u, 0u, 0u, 0u};
    EXPECT_NO_THROW(
        level_set::requireCollectiveLevelSetMaintenanceRequestSchedule(
            schedule, self));
    schedule.supported = false;
    EXPECT_THROW(
        level_set::requireCollectiveLevelSetMaintenanceRequestSchedule(
            schedule, self),
        std::runtime_error);
}

TEST(LevelSetMaintenanceRequestSchedule, GeometryStateWithoutASystemIsUnsupported)
{
    const auto state = level_set::canonicalLevelSetMaintenanceGeometryState(
        nullptr, std::span<const level_set::LevelSetMaintenanceRequest>{});
    EXPECT_FALSE(state.supported);
    EXPECT_EQ(state.words, (std::vector<std::uint64_t>{1u, 0u}));

    std::vector<std::uint64_t> section;
    level_set::appendCanonicalLevelSetMaintenanceGeometrySection(section, state);
    ASSERT_EQ(section.size(), 5u);
    EXPECT_EQ(section[1], 0u);
    EXPECT_EQ(section[2], 2u);
}

TEST(LevelSetMaintenanceRequestSchedule, AlgebraicRevisionFollowsTheStateBits)
{
    const std::vector<svmp::FE::Real> state{1.0, -2.0, 0.5};
    auto changed = state;
    changed[1] = -2.0 + 1.0e-15;
    const auto revision = level_set::levelSetMaintenanceAlgebraicRevision(state);
    EXPECT_NE(revision, 0u);
    EXPECT_EQ(revision, level_set::levelSetMaintenanceAlgebraicRevision(state));
    EXPECT_NE(revision, level_set::levelSetMaintenanceAlgebraicRevision(changed));
    EXPECT_NE(level_set::levelSetMaintenanceAlgebraicRevision(
                  std::span<const svmp::FE::Real>{}),
              0u);
    EXPECT_EQ(level_set::collectiveLevelSetMaintenanceAlgebraicRevision(
                  state, svmp::FE::systems::CollectiveCommunicator{}),
              revision);
}

// The maintenance names forward to the FE system revisions; the divergence
// text they bind keeps the bytes the maintenance revision threw.
TEST(LevelSetMaintenanceRequestSchedule, AlgebraicRevisionIsTheSystemStateRevision)
{
    const std::vector<svmp::FE::Real> state{1.0, -2.0, 0.5, -0.0};
    const auto revision = svmp::FE::systems::stateRevision(state);
    EXPECT_EQ(level_set::levelSetMaintenanceAlgebraicRevision(state), revision);
    EXPECT_EQ(level_set::collectiveLevelSetMaintenanceAlgebraicRevision(
                  state, svmp::FE::systems::CollectiveCommunicator{}),
              revision);
    EXPECT_EQ(level_set::kMaintenanceAlgebraicRevisionDivergenceText,
              std::string_view("[svMultiPhysics::Application] Level-set maintenance algebraic state "
                               "revision differs across the FE communicator."));
}
