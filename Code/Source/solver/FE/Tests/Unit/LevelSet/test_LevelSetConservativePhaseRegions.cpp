#include "LevelSet/LevelSetConservativePhaseRegions.h"

#include "Core/OptionSchema.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace FE = svmp::FE;
namespace level_set = svmp::FE::level_set;

[[nodiscard]] level_set::LevelSetPhaseFluxCorrectionResult
fourNodeCorrection()
{
    const std::array<FE::Real, 4> volumes{1.0, 1.0, 1.0, 1.0};
    const std::array<FE::Real, 4> previous{0.8, 0.6, 0.4, 0.2};
    const std::array<FE::Real, 4> lower{0.0, 0.0, 0.0, 0.0};
    const std::array<FE::Real, 4> upper{1.0, 1.0, 1.0, 1.0};
    const std::array<level_set::LevelSetPhaseFluxEdge, 3> edges{
        level_set::LevelSetPhaseFluxEdge{0, 1, 0.05, 0.30},
        level_set::LevelSetPhaseFluxEdge{1, 2, -0.02, -0.10},
        level_set::LevelSetPhaseFluxEdge{2, 3, 0.01, 0.05},
    };
    return level_set::applyLevelSetConservativePhaseFluxCorrection(
        level_set::LevelSetPhaseFluxStageView{
            .lumped_control_volume = volumes,
            .previous_phase_indicator = previous,
            .lower_phase_indicator = lower,
            .upper_phase_indicator = upper,
            .interior_edges = edges,
        });
}

TEST(LevelSetConservativePhaseRegions,
     ReconstructsFilmSheetAndRimCrossingFluxes)
{
    const auto correction = fourNodeCorrection();
    ASSERT_TRUE(correction.success) << correction.diagnostic;
    const std::vector<level_set::LevelSetPhaseRegionDefinition> definitions{
        level_set::LevelSetPhaseRegionDefinition{
            .name = "bottom_film",
            .kind = "wall_film",
            .node_membership = {1u, 1u, 0u, 0u},
        },
        level_set::LevelSetPhaseRegionDefinition{
            .name = "crown_sheet",
            .kind = "sheet",
            .node_membership = {0u, 1u, 1u, 0u},
        },
        level_set::LevelSetPhaseRegionDefinition{
            .name = "crown_rim",
            .kind = "rim",
            .node_membership = {0u, 0u, 1u, 0u},
        },
    };
    const auto result = level_set::buildLevelSetPhaseRegionLedgers(
        correction, definitions);
    ASSERT_TRUE(result.success) << result.diagnostic;
    ASSERT_TRUE(result.all_balances_satisfied);
    ASSERT_EQ(result.regions.size(), 3u);
    EXPECT_LE(result.maximum_balance_residual, 1.0e-14);
    EXPECT_LE(result.maximum_flux_reconstruction_residual, 1.0e-14);

    const auto& film = result.regions[0];
    EXPECT_EQ(film.kind, "wall_film");
    EXPECT_EQ(film.member_nodes,
              (std::vector<FE::GlobalIndex>{0, 1}));
    EXPECT_EQ(film.internal_edges, 1u);
    ASSERT_EQ(film.crossing_edges.size(), 1u);
    EXPECT_EQ(film.crossing_edges.front().first_node, 1);
    EXPECT_EQ(film.crossing_edges.front().second_node, 2);
    EXPECT_DOUBLE_EQ(
        film.low_order_crossing_mass_transfer,
        correction.edges[1].low_order_mass_transfer);
    EXPECT_DOUBLE_EQ(
        film.raw_crossing_antidiffusive_mass_transfer,
        correction.edges[1].raw_antidiffusive_mass_transfer);
    EXPECT_DOUBLE_EQ(
        film.limited_crossing_antidiffusive_mass_transfer,
        correction.edges[1].limited_antidiffusive_mass_transfer);
    EXPECT_NEAR(film.low_order_balance_residual, 0.0, 1.0e-14);
    EXPECT_NEAR(film.raw_target_balance_residual, 0.0, 1.0e-14);
    EXPECT_NEAR(film.limited_balance_residual, 0.0, 1.0e-14);

    const auto& sheet = result.regions[1];
    EXPECT_EQ(sheet.member_nodes,
              (std::vector<FE::GlobalIndex>{1, 2}));
    EXPECT_EQ(sheet.internal_edges, 1u);
    EXPECT_EQ(sheet.crossing_edges.size(), 2u);
    EXPECT_TRUE(sheet.balance_satisfied);

    const auto& rim = result.regions[2];
    EXPECT_EQ(rim.member_nodes,
              (std::vector<FE::GlobalIndex>{2}));
    EXPECT_EQ(rim.internal_edges, 0u);
    EXPECT_EQ(rim.crossing_edges.size(), 2u);
    EXPECT_TRUE(rim.balance_satisfied);
}

TEST(LevelSetConservativePhaseRegions,
     RejectsAmbiguousOrMalformedMembership)
{
    const auto correction = fourNodeCorrection();
    ASSERT_TRUE(correction.success) << correction.diagnostic;

    std::vector<level_set::LevelSetPhaseRegionDefinition> malformed{
        level_set::LevelSetPhaseRegionDefinition{
            .name = "film",
            .kind = "wall_film",
            .node_membership = {1u, 2u, 0u, 0u},
        },
    };
    auto result = level_set::buildLevelSetPhaseRegionLedgers(
        correction, malformed);
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.diagnostic.find("binary membership"),
              std::string::npos);

    malformed.front().node_membership = {1u, 1u, 0u, 0u};
    malformed.push_back(malformed.front());
    result = level_set::buildLevelSetPhaseRegionLedgers(
        correction, malformed);
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.diagnostic.find("unique valid names"),
              std::string::npos);

    malformed.resize(1u);
    malformed.front().kind =
        "invalid kind";
    result = level_set::buildLevelSetPhaseRegionLedgers(
        correction, malformed);
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.diagnostic.find("valid names and kinds"),
              std::string::npos);

    auto incomplete = correction;
    incomplete.node_component_ids.pop_back();
    result = level_set::buildLevelSetPhaseRegionLedgers(
        incomplete,
        std::span<const level_set::LevelSetPhaseRegionDefinition>{});
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.diagnostic.find("complete correction ledger"),
              std::string::npos);
}

TEST(LevelSetConservativePhaseRegions,
     EveryControlVolumeSubsetClosesAgainstItsCrossingEdges)
{
    const auto correction = fourNodeCorrection();
    ASSERT_TRUE(correction.success) << correction.diagnostic;
    for (unsigned int mask = 0u; mask < 16u; ++mask) {
        level_set::LevelSetPhaseRegionDefinition definition{
            .name = "subset",
            .kind = "observer",
            .node_membership = std::vector<std::uint8_t>(4u, 0u),
        };
        for (std::size_t node = 0u; node < 4u; ++node) {
            definition.node_membership[node] =
                (mask & (1u << node)) != 0u ? 1u : 0u;
        }
        const std::array definitions{definition};
        const auto result = level_set::buildLevelSetPhaseRegionLedgers(
            correction, definitions);
        ASSERT_TRUE(result.success)
            << "mask=" << mask << " diagnostic=" << result.diagnostic;
        ASSERT_EQ(result.regions.size(), 1u);
        EXPECT_TRUE(result.regions.front().balance_satisfied)
            << "mask=" << mask;
        EXPECT_LE(result.maximum_balance_residual, 1.0e-14)
            << "mask=" << mask;
        EXPECT_LE(result.maximum_flux_reconstruction_residual, 1.0e-14)
            << "mask=" << mask;
    }
}

TEST(LevelSetConservativePhaseRegions,
     ParsesAndEvaluatesPredeclaredEulerianBoxes)
{
    const auto boxes = level_set::parseLevelSetPhaseRegionBoxes(
        "film|wall_film|0|1|0|0.1|*|*;"
        "rim.tip|rim|0.8|1|0.5|1|*|*");
    ASSERT_EQ(boxes.size(), 2u);
    EXPECT_EQ(boxes[0].kind,
              "wall_film");
    EXPECT_EQ(boxes[1].kind,
              "rim");
    const std::array<std::array<FE::Real, 3>, 4> coordinates{
        std::array<FE::Real, 3>{0.2, 0.05, 0.0},
        std::array<FE::Real, 3>{0.9, 0.05, 0.0},
        std::array<FE::Real, 3>{0.9, 0.7, 0.0},
        std::array<FE::Real, 3>{0.3, 0.7, 0.0},
    };
    const auto definitions =
        level_set::makeAxisAlignedBoxPhaseRegions(boxes, coordinates);
    ASSERT_EQ(definitions.size(), 2u);
    EXPECT_EQ(definitions[0].node_membership,
              (std::vector<std::uint8_t>{1u, 1u, 0u, 0u}));
    EXPECT_EQ(definitions[1].node_membership,
              (std::vector<std::uint8_t>{0u, 0u, 1u, 0u}));

    EXPECT_THROW(
        static_cast<void>(level_set::parseLevelSetPhaseRegionBoxes(
            "film|wall_film|1|0|0|1|*|*")),
        std::invalid_argument);
    EXPECT_THROW(
        static_cast<void>(level_set::parseLevelSetPhaseRegionBoxes(
            "film|invalid kind|0|1|0|1|*|*")),
        std::invalid_argument);
    EXPECT_THROW(
        static_cast<void>(level_set::parseLevelSetPhaseRegionBoxes(
            "film|sheet|0|1|0|1|*|*;"
            "film|rim|0|1|0|1|*|*")),
        std::invalid_argument);

    auto invalid_kind = boxes.front();
    invalid_kind.kind =
        "invalid kind";
    const std::array invalid_boxes{invalid_kind};
    EXPECT_THROW(
        static_cast<void>(level_set::makeAxisAlignedBoxPhaseRegions(
            invalid_boxes, coordinates)),
        std::invalid_argument);
}

TEST(LevelSetConservativePhaseRegions,
     ExplicitlyClassifiesOnlyNonprimaryResolvedComponentsAsSatellites)
{
    const std::array<FE::Real, 5> volumes{1.0, 1.0, 1.0, 1.0, 1.0};
    const std::array<FE::Real, 5> previous{0.2, 0.2, 0.0, 0.2, 0.2};
    const std::array<FE::Real, 5> lower{0.0, 0.0, 0.0, 0.0, 0.0};
    const std::array<FE::Real, 5> upper{1.0, 1.0, 1.0, 1.0, 1.0};
    const std::array<level_set::LevelSetPhaseFluxEdge, 2> edges{
        level_set::LevelSetPhaseFluxEdge{0, 1, 0.01, 0.02},
        level_set::LevelSetPhaseFluxEdge{3, 4, 0.01, 0.02},
    };
    const auto correction =
        level_set::applyLevelSetConservativePhaseFluxCorrection(
            level_set::LevelSetPhaseFluxStageView{
                .lumped_control_volume = volumes,
                .previous_phase_indicator = previous,
                .lower_phase_indicator = lower,
                .upper_phase_indicator = upper,
                .interior_edges = edges,
            });
    ASSERT_TRUE(correction.success) << correction.diagnostic;
    ASSERT_EQ(correction.components.size(), 2u);

    const auto components = level_set::makeNonprimaryComponentRegions(correction, "resolved_satellite");
    ASSERT_EQ(components.size(), 1u);
    EXPECT_EQ(components.front().name, "resolved_satellite_3");
    EXPECT_EQ(components.front().kind, "resolved_satellite");
    const auto geometric = level_set::makeNonprimaryComponentRegions(correction);
    ASSERT_EQ(geometric.size(), 1u);
    EXPECT_EQ(geometric.front().name, "nonprimary_component_3");
    EXPECT_EQ(geometric.front().node_membership, components.front().node_membership);
    EXPECT_EQ(components.front().node_membership,
              (std::vector<std::uint8_t>{0u, 0u, 0u, 1u, 1u}));

    const auto result = level_set::buildLevelSetPhaseRegionLedgers(
        correction, components);
    ASSERT_TRUE(result.success) << result.diagnostic;
    ASSERT_EQ(result.regions.size(), 1u);
    EXPECT_NEAR(result.regions.front().limited_active_measure,
                0.4,
                1.0e-14);
    EXPECT_TRUE(result.regions.front().crossing_edges.empty());
    EXPECT_TRUE(result.regions.front().balance_satisfied);
}

TEST(LevelSetConservativePhaseRegions, ReadsRegionKindsThroughACallerKindTable)
{
    const FE::options::EnumCodec<std::string> kinds{
        .tokens = {{.value = "material_patch", .canonical = "material_patch", .synonyms = {"patch"}},
                   {.value = "observer", .canonical = "observer"}}};
    // Each spelling is compared without letter case, '_', '-' or white
    // space, and the entry takes the kind the table names.
    const auto boxes = level_set::parseLevelSetPhaseRegionBoxes(
        "a|Material-Patch|*|*|*|*|*|*;b|PATCH|*|*|*|*|*|*;c|material patch|*|*|*|*|*|*;"
        "d|Observer|0|1|*|*|*|*",
        &kinds);
    ASSERT_EQ(boxes.size(), 4u);
    EXPECT_EQ(boxes[0].kind, "material_patch");
    EXPECT_EQ(boxes[1].kind, "material_patch");
    EXPECT_EQ(boxes[2].kind, "material_patch");
    EXPECT_EQ(boxes[3].kind, "observer");
    EXPECT_EQ(boxes[3].name, "d");
    EXPECT_EQ(boxes[3].maximum[0], FE::Real{1});

    // A kind the table does not list is rejected, with its text as written.
    try {
        static_cast<void>(level_set::parseLevelSetPhaseRegionBoxes("a|sheet|*|*|*|*|*|*", &kinds));
        FAIL() << "an unlisted kind was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "unknown conservative phase region kind 'sheet'");
    }
    EXPECT_THROW(static_cast<void>(level_set::parseLevelSetPhaseRegionBoxes("a||*|*|*|*|*|*", &kinds)),
                 std::invalid_argument);
    // Without a table the kind is taken as written, and an empty list has no
    // entry in either case.
    EXPECT_EQ(level_set::parseLevelSetPhaseRegionBoxes("a|PATCH|*|*|*|*|*|*").front().kind, "PATCH");
    EXPECT_TRUE(level_set::parseLevelSetPhaseRegionBoxes(" ", &kinds).empty());
}

TEST(LevelSetConservativePhaseRegions, AcceptsCallerDefinedRegionKinds)
{
    const auto boxes = level_set::parseLevelSetPhaseRegionBoxes(
        "near_origin|material_patch|0|1|*|*|*|*");
    ASSERT_EQ(boxes.size(), 1u);
    const std::array<std::array<FE::Real, 3>, 2> points{{{0, 0, 0}, {2, 0, 0}}};
    const auto regions = level_set::makeAxisAlignedBoxPhaseRegions(boxes, points);
    ASSERT_EQ(regions.size(), 1u);
    EXPECT_EQ(regions.front().name, "near_origin");
    EXPECT_EQ(regions.front().kind, "material_patch");
    EXPECT_EQ(regions.front().node_membership, (std::vector<std::uint8_t>{1, 0}));
}

} // namespace
