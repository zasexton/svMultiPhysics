/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include <gtest/gtest.h>

#if SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Interfaces/LevelSetGeometrySnapshot.h"
#include "Interfaces/detail/PlanarMaterialCutBuilder.h"
#include "Interfaces/detail/PlanarMaterialSweptEdge.h"
#include "Mesh/Mesh.h"
#include "Systems/PlanarMaterialTransport.h"
#include "Systems/PlanarMaterialP1VertexTrace.h"
#include "Systems/SystemCollectives.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace svmp::FE::systems
{
namespace
{
using Triangle = interfaces::PlanarMaterialTriangle;
using Coordinates = interfaces::PlanarTriangleCoordinates;
using Point = std::array<Real, 3>;
using Tags = std::array<std::uint64_t, 3>;

CollectiveCommunicator communicator()
{
#if FE_HAS_MPI
    return CollectiveCommunicator(MPI_COMM_WORLD);
#else
    return {};
#endif
}

// Zero halo. Each owner uses a different local vertex numbering. The shared
// edge has opposite orientations in the two reference charts.
std::shared_ptr<svmp::Mesh> square(const CollectiveCommunicator& comm, bool reverse, Real width = 1,
                                   bool partly_numbered_dry_parent = false, Real dry_x = 9, bool include_ghost = false,
                                   bool third_dry_owner = false)
{
    const std::array<Point, 4> corners{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}}};
    const std::array<std::array<unsigned, 3>, 2> cells{{{0, 1, 2}, {1, 3, 2}}};
    const std::array<svmp::gid_t, 4> vertex_ids{13, 2, 19, 5};
    const auto numbering = (comm.rank() == 1) != reverse ? std::array{2u, 0u, 3u, 1u} : std::array{0u, 1u, 2u, 3u};
    std::vector<double> coords;
    std::vector<svmp::gid_t> ids;
    for (const auto i : numbering) {
        coords.insert(coords.end(), {width * corners[i][0], corners[i][1]});
        ids.push_back(vertex_ids[i]);
    }
    std::vector<svmp::index_t> nodes;
    std::vector<svmp::offset_t> offsets{0};
    std::vector<svmp::gid_t> parents;
    for (unsigned i = 0; i < 2; ++i) {
        const auto c = reverse ? 1u - i : i;
        if (comm.isParallel() && !include_ghost && i != static_cast<unsigned>(comm.rank())) continue;
        for (const auto vertex : cells[c])
            nodes.push_back(std::find(numbering.begin(), numbering.end(), vertex) - numbering.begin());
        offsets.push_back(static_cast<svmp::offset_t>(nodes.size()));
        parents.push_back(c);
    }
    if ((partly_numbered_dry_parent && comm.rank() == 0) || (third_dry_owner && comm.rank() == 2)) {
        const auto first = static_cast<svmp::index_t>(ids.size());
        coords.insert(coords.end(), {dry_x, 0, dry_x + 1, 0, dry_x, 1});
        ids.insert(ids.end(), {97, 98, partly_numbered_dry_parent ? svmp::INVALID_GID : svmp::gid_t{99}});
        nodes.insert(nodes.end(), {first, first + 1, first + 2});
        offsets.push_back(static_cast<svmp::offset_t>(nodes.size()));
        parents.push_back(7);
    }
    auto base = std::make_shared<svmp::MeshBase>();
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    base->build_from_arrays(2, coords, offsets, nodes, std::vector(parents.size(), tri));
    base->finalize();
    auto meshcomm = svmp::MeshComm::self();
#if FE_HAS_MPI
    if (comm.isParallel()) meshcomm = svmp::MeshComm(comm.native());
#endif
    auto mesh = std::make_shared<svmp::Mesh>(std::move(base), meshcomm);
    mesh->set_vertex_gids(ids);
    mesh->set_cell_gids(parents);
    for (std::size_t i = 0; i < parents.size(); ++i) {
        const auto parent = static_cast<int>(parents[i]);
        const int owner = comm.isParallel() && parent < 2 ? (reverse ? 1 - parent : parent) : comm.rank();
        mesh->set_ownership(static_cast<svmp::index_t>(i), svmp::EntityKind::Volume,
                            owner == comm.rank() ? svmp::Ownership::Owned : svmp::Ownership::Ghost, owner);
    }
    return mesh;
}

interfaces::CutInterfaceDomainRequest request(unsigned step)
{
    interfaces::CutInterfaceDomainRequest r;
    r.source = interfaces::LevelSetInterfaceSource::fromEvaluator("material", 1, step);
    r.generated_domain_id = "material";
    r.interface_marker = 92;
    r.quadrature_order = 2;
    return r;
}

Triangle seed(GlobalIndex parent, LocalIndex simplex, const Coordinates& p, Tags edges, Real width = 1)
{
    Triangle t;
    t.source_parent_global_id = parent;
    t.source_region = 20u + static_cast<std::uint64_t>(parent);
    t.source_simplex = simplex;
    t.source_coordinates = t.departure = t.arrival = p;
    for (auto& xi : t.source_coordinates) {
        xi[0] /= width;
        if (parent == 1) xi = {xi[0] + xi[1] - 1, 1 - xi[0], 0};
    }
    t.interface_edges = edges;
    return t;
}

void expectSupport(const interfaces::PlanarMaterialCut& cut, const CollectiveCommunicator& comm,
                   Real expected_area, const std::set<std::uint64_t>& expected_edges)
{
    Real area = 0;
    for (const auto& piece : cut.overlaps) area += piece.source_measure * piece.jacobian;
    EXPECT_NEAR(collectiveSumDouble(area, comm), expected_area, 1.e-14);
    const auto edges = collectiveGatherWords(cut.interface_edges, comm, "test material edge labels");
    EXPECT_EQ((std::set<std::uint64_t>{edges.begin(), edges.end()}), expected_edges);
}

enum class FaceFixture {
    Distributed, PartlyNumberedDryParent, CompleteWetIdsAfterClipping, CallerRouted, SeparateWalls, AmbiguousWetIds, SwappedRemoteEndpoints
};

void moveSharedKnot(FaceFixture fixture)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    // The compact vertical subdivision through e intersects the shared face
    // at exact parameter 1/3. Its physical y and reference weights need the wire chart.
    // The sources are its representable form: the face parameter 1/3 rounded to the grid
    // 2^-52, (1 - 2^-52, (2^53 + 1) / (3 2^52)), the same point from either owner.
    const Real width = 3;
    const Point a{.75, .75, 0}, b{2.25, .25, 0}, d{.75, .25, 0}, e{1, .125, 0}, f{2.25, .75, 0};
    const Point middle{1 - std::ldexp(1., -52), std::ldexp(3002399751580331., -52), 0};
    const std::set<std::uint64_t> boundary{101, 102, 103, 104, 105};
    for (const bool reverse : {false, true}) {
        SCOPED_TRACE(reverse);
        const auto native = square(comm, reverse, width, fixture == FaceFixture::PartlyNumberedDryParent);
        const auto vertex_ids = native->vertex_gids();
        const bool late_ids = fixture == FaceFixture::CompleteWetIdsAfterClipping || fixture == FaceFixture::AmbiguousWetIds;
        if (late_ids) {
            auto initial = vertex_ids;
            for (auto& id : initial)
                if (id == 13 || id == 5) id = svmp::INVALID_GID;
            native->set_vertex_gids(initial);
        }
        if (fixture == FaceFixture::SeparateWalls && comm.rank() == 1) {
            // The two geometrically coincident faces have distinct topological endpoints.
            auto separate = vertex_ids;
            for (auto& id : separate) id += 100;
            native->set_vertex_gids(separate);
        }
        if (fixture == FaceFixture::SwappedRemoteEndpoints && comm.rank() == 1) {
            auto swapped = vertex_ids;
            for (auto& id : swapped) {
                if (id == 2) id = 19;
                else if (id == 19) id = 2;
            }
            native->set_vertex_gids(swapped);
        }
        const assembly::MeshAccess mesh(*native);
        const auto dry_cells = fixture == FaceFixture::PartlyNumberedDryParent && comm.rank() == 0 ? 1 : 0;
        EXPECT_EQ(mesh.numCells(), (comm.isParallel() ? 1 : 2) + dry_cells);
        std::vector<Triangle> seeds{seed(0, 0, {a, d, e}, {101, 102, 0}, width),
                                    seed(0, 1, {a, e, b}, {0, 103, 0}, width),
                                    seed(1, 0, {b, f, a}, {104, 105, 0}, width)};
        if (fixture != FaceFixture::CallerRouted) {
            std::set<GlobalIndex> owned;
            mesh.forEachOwnedCell([&](GlobalIndex cell) { owned.insert(mesh.getCellGlobalId(cell)); });
            std::erase_if(seeds, [&](const auto& t) { return !owned.contains(t.source_parent_global_id); });
        }
        const auto cut = fixture == FaceFixture::CallerRouted
            ? interfaces::buildPlanarMaterialCut(request(1), mesh, seeds)
            : buildDistributedPlanarMaterialCut(request(1), mesh, seeds, comm);
        if (fixture == FaceFixture::AmbiguousWetIds) {
            auto ambiguous = vertex_ids;
            for (auto& id : ambiguous)
                if (id == 5) id = 19; // distinct corners of wet parent 1
            native->set_vertex_gids(ambiguous);
        }
        if (fixture == FaceFixture::AmbiguousWetIds || fixture == FaceFixture::SwappedRemoteEndpoints) {
            EXPECT_THROW((void)conformingPlanarMaterialSources(cut, mesh, comm), std::exception);
            continue;
        }
        if (late_ids) native->set_vertex_gids(vertex_ids);
        auto sources = conformingPlanarMaterialSources(cut, mesh, comm);
        std::set<GlobalIndex> parents_at_middle;
        for (auto& t : sources) {
            Coordinates motion{};
            for (std::size_t i = 0; i < 3; ++i)
                if (t.departure[i] == middle) {
                    parents_at_middle.insert(t.source_parent_global_id);
                    motion[i] = {1./32, 0, 0};
                }
            t = t.withVertexDisplacements(motion);
        }
        const auto parent_count = collectiveSumSize(parents_at_middle.size(), comm);
        if (fixture == FaceFixture::SeparateWalls) {
            EXPECT_EQ(parent_count, 1u);
            continue;
        }
        EXPECT_EQ(parent_count, 2u);
        auto moved = buildDistributedPlanarMaterialCut(request(2), mesh, sources, comm);
        expectSupport(moved, comm, 27./32, boundary);
        if (fixture != FaceFixture::Distributed) continue;
        // Revisiting either rigid position cuts the same support, even though
        // old trajectory triangles have crossed both owners in the meantime.
        // (The source count is not compared: each interval rounds the face
        // crossings of the last to the grid, which leaves a kink below
        // rounding size at each of them.)
        for (unsigned step = 0; step < 6; ++step) {
            auto next = conformingPlanarMaterialSources(moved, mesh, comm);
            Coordinates translation;
            translation.fill({step % 2 ? -1./16 : 1./16, 0, 0});
            for (auto& t : next) t = t.withVertexDisplacements(translation);
            moved = buildDistributedPlanarMaterialCut(request(3 + step), mesh, next, comm);
            expectSupport(moved, comm, 27./32, boundary);
        }
    }
}

TEST(PlanarMaterialSources, RejectsAMovedProducerOnOneDryRankCollectively)
{
    const auto comm = communicator();
    if (comm.size() != 2 && comm.size() != 3) GTEST_SKIP() << "one dry rank with valid peers";
    const auto native = square(comm, false, 1, false, 9, false, true);
    const assembly::MeshAccess mesh(*native);
    std::vector<Triangle> sources;
    if (comm.rank() == 0)
        sources.push_back(seed(0, 0, {{{.125, .125, 0}, {.25, .125, 0}, {.125, .25, 0}}}, {61, 62, 63}));
    auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, sources, comm);
    const bool dry_rank = comm.rank() == comm.size() - 1;
    if (dry_rank) {
        auto moved = std::move(cut);
        EXPECT_TRUE(moved.matchesTrajectoryDomain(moved.domain));
    }
    try {
        (void)conformingPlanarMaterialSources(cut, mesh, comm);
        ADD_FAILURE() << "query accepted an unregistered producer on one rank";
    } catch (const std::exception& error) {
        if (dry_rank) {
            EXPECT_STREQ(error.what(), "conforming sources require the registered material domain");
        } else {
            EXPECT_NE(std::string(error.what()).find("prepare conforming material sources"), std::string::npos);
        }
    }
}

TEST(PlanarMaterialSources, ReturnsCoverageToThePublisherAcrossAnOwnershipChange)
{
    const auto comm = communicator();
    if (comm.size() != 2 && comm.size() != 3) GTEST_SKIP() << "source and receiving owners";
    using Builder = interfaces::detail::PlanarMaterialCutBuilder;
    for (const bool reverse : {false, true}) {
        const auto native = square(comm, reverse, 1, false, 9, false, true);
        const assembly::MeshAccess mesh(*native);
        const int publisher = reverse ? 1 : 0;
        std::vector<Triangle> sources;
        if (comm.rank() == publisher) {
            const Point a{.125, .125, 0}, b{.25, .125, 0}, c{.25, .25, 0}, d{.125, .25, 0};
            sources.push_back(seed(0, 0, {a, b, c}, {61, 62, 0}));
            sources.push_back(seed(0, 1, {a, c, d}, {0, 63, 64}));
            for (auto& t : sources)
                for (auto& v : t.arrival) {
                    v[0] += .5;
                    v[1] += .5;
                }
        }
        const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, sources, comm);
        std::vector<int> counts(comm.size());
        const auto words = Builder::sourceCoverageWords(cut, counts);
        const bool receiver = comm.rank() == 1 - publisher;
        EXPECT_EQ(words.size(), receiver ? 8u : 0u);
        EXPECT_EQ(counts[publisher], receiver ? 8 : 0);
        for (int r = 0; r < comm.size(); ++r)
            if (r != publisher) EXPECT_EQ(counts[r], 0);
        const auto fresh = conformingPlanarMaterialSources(cut, mesh, comm);
        EXPECT_EQ(fresh.size(), receiver ? 2u : 0u);
    }
}

TEST(PlanarMaterialSources, EnumeratesTheSameTaggedBoundaryOfATiledRegionAfterOwnershipChanges)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP() << "one or two triangle owners";
    const auto native = square(comm, false);
    const assembly::MeshAccess mesh(*native);
    const auto vertex = [](int i, int j) { return Point{.125 + i / 32., .125 + j / 32., 0}; };
    std::vector<Triangle> tiles;
    if (comm.rank() == 0) {
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j) {
                const auto a = vertex(i, j), b = vertex(i + 1, j), c = vertex(i + 1, j + 1), d = vertex(i, j + 1);
                tiles.push_back(seed(0, static_cast<LocalIndex>(tiles.size()), {a, b, c}, {91, 91, 91}));
                tiles.push_back(seed(0, static_cast<LocalIndex>(tiles.size()), {a, c, d}, {91, 91, 91}));
            }
    }
    const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, tiles, comm);
    const auto packet = packPlanarMaterialCheckpoint(cut, mesh, comm);
    std::vector<std::uint64_t> original;
    for (bool reverse : {false, true}) {
        const auto target = square(comm, reverse);
        const assembly::MeshAccess receiving(*target);
        const auto restored = restorePlanarMaterialCheckpoint(request(1), receiving, packet, comm);
        const auto fresh = conformingPlanarMaterialSources(restored, receiving, comm);
        EXPECT_EQ(collectiveSumSize(fresh.size(), comm), 2u);
        const bool owns = !comm.isParallel() || comm.rank() == (reverse ? 1 : 0);
        EXPECT_EQ(fresh.size(), owns ? 2u : 0u);
        if (fresh.size() == 2) {
            EXPECT_EQ(fresh[0].departure, (Coordinates{vertex(0, 0), vertex(8, 0), vertex(8, 8)}));
            EXPECT_EQ(fresh[1].departure, (Coordinates{vertex(0, 0), vertex(8, 8), vertex(0, 8)}));
            EXPECT_EQ(fresh[0].interface_edges, (Tags{91, 91, 0}));
            EXPECT_EQ(fresh[1].interface_edges, (Tags{0, 91, 91}));
            EXPECT_EQ(fresh[0].source_region, fresh[1].source_region);
        }
        std::vector<std::uint64_t> words;
        for (std::size_t i = 0; i < fresh.size(); ++i) {
            EXPECT_EQ(fresh[i].source_parent_global_id, 0);
            EXPECT_EQ(fresh[i].source_simplex, static_cast<LocalIndex>(i));
            EXPECT_EQ(fresh[i].source_coordinates, fresh[i].departure);
            EXPECT_EQ(fresh[i].arrival, fresh[i].departure);
            interfaces::detail::forEachSourceWord(fresh[i], [&](auto word) { words.push_back(word); });
        }
        const auto all = collectiveGatherWords(words, comm, "compare restored stationary sources");
        if (reverse) EXPECT_EQ(all, original);
        else original = all;
    }
}

TEST(PlanarMaterialSources, MatchesTheMovingMiddleVertexAcrossOwnedFaces)
{
    moveSharedKnot(FaceFixture::Distributed);
}

TEST(PlanarMaterialSources, MatchesTheKnotDespiteAnUnrelatedPartlyNumberedDryParent)
{
    moveSharedKnot(FaceFixture::PartlyNumberedDryParent);
}

TEST(PlanarMaterialSources, UsesWetVertexIdsAssignedAfterTheCut)
{
    moveSharedKnot(FaceFixture::CompleteWetIdsAfterClipping);
}

TEST(PlanarMaterialSources, MatchesTheKnotOnACallerRoutedCut)
{
    moveSharedKnot(FaceFixture::CallerRouted);
}

TEST(PlanarMaterialSources, CoincidentWallsWithDifferentVertexIdsKeepTheirOwnKnots)
{
    if (communicator().size() != 2) GTEST_SKIP();
    moveSharedKnot(FaceFixture::SeparateWalls);
}

TEST(PlanarMaterialSources, RejectsAmbiguousLateWetVertexIdsCollectively)
{
    if (communicator().size() != 2) GTEST_SKIP();
    moveSharedKnot(FaceFixture::AmbiguousWetIds);
}

TEST(PlanarMaterialSources, RejectsDisagreementOnAPartitionEdgesPhysicalEndpoints)
{
    if (communicator().size() != 2) GTEST_SKIP();
    moveSharedKnot(FaceFixture::SwappedRemoteEndpoints);
}

// Each source has area 1/32 and lies entirely in its respective parent.
std::array<Triangle, 2> disjointSources()
{
    return {seed(0, 0, {{{.125, .125, 0}, {.375, .125, 0}, {.125, .375, 0}}}, {11, 12, 13}),
            seed(1, 0, {{{.625, .625, 0}, {.875, .625, 0}, {.625, .875, 0}}}, {21, 22, 23})};
}

TEST(PlanarMaterialSources, RejectsDifferentDistributedTrajectoriesAndEpochsCollectively)
{
    const auto comm = communicator();
    if (comm.size() != 2) GTEST_SKIP();
    const auto native = square(comm, false);
    const assembly::MeshAccess mesh(*native);
    const auto seeds = disjointSources();
    const auto build = [&](unsigned parent, unsigned step) {
        std::vector<Triangle> local;
        if (comm.rank() == static_cast<int>(parent)) local.push_back(seeds[parent]);
        return buildDistributedPlanarMaterialCut(request(step), mesh, local, comm);
    };
    const auto left = build(0, 1);
    const auto right = build(1, 1);
    const auto later = build(0, 2);
    expectSupport(left, comm, 1./32, {11, 12, 13});
    expectSupport(right, comm, 1./32, {21, 22, 23});
    EXPECT_NE(left.trajectorySourceDigest(), right.trajectorySourceDigest());
    EXPECT_EQ(left.trajectorySourceDigest(), later.trajectorySourceDigest());
    for (const auto* other : {&right, &later})
        EXPECT_THROW((void)conformingPlanarMaterialSources(comm.rank() == 0 ? left : *other, mesh, comm),
                     std::invalid_argument);
}

TEST(PlanarMaterialSources, SelectsFacetsOnlyFromTheRegisteredProducer)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    const auto native = square(comm, false);
    const assembly::MeshAccess mesh(*native);
    auto source = seed(0, 0, {{{.125,.125,0}, {.75,.125,0}, {.125,.75,0}}}, {1,2,3});
    source.source_region = 71;
    std::vector<Triangle> a, b;
    std::vector<interfaces::PlanarMaterialSourceId> ids;
    mesh.forEachOwnedCell([&](auto cell) {
        if (mesh.getCellGlobalId(cell) != 0) return;
        Coordinates first{}, second{};
        first.fill({.125,.125,0});
        second.fill({.1875,.125,0});
        a.push_back(source.withVertexDisplacements(first));
        b.push_back(source.withVertexDisplacements(second));
        ids.push_back({0,71,0});
    });
    const auto first = buildDistributedPlanarMaterialCut(request(1), mesh, a, comm);
    const auto second = buildDistributedPlanarMaterialCut(request(1), mesh, b, comm);
    const auto dry = buildDistributedPlanarMaterialCut(request(1), mesh, {}, comm);
    const auto select = [&](const auto& cut) { return gatherPlanarMaterialSourceFacets(cut, ids, comm); };
    const auto first_words = select(first), second_words = select(second);
    ASSERT_FALSE(first_words.empty());
    ASSERT_NE(first_words, second_words);
    const auto exact = interfaces::refinePlanarMaterialTrajectories(a, first_words);
    EXPECT_EQ(collectiveSumSize(exact.size(), comm), 3u);

    auto replaced = first;
    if (comm.rank() == 0) replaced.domain = dry.domain;
    EXPECT_THROW((void)select(replaced), std::exception);
    EXPECT_THROW((void)gatherPlanarMaterialSourceFacets(replaced, {}, comm), std::exception);
    auto copied = first;
    copied.overlaps.clear(); // selecting registered facets is independent of public projection scratch
    EXPECT_EQ(select(copied), first_words);
    if (!comm.isParallel()) return;

    // One distributed receiver cannot publish the whole partition by
    // switching to a single-rank communicator, even on its own rank zero.
    EXPECT_THROW((void)gatherPlanarMaterialSourceFacets(first, ids, {}), std::invalid_argument);
    const auto later = buildDistributedPlanarMaterialCut(request(2), mesh, a, comm);
    const auto other_native = square(comm, false, 2);
    const assembly::MeshAccess other_mesh(*other_native);
    const auto wide = buildDistributedPlanarMaterialCut(request(1), other_mesh, a, comm);
    ASSERT_EQ(first.trajectorySourceDigest(), wide.trajectorySourceDigest());
    for (const auto* wrong : {&second, &later, &wide}) {
        const auto& mixed = comm.rank() == 0 ? first : *wrong;
        EXPECT_THROW((void)select(mixed), std::invalid_argument);
        EXPECT_THROW((void)gatherPlanarMaterialSourceFacets(mixed, {}, comm), std::invalid_argument);
    }
}

TEST(PlanarMaterialSources, SelectsFacetsFromCompatibleCallerRoutedSubsets)
{
    const auto comm = communicator();
    if (comm.size() != 2) GTEST_SKIP();
    const auto native = square(comm, false);
    const assembly::MeshAccess mesh(*native);
    auto common = seed(0, 0, {{{.125,.125,0}, {.75,.125,0}, {.125,.75,0}}}, {1,2,3});
    Coordinates delta{};
    delta.fill({.125,.125,0});
    common = common.withVertexDisplacements(delta);
    const auto isolated = seed(1, 1, {{{.875,.875,0}, {.9375,.875,0}, {.875,.9375,0}}}, {4,5,6});
    std::vector<Triangle> visible{common}, published;
    std::vector<interfaces::PlanarMaterialSourceId> ids;
    if (comm.rank() == 0) {
        published.push_back(common);
        ids.push_back({0,common.source_region,0});
    } else {
        published.push_back(isolated);
        visible.push_back(isolated);
    }
    const auto distributed = buildDistributedPlanarMaterialCut(request(1), mesh, published, comm);
    const auto words = gatherPlanarMaterialSourceFacets(distributed, ids, comm);
    ASSERT_FALSE(words.empty());
    const auto routed = interfaces::buildPlanarMaterialCut(request(1), mesh, visible);
    EXPECT_EQ(gatherPlanarMaterialSourceFacets(routed, ids, comm), words);
    // The same common vertex has x=1 on owner zero and x=1.125 on
    // owner one. The selected material and its source signatures agree.
    const auto wide_native = square(comm, false, 1.125);
    const assembly::MeshAccess wide_mesh(*wide_native);
    const auto wide = interfaces::buildPlanarMaterialCut(request(1), wide_mesh, visible);
    const auto& mixed_geometry = comm.rank() == 0 ? routed : wide;
    EXPECT_THROW((void)gatherPlanarMaterialSourceFacets(mixed_geometry, ids, comm), std::exception);

    EXPECT_THROW((void)gatherPlanarMaterialSourceFacets(comm.rank() == 0 ? distributed : routed, ids, comm),
                 std::invalid_argument);
    if (comm.rank() == 1) visible[0].interface_edges[0] = 9;
    const auto conflicting = interfaces::buildPlanarMaterialCut(request(1), mesh, visible);
    EXPECT_THROW((void)gatherPlanarMaterialSourceFacets(conflicting, ids, comm), std::invalid_argument);
    // Even if the unique publisher has a valid key, its source crosses the
    // remote receiver. Omitting that visible piece would lose a facet.
    if (comm.rank() == 1) visible.erase(visible.begin());
    const auto incomplete = interfaces::buildPlanarMaterialCut(request(1), mesh, visible);
    EXPECT_THROW((void)gatherPlanarMaterialSourceFacets(incomplete, ids, comm), std::exception);
}

TEST(PlanarMaterialSources, ReconcilesCallerRoutedHaloCellsWithAnEmptyPeer)
{
    const auto comm = communicator();
    if (comm.size() != 2 && comm.size() != 3) GTEST_SKIP();
    enum class Change { None, Coordinate, Incidence, TwoOwners, NoOwner };
    const auto makeMesh = [&](Change change) {
        // The same cell has opposite corner order on the ghost. The owner
        // lacks one vertex ID. The third peer, when present, has no cells.
        const bool ghost = comm.rank() == 1;
        const bool empty = comm.rank() == 2;
        std::vector<double> xy = ghost ? std::vector<double>{0,1, 1,0, -0.,0}
                                       : std::vector<double>{0,0, 1,0, 0,1};
        std::vector<svmp::gid_t> ids = ghost ? std::vector<svmp::gid_t>{23,22,21}
                                             : std::vector<svmp::gid_t>{21,svmp::INVALID_GID,23};
        if (ghost && change == Change::Coordinate) xy[2] = std::nextafter(1., 2.);
        if (ghost && change == Change::Incidence) ids[0] = 25;
        const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
        auto base = std::make_shared<svmp::MeshBase>();
        base->build_from_arrays(2, xy,
            empty ? std::vector<svmp::offset_t>{0} : std::vector<svmp::offset_t>{0,3},
            empty ? std::vector<svmp::index_t>{} : std::vector<svmp::index_t>{0,1,2},
            empty ? std::vector<svmp::CellShape>{} : std::vector<svmp::CellShape>{tri});
        base->finalize();
        auto meshcomm = svmp::MeshComm::self();
#if FE_HAS_MPI
        meshcomm = svmp::MeshComm(comm.native());
#endif
        auto native = std::make_shared<svmp::Mesh>(std::move(base), meshcomm);
        native->set_vertex_gids(ids);
        if (!empty) {
            native->set_cell_gids({7});
            int owner = 0;
            if (change == Change::TwoOwners) owner = comm.rank();
            if (change == Change::NoOwner) owner = 2;
            native->set_ownership(0, svmp::EntityKind::Volume,
                owner == comm.rank() ? svmp::Ownership::Owned : svmp::Ownership::Ghost, owner);
        }
        return native;
    };
    for (const auto change : {Change::None, Change::Coordinate, Change::Incidence, Change::TwoOwners, Change::NoOwner}) {
        if (change == Change::NoOwner && comm.size() != 3) continue;
        SCOPED_TRACE(static_cast<int>(change));
        const auto native = makeMesh(change);
        const assembly::MeshAccess mesh(*native);
        const auto cut = interfaces::buildPlanarMaterialCut(request(1), mesh, {});
        if (change == Change::None) {
            EXPECT_TRUE(gatherPlanarMaterialSourceFacets(cut, {}, comm).empty());
        } else {
            EXPECT_THROW((void)gatherPlanarMaterialSourceFacets(cut, {}, comm), std::exception);
        }
    }
}

TEST(PlanarMaterialSources, UsesTheOwnerDeclarationWhenTheGhostAdapterHasNoOwnerRank)
{
    const auto comm = communicator();
    if (comm.size() != 2) GTEST_SKIP();
    class Halo final : public forms::test::SingleTriangleMeshAccess {
      public:
        explicit Halo(int rank) : rank_(rank) {}
        int parallelRank() const override { return rank_; }
        int parallelSize() const override { return 2; }
        bool globalCellIdsAvailable() const override { return true; }
        bool isOwnedCell(GlobalIndex) const override { return rank_ == 0; }
        GlobalIndex numOwnedCells() const override { return rank_ == 0 ? 1 : 0; }
        void forEachOwnedCell(std::function<void(GlobalIndex)> visit) const override { if (rank_ == 0) visit(0); }
      private:
        int rank_;
    };
    const Halo mesh(comm.rank());
    EXPECT_EQ(mesh.getCellOwnerRank(0), comm.rank() == 0 ? 0 : -1);
    const auto cut = interfaces::buildPlanarMaterialCut(request(1), mesh, {});
    EXPECT_TRUE(gatherPlanarMaterialSourceFacets(cut, {}, comm).empty());
}

TEST(PlanarMaterialSources, RejectsDifferentDistributedReceivingMeshesAtTheSameEpoch)
{
    const auto comm = communicator();
    if (comm.size() != 2) GTEST_SKIP();
    const auto narrow = square(comm, false), wide = square(comm, false, 2);
    const assembly::MeshAccess a(*narrow), b(*wide);
    std::vector<Triangle> local;
    if (comm.rank() == 0) local.push_back(disjointSources()[0]);
    const auto first = buildDistributedPlanarMaterialCut(request(1), a, local, comm);
    const auto second = buildDistributedPlanarMaterialCut(request(1), b, local, comm);
    EXPECT_EQ(first.trajectorySourceDigest(), second.trajectorySourceDigest());
    expectSupport(first, comm, 1./32, {11, 12, 13});
    expectSupport(second, comm, 1./32, {11, 12, 13});
    EXPECT_THROW((void)conformingPlanarMaterialSources(comm.rank() == 0 ? first : second,
                                                      comm.rank() == 0 ? a : b, comm), std::invalid_argument);
}

TEST(PlanarMaterialSources, AcceptsConsistentCallerRoutedSubsetsAndRejectsConflictingReplicas)
{
    const auto comm = communicator();
    if (comm.size() != 2) GTEST_SKIP();
    const auto native = square(comm, false);
    const assembly::MeshAccess mesh(*native);
    const auto seeds = disjointSources();
    const auto local = std::span<const Triangle>(seeds).subspan(static_cast<std::size_t>(comm.rank()), 1);
    const auto cut = interfaces::buildPlanarMaterialCut(request(1), mesh, local);
    const auto digests = collectiveGatherWords(std::array{cut.trajectorySourceDigest()}, comm, "caller source sets");
    EXPECT_NE(digests[0], digests[1]);
    const auto sources = conformingPlanarMaterialSources(cut, mesh, comm);
    const auto next = buildDistributedPlanarMaterialCut(request(2), mesh, sources, comm);
    expectSupport(next, comm, 1./16, {11, 12, 13, 21, 22, 23});

    auto replicas = seeds;
    if (comm.rank() == 1) replicas[0].interface_edges[0] = 99;
    const auto conflicting = interfaces::buildPlanarMaterialCut(request(1), mesh, replicas);
    EXPECT_THROW((void)conformingPlanarMaterialSources(conflicting, mesh, comm), std::invalid_argument);

    const auto distributed = buildDistributedPlanarMaterialCut(request(1), mesh, local, comm);
    EXPECT_THROW((void)conformingPlanarMaterialSources(comm.rank() == 0 ? distributed : cut, mesh, comm),
                 std::invalid_argument);
}

TEST(PlanarMaterialSources, RequiresEveryCallerRoutedImageCrossingAReceivingParent)
{
    const auto comm = communicator();
    if (comm.size() != 2) GTEST_SKIP();
    auto [a, b] = disjointSources();
    a.arrival = {{{.375, .375, 0}, {.75, .5, 0}, {.5, .75, 0}}};
    b.arrival = {{{.25, .25, 0}, {.875, .625, 0}, {.625, .875, 0}}};
    const auto small = seed(1, 7, {{{.875, .875, 0}, {.9375, .875, 0}, {.875, .9375, 0}}}, {51, 52, 53});
    for (const bool reverse : {false, true}) {
        const auto native = square(comm, reverse);
        const assembly::MeshAccess mesh(*native);
        const bool left = mesh.getCellGlobalId(0) == 0;
        const auto first = interfaces::buildPlanarMaterialCut(request(1), mesh, std::array{a});
        const auto second = interfaces::buildPlanarMaterialCut(request(1), mesh, std::array{b});
        expectSupport(first, comm, 1./16, {11, 12, 13});
        expectSupport(second, comm, 1./8, {21, 22, 23});
        EXPECT_THROW((void)conformingPlanarMaterialSources(left ? first : second, mesh, comm), std::exception);

        // Both parent boxes cover the square. Only the right triangle receives the small image.
        std::vector<Triangle> visible{a};
        if (!left) visible.push_back(small);
        const auto valid = interfaces::buildPlanarMaterialCut(request(1), mesh, visible);
        const auto sources = conformingPlanarMaterialSources(valid, mesh, comm);
        const auto next = buildDistributedPlanarMaterialCut(request(2), mesh, sources, comm);
        expectSupport(next, comm, 33./512, {11, 12, 13, 51, 52, 53});
    }
}

TEST(PlanarMaterialSources, RequiresCallerRoutedMaterialOnLocallyVisibleGhosts)
{
    const auto comm = communicator();
    if (comm.size() != 2) GTEST_SKIP();
    const auto native = square(comm, false, 1, false, 9, true);
    const assembly::MeshAccess mesh(*native);
    const auto source = disjointSources()[0];
    const auto whole = std::span<const Triangle>(&source, 1);
    EXPECT_EQ(mesh.numCells(), 2);
    const auto incomplete = interfaces::buildPlanarMaterialCut(request(1), mesh, comm.rank() == 0 ? whole : whole.first(0));
    EXPECT_THROW((void)conformingPlanarMaterialSources(incomplete, mesh, comm), std::exception);
    const auto complete = interfaces::buildPlanarMaterialCut(request(1), mesh, whole);
    const auto stationary = conformingPlanarMaterialSources(complete, mesh, comm);
    expectSupport(buildDistributedPlanarMaterialCut(request(2), mesh, stationary, comm), comm, 1./32, {11, 12, 13});
}

TEST(PlanarMaterialSources, CallerRoutingUsesExactPositiveAreaAndSharedBoundaryTraces)
{
    const auto comm = communicator();
    if (comm.size() != 2) GTEST_SKIP();
    const auto native = square(comm, false);
    const assembly::MeshAccess mesh(*native);
    const auto local = [&](const Triangle& t) {
        return interfaces::buildPlanarMaterialCut(request(1), mesh, comm.rank() == 0
            ? std::span<const Triangle>(&t, 1) : std::span<const Triangle>{});
    };
    const auto point = seed(0, 0, {{{.25, .25, 0}, {.5, .25, 0}, {.5, .5, 0}}}, {11, 12, 13});
    const auto facet = seed(0, 0, {{{.25, .25, 0}, {.75, .25, 0}, {.25, .75, 0}}}, {21, 22, 23});
    auto stationary = conformingPlanarMaterialSources(local(point), mesh, comm);
    expectSupport(buildDistributedPlanarMaterialCut(request(2), mesh, stationary, comm), comm, 1./32, {11, 12, 13});
    EXPECT_THROW((void)conformingPlanarMaterialSources(local(facet), mesh, comm), std::exception);

    // The exact image crosses the diagonal by 2^-80 while its public vertex still rounds to the diagonal.
    Coordinates delta{};
    delta[2][0] = std::ldexp(1., -80);
    const auto crossed = point.withVertexDisplacements(delta);
    EXPECT_EQ(crossed.arrival, point.arrival);
    EXPECT_THROW((void)conformingPlanarMaterialSources(local(crossed), mesh, comm), std::exception);

    // Move the entire collinear edge just inside its own parent. It leaves no trace on its neighbor.
    delta.fill({-std::ldexp(1., -80), 0, 0});
    const auto inset = facet.withVertexDisplacements(delta);
    EXPECT_EQ(inset.arrival, facet.arrival);
    stationary = conformingPlanarMaterialSources(local(inset), mesh, comm);
    expectSupport(buildDistributedPlanarMaterialCut(request(2), mesh, stationary, comm), comm, 1./8, {21, 22, 23});
}

TEST(PlanarMaterialSources, ValidatesDryReceivingChartsAndTheirOriginallyDeclaredVertexIds)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    const auto old_native = square(comm, false, 1, true), moved_native = square(comm, false, 1, true, 5);
    const assembly::MeshAccess fixed(*old_native), moved(*moved_native);
    EXPECT_EQ(fixed.geometryRevision(), moved.geometryRevision());
    EXPECT_EQ(fixed.topologyRevision(), moved.topologyRevision());
    EXPECT_EQ(fixed.ownershipRevision(), moved.ownershipRevision());

    const auto wet = disjointSources()[0];
    auto outside = wet;
    outside.source_simplex = 1;
    outside.interface_edges = {71, 72, 73};
    for (auto& p : outside.arrival) p[0] += 5;
    std::vector<Triangle> local;
    if (comm.rank() == 0) local = {wet, outside};
    const auto original = buildDistributedPlanarMaterialCut(request(1), fixed, local, comm);
    const auto fresh = buildDistributedPlanarMaterialCut(request(1), moved, local, comm);
    const auto routed = interfaces::buildPlanarMaterialCut(request(1), fixed, local);
    expectSupport(original, comm, 1./32, {11, 12, 13});
    expectSupport(fresh, comm, 1./16, {11, 12, 13, 71, 72, 73});
    EXPECT_EQ(original.trajectorySourceDigest(), fresh.trajectorySourceDigest());
    for (const auto* cut : {&original, &routed})
        EXPECT_THROW((void)conformingPlanarMaterialSources(*cut, moved, comm), std::exception);

    if (comm.rank() == 0) {
        auto ids = old_native->vertex_gids();
        ids.back() = 99;
        old_native->set_vertex_gids(ids);
    }
    for (const auto* cut : {&original, &routed}) {
        const auto next = conformingPlanarMaterialSources(*cut, fixed, comm);
        expectSupport(buildDistributedPlanarMaterialCut(request(2), fixed, next, comm), comm, 1./32, {11, 12, 13});
    }
    if (comm.rank() == 0) {
        auto ids = old_native->vertex_gids();
        ids[ids.size() - 3] = 137; // overwrites a known dry corner
        old_native->set_vertex_gids(ids);
    }
    for (const auto* cut : {&original, &routed})
        EXPECT_THROW((void)conformingPlanarMaterialSources(*cut, fixed, comm), std::exception);
}

TEST(PlanarMaterialSources, RejectsLocallyAlteredRegisteredGeometryOnEveryRank)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    const auto native = square(comm, false);
    const assembly::MeshAccess mesh(*native);
    const auto seeds = disjointSources();
    const auto cut = interfaces::buildPlanarMaterialCut(request(1), mesh, seeds);
    auto fragments = cut, overlaps = cut, labels = cut;
    if (comm.rank() == 0) {
        fragments.domain.addFragment(cut.domain.fragments().front());
        overlaps.overlaps.clear();
        labels.interface_edges.front() = 99;
    }
    for (const auto* changed : {&fragments, &overlaps, &labels})
        EXPECT_THROW((void)conformingPlanarMaterialSources(*changed, mesh, comm), std::exception);
}

TEST(PlanarMaterialSources, PreservesAHoleWhileItsCornerLeavesAnInteriorSubdivisionEdge)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    const auto native = square(comm, false);
    const assembly::MeshAccess mesh(*native);
    std::vector<Triangle> seeds;
    const auto quad = [&](Point a, Point b, Point c, Point d, std::array<std::uint64_t, 4> edges) {
        seeds.push_back(seed(0, static_cast<LocalIndex>(seeds.size()), {a, b, c}, {edges[0], edges[1], 0}));
        seeds.push_back(seed(0, static_cast<LocalIndex>(seeds.size()), {a, c, d}, {0, edges[2], edges[3]}));
    };
    const Point corner{.25, .25, 0};
    if (comm.rank() == 0) {
        quad({.125,.125,0}, {.25,.125,0}, {.25,.375,0}, {.125,.375,0}, {1,0,3,4});
        quad({.25,.125,0}, {.375,.125,0}, {.375,.1875,0}, corner, {1,0,5,0});
        quad(corner, {.375,.3125,0}, {.375,.375,0}, {.25,.375,0}, {7,0,3,0});
        quad({.375,.125,0}, {.5,.125,0}, {.5,.375,0}, {.375,.375,0}, {1,2,3,6});
    }
    const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, seeds, comm);
    auto sources = conformingPlanarMaterialSources(cut, mesh, comm);
    for (auto& t : sources) {
        Coordinates motion{};
        for (std::size_t i = 0; i < 3; ++i)
            if (t.departure[i] == corner) motion[i] = {1./32, 0, 0};
        t = t.withVertexDisplacements(motion);
    }
    const auto moved = buildDistributedPlanarMaterialCut(request(2), mesh, sources, comm);
    expectSupport(moved, comm, 45./512, {1, 2, 3, 4, 5, 6, 7});
}

TEST(PlanarMaterialSources, PointTouchingRegionsKeepIndependentVertexMotion)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    const Point tip{.5, .5, 0};
    const auto native = square(comm, true);
    const assembly::MeshAccess mesh(*native);
    std::vector<Triangle> seeds;
    mesh.forEachOwnedCell([&](GlobalIndex cell) {
        if (mesh.getCellGlobalId(cell) == 0)
            seeds.push_back(seed(0, 0, {{{.25, .375, 0}, tip, {.25, .625, 0}}}, {31, 32, 33}));
        else
            seeds.push_back(seed(1, 0, {{tip, {.75, .375, 0}, {.75, .625, 0}}}, {41, 42, 43}));
    });
    const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, seeds, comm);
    auto sources = conformingPlanarMaterialSources(cut, mesh, comm);
    std::set<std::uint64_t> tip_regions;
    for (auto& t : sources) {
        if (std::find(t.departure.begin(), t.departure.end(), tip) != t.departure.end())
            tip_regions.insert(t.source_region);
        Coordinates motion;
        motion.fill({t.source_parent_global_id == 0 ? -1./32 : 1./32, 0, 0});
        t = t.withVertexDisplacements(motion);
    }
    const auto region_words = collectiveGatherWords(std::vector<std::uint64_t>(tip_regions.begin(), tip_regions.end()),
                                                     comm, "test point contact");
    EXPECT_EQ((std::set<std::uint64_t>(region_words.begin(), region_words.end())).size(), 2u);
    const auto moved = buildDistributedPlanarMaterialCut(request(2), mesh, sources, comm);
    expectSupport(moved, comm, 1./16, {31, 32, 33, 41, 42, 43});
}

// The number of fragments and their summed measure on each parent, over all ranks.
std::map<GlobalIndex, std::pair<std::size_t, Real>> tracesByParent(const interfaces::PlanarMaterialCut& cut,
                                                                   const CollectiveCommunicator& comm)
{
    std::map<GlobalIndex, std::pair<std::size_t, Real>> result;
    for (const GlobalIndex parent : {0, 1}) {
        std::size_t count = 0;
        Real measure = 0;
        for (const auto& f : cut.domain.fragments()) {
            if (f.parent_cell_global_id != parent || f.owner_rank != comm.rank()) continue;
            EXPECT_TRUE(f.measure > 0 && f.active()) << f.topology_id;
            ++count;
            measure += f.measure;
        }
        result[parent] = {collectiveSumSize(count, comm), collectiveSumDouble(measure, comm)};
    }
    return result;
}

// This rank's fragments of one parent, with their reference end points.
std::string describeTraces(const interfaces::PlanarMaterialCut& cut, GlobalIndex parent)
{
    std::ostringstream os;
    os << std::setprecision(17);
    for (const auto& f : cut.domain.fragments()) {
        if (f.parent_cell_global_id != parent) continue;
        os << "\n  " << f.topology_id << ":";
        for (const auto& x : f.vertices) os << " (" << x.parent_coordinate[0] << ", " << x.parent_coordinate[1] << ")";
    }
    return os.str();
}

// A rectangle of material across the common face x + y = 1 of the two parents, with the vertex v of its top side
// on that face, seeded by the owner of each parent.
const Point face_vertex{.75, .25, 0};
std::vector<Triangle> faceVertexRectangle(const assembly::MeshAccess& mesh, const Point& v = face_vertex)
{
    const Point bl{.25, .125, 0}, p{.875, .125, 0}, br{.9375, .125, 0}, tr{.9375, .25, 0}, tl{.25, .25, 0};
    std::vector<Triangle> seeds;
    mesh.forEachOwnedCell([&](GlobalIndex cell) {
        if (mesh.getCellGlobalId(cell) == 0) {
            seeds.push_back(seed(0, 0, {bl, v, tl}, {0, 31, 32}));
            seeds.push_back(seed(0, 1, {bl, p, v}, {33, 0, 0}));
        } else {
            seeds.push_back(seed(1, 0, {p, br, v}, {34, 0, 0}));
            seeds.push_back(seed(1, 1, {br, tr, v}, {35, 36, 0}));
        }
    });
    return seeds;
}

// One step of the production path: the conforming sources of the accepted cut, a displacement dx along x of the
// face vertex, and the distributed build.
interfaces::PlanarMaterialCut moveFaceVertex(const interfaces::PlanarMaterialCut& from, const assembly::MeshAccess& mesh,
                                             const CollectiveCommunicator& comm, Real dx, unsigned revision)
{
    auto sources = conformingPlanarMaterialSources(from, mesh, comm);
    std::size_t moved_vertices = 0;
    for (auto& t : sources) {
        Coordinates motion{};
        for (std::size_t i = 0; i < 3; ++i)
            if (t.departure[i] == face_vertex) {
                motion[i] = {dx, 0, 0};
                ++moved_vertices;
            }
        t = t.withVertexDisplacements(motion);
    }
    EXPECT_GT(collectiveSumSize(moved_vertices, comm), 0u);
    return buildDistributedPlanarMaterialCut(request(revision), mesh, sources, comm);
}

TEST(PlanarMaterialSources, ATraceShorterThanTheRoundingOfItsEndPointsIsAnEdgeTouchWithoutAFragment)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    // A step that moves the face vertex v by 2^-60 into parent 0 leaves there the piece of the top side from the
    // face to v: a trace of exact length 2^-60 whose end points round to one point.
    const std::set<std::uint64_t> boundary{31, 32, 33, 34, 35, 36};
    const Real area = 11. / 128;
    for (const bool reverse : {false, true}) {
        for (const Real shift : {-std::ldexp(1., -60), std::ldexp(1., -60)}) {
            SCOPED_TRACE(::testing::Message() << "reverse " << reverse << " shift " << shift);
            const auto native = square(comm, reverse);
            const assembly::MeshAccess mesh(*native);
            const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, faceVertexRectangle(mesh), comm);
            expectSupport(cut, comm, area, boundary);
            const auto seeded = tracesByParent(cut, comm);
            auto step = [&](const interfaces::PlanarMaterialCut& from, Real dx, unsigned revision) {
                return moveFaceVertex(from, mesh, comm, dx, revision);
            };
            // The same step without the move is the reference: its partition already splits some sides.
            const auto still = step(cut, 0, 2);
            const auto moved = step(cut, shift, 2);
            expectSupport(moved, comm, area, boundary);
            const auto reference = tracesByParent(still, comm);
            const auto traces = tracesByParent(moved, comm);
            // Into parent 0 the face-to-v piece has no fragment; into parent 1 it is one, of represented length.
            EXPECT_EQ(traces.at(0).first, reference.at(0).first)
                << describeTraces(still, 0) << "\nmoved:" << describeTraces(moved, 0);
            EXPECT_EQ(traces.at(1).first, reference.at(1).first + (shift > 0 ? 1u : 0u))
                << describeTraces(still, 1) << "\nmoved:" << describeTraces(moved, 1);
            for (const GlobalIndex parent : {0, 1})
                EXPECT_NEAR(traces.at(parent).second, seeded.at(parent).second, 1e-15);
            // The next step starts from that support and returns v to the face.
            const auto back = step(moved, -shift, 3);
            expectSupport(back, comm, area, boundary);
        }
    }
}

TEST(PlanarMaterialSources, ASubcellNarrowerThanTheRoundingOfItsPointsIsCertifiedByTheSignOfItsSide)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    // Moving the face vertex v by 2^-60 into parent 0 makes parent 1's material poke across the face into parent 0:
    // a strip between the face and the edge from p to v that is narrower than the rounding of its own vertices.
    // Its rounded vertices are collinear, and its quadrature points, computed in doubles, round across the face,
    // where the evaluator reads the distance to the nearest trace. The snapshot refused them before the subcells
    // declared their side; it now certifies the phase of every clipped rule and counts the disagreements.
    const auto scaled_tolerance = Real(128) * interfaces::LevelSetGeometrySnapshotPolicy{}.tolerance;
    for (const bool reverse : {false, true}) {
        for (const Real shift : {-std::ldexp(1., -60), std::ldexp(1., -60)}) {
            SCOPED_TRACE(::testing::Message() << "reverse " << reverse << " shift " << shift);
            const auto native = square(comm, reverse);
            const assembly::MeshAccess mesh(*native);
            const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, faceVertexRectangle(mesh), comm);
            const auto moved = moveFaceVertex(cut, mesh, comm, shift, 2);
            bool collinear = false;
            for (const auto& r : moved.domain.volumeRegions()) {
                if (r.parent_cell_global_id != 0 || r.side != geometry::CutIntegrationSide::Negative) continue;
                for (const auto& s : r.reference_subcells) {
                    const auto& a = s.vertices[0];
                    const auto& b = s.vertices[1];
                    const auto& c = s.vertices[2];
                    collinear |= (b[0] - a[0]) * (c[1] - a[1]) == (c[0] - a[0]) * (b[1] - a[1]);
                }
            }
            const auto snapshot = interfaces::buildLevelSetGeometrySnapshot(
                moved.domain, {}, {}, mesh, {}, moved.evaluator, request(2).generated_domain_id,
                ownershipCollective(comm));
            for (const auto& r : snapshot->rules()) {
                if (r.reference_rule.kind == geometry::CutQuadratureKind::Volume &&
                    !r.reference_rule.full_cell_equivalent) {
                    EXPECT_TRUE(r.moment_certificate.phase_sign_certified) << r.topology_id;
                }
            }
            const auto& ledger = snapshot->ledger();
            EXPECT_EQ(collectiveSumSize(ledger.invalid_phase_point_count, comm), 0u);
            EXPECT_GT(collectiveSumSize(ledger.represented_phase_point_count, comm), 0u);
            if (shift < 0) {
                EXPECT_TRUE(collectiveAnyTrue(collinear, comm));
                EXPECT_GT(collectiveSumSize(ledger.represented_phase_disagreement_count, comm), 0u);
                EXPECT_GT(collectiveMaxDouble(ledger.maximum_represented_phase_disagreement, comm), scaled_tolerance);
            }
        }
    }
}

// ---- The representable form of each interval's sources.

using Rational = boost::multiprecision::cpp_rational;
using ExactPoint = interfaces::detail::ExactPlanarPoint;

// The exact physical vertices a source departs from.
std::array<ExactPoint, 3> exactDeparture(const Triangle& t)
{
    return interfaces::detail::materialTriangleAtStepOrigin(t, 0);
}

ExactPoint exactPoint(const Point& p)
{
    return {Rational(p[0]), Rational(p[1])};
}

Rational orient(const ExactPoint& a, const ExactPoint& b, const ExactPoint& c)
{
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

// A source with physical vertices p in parent 0 or 1 of square() or in any parent of row(), whose reference
// coordinates the parent's affine chart gives exactly in doubles at the points these fixtures use.
Triangle seedIn(GlobalIndex parent, LocalIndex simplex, const Coordinates& p, Tags edges, bool row_mesh = false)
{
    Triangle t;
    t.source_parent_global_id = parent;
    t.source_region = 20u + static_cast<std::uint64_t>(parent);
    t.source_simplex = simplex;
    t.source_coordinates = t.departure = t.arrival = p;
    for (auto& xi : t.source_coordinates) {
        if (parent == 1) xi = {(xi[0] - 1) + xi[1], 1 - xi[0], 0};
        else if (parent == 2 && row_mesh) xi = {xi[0] - 1, xi[1], 0};
    }
    t.interface_edges = edges;
    return t;
}

// Every source checked: no zero area and no zero-length edge in its exact chart.
void expectNoDegenerateSource(const std::vector<Triangle>& sources)
{
    for (const auto& t : sources) {
        const auto x = exactDeparture(t);
        EXPECT_NE(orient(x[0], x[1], x[2]), 0) << t.source_parent_global_id << "/" << t.source_simplex;
        for (std::size_t i = 0; i < 3; ++i) EXPECT_NE(x[i], x[(i + 1) % 3]);
    }
}

// Over all ranks: the source edges of one parent that lie on the face x + y = 1 of square(), as exact
// intervals of y, and the knots that end them. Each parent's sources meet the face in doubles here.
struct FaceTouch {
    std::set<std::pair<Real, Real>> intervals; // merged
    std::set<Real> knots;
    bool operator==(const FaceTouch&) const = default;
};
FaceTouch faceTouch(const std::vector<Triangle>& sources, GlobalIndex parent, const CollectiveCommunicator& comm)
{
    std::vector<std::uint64_t> words;
    for (const auto& t : sources) {
        if (t.source_parent_global_id != parent) continue;
        const auto x = exactDeparture(t);
        for (std::size_t i = 0; i < 3; ++i) {
            const auto& a = x[i];
            const auto& b = x[(i + 1) % 3];
            if (a[0] + a[1] != 1 || b[0] + b[1] != 1) continue;
            EXPECT_EQ(Rational(Real(a[1])), a[1]) << "a face knot that is not a double";
            EXPECT_EQ(Rational(Real(b[1])), b[1]) << "a face knot that is not a double";
            const auto lo = std::min(Real(a[1]), Real(b[1])), hi = std::max(Real(a[1]), Real(b[1]));
            words.push_back(std::bit_cast<std::uint64_t>(lo));
            words.push_back(std::bit_cast<std::uint64_t>(hi));
        }
    }
    const auto all = collectiveGatherWords(words, comm, "test face intervals");
    std::vector<std::pair<Real, Real>> pieces;
    FaceTouch result;
    for (std::size_t i = 0; i + 1 < all.size(); i += 2) {
        pieces.emplace_back(std::bit_cast<Real>(all[i]), std::bit_cast<Real>(all[i + 1]));
        result.knots.insert(pieces.back().first);
        result.knots.insert(pieces.back().second);
    }
    std::sort(pieces.begin(), pieces.end());
    std::vector<std::pair<Real, Real>> merged;
    for (const auto& p : pieces) {
        if (!merged.empty() && merged.back().second >= p.first) merged.back().second = std::max(merged.back().second, p.second);
        else merged.push_back(p);
    }
    result.intervals.insert(merged.begin(), merged.end());
    return result;
}

// The sources over all ranks, each as a digest of its parent, region and exact physical triangle up to rotation.
std::multiset<std::uint64_t> sourceSet(const std::vector<Triangle>& sources, const CollectiveCommunicator& comm)
{
    std::vector<std::uint64_t> words;
    for (const auto& t : sources) {
        const auto x = exactDeparture(t);
        std::array<std::string, 3> v;
        for (std::size_t i = 0; i < 3; ++i) v[i] = x[i][0].str() + "," + x[i][1].str();
        const auto first = static_cast<std::size_t>(std::min_element(v.begin(), v.end()) - v.begin());
        std::string text = std::to_string(t.source_parent_global_id) + ":" + std::to_string(t.source_region);
        for (std::size_t i = 0; i < 3; ++i) text += ";" + v[(first + i) % 3];
        words.push_back(std::hash<std::string>{}(text));
    }
    const auto all = collectiveGatherWords(words, comm, "test source set");
    return {all.begin(), all.end()};
}

bool hasExactVertex(const std::vector<Triangle>& sources, GlobalIndex parent, const ExactPoint& p)
{
    for (const auto& t : sources) {
        if (t.source_parent_global_id != parent) continue;
        const auto x = exactDeparture(t);
        if (std::find(x.begin(), x.end(), p) != x.end()) return true;
    }
    return false;
}

bool hasExactVertexAnywhere(const std::vector<Triangle>& sources, GlobalIndex parent, const ExactPoint& p,
                            const CollectiveCommunicator& comm)
{
    return collectiveAnyTrue(hasExactVertex(sources, parent, p), comm);
}

// The face-vertex rectangle with its face vertex moved by dx along x, built from the seeds directly.
interfaces::PlanarMaterialCut movedFaceVertexRectangle(const assembly::MeshAccess& mesh,
    const CollectiveCommunicator& comm, const Point& v, Real dx)
{
    auto seeds = faceVertexRectangle(mesh, v);
    for (auto& t : seeds) {
        Coordinates motion{};
        for (std::size_t i = 0; i < 3; ++i)
            if (t.departure[i] == v) motion[i] = {dx, 0, 0};
        t = t.withVertexDisplacements(motion);
    }
    return buildDistributedPlanarMaterialCut(request(2), mesh, seeds, comm);
}

TEST(PlanarMaterialSources, AVertexWithinTheToleranceOfAFaceMergesIntoItsFaceNeighbourOnBothSides)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    // After the step of FV2's fixture, the face vertex v lies 2^-60 inside one parent, its trace to the face
    // crossing a of the top side has exact length 2^-60, and a strip of the other parent's material lies between
    // the face and the edge from p to v. The next interval's sources merge v into the represented point of a:
    // the trace and the strip collapse, and both parents touch the face on [p, a] with the same knots. In the
    // straddle variant v sits at a face parameter where rounding v's own foot and a separately would give two
    // grid points; they still coincide.
    const std::set<std::uint64_t> boundary{31, 32, 33, 34, 35, 36};
    const Point straddle{.75 - std::ldexp(1., -53), .25 + std::ldexp(1., -53), 0};
    for (const Point& v : {face_vertex, straddle}) {
        for (const bool reverse : {false, true}) {
            for (const Real shift : {-std::ldexp(1., -60), std::ldexp(1., -60)}) {
                SCOPED_TRACE(::testing::Message() << "v.y " << v[1] << " reverse " << reverse << " shift " << shift);
                const auto native = square(comm, reverse);
                const assembly::MeshAccess mesh(*native);
                const auto moved = movedFaceVertexRectangle(mesh, comm, v, shift);
                const auto sources = conformingPlanarMaterialSources(moved, mesh, comm);
                expectNoDegenerateSource(sources);
                // The moved vertex is gone; both parents have the represented crossing (.75, .25).
                const ExactPoint shifted{Rational(v[0]) + Rational(shift), Rational(v[1])};
                for (const GlobalIndex parent : {0, 1}) {
                    EXPECT_FALSE(hasExactVertexAnywhere(sources, parent, shifted, comm)) << parent;
                    EXPECT_TRUE(hasExactVertexAnywhere(sources, parent, exactPoint(face_vertex), comm)) << parent;
                }
                const auto touch = faceTouch(sources, 0, comm);
                EXPECT_EQ(touch, faceTouch(sources, 1, comm));
                EXPECT_EQ(touch.intervals, (std::set<std::pair<Real, Real>>{{.125, .25}}));
                // The next build has the traces of the unmoved rectangle, every one with its fragment.
                const auto reference = buildDistributedPlanarMaterialCut(request(3), mesh, faceVertexRectangle(mesh, v), comm);
                const auto next = buildDistributedPlanarMaterialCut(request(3), mesh, sources, comm);
                expectSupport(next, comm, 11. / 128, boundary);
                const auto traces = tracesByParent(next, comm), expected = tracesByParent(reference, comm);
                for (const GlobalIndex parent : {0, 1})
                    EXPECT_NEAR(traces.at(parent).second, expected.at(parent).second, 1e-15) << parent;
            }
        }
    }
}

TEST(PlanarMaterialSources, AChainOfNearFacetTraceVerticesMergesIntoTheTracesFacetEnd)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    // The trace leaves the bottom facet at S and runs through R1 and R2, 2^-55 and 3 2^-56 above it, before rising
    // to T. The slab triangulation puts facet points D1 and D2 under R1 and R2, which round to another grid point
    // than S. Each R merges into the represented point of its trace neighbour on the facet, R1 into S, R2 into R1,
    // so the trace collapses into S instead of being laid along the facet, and parent 0 keeps no exact R.
    const Real q = std::ldexp(1., -54);
    const Point o{0, 0, 0}, s{.25 + 3 * q, 0, 0}, r1{.25 + 2 * q, std::ldexp(1., -55), 0},
        r2{.25 + q, std::ldexp(3., -56), 0}, t{0, .25, 0};
    for (const bool reverse : {false, true}) {
        SCOPED_TRACE(reverse);
        const auto native = square(comm, reverse);
        const assembly::MeshAccess mesh(*native);
        std::vector<Triangle> seeds;
        mesh.forEachOwnedCell([&](GlobalIndex cell) {
            if (mesh.getCellGlobalId(cell) != 0) return;
            seeds.push_back(seedIn(0, 0, {o, s, r1}, {0, 81, 0}));
            seeds.push_back(seedIn(0, 1, {o, r1, r2}, {0, 82, 0}));
            seeds.push_back(seedIn(0, 2, {o, r2, t}, {0, 83, 0}));
        });
        const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, seeds, comm);
        const auto sources = conformingPlanarMaterialSources(cut, mesh, comm);
        expectNoDegenerateSource(sources);
        for (const auto& p : {r1, r2}) EXPECT_FALSE(hasExactVertexAnywhere(sources, 0, exactPoint(p), comm));
        EXPECT_TRUE(hasExactVertexAnywhere(sources, 0, {Rational(.25) + Rational(std::ldexp(1., -52)), Rational(0)}, comm));
        const auto next = buildDistributedPlanarMaterialCut(request(2), mesh, sources, comm);
        expectSupport(next, comm, .03125, {83});
    }
}

TEST(PlanarMaterialSources, KeepsTheInteriorExactWhereCaptureWouldAddAFaceContact)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    // Parent 0's trace from v, 2^-50 below the face, to u on the face is nearly parallel to the face, and u is
    // far from v. Capturing v would lay the trace along the face, a contact the exact material does not have,
    // so parent 0 keeps its interior exact (level 1). Its other region, across the face from parent 1's material,
    // still touches the face on the same interval as parent 1.
    const Point bl{.25, .125, 0}, u{.625, .375, 0}, v{.75 - std::ldexp(1., -50), .25, 0};
    const Point b2{.8125, .125, 0}, p2{.875, .125, 0}, q2{.8125, .1875, 0}, r2{.9375, .125, 0};
    for (const bool reverse : {false, true}) {
        SCOPED_TRACE(reverse);
        const auto native = square(comm, reverse);
        const assembly::MeshAccess mesh(*native);
        std::vector<Triangle> seeds;
        mesh.forEachOwnedCell([&](GlobalIndex cell) {
            if (mesh.getCellGlobalId(cell) == 0) {
                seeds.push_back(seedIn(0, 0, {bl, v, u}, {51, 52, 53}));
                seeds.push_back(seedIn(0, 1, {b2, p2, q2}, {54, 0, 55}));
            } else {
                seeds.push_back(seedIn(1, 0, {q2, p2, r2}, {0, 56, 57}));
            }
        });
        const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, seeds, comm);
        const auto sources = conformingPlanarMaterialSources(cut, mesh, comm);
        expectNoDegenerateSource(sources);
        EXPECT_TRUE(hasExactVertexAnywhere(sources, 0, exactPoint(v), comm));
        const auto touch = faceTouch(sources, 0, comm);
        EXPECT_EQ(touch, faceTouch(sources, 1, comm));
        EXPECT_EQ(touch.intervals, (std::set<std::pair<Real, Real>>{{.125, .1875}}));
        const auto next = buildDistributedPlanarMaterialCut(request(2), mesh, sources, comm);
        expectSupport(next, comm, 11. / 256, {51, 52, 53, 54, 55, 56, 57});
    }
}

TEST(PlanarMaterialSources, AStripWithNoRepresentableFormKeepsItsFacetsExactOnBothSidesOnEveryLayout)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    // Parent 1's material, moved 2^-60 toward parent 0, leaves there a strip along the whole face whose four
    // vertices all lie on parent 0's facets, each within one grid step of a corner. Every representable form of
    // the strip vanishes, so parent 0 keeps it exactly and its facets are kept exact on both sides: parent 1's
    // point (1 - 2^-60, 2^-60) on the face stays exact. The sources on two ranks equal those on one.
    const Real delta = std::ldexp(1., -60);
    const ExactPoint on_face{Rational(1) - Rational(delta), Rational(delta)};
    const auto run = [&](const CollectiveCommunicator& c, bool reverse) {
        const auto native = square(c, reverse);
        const assembly::MeshAccess mesh(*native);
        std::vector<Triangle> seeds;
        mesh.forEachOwnedCell([&](GlobalIndex cell) {
            if (mesh.getCellGlobalId(cell) == 1)
                seeds.push_back(seedIn(1, 0, {{{1, 0, 0}, {1, 1, 0}, {0, 1, 0}}}, {61, 62, 63}));
        });
        for (auto& t : seeds) {
            Coordinates motion;
            motion.fill({-delta, 0, 0});
            t = t.withVertexDisplacements(motion);
        }
        const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, seeds, c);
        auto sources = conformingPlanarMaterialSources(cut, mesh, c);
        expectNoDegenerateSource(sources);
        EXPECT_TRUE(hasExactVertexAnywhere(sources, 0, on_face, c));
        EXPECT_TRUE(hasExactVertexAnywhere(sources, 1, on_face, c));
        EXPECT_TRUE(hasExactVertexAnywhere(sources, 0, {Rational(1) - Rational(delta), Rational(0)}, c));
        const auto next = buildDistributedPlanarMaterialCut(request(2), mesh, sources, c);
        (void)next;
        return sourceSet(sources, c);
    };
    for (const bool reverse : {false, true}) {
        SCOPED_TRACE(reverse);
        const auto reference = run(CollectiveCommunicator{}, false);
        EXPECT_EQ(run(comm, reverse), reference);
    }
}

// Three parents in a row, P | g | R | h | Q: P = (0,0),(1,0),(0,1), R = (1,0),(1,1),(0,1), Q = (1,0),(2,0),(1,1);
// g is the face x + y = 1 of P and R, h the face x = 1 of R and Q. owners gives each parent's rank (zero halo);
// reverse numbers the local vertices and cells backwards.
std::shared_ptr<svmp::Mesh> row(const CollectiveCommunicator& comm, std::array<int, 3> owners, bool reverse)
{
    const std::array<Point, 5> corners{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {2, 0, 0}}};
    const std::array<std::array<unsigned, 3>, 3> cells{{{0, 1, 2}, {1, 3, 2}, {1, 4, 3}}};
    const std::array<svmp::gid_t, 5> vertex_ids{11, 23, 37, 41, 53};
    std::vector<unsigned> local_cells, vertices;
    for (unsigned c = 0; c < 3; ++c)
        if (!comm.isParallel() || owners[c] == comm.rank()) local_cells.push_back(c);
    if (reverse) std::reverse(local_cells.begin(), local_cells.end());
    for (const auto c : local_cells)
        for (const auto v : cells[c])
            if (std::find(vertices.begin(), vertices.end(), v) == vertices.end()) vertices.push_back(v);
    if (reverse) std::reverse(vertices.begin(), vertices.end());
    std::vector<double> coords;
    std::vector<svmp::gid_t> ids, parents;
    for (const auto v : vertices) {
        coords.insert(coords.end(), {corners[v][0], corners[v][1]});
        ids.push_back(vertex_ids[v]);
    }
    std::vector<svmp::index_t> nodes;
    std::vector<svmp::offset_t> offsets{0};
    for (const auto c : local_cells) {
        for (const auto v : cells[c])
            nodes.push_back(static_cast<svmp::index_t>(std::find(vertices.begin(), vertices.end(), v) - vertices.begin()));
        offsets.push_back(static_cast<svmp::offset_t>(nodes.size()));
        parents.push_back(c);
    }
    auto base = std::make_shared<svmp::MeshBase>();
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    base->build_from_arrays(2, coords, offsets, nodes, std::vector(parents.size(), tri));
    base->finalize();
    auto meshcomm = svmp::MeshComm::self();
#if FE_HAS_MPI
    if (comm.isParallel()) meshcomm = svmp::MeshComm(comm.native());
#endif
    auto mesh = std::make_shared<svmp::Mesh>(std::move(base), meshcomm);
    mesh->set_vertex_gids(ids);
    mesh->set_cell_gids(parents);
    for (std::size_t i = 0; i < parents.size(); ++i)
        mesh->set_ownership(static_cast<svmp::index_t>(i), svmp::EntityKind::Volume, svmp::Ownership::Owned,
                            comm.isParallel() ? owners[static_cast<std::size_t>(parents[i])] : 0);
    return mesh;
}

TEST(PlanarMaterialSources, AVertexAboveAFaceContactIsCapturedAtItsFootAndBothSidesSplitThere)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    // R's material touches h on [p, q] and has a notch whose tip v lies 2^-50 from h, far from p and q, so the
    // material between v and h is a sliver over the contact. v goes to its foot on h, the sliver collapses, and
    // both R and Q keep the contact [p, q] and are split at the represented foot.
    const Real e = std::ldexp(1., -50);
    const Point p{1, .25, 0}, q{1, .75, 0}, tl{.375, .75, 0}, n1{.625, .5625, 0}, v{1 - e, .5, 0}, n2{.625, .4375, 0},
        bl{.8125, .25, 0}, tip{1.25, .5, 0};
    for (const bool reverse : {false, true}) {
        SCOPED_TRACE(reverse);
        const auto native = row(comm, {0, 0, 1}, reverse);
        const assembly::MeshAccess mesh(*native);
        std::vector<Triangle> seeds;
        mesh.forEachOwnedCell([&](GlobalIndex cell) {
            if (mesh.getCellGlobalId(cell) == 1) {
                seeds.push_back(seedIn(1, 0, {p, q, v}, {0, 0, 0}, true));
                seeds.push_back(seedIn(1, 1, {q, tl, n1}, {91, 92, 0}, true));
                seeds.push_back(seedIn(1, 2, {q, n1, v}, {0, 93, 0}, true));
                seeds.push_back(seedIn(1, 3, {p, v, n2}, {0, 94, 0}, true));
                seeds.push_back(seedIn(1, 4, {p, n2, bl}, {0, 95, 96}, true));
            } else if (mesh.getCellGlobalId(cell) == 2) {
                seeds.push_back(seedIn(2, 0, {q, p, tip}, {0, 97, 98}, true));
            }
        });
        const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, seeds, comm);
        const auto sources = conformingPlanarMaterialSources(cut, mesh, comm);
        expectNoDegenerateSource(sources);
        EXPECT_FALSE(hasExactVertexAnywhere(sources, 1, exactPoint(v), comm));
        // The vertices of R and of Q on h, over all ranks.
        const auto on_h = [&](GlobalIndex parent) {
            std::vector<std::uint64_t> words;
            for (const auto& t : sources)
                if (t.source_parent_global_id == parent)
                    for (const auto& x : exactDeparture(t))
                        if (x[0] == 1) {
                            EXPECT_EQ(Rational(Real(x[1])), x[1]);
                            words.push_back(std::bit_cast<std::uint64_t>(Real(x[1])));
                        }
            const auto all = collectiveGatherWords(words, comm, "test knots on h");
            std::set<Real> knots;
            for (const auto w : all) knots.insert(std::bit_cast<Real>(w));
            return knots;
        };
        const auto knots = on_h(1);
        EXPECT_EQ(knots, on_h(2));
        ASSERT_EQ(knots.size(), 3u);
        EXPECT_EQ(*knots.begin(), .25);
        EXPECT_EQ(*knots.rbegin(), .75);
        EXPECT_NEAR(*std::next(knots.begin()), .5, 4 * e);
        const auto next = buildDistributedPlanarMaterialCut(request(2), mesh, sources, comm);
        expectSupport(next, comm, .232421875, {91, 92, 93, 94, 95, 96, 97, 98});
    }
}

TEST(PlanarMaterialSources, FacetsKeptExactInSynchronizedRoundsDoNotDependOnTheLayout)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    // P's triangle stands on the contact [u, w] with R across g, an interval shorter than one grid step at
    // parameters off the grid. R's triangle has its third vertex x1 on h, at a parameter off the grid, where Q's
    // triangle touches it. Every vertex of P and R lies on a facet. Against no kept facets u and w merge, so P and
    // R vanish: P asks for g, R for g and h. Against g alone R would pass and never ask for h, so a rule that
    // applied P's request at once would leave h to the order of evaluation. In synchronized rounds h is kept exact
    // on every layout: R and Q keep x1 exactly.
    const Real e = std::ldexp(1., -53);
    const Point u{.5 + e, .5 - e, 0}, w{.5 - e, .5 + e, 0}, apex{.25, .25, 0};
    const Point x1{1, .5 - std::ldexp(1., -54), 0}, q1{1.25, .375, 0}, q2{1.25, .625, 0};
    const auto run = [&](const CollectiveCommunicator& c, std::array<int, 3> owners, bool reverse) {
        const auto native = row(c, owners, reverse);
        const assembly::MeshAccess mesh(*native);
        std::vector<Triangle> seeds;
        mesh.forEachOwnedCell([&](GlobalIndex cell) {
            switch (mesh.getCellGlobalId(cell)) {
            case 0: seeds.push_back(seedIn(0, 0, {u, w, apex}, {0, 71, 72}, true)); break;
            case 1: seeds.push_back(seedIn(1, 0, {u, x1, w}, {73, 74, 0}, true)); break;
            default: seeds.push_back(seedIn(2, 0, {x1, q1, q2}, {75, 76, 77}, true)); break;
            }
        });
        SCOPED_TRACE("seeds");
        const auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, seeds, c);
        SCOPED_TRACE("sources");
        const auto sources = conformingPlanarMaterialSources(cut, mesh, c);
        expectNoDegenerateSource(sources);
        EXPECT_TRUE(hasExactVertexAnywhere(sources, 1, exactPoint(x1), c));
        EXPECT_TRUE(hasExactVertexAnywhere(sources, 2, exactPoint(x1), c));
        for (const auto& p : {u, w}) {
            EXPECT_TRUE(hasExactVertexAnywhere(sources, 0, exactPoint(p), c));
            EXPECT_TRUE(hasExactVertexAnywhere(sources, 1, exactPoint(p), c));
        }
        SCOPED_TRACE("next");
        const auto next = buildDistributedPlanarMaterialCut(request(2), mesh, sources, c);
        (void)next;
        return sourceSet(sources, c);
    };
    const auto guarded = [&](const CollectiveCommunicator& c, std::array<int, 3> owners, bool reverse) {
        try {
            return run(c, owners, reverse);
        } catch (const std::exception& error) {
            ADD_FAILURE() << error.what();
        }
        return std::multiset<std::uint64_t>{};
    };
    const auto reference = guarded(CollectiveCommunicator{}, {0, 0, 0}, false);
    EXPECT_EQ(guarded(CollectiveCommunicator{}, {0, 0, 0}, true), reference);
    if (comm.isParallel())
        for (const auto& owners : {std::array{0, 1, 1}, std::array{1, 0, 0}, std::array{0, 0, 1}, std::array{1, 1, 0}})
            for (const bool reverse : {false, true}) {
                SCOPED_TRACE(::testing::Message() << owners[0] << owners[1] << owners[2] << " reverse " << reverse);
                EXPECT_EQ(guarded(comm, owners, reverse), reference);
            }
}

TEST(PlanarMaterialSources, TheExactChartsOfTheSourcesStayBoundedUnderRepeatedNonuniformMotion)
{
    const auto comm = communicator();
    if (comm.size() > 2) GTEST_SKIP();
    // Material below y = 1/4 on the boundary facets of the square, with its material boundary across the face.
    // Each step moves it vertically, affine in each parent with a kink across the face, so that boundary crosses
    // the face at new points whose exact crossings are long fractions. Each interval departs from the
    // representable form, so the words of every exact chart stay within a fixed bound however many steps are
    // taken (without it they grow past it within two steps).
    constexpr std::size_t bound = 32;
    const auto native = square(comm, false);
    const assembly::MeshAccess mesh(*native);
    const Point o{0, 0, 0}, a{1, 0, 0}, c{.75, .25, 0}, d{0, .25, 0}, b{1, .25, 0};
    std::vector<Triangle> seeds;
    mesh.forEachOwnedCell([&](GlobalIndex cell) {
        if (mesh.getCellGlobalId(cell) == 0) {
            seeds.push_back(seedIn(0, 0, {o, a, c}, {0, 0, 0}));
            seeds.push_back(seedIn(0, 1, {o, c, d}, {0, 81, 0}));
        } else {
            seeds.push_back(seedIn(1, 0, {a, b, c}, {0, 82, 0}));
        }
    });
    auto cut = buildDistributedPlanarMaterialCut(request(1), mesh, seeds, comm);
    for (unsigned step = 0; step < 20; ++step) {
        auto sources = conformingPlanarMaterialSources(cut, mesh, comm);
        std::size_t words = 0;
        for (const auto& t : sources) words = std::max(words, t.source_chart_words.size());
        words = static_cast<std::size_t>(collectiveMaxDouble(static_cast<Real>(words), comm));
        const auto count = collectiveSumSize(sources.size(), comm);
        if (comm.rank() == 0)
            std::cout << "step " << step << " sources " << count << " largest chart words " << words << std::endl;
        EXPECT_LE(words, bound) << step;
        // The vertical displacement: e y in parent 0, and the affine continuation with its value f at (1, 1)
        // in parent 1. It vanishes on the bottom, keeps the boundary facets and is continuous across the face.
        const Real e = std::ldexp(step % 2 ? -1. : 1., -6) * (1 + step / 16.), f = -e / 2;
        for (auto& t : sources) {
            Coordinates motion{};
            for (std::size_t i = 0; i < 3; ++i) {
                const auto x = t.departure[i][0], y = t.departure[i][1];
                motion[i] = {0, x + y <= 1 ? e * y : e * (1 - x) + f * (x + y - 1), 0};
            }
            t = t.withVertexDisplacements(motion);
        }
        cut = buildDistributedPlanarMaterialCut(request(2 + step), mesh, sources, comm);
    }
}
} // namespace
} // namespace svmp::FE::systems
#endif
