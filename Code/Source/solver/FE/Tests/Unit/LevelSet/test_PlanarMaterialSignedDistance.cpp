/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "LevelSet/PlanarMaterialSignedDistance.h"

#include "Assembly/CutIntegrationContext.h"
#include "Assembly/MeshAccess.h"
#include "LevelSet/LevelSetGeometry.h"
#include "LevelSet/LevelSetGeometryService.h"
#include "Dofs/DofHandler.h"
#include "Dofs/EntityDofMap.h"
#include "Mesh/Mesh.h"
#include "Spaces/H1Space.h"
#include "Systems/FESystem.h"
#include "Systems/PlanarMaterialTransport.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace svmp::FE::level_set
{
namespace
{
using interfaces::PlanarMaterialTriangle;
using interfaces::PlanarTriangleCoordinates;
using Point = std::array<Real, 3>;

interfaces::CutInterfaceDomainRequest request()
{
    interfaces::CutInterfaceDomainRequest r;
    r.generated_domain_id = "material-distance";
    r.source = interfaces::LevelSetInterfaceSource::fromEvaluator("material", 1, 2);
    r.interface_marker = 19;
    r.quadrature_order = 2;
    r.isovalue = .25;
    return r;
}

PlanarMaterialTriangle patch(LocalIndex simplex, const PlanarTriangleCoordinates& x,
                             std::array<std::uint64_t, 3> edges)
{
    PlanarMaterialTriangle t;
    t.source_parent_global_id = 0;
    t.source_region = 71;
    t.source_simplex = simplex;
    t.source_coordinates = {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
    t.departure = t.arrival = x;
    t.interface_edges = edges;
    return t;
}

const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};

std::shared_ptr<svmp::Mesh> meshOf(const std::vector<svmp::real_t>& coordinates,
                                   const std::vector<svmp::index_t>& nodes,
                                   svmp::MeshFinalizeOptions topology = {})
{
    auto base = std::make_shared<svmp::MeshBase>();
    std::vector<svmp::offset_t> offsets{0};
    for (std::size_t end = 3; end <= nodes.size(); end += 3)
        offsets.push_back(static_cast<svmp::offset_t>(end));
    base->build_from_arrays(2, coordinates, offsets, nodes, std::vector(nodes.size() / 3, tri));
    base->finalize(topology);
    return svmp::create_mesh(std::move(base), svmp::MeshComm::self());
}

dofs::DofHandler scalarP1(const svmp::Mesh& mesh)
{
    dofs::DofHandler field;
    dofs::DofDistributionOptions options;
    if (mesh.world_size() == 1)
        options.numbering = dofs::DofNumberingStrategy::CuthillMcKee;
    field.distributeDofs(mesh, spaces::H1Space(ElementType::Triangle3, 1), options);
    field.finalize();
    return field;
}

template <typename Expected>
void expectNodalDistances(const PlanarMaterialSignedDistance& result, const assembly::MeshAccess& mesh,
                          const dofs::DofHandler& field, Expected expected)
{
    ASSERT_EQ(result.coefficients.size(), static_cast<std::size_t>(field.getNumDofs()));
    const auto* entities = field.getEntityDofMap();
    ASSERT_NE(entities, nullptr);
    for (GlobalIndex v = 0; v < mesh.numVertices(); ++v) {
        const auto dofs = entities->getVertexDofs(v);
        ASSERT_EQ(dofs.size(), 1u);
        EXPECT_NEAR(result.coefficients.at(static_cast<std::size_t>(dofs.front())),
                    .25 + expected(mesh.getNodeCoordinates(v)), 2e-14);
    }
}

TEST(PlanarMaterialSignedDistance, EnclosedDropletSurvivesAllPositiveBackgroundValues)
{
    const auto native = meshOf({4, -2, 8, -2, 4, 0, 8, 0}, {0, 1, 2, 1, 3, 2});
    assembly::MeshAccess mesh(*native);
    const auto field = scalarP1(*native);
    const auto droplet = patch(0, {{{4.5, -1.75, 0}, {5.5, -1.75, 0}, {4.5, -1.25, 0}}}, {1, 2, 3});
    const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, {&droplet, 1});
    const auto result = derivePlanarMaterialSignedDistance(cut, mesh, field);
    EXPECT_EQ(result.interface_segments, 3u);
    EXPECT_EQ(result.open_ends, 0u);
    EXPECT_TRUE(result.has_negative_volume);
    EXPECT_TRUE(result.has_positive_volume);
    expectNodalDistances(result, mesh, field, [](Point x) {
        if (x[0] == 8)
            return std::hypot(2.5, x[1] + 1.75);
        return std::hypot(.5, x[1] == 0 ? 1.25 : .25);
    });
    ASSERT_EQ(cut.overlaps.size(), 1u);
    EXPECT_DOUBLE_EQ(cut.overlaps.front().source_measure, .25);
}

TEST(PlanarMaterialSignedDistance, ContinuesAnOpenSegmentAtThePhysicalWallInFieldOrder)
{
    const auto native = meshOf({0, 0, 4, 0, 0, 2}, {2, 1, 0});
    assembly::MeshAccess mesh(*native);
    systems::FESystem system(native);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    (void)system.addField({.name = "u", .space = space});
    const auto phi = system.addField(
        {.name = "phi", .space = space, .source_kind = systems::FieldSourceKind::PrescribedData});
    systems::SetupOptions options;
    options.dof_options.numbering = dofs::DofNumberingStrategy::CuthillMcKee;
    system.setup(options);
    const auto& field = system.fieldDofHandler(phi);
    bool reordered = false;
    for (GlobalIndex v = 0; v < mesh.numVertices(); ++v)
        reordered |= field.getEntityDofMap()->getVertexDofs(v).front() != v;
    ASSERT_TRUE(reordered);
    const auto wedge = patch(0, {{{0, 0, 0}, {2, 0, 0}, {0, .5, 0}}}, {0, 11, 0});
    const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, {&wedge, 1});
    const auto result = derivePlanarMaterialSignedDistance(cut, mesh, field);
    system.setPrescribedFieldCoefficients(phi, result.coefficients);
    EXPECT_TRUE(std::ranges::equal(system.prescribedFieldCoefficients(phi), result.coefficients));
    EXPECT_EQ(result.interface_segments, 1u);
    EXPECT_EQ(result.open_ends, 2u);
    expectNodalDistances(result, mesh, field, [](Point x) { return (x[0] + 4 * x[1] - 2) / std::sqrt(17.); });
}

TEST(PlanarMaterialSignedDistance, PointContactAtAnInteriorMeshVertexHasNoRay)
{
    const auto native = meshOf({0, 0, 4, 0, 4, 2, 0, 2, 2, 1}, {0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4});
    assembly::MeshAccess mesh(*native);
    const auto field = scalarP1(*native);
    const auto left = patch(0, {{{1, .75, 0}, {2, 1, 0}, {1, 1.25, 0}}}, {1, 2, 3});
    const auto right = patch(1, {{{3, 1.25, 0}, {2, 1, 0}, {3, .75, 0}}}, {4, 5, 6});
    const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, std::array{left, right});
    const auto result = derivePlanarMaterialSignedDistance(cut, mesh, field);
    EXPECT_EQ(result.open_ends, 0u);
    expectNodalDistances(result, mesh, field, [](Point x) { return x[0] == 2 ? 0. : 1.25; });
}

TEST(PlanarMaterialSignedDistance, WallEndsAreIndependentOfStoredFaceTopology)
{
    const auto native = meshOf({0, 0, 1, 0, 0, 1, 1, 1}, {0, 1, 2, 1, 3, 2},
                               {.codim1_storage = svmp::MeshCodim1StorageMode::None, .edge_storage = false});
    ASSERT_EQ(native->n_faces(), 0u);
    assembly::MeshAccess mesh(*native);
    const auto field = scalarP1(*native);
    const auto wedge = patch(0, {{{0, 0, 0}, {.25, 0, 0}, {0, .25, 0}}}, {0, 11, 0});
    const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, {&wedge, 1});
    const auto result = derivePlanarMaterialSignedDistance(cut, mesh, field);
    EXPECT_EQ(result.open_ends, 2u);
    expectNodalDistances(result, mesh, field, [](Point x) { return (x[0] + x[1] - .25) / std::sqrt(2.); });
}

TEST(PlanarMaterialSignedDistance, UsesTheRepresentedPhaseOnBothSidesOfADryHole)
{
    const auto native = meshOf({0, 0, 2, 0, 2, 2, 0, 2, 1, 1}, {0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4});
    assembly::MeshAccess mesh(*native);
    const auto field = scalarP1(*native);
    const std::array<Point, 4> outer{{{0, 0, 0}, {2, 0, 0}, {2, 2, 0}, {0, 2, 0}}};
    const std::array<Point, 4> inner{{{.75, .75, 0}, {1.25, .75, 0}, {1.25, 1.25, 0}, {.75, 1.25, 0}}};
    std::vector<PlanarMaterialTriangle> annulus;
    for (LocalIndex i = 0; i < 4; ++i) {
        const auto j = (i + 1) % 4;
        annulus.push_back(patch(2 * i, {outer[i], outer[j], inner[j]}, {}));
        annulus.push_back(patch(2 * i + 1, {outer[i], inner[j], inner[i]}, {0, 10u + i, 0}));
    }
    const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, annulus);
    const auto result = derivePlanarMaterialSignedDistance(cut, mesh, field);
    EXPECT_EQ(result.open_ends, 0u);
    expectNodalDistances(result, mesh, field,
                         [](Point x) { return x[0] == 1 ? .25 : -std::hypot(.75, .75); });
}

TEST(PlanarMaterialSignedDistance, ReportsTheOccupiedPhaseWhenDistanceIsUndefined)
{
    const auto native = meshOf({0, 0, 4, 0, 0, 2}, {0, 1, 2});
    assembly::MeshAccess mesh(*native);
    const auto field = scalarP1(*native);
    const auto full = patch(0, {{{0, 0, 0}, {4, 0, 0}, {0, 2, 0}}}, {});
    for (const auto wet : {false, true}) {
        const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, {&full, wet ? 1u : 0u});
        const auto result = derivePlanarMaterialSignedDistance(cut, mesh, field);
        EXPECT_EQ(result.interface_segments, 0u);
        EXPECT_EQ(result.open_ends, 0u);
        EXPECT_TRUE(result.coefficients.empty());
        EXPECT_EQ(result.has_negative_volume, wet);
        EXPECT_EQ(result.has_positive_volume, !wet);
    }
}

PlanarMaterialTriangle tinyWedgeAt(Real origin)
{
    const auto source =
        patch(0, {{{origin, origin, 0}, {origin + .125, origin, 0}, {origin, origin + .125, 0}}}, {0, 11, 0});
    const Real d = std::ldexp(1., -55);
    return source.withVertexDisplacements({{{0, 0, 0}, {d - .125, 0, 0}, {0, d - .125, 0}}});
}

TEST(PlanarMaterialSignedDistance, TranslationPreservesSubUlpWallEndpointsAndDistance)
{
    const Real d = std::ldexp(1., -55);
    for (Real origin : {0., 1.}) {
        const auto native = meshOf({origin, origin, origin + 1, origin, origin, origin + 1}, {0, 1, 2});
        assembly::MeshAccess mesh(*native);
        const auto field = scalarP1(*native);
        const auto source = tinyWedgeAt(origin);
        auto req = request();
        req.isovalue = 0;
        const auto cut = interfaces::buildPlanarMaterialCut(req, mesh, {&source, 1});
        const auto result = derivePlanarMaterialSignedDistance(cut, mesh, field);
        EXPECT_EQ(result.interface_segments, 1u);
        EXPECT_EQ(result.open_ends, 2u);
        const auto row = [&](GlobalIndex node) {
            return static_cast<std::size_t>(field.getEntityDofMap()->getVertexDofs(node).front());
        };
        EXPECT_NEAR(result.coefficients.at(row(0)), -d / std::sqrt(2.), 1e-13 * d);
        EXPECT_NEAR(result.coefficients.at(row(1)), (1 - d) / std::sqrt(2.), 1e-14);
        EXPECT_NEAR(result.coefficients.at(row(2)), (1 - d) / std::sqrt(2.), 1e-14);
    }
}

TEST(PlanarMaterialSignedDistance, RejectsAnAppendedUnregisteredExposedFragment)
{
    const auto native = meshOf({0, 0, 1, 0, 0, 1}, {0, 1, 2});
    assembly::MeshAccess mesh(*native);
    const auto field = scalarP1(*native);
    const auto source = patch(0, {{{.125, .125, 0}, {.5, .125, 0}, {.125, .5, 0}}}, {11, 12, 13});
    const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, {&source, 1});
    auto changed = cut;
    auto fake = changed.domain.fragments().front();
    fake.vertices[0].parent_coordinate = {0, 0, 0};
    fake.vertices[0].parent_facet_mask = 5;
    fake.vertices[1].parent_coordinate = {1, 0, 0};
    fake.vertices[1].parent_facet_mask = 3;
    fake.local_fragment_index = 3;
    fake.stable_id = 0;
    changed.domain.addFragment(fake);
    ASSERT_EQ(&cut.domain.volumeRegions(), &changed.domain.volumeRegions());
    EXPECT_THROW((void)derivePlanarMaterialSignedDistance(changed, mesh, field), std::invalid_argument);
}

TEST(PlanarMaterialSignedDistance, CheckpointRestoresASubUlpWallWedgeAndRejectsAlteredInput)
{
    const systems::CollectiveCommunicator comm;
    const auto native = meshOf({1, 1, 2, 1, 1, 2}, {0, 1, 2});
    assembly::MeshAccess mesh(*native);
    const auto field = scalarP1(*native);
    auto req = request();
    req.isovalue = 0;
    req.source.value_revision = 19;
    const auto source = tinyWedgeAt(1);
    const auto cut = interfaces::buildPlanarMaterialCut(req, mesh, {&source, 1});
    const auto packet = systems::packPlanarMaterialCheckpoint(cut, mesh, comm);
    auto initial_request = req;
    initial_request.source.value_revision = 1;
    const auto restored = systems::restorePlanarMaterialCheckpoint(initial_request, mesh, packet, comm);
    EXPECT_EQ(restored.domain.request().source.value_revision, 19u);
    EXPECT_EQ(restored.trajectorySourceDigest(), cut.trajectorySourceDigest());
    const auto observed = derivePlanarMaterialSignedDistance(restored, mesh, field);
    EXPECT_EQ(observed.coefficients, derivePlanarMaterialSignedDistance(cut, mesh, field).coefficients);
    EXPECT_LT(*std::min_element(observed.coefficients.begin(), observed.coefficients.end()), 0);
    auto damaged = packet;
    damaged.back() ^= 1u;
    EXPECT_THROW((void)systems::restorePlanarMaterialCheckpoint(req, mesh, damaged, comm), std::invalid_argument);
    initial_request.interface_marker++;
    EXPECT_THROW((void)systems::restorePlanarMaterialCheckpoint(initial_request, mesh, packet, comm), std::invalid_argument);
    auto edited = cut;
    edited.overlaps.clear();
    EXPECT_THROW((void)systems::packPlanarMaterialCheckpoint(edited, mesh, comm), std::invalid_argument);
}

TEST(PlanarMaterialSignedDistance, CheckpointRequiresAnOwnedSourceParent)
{
    const systems::CollectiveCommunicator comm;
    const auto native = meshOf({0, 0, 1, 0, 0, 1}, {0, 1, 2});
    assembly::MeshAccess mesh(*native);
    auto t = patch(0, {{{.125, .125, 0}, {.25, .125, 0}, {.125, .25, 0}}}, {1, 2, 3});
    t.source_parent_global_id = 9;
    const auto visible = interfaces::buildPlanarMaterialCut(request(), mesh, {&t, 1});
    EXPECT_FALSE(visible.overlaps.empty());
    EXPECT_THROW((void)systems::packPlanarMaterialCheckpoint(visible, mesh, comm), std::invalid_argument);
}

TEST(PlanarMaterialSignedDistance, RestoredFieldSourceRefreshesOnTheLiveNumbering)
{
    const systems::CollectiveCommunicator comm;
    std::vector<std::uint64_t> packet;
    std::uint64_t original_layout{};
    for (auto numbering : {dofs::DofNumberingStrategy::Sequential, dofs::DofNumberingStrategy::CuthillMcKee}) {
        const auto mesh = meshOf({0, 0, 1, 0, 0, 1, 1, 1}, {0, 1, 2, 1, 3, 2});
        systems::FESystem system(mesh);
        const auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
        const auto phi = system.addField({.name = "phi", .space = space,
                                         .source_kind = systems::FieldSourceKind::PrescribedData});
        (void)system.addField({.name = "T", .space = space});
        auto geometry = level_set::cutGeometry(system, *mesh, {.level_set_field_name = "phi", .domain_id = "wet"});
        (void)geometry.side(forms::CutVolumeSide::Negative);
        (void)geometry.side(forms::CutVolumeSide::Positive);
        systems::SetupOptions opts;
        opts.dof_options.numbering = numbering;
        system.setup(opts);
        const auto& field = system.fieldDofHandler(phi);
        system.setPrescribedFieldCoefficients(phi, std::vector<Real>(static_cast<std::size_t>(field.getNumDofs()), -1.));
        (void)geometry.refresh();
        const auto seed = geometry.service()->captureMaterialSource("wet");
        const assembly::MeshAccess access(*mesh);
        if (packet.empty()) {
            packet = systems::packPlanarMaterialCheckpoint(*seed, access, comm);
            original_layout = field.getDofStateRevision();
            continue;
        }
        ASSERT_NE(field.getDofStateRevision(), original_layout);
        const auto restored = std::make_shared<interfaces::PlanarMaterialCut>(
            systems::restorePlanarMaterialCheckpoint(seed->domain.request(), access, packet, comm));
        EXPECT_EQ(restored->domain.request().source.layout_revision, field.getDofStateRevision());
        geometry.service()->setMaterialSource("wet", restored);
        (void)geometry.refresh();
        EXPECT_DOUBLE_EQ(system.cutIntegrationContext()->levelSetGeometrySnapshots().at(0)
                         ->ledger().owned_unpruned_negative_physical_volume, 1.);
        EXPECT_EQ(systems::packPlanarMaterialCheckpoint(*restored, access, comm), packet);
    }
}

TEST(PlanarMaterialSignedDistance, ReportsWhenTheShiftedCoefficientCannotRepresentThePhase)
{
    const auto native = meshOf({0, 0, 1, 0, 0, 1}, {0, 1, 2});
    assembly::MeshAccess mesh(*native);
    const auto field = scalarP1(*native);
    const auto source = patch(0, {{{0, 0, 0}, {.5, 0, 0}, {0, .5, 0}}}, {0, 11, 0});
    auto req = request();
    req.isovalue = 1e16;
    const auto cut = interfaces::buildPlanarMaterialCut(req, mesh, {&source, 1});
    EXPECT_THROW((void)derivePlanarMaterialSignedDistance(cut, mesh, field), std::range_error);
}

#if FE_HAS_MPI && defined(MESH_HAS_MPI)
TEST(PlanarMaterialSignedDistanceMPI, PartitionSeamIsInteriorWithoutStoredFacesOrAHalo)
{
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two native owners";
    auto native = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
    native->build_from_arrays_global_and_partition(2, {0, 0, 1, 0, 0, 1, 1, 1}, {0, 3, 6},
                                                   {0, 1, 2, 1, 3, 2}, {tri, tri},
                                                   svmp::PartitionHint::Cells, 0, {{"partition_method", "block"}});
    native->base().set_faces_from_arrays({}, {0}, {}, {}, svmp::MeshCodim1StorageMode::None);
    ASSERT_EQ(native->n_faces(), 0u);
    assembly::MeshAccess mesh(*native);
    ASSERT_EQ(mesh.numCells(), 1);
    const auto field = scalarP1(*native);
    std::vector<Point> corners;
    mesh.getCellCoordinates(0, corners);
    std::vector<PlanarMaterialTriangle> owned;
    if (std::ranges::find(corners, Point{0, 0, 0}) != corners.end()) {
        auto& t = owned.emplace_back(patch(0, {{{0, 0, 0}, {.75, 0, 0}, {0, 1.5, 0}}}, {0, 11, 0}));
        t.source_parent_global_id = mesh.getCellGlobalId(0);
    }
    const auto cut = systems::buildDistributedPlanarMaterialCut(request(), mesh, owned, comm);
    const auto result = derivePlanarMaterialSignedDistance(cut, mesh, field);
    EXPECT_EQ(result.interface_segments, 2u);
    EXPECT_EQ(result.open_ends, 2u);
    expectNodalDistances(result, mesh, field, [](Point x) { return (2 * x[0] + x[1] - 1.5) / std::sqrt(5.); });

    // An unlabelled edge may lie on a wall. The receiving partition's
    // diagonal has fluid space on both sides and cannot close this polygon.
    if (!owned.empty()) {
        auto exposed_seam = patch(0, {{{.5, 0, 0}, {1, 0, 0}, {.5, .5, 0}}}, {0, 0, 11});
        exposed_seam.source_parent_global_id = owned.front().source_parent_global_id;
        owned.front() = std::move(exposed_seam);
    }
    EXPECT_THROW((void)systems::buildDistributedPlanarMaterialCut(request(), mesh, owned, comm), std::exception);
}

TEST(PlanarMaterialSignedDistanceMPI, SubUlpOpenEndsReachADryOwnerAndFailedShiftsAreCollective)
{
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two native owners";
    auto native = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
    native->build_from_arrays_global_and_partition(2, {1, 1, 2, 1, 1, 2, 2, 2}, {0, 3, 6}, {0, 1, 2, 1, 3, 2},
                                                   {tri, tri}, svmp::PartitionHint::Cells, 0,
                                                   {{"partition_method", "block"}});
    assembly::MeshAccess mesh(*native);
    ASSERT_EQ(mesh.numCells(), 1);
    const auto field = scalarP1(*native);
    std::vector<Point> corners;
    mesh.getCellCoordinates(0, corners);
    std::vector<PlanarMaterialTriangle> owned;
    if (std::ranges::find(corners, Point{1, 1, 0}) != corners.end()) {
        owned.push_back(tinyWedgeAt(1));
        owned.front().source_parent_global_id = mesh.getCellGlobalId(0);
    }
    auto req = request();
    req.isovalue = 0;
    const auto cut = systems::buildDistributedPlanarMaterialCut(req, mesh, owned, comm);
    const auto result = derivePlanarMaterialSignedDistance(cut, mesh, field);
    EXPECT_EQ(result.open_ends, 2u);
    for (GlobalIndex v = 0; v < mesh.numVertices(); ++v) {
        const auto x = mesh.getNodeCoordinates(v);
        const Real expected = ((x[0] - 1) + (x[1] - 1) - std::ldexp(1., -55)) / std::sqrt(2.);
        const auto row = static_cast<std::size_t>(field.getEntityDofMap()->getVertexDofs(v).front());
        EXPECT_NEAR(result.coefficients.at(row), expected, 1e-13 * std::abs(expected));
    }
    auto altered = cut;
    if (!owned.empty()) {
        auto duplicate = altered.domain.fragments().front();
        duplicate.local_fragment_index = 1;
        duplicate.stable_id = 0;
        altered.domain.addFragment(duplicate);
    }
    EXPECT_THROW((void)derivePlanarMaterialSignedDistance(altered, mesh, field), std::exception);

    req.isovalue = 1;
    const auto shifted = systems::buildDistributedPlanarMaterialCut(req, mesh, owned, comm);
    EXPECT_THROW((void)derivePlanarMaterialSignedDistance(shifted, mesh, field), std::range_error);
}

TEST(PlanarMaterialSignedDistanceMPI, RemoteSegmentsReachAFullyDryParentWithZeroHalo)
{
    const systems::CollectiveCommunicator comm(MPI_COMM_WORLD);
    if (comm.size() != 2)
        GTEST_SKIP() << "two native owners";
    for (bool reverse : {false, true}) {
        auto native = std::make_shared<svmp::Mesh>(svmp::MeshComm(MPI_COMM_WORLD));
        std::vector<svmp::index_t> nodes{0, 1, 2, 1, 3, 2};
        if (reverse)
            std::rotate(nodes.begin(), nodes.begin() + 3, nodes.end());
        native->build_from_arrays_global_and_partition(2, {4, 0, 8, 0, 4, 2, 8, 2}, {0, 3, 6}, nodes,
                                                       {tri, tri}, svmp::PartitionHint::Cells, 0,
                                                       {{"partition_method", "block"}});
        assembly::MeshAccess mesh(*native);
        ASSERT_EQ(mesh.numCells(), 1);
        const auto field = scalarP1(*native);
        std::vector<Point> x;
        mesh.getCellCoordinates(0, x);
        const bool contains_origin = std::find(x.begin(), x.end(), Point{4, 0, 0}) != x.end();
        for (bool crossed : {false, true}) {
            std::vector<PlanarMaterialTriangle> owned;
            if (contains_origin) {
                auto& t =
                    owned.emplace_back(patch(0, {{{4.5, .25, 0}, {5.5, .25, 0}, {4.5, .75, 0}}}, {1, 2, 3}));
                t.source_parent_global_id = mesh.getCellGlobalId(0);
                // Near the lower-right corner, the two parent charts round a shared
                // crossing to different physical y values. Neither end is on a wall.
                if (crossed)
                    t.arrival = {{{7.92, .02, 0}, {7.992, .03, 0}, {7.92, .06, 0}}};
            }
            auto req = request();
            if (crossed)
                req.isovalue = comm.rank() == 0 ? 0. : -0.;
            const auto cut = systems::buildDistributedPlanarMaterialCut(req, mesh, owned, comm);
            if (!crossed && !contains_origin) {
                EXPECT_TRUE(cut.domain.fragments().empty());
            }
            const auto result = derivePlanarMaterialSignedDistance(cut, mesh, field);
            EXPECT_EQ(result.open_ends, 0u);
            ASSERT_EQ(result.coefficients.size(), 4u);
            auto root_values = result.coefficients;
            MPI_Bcast(root_values.data(), 4, MPI_DOUBLE, 0, comm.native());
            EXPECT_EQ(result.coefficients, root_values);
            if (!crossed) {
                EXPECT_EQ(result.interface_segments, 3u);
                expectNodalDistances(result, mesh, field, [](Point point) {
                    if (point[0] == 8)
                        return std::hypot(2.5, point[1] - .25);
                    return std::hypot(.5, point[1] == 2 ? 1.25 : .25);
                });
            } else {
                EXPECT_GT(result.interface_segments, 3u);
            }
        }
    }
}
#endif
} // namespace
} // namespace svmp::FE::level_set
