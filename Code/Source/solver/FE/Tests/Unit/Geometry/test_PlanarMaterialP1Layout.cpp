/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */

#include <gtest/gtest.h>

#if SVMP_FE_WITH_MESH
#include "Assembly/CutIntegrationContext.h"
#include "Assembly/MeshAccess.h"
#include "Assembly/StandardAssembler.h"
#include "Backends/Interfaces/BackendFactory.h"
#include "Backends/Interfaces/GenericVector.h"
#include "Constraints/NormalComponentConstraint.h"
#include "Constraints/StrongDirichletConstraint.h"
#include "Dofs/PlanarMaterialP1Layout.h"
#include "Forms/CutCellForms.h"
#include "Forms/FormCompiler.h"
#include "Forms/FormKernels.h"
#include "Forms/Vocabulary.h"
#include "Geometry/CutQuadratureMapping.h"
#include "Interfaces/PlanarMaterialCut.h"
#include "Mesh/Mesh.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"
#include "Systems/FESystem.h"
#include "Systems/PlanarMaterialP1Field.h"
#include "Systems/PlanarMaterialP1Projection.h"
#include "Systems/PlanarMaterialTransport.h"
#include "Systems/StageEndpointMap.h"
#include "Tests/Unit/Systems/FieldStateTestSupport.h"
#include "TimeStepping/TimeHistory.h"
#include "TimeStepping/TimeHistoryCheckpoint.h"

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace svmp::FE::dofs
{
namespace
{
using Point = std::array<Real, 3>;
using Triangle = std::array<Point, 3>;
using interfaces::PlanarMaterialCut;
using interfaces::PlanarMaterialTriangle;

std::shared_ptr<svmp::Mesh> meshOf(std::vector<Real> points, std::vector<svmp::index_t> vertices)
{
    const std::vector<svmp::CellShape> triangles(vertices.size() / 3, {svmp::CellFamily::Triangle, 3, 1});
    std::vector<svmp::offset_t> offsets{0};
    for (std::size_t i = 0; i < triangles.size(); ++i)
        offsets.push_back(offsets.back() + 3);
    auto base = std::make_shared<svmp::MeshBase>();
    base->build_from_arrays(2, points, offsets, vertices, triangles);
    base->finalize();
    return svmp::create_mesh(std::move(base));
}

interfaces::CutInterfaceDomainRequest request(std::uint64_t revision = 1)
{
    interfaces::CutInterfaceDomainRequest r;
    r.generated_domain_id = "restricted-material";
    r.source = interfaces::LevelSetInterfaceSource::fromEvaluator("restricted-material", 1, revision);
    r.interface_marker = 92;
    r.quadrature_order = 2;
    return r;
}

PlanarMaterialTriangle material(std::uint64_t id, Triangle image)
{
    PlanarMaterialTriangle t;
    t.source_parent_global_id = 0;
    t.source_region = id;
    t.source_coordinates = {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
    t.departure = t.arrival = image;
    t.interface_edges = {3 * id, 3 * id + 1, 3 * id + 2};
    return t;
}

std::uint64_t region(const PlanarMaterialCut& cut, MeshIndex parent, std::uint64_t source)
{
    for (const auto& overlap : cut.overlaps)
        if (overlap.target_parent == parent && overlap.source_region == source)
            return overlap.target_region;
    throw std::invalid_argument("fixture has no overlap with this parent and source");
}

TEST(PlanarMaterialP1Layout, IntegratesIndependentCoefficientsOnInteriorRegionsAndTheirTraces)
{
    const auto native = meshOf({0, 0, 2, 0, 0, 3}, {0, 1, 2});
    assembly::MeshAccess mesh(*native);
    const auto a = material(10, {{{.25, .375, 0}, {.75, .375, 0}, {.25, 1.125, 0}}});
    const auto b = material(20, {{{1.25, .375, 0}, {1.5, .375, 0}, {1.25, .75, 0}}});
    const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, std::array{a, b});
    const auto snapshot =
        interfaces::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator);
    assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    const auto parent = mesh.getCellGlobalId(0);
    const auto wet_a = region(cut, 0, 10), wet_b = region(cut, 0, 20);

    const auto layout = buildPlanarMaterialP1Layout(cut, mesh);
    EXPECT_EQ(layout.numRows(), 6);
    const auto& rows_a = layout.volumeRows(parent, wet_a);
    const auto& rows_b = layout.volumeRows(parent, wet_b);
    std::vector<std::array<Real, 2>> field(static_cast<std::size_t>(layout.numRows()));
    for (std::size_t j = 0; j < 3; ++j) {
        EXPECT_NE(rows_a[j], rows_b[j]);
        field.at(static_cast<std::size_t>(rows_a[j])) = {2, -3};
    }
    const auto integrate = [&](const geometry::CutQuadratureRule& rule, const auto& rows) {
        std::array<Real, 2> integral{};
        for (const auto& q : geometry::mapCutQuadratureRuleToPhysical(mesh, rule).points) {
            const auto& x = q.reference_point;
            const std::array<Real, 3> basis{1 - x[0] - x[1], x[0], x[1]};
            for (std::size_t j = 0; j < 3; ++j)
                for (std::size_t d = 0; d < 2; ++d)
                    integral[d] +=
                        q.physical_weight * basis[j] * field.at(static_cast<std::size_t>(rows[j]))[d];
        }
        return integral;
    };
    const auto volumes =
        context.generatedVolumeRulesForMarkerAndSide(92, geometry::CutIntegrationSide::Negative);
    ASSERT_EQ(volumes.size(), 2u);
    std::vector<Real> unit_load(static_cast<std::size_t>(layout.numRows()));
    for (const auto* rule : volumes) {
        const auto id = rule->provenance.source_stable_id;
        const auto& rows = layout.volumeRows(parent, id);
        for (const auto& q : geometry::mapCutQuadratureRuleToPhysical(mesh, *rule).points) {
            const auto& x = q.reference_point;
            const std::array<Real, 3> basis{1 - x[0] - x[1], x[0], x[1]};
            for (std::size_t j = 0; j < 3; ++j)
                unit_load.at(static_cast<std::size_t>(rows[j])) += q.physical_weight * basis[j];
        }
        const auto integral = integrate(*rule, rows);
        EXPECT_NEAR(integral[0], id == wet_a ? .375 : 0, 1e-14);
        EXPECT_NEAR(integral[1], id == wet_a ? -.5625 : 0, 1e-14);
    }
    // Integral of each unit basis = physical triangle area times its
    // barycentric value at that triangle's centroid.
    const std::array<Real, 3> first_moments{7. / 64, 5. / 128, 5. / 128};
    const std::array<Real, 3> second_moments{1. / 128, 1. / 32, 1. / 128};
    for (std::size_t j = 0; j < 3; ++j) {
        EXPECT_NEAR(unit_load.at(static_cast<std::size_t>(rows_a[j])), first_moments[j], 1e-14);
        EXPECT_NEAR(unit_load.at(static_cast<std::size_t>(rows_b[j])), second_moments[j], 1e-14);
    }
    const auto surfaces = context.interfaceRulesForMarker(92);
    ASSERT_EQ(surfaces.size(), 6u);
    std::array<Real, 2> perimeter{};
    for (const auto* rule : surfaces) {
        const auto id = rule->provenance.source_stable_id;
        const auto integral = integrate(*rule, layout.surfaceRows(parent, id));
        perimeter[0] += integral[0];
        perimeter[1] += integral[1];
    }
    const Real first_length = .5 + .75 + std::hypot(.5, .75);
    EXPECT_NEAR(perimeter[0], 2 * first_length, 1e-13);
    EXPECT_NEAR(perimeter[1], -3 * first_length, 1e-13);
}

TEST(PlanarMaterialP1Layout, BuildsTwoComponentAssemblyMapsAndAnEmptyDryParent)
{
    const auto native = meshOf({0, 0, 1, 0, 0, 1, 1, 1}, {0, 1, 2, 3, 2, 1});
    assembly::MeshAccess mesh(*native);
    const auto a = material(11, {{{.0625, .125, 0}, {.3125, .125, 0}, {.0625, .375, 0}}});
    const auto b = material(12, {{{.5, .125, 0}, {.75, .125, 0}, {.5, .375, 0}}});
    const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, std::array{a, b});
    const auto layout = std::make_shared<PlanarMaterialP1Layout>(buildPlanarMaterialP1Layout(cut, mesh));
    const auto field = systems::buildPlanarMaterialP1Field(layout, cut, mesh, 2);
    assembly::CutFieldDofMaps maps;
    field.registerMaps(maps);
    const auto& base = field.handler->getDofMap();
    EXPECT_EQ(field.handler->getNumDofs(), 12);
    EXPECT_EQ(field.handler->getNumLocalDofs(), 12);
    EXPECT_EQ(base.getCellDofs(0).size(), 12u);
    EXPECT_TRUE(base.getCellDofs(1).empty());
    EXPECT_TRUE(field.handler->getPartition().ghost().empty());
    for (const auto& r : cut.domain.volumeRegions()) {
        if (r.side != geometry::CutIntegrationSide::Negative)
            continue;
        const auto& rows = layout->volumeRows(r.parent_cell_global_id, r.stable_id);
        const auto* layer = maps.select(&base, r.stable_id);
        const auto local = layer->getCellDofs(0);
        ASSERT_EQ(local.size(), 6u);
        for (std::size_t c = 0; c < 2; ++c)
            for (std::size_t j = 0; j < 3; ++j)
                EXPECT_EQ(local[3 * c + j], 2 * rows[j] + static_cast<GlobalIndex>(c));
        EXPECT_TRUE(layer->getCellDofs(1).empty());
        for (const auto& f : cut.domain.fragments())
            if (f.volume_incidence->negative == r.stable_id)
                EXPECT_EQ(maps.select(&base, f.stable_id), layer);
    }
    EXPECT_THROW(systems::buildPlanarMaterialP1Field(layout, cut, mesh, 0), std::invalid_argument);
}

TEST(PlanarMaterialP1Layout, StrongWallValueUsesOnlyComponentsWithAPositiveLengthTrace)
{
    const auto native = meshOf({0, 0, 1, 0, 0, 1}, {0, 1, 2});
    constexpr int wall_marker = 71;
    assembly::MeshAccess(*native).forEachBoundaryFace(-1, [&](auto face, auto) {
        native->set_boundary_label(static_cast<svmp::index_t>(face), wall_marker);
    });
    systems::FESystem system(native);
    const auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    const auto u = system.addField(
        {.name = "u", .space = std::make_shared<spaces::ProductSpace>(space, 2), .components = 2});
    system.addOperator("mass");
    system.setup();
    const auto& mesh = system.meshAccess();
    auto wall = material(11, {{{.125, 0, 0}, {.25, 0, 0}, {.125, .125, 0}}});
    wall.interface_edges[0] = 0;
    const auto island = material(12, {{{.375, .125, 0}, {.5, .125, 0}, {.375, .25, 0}}});
    const auto point = material(13, {{{.625, 0, 0}, {.75, .0625, 0}, {.625, .125, 0}}});
    const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, std::array{wall, island, point});
    const auto layout = std::make_shared<PlanarMaterialP1Layout>(buildPlanarMaterialP1Layout(cut, mesh));
    auto maps = std::make_shared<assembly::CutFieldDofMaps>();
    systems::buildPlanarMaterialP1Field(layout, cut, mesh, 2).registerMaps(*maps, u);
    auto context = std::make_shared<assembly::CutIntegrationContext>();
    context->addLevelSetGeometrySnapshot(
        interfaces::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator));
    context->setFieldDofMaps(maps);
    system.setCutIntegrationContext(context);
    system.addSystemConstraint(std::make_unique<constraints::StrongDirichletConstraint>(
        u, wall_marker, forms::FormExpr::constant(2.) + forms::FormExpr::coordinate().component(0), 1));
    system.setup();
    const auto& constraints = system.constraints();
    const auto& rows = layout->volumeRows(0, region(cut, 0, 11));
    ASSERT_EQ(constraints.numConstraints(), 2u);
    for (GlobalIndex row = 0; row < layout->numRows(); ++row) {
        EXPECT_FALSE(constraints.isConstrained(2 * row));
        EXPECT_EQ(constraints.isConstrained(2 * row + 1), row == rows[0] || row == rows[1]);
    }
    EXPECT_DOUBLE_EQ(constraints.getInhomogeneity(2 * rows[0] + 1), 2.);
    EXPECT_DOUBLE_EQ(constraints.getInhomogeneity(2 * rows[1] + 1), 3.);

    const auto normals = constraints::boundaryPointNormals(system, u, std::array{wall_marker});
    ASSERT_EQ(normals.size(), 4u);
    for (const auto row : {rows[0], rows[1]}) {
        for (LocalIndex c = 0; c < 2; ++c) {
            const auto& normal = normals.at(2 * row + c);
            ASSERT_TRUE(normal);
            EXPECT_EQ(*normal, (Point{0., -1., 0.}));
        }
    }
    // The midpoint of [.125, .25] is 3/16. The affine trace with nodal
    // values -3/16 and 13/16 has zero integrated normal flux there.
    const auto has_flux = [&](Real ratio) {
        constraints::AffineConstraints test;
        test.addLine(2 * rows[0] + 1);
        test.addEntry(2 * rows[0] + 1, 2 * rows[1] + 1, ratio);
        test.close();
        return !constraints::regionsWithFreeNormalFlux(system, u, test, {}).empty();
    };
    EXPECT_FALSE(has_flux(-3. / 13.));
    EXPECT_TRUE(has_flux(-1.));
}

TEST(PlanarMaterialP1Layout, GeneratedWallSubsetSelectsBothWetTracesAndExcludesTheDrySide)
{
    using Side = geometry::CutIntegrationSide;
    constexpr int wall_marker = 71;
    const auto native = meshOf({0, 0, 1, 0, 0, 1}, {0, 1, 2});
    for (svmp::index_t face = 0; face < static_cast<svmp::index_t>(native->n_faces()); ++face) {
        const auto vertices = native->face_vertices(face);
        if (std::find(vertices.begin(), vertices.end(), 2) == vertices.end())
            native->set_boundary_label(face, wall_marker);
    }
    systems::FESystem system(native);
    const auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    const auto u = system.addField({.name = "wet", .space = space, .components = 1});
    const auto phi = system.addField({.name = "background", .space = space, .components = 1});
    system.addOperator("mass");
    system.setup();
    const auto& mesh = system.meshAccess();
    auto left = material(10, {{{.125, 0, 0}, {.25, 0, 0}, {.125, .125, 0}}});
    auto right = material(20, {{{.5, 0, 0}, {.75, 0, 0}, {.5, .125, 0}}});
    left.interface_edges[0] = right.interface_edges[0] = 0;
    const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, std::array{left, right});
    const auto& source = cut.domain.request();
    const auto configure = [&](auto& req) {
        req.generated_domain_id = source.generated_domain_id;
        req.source = source.source;
        req.source_value_revision = source.source.value_revision;
        req.isovalue = source.isovalue;
        req.tolerance = source.tolerance;
        req.frame = source.frame;
        req.mesh_geometry_revision = source.mesh_geometry_revision;
        req.mesh_topology_revision = source.mesh_topology_revision;
        req.ownership_revision = source.ownership_revision;
        req.quadrature_policy_key = source.quadrature_policy_key;
        req.coefficient_classification_policy = source.coefficient_classification_policy;
        req.interface_marker = source.interface_marker;
        req.boundary_marker = wall_marker;
        req.quadrature_order = source.quadrature_order;
    };
    interfaces::GeneratedInterfaceBoundaryIntersectionRequest contact_req;
    configure(contact_req);
    const auto contacts = interfaces::buildGeneratedInterfaceBoundaryIntersectionDomain(contact_req, cut.domain, mesh);
    interfaces::GeneratedActiveBoundaryScalarField level_set;
    level_set.value_at_node = [&](GlobalIndex node) { return cut.evaluator.value(0, mesh.getNodeCoordinates(node), {}); };
    level_set.value_in_cell = [&](MeshIndex cell, const Point& xi) { return cut.evaluator.value(cell, xi, {}); };
    std::vector<interfaces::GeneratedActiveBoundaryDomain> walls;
    for (const auto side : {Side::Negative, Side::Positive}) {
        interfaces::GeneratedActiveBoundaryRequest wall_req;
        configure(wall_req);
        wall_req.side = side;
        walls.push_back(interfaces::buildGeneratedActiveBoundaryDomain(wall_req, cut.domain, contacts, mesh, level_set));
    }
    const auto context = std::make_shared<assembly::CutIntegrationContext>();
    context->addLevelSetGeometrySnapshot(
        interfaces::buildLevelSetGeometrySnapshot(cut.domain, {contacts}, walls, mesh, {}, cut.evaluator));
    const auto layout = std::make_shared<PlanarMaterialP1Layout>(buildPlanarMaterialP1Layout(cut, mesh));
    const auto maps = std::make_shared<assembly::CutFieldDofMaps>();
    systems::buildPlanarMaterialP1Field(layout, cut, mesh, 1).registerMaps(*maps, u);
    context->setFieldDofMaps(maps);
    system.setCutIntegrationContext(context);
    system.setup();
    const auto constrained = [&](FieldId field, int marker) {
        constraints::AffineConstraints out;
        constraints::StrongDirichletConstraint wall(field, wall_marker, forms::FormExpr::constant(1.), 0, {}, marker);
        wall.apply(system, out);
        out.close();
        return out;
    };
    const auto wet = constrained(u, walls[0].marker());
    EXPECT_EQ(wet.numConstraints(), 4u);
    for (const auto id : {10u, 20u}) {
        const auto& rows = layout->volumeRows(0, region(cut, 0, id));
        EXPECT_TRUE(wet.isConstrained(rows[0]));
        EXPECT_TRUE(wet.isConstrained(rows[1]));
        EXPECT_FALSE(wet.isConstrained(rows[2]));
    }
    EXPECT_EQ(constrained(u, walls[1].marker()).numConstraints(), 0u);
    EXPECT_EQ(constrained(phi, walls[1].marker()).numConstraints(), 2u);
}

TEST(PlanarMaterialP1Layout, GhostPenaltyCouplesOnlyRegionsSharingAWetEdgeInterval)
{
    using namespace forms;
    const auto native = meshOf({0, 0, 1, 0, 0, 1, 1, 1}, {0, 1, 2, 3, 2, 1});
    assembly::MeshAccess mesh(*native);
    const auto a = material(10, {{{.125, .75, 0}, {.3125, .75, 0}, {.1875, .9375, 0}}});
    const auto b = material(20, {{{.6875, .125, 0}, {.9375, .125, 0}, {.8125, .375, 0}}});
    const auto island = material(30, {{{.125, .125, 0}, {.25, .125, 0}, {.125, .25, 0}}});
    const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, std::array{a, b, island});
    const auto layout = std::make_shared<PlanarMaterialP1Layout>(buildPlanarMaterialP1Layout(cut, mesh));
    const auto field = systems::buildPlanarMaterialP1Field(layout, cut, mesh, 1);
    const auto maps = std::make_shared<assembly::CutFieldDofMaps>();
    field.registerMaps(*maps);
    assembly::CutIntegrationContext context;
    const auto marker = cut.domain.marker();
    assembly::CutFacetSetHandle handle{.marker = marker, .side = geometry::CutIntegrationSide::Negative};
    mesh.forEachInteriorFace([&](auto face, auto, auto) { handle.facets.push_back(face); });
    ASSERT_EQ(handle.facets.size(), 1u);
    context.addFacetSetHandle(handle);
    context.setFieldDofMaps(maps);
    spaces::H1Space space(ElementType::Triangle3, 1);
    const auto trial = TrialFunction(space, "p"), test = TestFunction(space, "q");
    const auto integrand = inner(jump(grad(trial)), jump(grad(test)));
    FormKernel penalty(FormCompiler().compileBilinear(cutAdjacentFacetIntegral(integrand, marker, CutVolumeSide::Negative)));
    assembly::StandardAssembler assembler;
    assembler.setCutIntegrationContext(&context);
    assembler.setDofMap(field.handler->getDofMap());
    assembly::DenseSystemView out(layout->numRows());
    const auto result = assembler.assembleInteriorFaces(mesh, space, space, penalty, out, nullptr, marker, handle.side);
    ASSERT_TRUE(result.success);
    const auto& lower_a = layout->volumeRows(0, region(cut, 0, 10));
    const auto& lower_b = layout->volumeRows(0, region(cut, 0, 20));
    for (const auto id : {10u, 20u}) {
        const auto& lower = layout->volumeRows(0, region(cut, 0, id));
        const auto& upper = layout->volumeRows(1, region(cut, 1, id));
        // Each outer vertex hat has gradient jump (-1,-1) on the sqrt(2) facet.
        EXPECT_NEAR(out.getMatrixEntry(lower[0], lower[0]), 2 * std::sqrt(2.), 1.e-12);
        EXPECT_NEAR(out.getMatrixEntry(lower[0], upper[0]), 2 * std::sqrt(2.), 1.e-12);
        EXPECT_NEAR(out.getMatrixEntry(upper[0], upper[0]), 2 * std::sqrt(2.), 1.e-12);
    }
    for (const auto i : lower_a)
        for (const auto j : lower_b)
            EXPECT_DOUBLE_EQ(out.getMatrixEntry(i, j), 0.);
    for (const auto row : layout->volumeRows(0, region(cut, 0, 30))) {
        for (GlobalIndex j = 0; j < layout->numRows(); ++j) {
            EXPECT_DOUBLE_EQ(out.getMatrixEntry(row, j), 0.);
            EXPECT_DOUBLE_EQ(out.getMatrixEntry(j, row), 0.);
        }
    }
    handle.side = geometry::CutIntegrationSide::Positive;
    context.addFacetSetHandle(handle);
    FormKernel dry_penalty(FormCompiler().compileBilinear(
        cutAdjacentFacetIntegral(integrand, marker, CutVolumeSide::Positive)));
    assembly::DenseSystemView dry(layout->numRows());
    ASSERT_TRUE(assembler.assembleInteriorFaces(mesh, space, space, dry_penalty, dry, nullptr, marker, handle.side).success);
    for (GlobalIndex i = 0; i < layout->numRows(); ++i)
        for (GlobalIndex j = 0; j < layout->numRows(); ++j)
            EXPECT_DOUBLE_EQ(dry.getMatrixEntry(i, j), 0.);
}

TEST(PlanarMaterialP1Layout, SystemSetupRebuildsTheRestrictedFieldAlongsideABackgroundField)
{
    const auto native = meshOf({0, 0, 1, 0, 0, 1}, {0, 1, 2});
    systems::FESystem system(native);
    const auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    const auto pressure = system.addField({.name = "p", .space = space, .components = 1});
    const auto phi = system.addField({.name = "phi", .space = space, .components = 1});
    system.addOperator("mass");
    system.addCutVolumeKernel("mass", request().interface_marker, geometry::CutIntegrationSide::Negative,
                              pressure, std::make_shared<assembly::MassKernel>(1.));
    system.addCellKernel("mass", phi, std::make_shared<assembly::MassKernel>(1.));
    system.setup();
    const auto a = material(11, {{{.0625, .125, 0}, {.3125, .125, 0}, {.0625, .375, 0}}});
    const auto b = material(12, {{{.5, .125, 0}, {.75, .125, 0}, {.5, .375, 0}}});
    for (const auto& pieces : {std::vector{a, b}, std::vector{a}}) {
        const bool trial = pieces.size() == 1;
        if (trial)
            system.beginCutIntegrationContextTransaction();
        auto req = request(pieces.size());
        const auto& mesh = system.meshAccess();
        const auto cut = interfaces::buildPlanarMaterialCut(req, mesh, pieces);
        const auto layout = std::make_shared<PlanarMaterialP1Layout>(buildPlanarMaterialP1Layout(cut, mesh));
        auto field = systems::buildPlanarMaterialP1Field(layout, cut, mesh, 1);
        auto maps = std::make_shared<assembly::CutFieldDofMaps>();
        field.registerMaps(*maps, pressure);
        auto context = std::make_shared<assembly::CutIntegrationContext>();
        context->addLevelSetGeometrySnapshot(
            interfaces::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator));
        context->setFieldDofMaps(maps);
        system.setCutIntegrationContext(context);
        assembly::DenseSystemView stale(9);
        EXPECT_THROW((void)system.assembleMass({}, stale), std::exception);
        if (trial) {
            systems::SetupOptions trial_options;
            trial_options.assembly_options.num_threads = 2;
            system.setup(trial_options);
        } else {
            EXPECT_TRUE(system.rebindCutFieldLayout());
        }
        EXPECT_FALSE(system.rebindCutFieldLayout());
        const auto n = layout->numRows();
        EXPECT_EQ(system.fieldDofHandler(pressure).getNumDofs(), n);
        EXPECT_EQ(system.fieldDofOffset(phi), n);
        EXPECT_EQ(system.dofHandler().getNumDofs(), n + 3);
        assembly::DenseSystemView matrix(n + 3);
        ASSERT_TRUE(system.assembleMass({}, matrix).success);
        std::vector<Real> expected(static_cast<std::size_t>(n * n), 0.);
        for (const auto& o : cut.overlaps) {
            const auto& rows = layout->volumeRows(0, o.target_region);
            const auto block = interfaces::planarMaterialP1Transfer(o, 2);
            for (std::size_t i = 0; i < 3; ++i)
                for (std::size_t j = 0; j < 3; ++j)
                    expected[static_cast<std::size_t>(rows[i] * n + rows[j])] +=
                        block.receiving_mass[3 * i + j];
        }
        for (GlobalIndex i = 0; i < n; ++i)
            for (GlobalIndex j = 0; j < n; ++j)
                EXPECT_NEAR(matrix.matrixEntry(i, j), expected[static_cast<std::size_t>(i * n + j)], 1e-14);
        for (GlobalIndex i = 0; i < 3; ++i)
            for (GlobalIndex j = 0; j < 3; ++j)
                EXPECT_NEAR(matrix.matrixEntry(n + i, n + j), i == j ? 1. / 12 : 1. / 24, 1e-14);
        if (trial) {
            system.rollbackCutIntegrationContextTransaction();
            EXPECT_EQ(system.assemblyThreadCount(), 1);
            EXPECT_EQ(system.fieldDofHandler(pressure).getNumDofs(), 6);
            EXPECT_EQ(system.fieldDofOffset(phi), 6);
            EXPECT_EQ(system.dofHandler().getNumDofs(), 9);
            assembly::DenseSystemView restored(9);
            ASSERT_TRUE(system.assembleMass({}, restored).success);
            EXPECT_NEAR(restored.matrixEntry(6, 6), 1. / 12, 1.e-14);
            system.beginCutIntegrationContextTransaction();
            system.setCutIntegrationContext(context);
            systems::SetupOptions invalid;
            invalid.assembler_name = "missing_assembler";
            EXPECT_THROW(system.setup(invalid), std::exception);
            system.rollbackCutIntegrationContextTransaction();
            EXPECT_EQ(system.dofHandler().getNumDofs(), 9);
            EXPECT_FALSE(system.rebindCutFieldLayout());
            assembly::DenseSystemView retried(9);
            ASSERT_TRUE(system.assembleMass({}, retried).success);
            EXPECT_NEAR(retried.matrixEntry(6, 6), 1. / 12, 1.e-14);
        }
    }
}

TEST(PlanarMaterialP1Layout, JoinsOnlyTheTwoSharedVerticesOnStrictlyOverlappingFacetIntervals)
{
    const auto native = meshOf({0, 0, 1, 0, 0, 1, 1, 1}, {0, 1, 2, 1, 3, 2});
    native->set_vertex_gids({75, 99, 42, 30});
    native->set_cell_gids({85, 12});
    assembly::MeshAccess mesh(*native);
    const auto a = material(10, {{{.125, .75, 0}, {.25, .75, 0}, {.125, .875, 0}}});
    const Real eps = std::ldexp(1., -52);
    for (const Real start : {.25 - eps, .25, .25 + eps}) {
        const auto b = material(20, {{{start, 1 - start, 0}, {.375, .625, 0}, {.375, .75, 0}}});
        const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, std::array{a, b});
        const auto layout = buildPlanarMaterialP1Layout(cut, mesh);
        const auto& lower = layout.volumeRows(85, region(cut, 0, 10));
        const auto& upper = layout.volumeRows(12, region(cut, 1, 20));
        const bool joined = start < .25;
        EXPECT_EQ(layout.edgeTraces().connections.size(), joined ? 1u : 0u);
        if (joined) {
            const std::array pair{region(cut, 1, 20), region(cut, 0, 10)};
            EXPECT_TRUE(layout.edgeTraces().connections.at({12, 85}).contains(pair));
        }
        EXPECT_EQ(layout.numRows(), joined ? 4 : 6);
        EXPECT_EQ(lower[1] == upper[0], joined);
        EXPECT_EQ(lower[2] == upper[2], joined);
        EXPECT_NE(lower[0], upper[1]);
        EXPECT_EQ(layout.key(lower[0]), (PlanarMaterialP1Key{75, 85, 0}));
        EXPECT_EQ(layout.key(upper[1]), (PlanarMaterialP1Key{30, 12, 0}));
        EXPECT_EQ(layout.key(lower[1]), (PlanarMaterialP1Key{99, joined ? 12 : 85, 0}));
        EXPECT_EQ(layout.key(upper[2]), (PlanarMaterialP1Key{42, 12, 0}));
        for (GlobalIndex row = 0; row < layout.numRows(); ++row)
            EXPECT_EQ(layout.owner(row), 0);
    }
}

TEST(PlanarMaterialP1Layout, ExactFacetJoinsDistinguishEndpointsThatRoundToTheSamePosition)
{
    const auto native = meshOf({0, 0, 1, 0, 0, 1, 1, 1}, {0, 1, 2, 1, 3, 2});
    assembly::MeshAccess mesh(*native);
    const auto left = material(1, {{{0, 0, 0}, {1, 2, 0}, {0, 1, 0}}});
    const auto identity = [](const auto&, const Point&, const Point& x) { return x; };
    const auto retain = [&](const PlanarMaterialTriangle& t, GlobalIndex parent,
                            std::vector<PlanarMaterialTriangle>& sources) {
        const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, {&t, 1});
        bool rounded_contact = false;
        for (auto piece : cut.mapVertices(mesh, identity)) {
            if (piece.source_parent_global_id != parent)
                continue;
            for (const auto& v : piece.departure)
                rounded_contact |= v == Point{1. / 3, 2. / 3, 0};
            // Keeping only this parent exposes its formerly internal cut edge.
            const auto edge = 100 + 3 * sources.size();
            piece.interface_edges = {edge, edge + 1, edge + 2};
            sources.push_back(std::move(piece));
        }
        EXPECT_TRUE(rounded_contact);
    };
    const auto eps = std::ldexp(1., -60);
    for (auto delta : {-eps, 0., eps}) {
        const auto right = material(2, {{{0, delta, 0}, {2, 0, 0}, {1, 2, 0}}});
        std::vector<PlanarMaterialTriangle> sources;
        retain(left, 0, sources);
        retain(right, 1, sources);
        const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, sources);
        const auto layout = buildPlanarMaterialP1Layout(cut, mesh);
        // On the diagonal the left interval ends at x=1/3 and the right
        // begins at x=(1-delta)/(3-delta). The public endpoints coincide.
        EXPECT_EQ(layout.numRows(), delta > 0 ? 4 : 6);
    }
}

TEST(PlanarMaterialP1Layout, AConnectionOutsideTheOppositeVertexStarKeepsItsTwoRestrictions)
{
    const auto native = meshOf({0, 0, 1, 0, 0, 1, 1, 1}, {0, 1, 2, 1, 3, 2});
    assembly::MeshAccess mesh(*native);
    const auto a = material(10, {{{.125, .75, 0}, {.25, .75, 0}, {.125, .875, 0}}});
    const auto b = material(20, {{{.625, .25, 0}, {.75, .25, 0}, {.625, .375, 0}}});
    const auto bridge = material(30, {{{1, 0, 0}, {1, 1, 0}, {0, 1, 0}}});
    const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, std::array{a, b, bridge});
    const auto layout = buildPlanarMaterialP1Layout(cut, mesh);
    const auto& left = layout.volumeRows(0, region(cut, 0, 10));
    const auto& right = layout.volumeRows(0, region(cut, 0, 20));
    const auto& across = layout.volumeRows(1, region(cut, 1, 30));
    EXPECT_EQ(layout.numRows(), 5);
    EXPECT_NE(left[0], right[0]);
    EXPECT_EQ(layout.key(left[0]), (PlanarMaterialP1Key{0, 0, 0}));
    EXPECT_EQ(layout.key(right[0]), (PlanarMaterialP1Key{0, 0, 1}));
    EXPECT_EQ(left[1], right[1]);
    EXPECT_EQ(left[1], across[0]);
    EXPECT_EQ(left[2], right[2]);
    EXPECT_EQ(left[2], across[2]);
}

TEST(PlanarMaterialP1Layout, CoincidentMeshEdgesWithIndependentVerticesKeepIndependentRows)
{
    const auto native = meshOf({0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1}, {0, 1, 2, 3, 4, 5});
    assembly::MeshAccess mesh(*native);
    const auto a = material(10, {{{.125, .75, 0}, {.25, .75, 0}, {.125, .875, 0}}});
    const auto b = material(20, {{{.125, .875, 0}, {.25, .75, 0}, {.25, .875, 0}}});
    const auto cut = interfaces::buildPlanarMaterialCut(request(), mesh, std::array{a, b});
    const auto layout = buildPlanarMaterialP1Layout(cut, mesh);
    const auto& lower = layout.volumeRows(0, region(cut, 0, 10));
    const auto& upper = layout.volumeRows(1, region(cut, 1, 20));
    EXPECT_EQ(layout.numRows(), 6);
    EXPECT_NE(lower[1], upper[0]);
    EXPECT_NE(lower[2], upper[2]);
}

TEST(PlanarMaterialP1Layout, KeysSurviveARevisedAndReorderedSourceAtAPointContact)
{
    const auto native = meshOf({0, 0, 1, 0, 0, 1}, {0, 1, 2});
    assembly::MeshAccess mesh(*native);
    const Point common{.125, .125, 0};
    auto lower = material(10, {common, {.375, .125, 0}, {.375, .1875, 0}});
    auto upper = material(20, {common, {.25, .25, 0}, {.1875, .375, 0}});
    const auto first = interfaces::buildPlanarMaterialCut(request(1), mesh, std::array{lower, upper});
    const auto layout = buildPlanarMaterialP1Layout(first, mesh);
    std::swap(lower.source_region, upper.source_region);
    const auto next = interfaces::buildPlanarMaterialCut(request(2), mesh, std::array{upper, lower});
    const auto revised = buildPlanarMaterialP1Layout(next, mesh);
    EXPECT_NE(region(first, 0, 10), region(next, 0, 20));
    for (std::uint64_t id : {10u, 20u}) {
        const auto& a = layout.volumeRows(0, region(first, 0, id));
        const auto& b = revised.volumeRows(0, region(next, 0, 30 - id));
        for (std::size_t j = 0; j < 3; ++j) {
            EXPECT_EQ(a[j], b[j]);
            EXPECT_EQ(layout.key(a[j]),
                      (PlanarMaterialP1Key{static_cast<GlobalIndex>(j), 0, id == 10 ? 0u : 1u}));
            EXPECT_EQ(layout.key(a[j]), revised.key(b[j]));
        }
    }
    const auto dry = interfaces::buildPlanarMaterialCut(request(), mesh, {});
    const auto empty = buildPlanarMaterialP1Layout(dry, mesh);
    EXPECT_EQ(empty.numRows(), 0);
    EXPECT_THROW((void)empty.volumeRows(0, dry.domain.volumeRegions().front().stable_id), std::out_of_range);
}

constexpr systems::PlanarMaterialSlotTexts kSlotTexts{
    .rows_label = "rows words",
    .rows_system = "rows system refusal",
    .rows_endpoint = "rows endpoint refusal",
    .rows_support = "rows support refusal",
    .rows_parent = "rows parent refusal",
    .rows_cell_map = "rows cell map refusal",
    .rows_gather_label = "rows gather",
    .rows_check_label = "rows check",
    .rows_record = "rows record refusal",
    .rows_owner = "rows owner refusal",
    .rows_missing = "rows missing refusal",
    .background_label = "background words",
    .background_edge = "background edge refusal",
    .background_gather_label = "background gather",
    .background_check_label = "background check",
    .background_record = "background record refusal",
    .background_slot = "background slot refusal",
    .background_incidence = "background incidence refusal",
    .support_label = "support words",
    .support_mesh = "support mesh refusal",
    .capture_size_label = "size words",
    .capture_size = "size refusal",
    .capture_clock_label = "clock words",
    .capture_clock = "clock refusal",
    .capture_words_label = "snapshot words",
    .capture_layout_label = "snapshot layout words",
    .capture_disagreement = "snapshot disagreement",
    .capture_values_label = "values words",
    .capture_values = "values refusal",
    .slot_index = "slot index refusal",
    .restore_label = "restore words",
    .restore_layout = "restore layout refusal",
    .restore_fields = "restore fields refusal",
    .restore_words_label = "restore agreement",
    .restore_disagreement = "restore disagreement",
    .restore_prepare_label = "prepare words",
    .restore_communicator = "communicator refusal",
    .restore_background = "restore background refusal",
    .restore_allocate_label = "allocate words"};

constexpr systems::PlanarMaterialRegionTexts kRegionTexts{
    .balance = {.agreement = "balance words", .inconsistent = "balance refusal"},
    .stage_refusal = "stage refusal",
    .region_agreement = "region words",
    .layout_agreement = "layout words",
    .stage_agreement = "stage words",
    .field_family = "family refusal",
    .slots = kSlotTexts};

/// One triangle with a one-component and a three-component restricted field, a
/// background unknown and a prescribed field, set up on their nodal maps. The
/// cut holds two regions of the parent; the current context binds its geometry
/// and a background map, and no field.
struct RegionSystem {
    std::shared_ptr<svmp::Mesh> native = meshOf({0, 0, 1, 0, 0, 1}, {0, 1, 2});
    systems::FESystem system{native};
    std::shared_ptr<spaces::H1Space> space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    FieldId scalar = system.addField({.name = "s", .space = space, .components = 1});
    FieldId triple = system.addField(
        {.name = "w", .space = std::make_shared<spaces::ProductSpace>(space, 3), .components = 3});
    FieldId background = system.addField({.name = "phi", .space = space, .components = 1});
    FieldId data = system.addField(
        {.name = "data", .space = space, .components = 1, .source_kind = systems::FieldSourceKind::PrescribedData});
    PlanarMaterialCut cut = interfaces::buildPlanarMaterialCut(
        request(), system.meshAccess(),
        std::array{material(11, {{{.0625, .125, 0}, {.3125, .125, 0}, {.0625, .375, 0}}}),
                   material(12, {{{.5, .125, 0}, {.75, .125, 0}, {.5, .375, 0}}})});
    std::shared_ptr<dofs::DofMap> other = std::make_shared<dofs::DofMap>(1, 0, 0);

    RegionSystem()
    {
        system.addOperator("mass");
        system.addCutVolumeKernel("mass", request().interface_marker, geometry::CutIntegrationSide::Negative,
                                  scalar, std::make_shared<assembly::MassKernel>(1.));
        system.addCellKernel("mass", background, std::make_shared<assembly::MassKernel>(1.));
        system.setup();
        const auto& mesh = system.meshAccess();
        other->setCellDofs(0, std::span<const GlobalIndex>{});
        other->finalize();
        auto maps = std::make_shared<assembly::CutFieldDofMaps>();
        maps->addField(other, {});
        auto context = std::make_shared<assembly::CutIntegrationContext>();
        context->addLevelSetGeometrySnapshot(
            interfaces::buildLevelSetGeometrySnapshot(cut.domain, {}, {}, mesh, {}, cut.evaluator));
        context->setFieldDofMaps(maps);
        system.setCutIntegrationContext(context);
    }

    systems::PlanarMaterialRegion& attachRegion(std::vector<systems::PlanarMaterialRestrictedField> fields)
    {
        auto& region = system.attachment<systems::PlanarMaterialRegion>();
        region = {background, request().interface_marker, request().generated_domain_id, std::move(fields),
                  triple, 2., 1.e-9, kRegionTexts};
        return region;
    }
};

std::string thrownText(const std::function<void()>& call)
{
    try {
        call();
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    return "no std::invalid_argument";
}

TEST(PlanarMaterialRegion, StagePreparationBindsEveryListedFieldOnTheTrajectoryAndKeepsOtherMaps)
{
    RegionSystem r;
    r.attachRegion({{r.scalar, 1}, {r.triple, 3}});
    const auto& mesh = r.system.meshAccess();
    const auto* frozen = r.system.cutIntegrationContext();
    const auto marker = request().interface_marker;
    auto stage = systems::preparePlanarMaterialStage(r.system, r.cut, .5, .5);
    ASSERT_TRUE(stage.layout);
    ASSERT_TRUE(stage.context);
    EXPECT_TRUE(stage.layout->matchesCut(r.cut));
    const auto n = stage.layout->numRows();
    EXPECT_EQ(n, buildPlanarMaterialP1Layout(r.cut, mesh).numRows());
    EXPECT_EQ(n, 6);
    // The trajectory is bound on the new context only.
    ASSERT_TRUE(stage.context->materialTrajectoryBinding(marker));
    EXPECT_EQ(stage.context->materialTrajectoryBinding(marker)->elapsed, .5);
    EXPECT_FALSE(frozen->materialTrajectoryBinding(marker));
    const auto check = [&](const systems::PlanarMaterialStage& prepared) {
        const auto& maps = *prepared.context->fieldDofMaps();
        EXPECT_TRUE(maps.contains(r.other.get()));
        EXPECT_EQ(maps.bindings().size(), 2u);
        EXPECT_FALSE(maps.bindings().contains(r.background));
        for (const auto& [field, components] : {std::pair{r.scalar, 1u}, std::pair{r.triple, 3u}}) {
            SCOPED_TRACE(components);
            const auto& bound = maps.bindings().at(field);
            EXPECT_EQ(bound.components, components);
            EXPECT_EQ(bound.handler->getNumDofs(), static_cast<GlobalIndex>(components) * n);
            EXPECT_EQ(bound.scalar_support.get(), prepared.layout.get());
            // The same maps as the field built directly on the stage's layout.
            const auto direct = systems::buildPlanarMaterialP1Field(prepared.layout, r.cut, mesh, components);
            const auto& base = bound.handler->getDofMap();
            const auto cell = base.getCellDofs(0);
            const auto expected = direct.handler->getDofMap().getCellDofs(0);
            EXPECT_TRUE(std::equal(cell.begin(), cell.end(), expected.begin(), expected.end()));
            assembly::CutFieldDofMaps own;
            direct.registerMaps(own);
            for (const auto& region : r.cut.domain.volumeRegions()) {
                if (region.side != geometry::CutIntegrationSide::Negative || !region.active())
                    continue;
                const auto got = maps.select(&base, region.stable_id)->getCellDofs(0);
                const auto want = own.select(&direct.handler->getDofMap(), region.stable_id)->getCellDofs(0);
                EXPECT_EQ(got.size(), 3u * components);
                EXPECT_TRUE(std::equal(got.begin(), got.end(), want.begin(), want.end()));
            }
        }
    };
    check(stage);
    // Preparing again from the installed stage replaces both bindings.
    r.system.setCutIntegrationContext(stage.context);
    stage = systems::preparePlanarMaterialStage(r.system, r.cut, .5, .5);
    check(stage);
    r.system.setCutIntegrationContext(stage.context);
    EXPECT_TRUE(r.system.rebindCutFieldLayout());
    EXPECT_EQ(r.system.fieldDofHandler(r.scalar).getNumDofs(), n);
    EXPECT_EQ(r.system.fieldDofHandler(r.triple).getNumDofs(), 3 * n);
}

TEST(PlanarMaterialRegion, StagePreparationTakesTheFieldListInItsOrderAndRefusesAnotherCut)
{
    RegionSystem r;
    auto& region = r.attachRegion({{r.triple, 3}});
    auto stage = systems::preparePlanarMaterialStage(r.system, r.cut, .5, .5);
    EXPECT_EQ(stage.context->fieldDofMaps()->bindings().size(), 1u);
    EXPECT_EQ(stage.context->fieldDofMaps()->bindings().at(r.triple).components, 3u);
    region.fields = {{r.triple, 3}, {r.scalar, 1}};
    stage = systems::preparePlanarMaterialStage(r.system, r.cut, .5, .5);
    EXPECT_EQ(stage.context->fieldDofMaps()->bindings().at(r.scalar).components, 1u);

    // The region's texts refuse a cut of another domain or marker, and a system without a cut context.
    const auto prepare = [&] { (void)systems::preparePlanarMaterialStage(r.system, r.cut, .5, .5); };
    region.generated_domain_id = "another";
    EXPECT_EQ(thrownText(prepare), "stage refusal");
    region.generated_domain_id = request().generated_domain_id;
    ++region.interface_marker;
    EXPECT_EQ(thrownText(prepare), "stage refusal");
    --region.interface_marker;
    const auto installed = r.system.cutIntegrationContext();
    r.system.setCutIntegrationContext(nullptr);
    EXPECT_EQ(thrownText(prepare), "stage refusal");
    ASSERT_NE(installed, nullptr);

    systems::FESystem bare(r.native);
    bare.addField({.name = "s", .space = r.space, .components = 1});
    EXPECT_EQ(thrownText([&] { (void)systems::preparePlanarMaterialStage(bare, r.cut, .5, .5); }),
              "planar material stage requires the system's material region");
}

TEST(PlanarMaterialRegion, RestrictedFieldComponentValuesReadEachRowsComponentsOfAListedField)
{
    RegionSystem r;
    r.attachRegion({{r.scalar, 1}, {r.triple, 3}});
    const auto stage = systems::preparePlanarMaterialStage(r.system, r.cut, .5, .5);
    r.system.setCutIntegrationContext(stage.context);
    ASSERT_TRUE(r.system.rebindCutFieldLayout());
    const auto n = static_cast<std::size_t>(stage.layout->numRows());
    auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    ASSERT_TRUE(factory);
    auto vector = factory->createVector(r.system.dofHandler().getNumDofs());
    vector->set(-1.);
    const auto& map = r.system.fieldMap();
    const auto index = [&](FieldId field) { return static_cast<std::size_t>(map.getFieldIndex(r.system.fieldRecord(field).name)); };
    const auto value = [](FieldId field, std::size_t row, std::size_t c) { return 1000. * field + 10. * row + c; };
    auto values = vector->localSpan();
    for (const auto& [field, components] : {std::pair{r.scalar, 1u}, std::pair{r.triple, 3u}})
        for (std::size_t row = 0; row < n; ++row)
            for (LocalIndex c = 0; c < components; ++c)
                values[static_cast<std::size_t>(map.componentToGlobal(index(field), c, static_cast<GlobalIndex>(row)))] =
                    value(field, row, c);
    const systems::CollectiveCommunicator serial;
    for (const auto& [field, components] : {std::pair{r.scalar, 1u}, std::pair{r.triple, 3u}}) {
        const auto read = systems::restrictedFieldComponentValues(r.system, vector.get(), field, *stage.layout, serial);
        ASSERT_EQ(read.size(), components * n);
        for (std::size_t row = 0; row < n; ++row)
            for (std::size_t c = 0; c < components; ++c)
                EXPECT_EQ(read[components * row + c], value(field, row, c));
    }
    const auto refusal = "restricted field values require a field of the system's material region";
    EXPECT_EQ(thrownText([&] {
        (void)systems::restrictedFieldComponentValues(r.system, vector.get(), r.background, *stage.layout, serial);
    }), refusal);
    r.system.attachment<systems::PlanarMaterialRegion>().fields.clear();
    EXPECT_EQ(thrownText([&] {
        (void)systems::restrictedFieldComponentValues(r.system, vector.get(), r.scalar, *stage.layout, serial);
    }), refusal);
}

TEST(PlanarMaterialRegion, FieldFamilyCheckAcceptsComponentwiseTriangleP1UnknownsOnly)
{
    RegionSystem r;
    EXPECT_EQ(&systems::planarMaterialFieldCellMap(r.system, r.scalar, 1, "family refusal"),
              &r.system.fieldDofHandler(r.scalar).getDofMap());
    EXPECT_EQ(&systems::planarMaterialFieldCellMap(r.system, r.triple, 3, "family refusal"),
              &r.system.fieldDofHandler(r.triple).getDofMap());
    EXPECT_EQ(&systems::planarMaterialFieldCellMap(r.system, r.background, 1, "family refusal"),
              &r.system.fieldDofHandler(r.background).getDofMap());
    for (const auto& [field, components] : {std::pair{r.scalar, 3u}, std::pair{r.triple, 1u},
                                            std::pair{r.triple, 2u}, std::pair{r.data, 1u}}) {
        SCOPED_TRACE(field);
        EXPECT_EQ(thrownText([&] { (void)systems::planarMaterialFieldCellMap(r.system, field, components, "family refusal"); }),
                  "family refusal");
    }
    systems::FESystem quadratic(r.native);
    const auto p2 = quadratic.addField(
        {.name = "q", .space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 2), .components = 1});
    quadratic.addOperator("mass");
    quadratic.addCellKernel("mass", p2, std::make_shared<assembly::MassKernel>(1.));
    quadratic.setup();
    EXPECT_EQ(thrownText([&] { (void)systems::planarMaterialFieldCellMap(quadratic, p2, 1, "family refusal"); }),
              "family refusal");
}

/// The slots of one history on the region's system: for slot k (the current
/// state, two previous states, the rate and the second rate) a restricted value
/// that is affine in the vertex position, and a distinct value on every other row.
struct SlotHistory {
    std::vector<std::unique_ptr<backends::GenericVector>> vectors;
    systems::PlanarMaterialHistoryClock clock{.step_index = 3, .time = .5, .dt = .125, .dt_prev = .25,
                                              .dt_history = {.25, .125}};

    static Real restricted(std::size_t slot, std::size_t channel, const std::array<Real, 3>& x)
    {
        return 100. * static_cast<Real>(slot) + 10. * static_cast<Real>(channel) + 1. + 2. * x[0] - 3. * x[1];
    }
    static Real other(std::size_t slot, GlobalIndex row) { return -1000. * static_cast<Real>(slot + 1) - Real(row); }

    systems::PlanarMaterialHistorySlots slots() const
    {
        systems::PlanarMaterialHistorySlots result{.rates = true, .clock = clock};
        for (const auto& vector : vectors)
            result.vectors.push_back(vector.get());
        return result;
    }
};

/// The FE row of component c of a field at material row `row` of the installed restricted layout.
GlobalIndex materialRow(const systems::FESystem& system, FieldId field, GlobalIndex row, LocalIndex c = 0)
{
    const auto& map = system.fieldMap();
    return map.componentToGlobal(static_cast<std::size_t>(map.getFieldIndex(system.fieldRecord(field).name)), c, row);
}

/// A history of RegionSystem on its nodal maps, on the region {w (3, transport), s (1)}; s is declared an
/// algebraic endpoint field.
SlotHistory nodalHistory(RegionSystem& r, const backends::BackendFactory& factory)
{
    r.system.attachment<systems::EndpointAlgebraicFields>().algebraic_fields.insert(r.scalar);
    const auto& mesh = r.system.meshAccess();
    const auto n = r.system.dofHandler().getNumDofs();
    SlotHistory history;
    std::vector<GlobalIndex> nodes;
    mesh.getCellNodes(0, nodes);
    for (std::size_t slot = 0; slot < 5; ++slot) {
        std::vector<Real> values(static_cast<std::size_t>(n));
        for (GlobalIndex row = 0; row < n; ++row)
            values[static_cast<std::size_t>(row)] = SlotHistory::other(slot, row);
        for (std::size_t i = 0; i < 3; ++i) {
            const auto x = mesh.getNodeCoordinates(nodes[i]);
            for (std::size_t c = 0; c < 3; ++c)
                values[static_cast<std::size_t>(r.system.fieldDofOffset(r.triple) +
                                                r.system.fieldDofHandler(r.triple).getCellDofs(0)[i + 3 * c])] =
                    SlotHistory::restricted(slot, c, x);
            values[static_cast<std::size_t>(r.system.fieldDofOffset(r.scalar) +
                                            r.system.fieldDofHandler(r.scalar).getCellDofs(0)[i])] =
                SlotHistory::restricted(slot, 3, x);
        }
        history.vectors.push_back(factory.createVector(n));
        systems::assignFeOrderedVectorCollectively(*history.vectors.back(), values, {});
    }
    return history;
}

TEST(PlanarMaterialRegion, RestrictedRowsListEachFieldsComponentsInTheRegionsOrder)
{
    RegionSystem r;
    auto& region = r.attachRegion({{r.triple, 3}, {r.scalar, 1}});
    r.system.attachment<systems::EndpointAlgebraicFields>().algebraic_fields.insert(r.scalar);
    const systems::CollectiveCommunicator serial;
    const auto& mesh = r.system.meshAccess();
    const auto source = buildPlanarMaterialP1Layout(r.cut, mesh);

    // On the nodal maps every material row takes its parent vertex's rows.
    const auto nodal = systems::planarMaterialRestrictedRows(r.system, region, source, r.cut, serial, false);
    ASSERT_EQ(nodal.size(), 6u);
    const auto w = r.system.fieldDofHandler(r.triple).getCellDofs(0);
    const auto s = r.system.fieldDofHandler(r.scalar).getCellDofs(0);
    for (GlobalIndex row = 0; row < source.numRows(); ++row) {
        const auto vertex = static_cast<std::size_t>(source.key(row).vertex_global_id);
        std::vector<GlobalIndex> expected;
        for (std::size_t c = 0; c < 3; ++c)
            expected.push_back(r.system.fieldDofOffset(r.triple) + w[vertex + 3 * c]);
        expected.push_back(r.system.fieldDofOffset(r.scalar) + s[vertex]);
        EXPECT_EQ(nodal[static_cast<std::size_t>(row)], expected);
    }
    EXPECT_EQ(thrownText([&] { (void)systems::planarMaterialRestrictedRows(r.system, region, source, r.cut, serial, true); }),
              "rows support refusal");

    // On the restricted maps each field's components of each row, in the list's order.
    const auto stage = systems::preparePlanarMaterialStage(r.system, r.cut, .5, .5);
    r.system.setCutIntegrationContext(stage.context);
    ASSERT_TRUE(r.system.rebindCutFieldLayout());
    for (const auto& fields : {std::vector<systems::PlanarMaterialRestrictedField>{{r.triple, 3}, {r.scalar, 1}},
                               std::vector<systems::PlanarMaterialRestrictedField>{{r.scalar, 1}, {r.triple, 3}}}) {
        region.fields = fields;
        const auto rows = systems::planarMaterialRestrictedRows(r.system, region, *stage.layout, r.cut, serial, true);
        ASSERT_EQ(rows.size(), static_cast<std::size_t>(stage.layout->numRows()));
        for (GlobalIndex row = 0; row < stage.layout->numRows(); ++row) {
            std::vector<GlobalIndex> expected;
            for (const auto& field : fields)
                for (LocalIndex c = 0; c < field.components; ++c)
                    expected.push_back(materialRow(r.system, field.field, row, c));
            EXPECT_EQ(rows[static_cast<std::size_t>(row)], expected);
        }
    }

    // The region's texts refuse a repeated field and a field other than the transport field that
    // is not an algebraic endpoint field.
    const auto rows = [&] { (void)systems::planarMaterialRestrictedRows(r.system, region, *stage.layout, r.cut, serial, true); };
    region.fields = {{r.triple, 3}, {r.triple, 3}};
    EXPECT_EQ(thrownText(rows), "rows system refusal");
    region.fields = {{r.triple, 3}, {r.scalar, 1}};
    r.system.attachment<systems::EndpointAlgebraicFields>().algebraic_fields.clear();
    EXPECT_EQ(thrownText(rows), "rows endpoint refusal");
    r.system.attachment<systems::EndpointAlgebraicFields>().algebraic_fields.insert(r.scalar);
    EXPECT_NO_THROW(rows());
}

TEST(PlanarMaterialRegion, BackgroundRowKeysIdentifyEveryRowOutsideTheRestrictedFields)
{
    RegionSystem r;
    const auto& region = r.attachRegion({{r.triple, 3}, {r.scalar, 1}});
    const systems::CollectiveCommunicator serial;
    const auto keys = systems::planarMaterialBackgroundRowKeys(r.system, region, serial);
    const auto& map = r.system.fieldMap();
    std::map<GlobalIndex, systems::PlanarMaterialBackgroundKey> by_row;
    for (const auto& [key, row] : keys)
        EXPECT_TRUE(by_row.emplace(row, key).second);
    // Every row of the background field, keyed by the field, the cell and the basis slot.
    const auto phi = r.system.fieldDofHandler(r.background).getCellDofs(0);
    for (std::size_t i = 0; i < phi.size(); ++i) {
        const auto row = map.fieldToGlobal(static_cast<std::size_t>(map.getFieldIndex("phi")), phi[i]);
        ASSERT_TRUE(by_row.contains(row));
        EXPECT_EQ(by_row.at(row), (systems::PlanarMaterialBackgroundKey{static_cast<std::uint64_t>(r.background), 0, i, 0, 0}));
    }
    // No row of a restricted field; every other row.
    for (const auto field : {r.triple, r.scalar})
        for (const auto dof : r.system.fieldDofHandler(field).getCellDofs(0))
            EXPECT_FALSE(by_row.contains(r.system.fieldDofOffset(field) + dof));
    EXPECT_EQ(keys.size(), static_cast<std::size_t>(r.system.dofHandler().getNumDofs()) - 9u - 3u);
}

// G26: the providers of a history packet on the region's material support, and a packet through them.
TEST(PlanarMaterialRegion, HistoryRowKeysIdentifyTheSupportTheMaterialRowsAndEveryOtherRow)
{
    RegionSystem r;
    const auto& region = r.attachRegion({{r.triple, 3}, {r.scalar, 1}});
    r.system.attachment<systems::EndpointAlgebraicFields>().algebraic_fields.insert(r.scalar);
    const systems::CollectiveCommunicator serial;
    const auto& mesh = dynamic_cast<const assembly::MeshAccess&>(r.system.meshAccess());
    const auto stage = systems::preparePlanarMaterialStage(r.system, r.cut, .5, .5);
    r.system.setCutIntegrationContext(stage.context);
    ASSERT_TRUE(r.system.rebindCutFieldLayout());
    const auto identity = systems::planarMaterialHistoryRowIdentity(r.system, region, *stage.layout, r.cut);

    // Every field of the region, algebraic unless it is the transport field.
    EXPECT_EQ(identity.restricted_fields, (std::vector<std::pair<FieldId, bool>>{{r.triple, false}, {r.scalar, true}}));
    // The support's identity: the digest word of the cut's checkpoint.
    EXPECT_EQ(identity.support(),
              std::vector<std::uint64_t>{systems::packPlanarMaterialCheckpoint(r.cut, mesh, serial).back()});
    // Each material row under its layout key, with its restricted rows.
    const auto restricted = identity.restricted_rows();
    const auto rows = systems::planarMaterialRestrictedRows(r.system, region, *stage.layout, r.cut, serial, true);
    ASSERT_EQ(restricted.size(), rows.size());
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const auto& key = stage.layout->key(static_cast<GlobalIndex>(row));
        EXPECT_EQ(restricted[row].first, (std::vector<std::uint64_t>{static_cast<std::uint64_t>(key.vertex_global_id),
                                                                     static_cast<std::uint64_t>(key.anchor_parent_global_id),
                                                                     static_cast<std::uint64_t>(key.anchor_region_index)}));
        EXPECT_EQ(restricted[row].second, rows[row]);
    }
    // Every other row under its background key.
    const auto others = identity.other_rows();
    const auto background = systems::planarMaterialBackgroundRowKeys(r.system, region, serial);
    ASSERT_EQ(others.size(), background.size());
    auto expected = background.begin();
    for (const auto& [key, other] : others) {
        EXPECT_EQ(key, std::vector<std::uint64_t>(expected->first.begin(), expected->first.end()));
        EXPECT_EQ(other, std::vector<GlobalIndex>{expected->second});
        ++expected;
    }

    // A packet through the providers: every slot back by row identity, and the same words again.
    auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    ASSERT_TRUE(factory);
    const auto n = r.system.dofHandler().getNumDofs();
    auto history = timestepping::TimeHistory::allocate(*factory, n, 2, true);
    Real slot = 0;
    history.forEachSlot([&](timestepping::TimeHistorySlot, backends::GenericVector& vector) {
        std::vector<Real> values(static_cast<std::size_t>(n));
        for (GlobalIndex row = 0; row < n; ++row)
            values[static_cast<std::size_t>(row)] = 100. * slot + Real(row) + .25;
        systems::assignFeOrderedVectorCollectively(vector, values, serial);
        slot += 1;
    });
    history.setStepIndex(3);
    history.setTime(.5);
    history.setDt(.125);
    history.setPrevDt(.25);
    history.setDtHistory(std::vector<double>{.25, .125});
    const auto& texts = field_state_test::kPacketTexts;
    const auto words = timestepping::writeTimeHistoryPacket(r.system, history, identity, texts);
    ASSERT_GT(words.size(), 2u);
    EXPECT_EQ(words[1], identity.support().front());
    auto restored = timestepping::readTimeHistoryPacket(r.system, *factory, identity, words, texts);
    EXPECT_EQ(restored.stepIndex(), 3);
    EXPECT_EQ(restored.time(), .5);
    std::vector<std::vector<Real>> written, read;
    history.forEachSlot([&](timestepping::TimeHistorySlot, backends::GenericVector& vector) {
        written.push_back(systems::captureFeOrderedVectorCollectively(vector, serial));
    });
    restored.forEachSlot([&](timestepping::TimeHistorySlot, backends::GenericVector& vector) {
        read.push_back(systems::captureFeOrderedVectorCollectively(vector, serial));
    });
    EXPECT_EQ(read, written);
    EXPECT_EQ(timestepping::writeTimeHistoryPacket(r.system, restored, identity, texts), words);

    // The support refuses a layout that is not the cut's, with the family's text.
    const auto other_cut = interfaces::buildPlanarMaterialCut(request(), mesh, {});
    const auto other_layout = buildPlanarMaterialP1Layout(other_cut, mesh);
    const auto other = systems::planarMaterialHistoryRowIdentity(r.system, region, other_layout, r.cut);
    EXPECT_EQ(thrownText([&] { (void)other.support(); }),
              "material restart requires the system's accepted native cut and layout");
}

TEST(PlanarMaterialRegion, SlotSnapshotCarriesEverySlotToANewSupportByProjectionAndRowIdentity)
{
    // The region's list in both orders: the transport field (three components, with a rate) first, then
    // the algebraic endpoint field, and the reverse.
    for (const bool transport_first : {true, false}) {
        SCOPED_TRACE(transport_first);
        const std::size_t w = transport_first ? 0 : 1, s = 1 - w;
        RegionSystem r;
        const auto& region = transport_first ? r.attachRegion({{r.triple, 3}, {r.scalar, 1}})
                                              : r.attachRegion({{r.scalar, 1}, {r.triple, 3}});
        auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
        ASSERT_TRUE(factory);
        const auto history = nodalHistory(r, *factory);
        const auto& mesh = r.system.meshAccess();
        const auto source = buildPlanarMaterialP1Layout(r.cut, mesh);
        const auto n_source = r.system.dofHandler().getNumDofs();
        const auto background = systems::planarMaterialBackgroundRowKeys(r.system, region, {});

        const auto accepted = systems::capturePlanarMaterialSlots(r.system, history.slots(), region, source, r.cut);
        const auto candidate = systems::capturePlanarMaterialSlots(r.system, history.slots(), region, source, r.cut,
                                                                   systems::PlanarMaterialSourceSlot::CandidateEndpoint);
        for (GlobalIndex row = 0; row < source.numRows(); ++row) {
            const auto x = mesh.getNodeCoordinates(source.key(row).vertex_global_id);
            for (LocalIndex c = 0; c < 3; ++c) {
                // An accepted endpoint is previous slot 1; a candidate endpoint is the current slot.
                EXPECT_EQ(accepted.value(w, row, c), SlotHistory::restricted(1, c, x));
                EXPECT_EQ(candidate.value(w, row, c), SlotHistory::restricted(0, c, x));
                // The transport field carries the rate.
                EXPECT_EQ(accepted.rate(w, row, c), std::optional<Real>(SlotHistory::restricted(3, c, x)));
            }
            EXPECT_EQ(accepted.value(s, row, 0), SlotHistory::restricted(1, 3, x));
            // The algebraic endpoint field carries no rate.
            EXPECT_EQ(accepted.rate(s, row, 0), std::nullopt);
        }
        const auto index = [&](std::size_t field, GlobalIndex row, LocalIndex c) {
            try {
                (void)accepted.value(field, row, c);
            } catch (const std::out_of_range& error) {
                return std::string(error.what());
            }
            return std::string("no std::out_of_range");
        };
        EXPECT_EQ(index(2, 0, 0), "slot index refusal");
        EXPECT_EQ(index(w, 0, 3), "slot index refusal");
        EXPECT_EQ(index(s, 0, 1), "slot index refusal");
        EXPECT_EQ(index(w, source.numRows(), 0), "slot index refusal");

        // A new epoch of the same material on its restricted support.
        const auto next = interfaces::buildPlanarMaterialCut(
            request(2), mesh, r.cut.mapVertices(mesh, [](const auto&, const Point&, Point x) { return x; }));
        // The geometry refresh installs the new epoch's snapshot before the stage is prepared.
        auto refreshed = std::make_shared<assembly::CutIntegrationContext>();
        refreshed->addLevelSetGeometrySnapshot(
            interfaces::buildLevelSetGeometrySnapshot(next.domain, {}, {}, mesh, {}, next.evaluator));
        auto maps = std::make_shared<assembly::CutFieldDofMaps>();
        maps->addField(r.other, {});
        refreshed->setFieldDofMaps(maps);
        r.system.setCutIntegrationContext(refreshed);
        const auto stage = systems::preparePlanarMaterialStage(r.system, next, .5, .5);
        r.system.setCutIntegrationContext(stage.context);
        ASSERT_TRUE(r.system.rebindCutFieldLayout());
        const auto n = r.system.dofHandler().getNumDofs();
        ASSERT_NE(n, n_source);
        std::vector<std::unique_ptr<backends::GenericVector>> receiving;
        std::optional<systems::PlanarMaterialHistoryClock> clock;
        bool rates = false;
        const auto allocate = [&](const systems::PlanarMaterialHistoryClock& carried, bool carried_rates) {
            clock = carried;
            rates = carried_rates;
            receiving.clear();
            std::vector<backends::GenericVector*> slots;
            for (std::size_t slot = 0; slot < 5; ++slot) {
                receiving.push_back(factory->createVector(n));
                slots.push_back(receiving.back().get());
            }
            return slots;
        };
        systems::restorePlanarMaterialSlots(accepted, source, *stage.layout, next, r.system, *factory, allocate, 3);
        ASSERT_TRUE(clock);
        EXPECT_EQ(clock->step_index, 3);
        EXPECT_EQ(clock->time, .5);
        EXPECT_EQ(clock->dt, .125);
        EXPECT_EQ(clock->dt_prev, .25);
        EXPECT_EQ(clock->dt_history, (std::vector<double>{.25, .125}));
        EXPECT_TRUE(rates);
        const auto after = systems::planarMaterialBackgroundRowKeys(r.system, region, {});
        ASSERT_EQ(after.size(), background.size());
        for (std::size_t slot = 0; slot < 5; ++slot) {
            SCOPED_TRACE(slot);
            const auto values = systems::captureFeOrderedVectorCollectively(*receiving[slot], {});
            // The other rows move with their identity.
            for (const auto& [key, row] : after)
                EXPECT_EQ(values[static_cast<std::size_t>(row)], SlotHistory::other(slot, background.at(key)));
            for (GlobalIndex row = 0; row < stage.layout->numRows(); ++row) {
                const auto x = mesh.getNodeCoordinates(stage.layout->key(row).vertex_global_id);
                // The receiving current slot is seeded by the accepted endpoint; the second rate's material rows
                // are zero, and so is the rate of the algebraic endpoint field.
                const std::size_t from = slot == 0 ? 1 : slot;
                for (LocalIndex c = 0; c < 3; ++c)
                    EXPECT_NEAR(values[static_cast<std::size_t>(materialRow(r.system, r.triple, row, c))],
                                slot == 4 ? 0. : SlotHistory::restricted(from, c, x), 1e-9);
                EXPECT_NEAR(values[static_cast<std::size_t>(materialRow(r.system, r.scalar, row))],
                            slot >= 3 ? 0. : SlotHistory::restricted(from, 3, x), 1e-9);
            }
        }
        // Receiving slots that do not match the snapshot's are refused.
        EXPECT_EQ(thrownText([&] {
            systems::restorePlanarMaterialSlots(accepted, source, *stage.layout, next, r.system, *factory,
                                                [&](const auto& carried, bool carried_rates) {
                                                    auto slots = allocate(carried, carried_rates);
                                                    slots.pop_back();
                                                    return slots;
                                                },
                                                3);
        }), "the receiving slots do not match the snapshot's slots");
        // A source layout other than the captured one is refused with the region's text.
        const auto other_source = buildPlanarMaterialP1Layout(next, mesh);
        EXPECT_EQ(thrownText([&] {
            systems::restorePlanarMaterialSlots(accepted, other_source, *stage.layout, next, r.system, *factory, allocate, 3);
        }), "restore layout refusal");
    }
}

TEST(PlanarMaterialRegion, SlotSnapshotRefusesFewSlotsAnInvalidClockAndNonfiniteValues)
{
    RegionSystem r;
    const auto& region = r.attachRegion({{r.triple, 3}, {r.scalar, 1}});
    auto factory = backends::BackendFactory::create(backends::BackendKind::Eigen);
    ASSERT_TRUE(factory);
    const auto history = nodalHistory(r, *factory);
    const auto source = buildPlanarMaterialP1Layout(r.cut, r.system.meshAccess());
    const auto capture = [&](const systems::PlanarMaterialHistorySlots& slots) {
        return thrownText([&] { (void)systems::capturePlanarMaterialSlots(r.system, slots, region, source, r.cut); });
    };
    EXPECT_EQ(capture(history.slots()), "no std::invalid_argument");
    // One previous slot only; a rate without a second rate.
    auto slots = history.slots();
    slots.clock.dt_history = {.25};
    slots.vectors.erase(slots.vectors.begin() + 2);
    EXPECT_EQ(capture(slots), "size refusal");
    slots = history.slots();
    slots.vectors.pop_back();
    EXPECT_EQ(capture(slots), "size refusal");
    // The last accepted interval is not the previous step.
    slots = history.slots();
    slots.clock.dt_history = {.125, .125};
    EXPECT_EQ(capture(slots), "clock refusal");
    // A restricted value that is not finite.
    slots = history.slots();
    auto values = systems::captureFeOrderedVectorCollectively(*history.vectors[1], {});
    values[static_cast<std::size_t>(r.system.fieldDofOffset(r.scalar) + r.system.fieldDofHandler(r.scalar).getCellDofs(0)[0])] =
        std::numeric_limits<Real>::quiet_NaN();
    auto nonfinite = factory->createVector(r.system.dofHandler().getNumDofs());
    systems::assignFeOrderedVectorCollectively(*nonfinite, values, {});
    slots.vectors[1] = nonfinite.get();
    EXPECT_EQ(capture(slots), "values refusal");
}
} // namespace
} // namespace svmp::FE::dofs
#endif
