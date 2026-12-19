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

#include <algorithm>
#include <functional>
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

constexpr systems::PlanarMaterialRegionTexts kRegionTexts{
    .balance = {.agreement = "balance words", .inconsistent = "balance refusal"},
    .stage_refusal = "stage refusal",
    .region_agreement = "region words",
    .layout_agreement = "layout words",
    .stage_agreement = "stage words",
    .field_family = "family refusal"};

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
} // namespace
} // namespace svmp::FE::dofs
#endif
