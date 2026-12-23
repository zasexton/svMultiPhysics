/**
 * @file test_LevelSetGeometry.cpp
 * @brief Typed domains of a bound level-set geometry use the stable generated markers
 */

#include <gtest/gtest.h>

#include "Analysis/ConstraintRangeCertificate.h"
#include "Assembly/CutIntegrationContext.h"
#include "Assembly/GlobalSystemView.h"
#include "Constraints/AffineConstraints.h"
#include "Constraints/ConstraintPlan.h"
#include "Constraints/DirichletBC.h"
#include "Constraints/MultiPointConstraint.h"
#include "Core/FEConfig.h"
#include "Forms/FormExpr.h"
#include "Forms/IntegrationDomain.h"
#include "Forms/Vocabulary.h"
#include "Interfaces/GeneratedActiveBoundaryDomain.h"
#include "Interfaces/GeneratedInterfaceBoundaryIntersectionDomain.h"
#include "Interfaces/LevelSetInterfaceDomain.h"
#include "LevelSet/LevelSetGeometry.h"
#include "Spaces/H1Space.h"
#include "Spaces/ProductSpace.h"
#include "Systems/FESystem.h"
#include "Systems/FormsInstaller.h"
#include "Systems/FunctionalFormEvaluator.h"
#include "Systems/SystemCollectives.h"
#include "Systems/SystemManifest.h"
#include "Tests/Support/QuadCutSnapshotFixture.h"
#include "Tests/Unit/Forms/FormsTestHelpers.h"

#if SVMP_FE_WITH_MESH
#include "Interfaces/PlanarMaterialCut.h"
#include "LevelSet/LevelSetGeometryService.h"
#include "Mesh/Core/MeshBase.h"
#include "Mesh/Fields/MeshFields.h"
#include "Mesh/Mesh.h"
#include "Tests/Unit/Systems/TraceMultiplierTestMeshes.h"
#endif

#if FE_HAS_EIGEN
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <stdexcept>
#include <vector>

namespace svmp::FE::level_set::test {
namespace {

using forms::CutVolumeSide;
using forms::FormExpr;

struct GeometrySystem {
    std::shared_ptr<forms::test::SingleTetraMeshAccess> mesh{
        std::make_shared<forms::test::SingleTetraMeshAccess>()};
    std::shared_ptr<spaces::H1Space> scalar{
        std::make_shared<spaces::H1Space>(ElementType::Tetra4, 1)};
    std::shared_ptr<spaces::ProductSpace> vector{
        std::make_shared<spaces::ProductSpace>(scalar, 3)};
    std::unique_ptr<systems::FESystem> system{};
    FieldId phi{INVALID_FIELD_ID};
    FieldId u{INVALID_FIELD_ID};

    GeometrySystem()
    {
        system = std::make_unique<systems::FESystem>(mesh);
        u = system->addField(systems::FieldSpec{.name = "u", .space = vector, .components = 3});
        phi = system->addField(systems::FieldSpec{.name = "phi", .space = scalar, .components = 1});
    }
};

TEST(LevelSetGeometry, BindResolvesTheStableGeneratedInterfaceMarker)
{
    GeometrySystem s;
    const auto G = LevelSetGeometry::bind(
        *s.system, {.level_set_field_name = "phi", .domain_id = "drop", .isovalue = 0.25});
    interfaces::GeneratedInterfaceMarkerKey key{};
    key.source = interfaces::LevelSetInterfaceSource::fromField(s.phi);
    key.domain_id = "drop";
    key.isovalue = 0.25;
    key.requested_marker = -1;
    EXPECT_EQ(G.levelSetField(), s.phi);
    EXPECT_EQ(G.interfaceMarker(), interfaces::stableGeneratedInterfaceMarker(key));
    EXPECT_EQ(G.interface().marker(), G.interfaceMarker());

    // By field id, and with an explicit marker.
    const auto by_id = LevelSetGeometry::bind(*s.system, {.level_set_field = s.phi, .domain_id = "drop", .isovalue = 0.25});
    EXPECT_EQ(by_id.interfaceMarker(), G.interfaceMarker());
    const auto explicit_marker =
        LevelSetGeometry::bind(*s.system, {.level_set_field = s.phi, .domain_id = "drop", .interface_marker = 12});
    EXPECT_EQ(explicit_marker.interfaceMarker(), 12);
}

TEST(LevelSetGeometry, BindRejectsUnknownOrVectorFieldsAndMissingDomainIds)
{
    GeometrySystem s;
    EXPECT_THROW((void)LevelSetGeometry::bind(*s.system, {.level_set_field_name = "psi", .domain_id = "drop"}),
                 std::invalid_argument);
    EXPECT_THROW((void)LevelSetGeometry::bind(*s.system, {.level_set_field = s.u, .domain_id = "drop"}),
                 std::invalid_argument);
    EXPECT_THROW((void)LevelSetGeometry::bind(*s.system, {.level_set_field = s.phi}), std::invalid_argument);
}

TEST(LevelSetGeometry, SideDomainsUseTheInterfaceMarkerAndSide)
{
    GeometrySystem s;
    const auto G = LevelSetGeometry::bind(*s.system, {.level_set_field = s.phi, .domain_id = "drop"});
    for (const auto side : {CutVolumeSide::Negative, CutVolumeSide::Positive}) {
        const auto L = G.side(side);
        EXPECT_EQ(L.side(), side);
        EXPECT_EQ(L.volume(), forms::VolumeDomain::cut(G.interfaceMarker(), side));
        EXPECT_EQ(L.interface(), forms::InterfaceDomain(G.interfaceMarker()));
        EXPECT_EQ(L.cutFacets(), forms::FacetDomain::cutAdjacent(G.interfaceMarker(), side));
    }
}

TEST(LevelSetGeometry, OutwardNormalIsTheRuleNormalFlippedOnThePositiveSide)
{
    GeometrySystem s;
    const auto G = LevelSetGeometry::bind(*s.system, {.level_set_field = s.phi, .domain_id = "drop"});
    const auto n = FormExpr::normal();
    EXPECT_EQ(systems::formExprTreeHash(G.side(CutVolumeSide::Negative).outwardNormal()),
              systems::formExprTreeHash(n));
    EXPECT_EQ(systems::formExprTreeHash(G.side(CutVolumeSide::Positive).outwardNormal()),
              systems::formExprTreeHash(-n));
    EXPECT_EQ(G.side(CutVolumeSide::Positive).outwardNormal().toString(), (-n).toString());
}

TEST(LevelSetGeometry, ContactLineUsesTheStableIntersectionMarker)
{
    GeometrySystem s;
    const auto G = LevelSetGeometry::bind(*s.system, {.level_set_field = s.phi, .domain_id = "drop", .isovalue = 0.0});
    interfaces::GeneratedInterfaceBoundaryIntersectionMarkerKey key{};
    key.source = interfaces::LevelSetInterfaceSource::fromField(s.phi);
    key.domain_id = "drop";
    key.isovalue = 0.0;
    key.interface_marker = G.interfaceMarker();
    key.boundary_marker = 4;
    key.requested_marker = -1;
    EXPECT_EQ(G.contactLineKey(4).stableKey(), key.stableKey());
    const auto CL = G.contactLine(4);
    EXPECT_EQ(CL.marker(), interfaces::stableGeneratedInterfaceBoundaryIntersectionMarker(key));
    EXPECT_EQ(CL.wallBoundaryMarker(), 4);
    EXPECT_EQ(G.side(CutVolumeSide::Negative).contactLine(4), CL);
    key.requested_marker = 77;
    EXPECT_EQ(G.contactLine(4, 77).marker(),
              interfaces::stableGeneratedInterfaceBoundaryIntersectionMarker(key));
}

TEST(LevelSetGeometry, WettedBoundaryIsTheGeneratedActiveSubsetOfTheSide)
{
    GeometrySystem s;
    const auto G = LevelSetGeometry::bind(*s.system, {.level_set_field = s.phi, .domain_id = "drop"});
    for (const auto side : {CutVolumeSide::Negative, CutVolumeSide::Positive}) {
        const auto L = G.side(side);
        interfaces::GeneratedActiveBoundaryMarkerKey key;
        key.source = interfaces::LevelSetInterfaceSource::fromField(s.phi);
        key.domain_id = "drop";
        key.isovalue = 0.0;
        key.interface_marker = G.interfaceMarker();
        key.boundary_marker = 2;
        key.side = side == CutVolumeSide::Negative ? geometry::CutIntegrationSide::Negative
                                                   : geometry::CutIntegrationSide::Positive;
        EXPECT_EQ(L.boundaryKey(2).stableKey(), key.stableKey());
        const auto expected = forms::BoundaryDomain::generatedActiveSubset(
            2, interfaces::stableGeneratedActiveBoundaryMarker(key));
        EXPECT_EQ(L.boundary(2), expected);
    }
    EXPECT_NE(G.side(CutVolumeSide::Negative).boundary(2), G.side(CutVolumeSide::Positive).boundary(2));
}

TEST(LevelSetGeometry, DomainsGiveTheSameFormsAsMarkersWrittenByHand)
{
    GeometrySystem s;
    const auto G = LevelSetGeometry::bind(*s.system, {.level_set_field = s.phi, .domain_id = "drop"});
    const auto L = G.side(CutVolumeSide::Positive);
    const auto v = forms::TestField(s.u, *s.vector, "v");
    const auto u = forms::StateField(s.u, *s.vector, "u");
    const auto integrand = forms::inner(L.outwardNormal(), v);
    const int m = G.interfaceMarker();
    EXPECT_EQ(systems::formExprTreeHash(integrand.dI(L.interface())),
              systems::formExprTreeHash(integrand.dI(m)));
    EXPECT_EQ(systems::formExprTreeHash(forms::inner(u, v).dx(L.volume())),
              systems::formExprTreeHash(forms::inner(u, v).dCutVolume(m, CutVolumeSide::Positive)));
    const auto CL = G.contactLine(4);
    EXPECT_EQ(systems::formExprTreeHash(integrand.dL(CL)),
              systems::formExprTreeHash(integrand.dI(CL.marker())));
    const auto W = L.boundary(4);
    EXPECT_EQ(systems::formExprTreeHash(forms::inner(u, v).ds(W)),
              systems::formExprTreeHash(forms::inner(u, v).dExteriorBoundary(
                  forms::ExteriorBoundaryMeasure::generatedActiveSubset(4, W.generatedActiveBoundaryMarker()))));
}

TEST(LevelSetGeometry, CutVolumeRequestPolicyKeyIgnoresProvenance)
{
    ActiveCutVolumeRequest a;
    a.level_set_field_name = "phi";
    a.domain_id = "drop";
    ActiveCutVolumeRequest b = a;
    b.origin = ActiveCutVolumeRequestOrigin::InterfaceBoundary;
    b.equation_type = "fluid";
    b.geometry_tangent_policy_explicit = true;
    EXPECT_EQ(activeCutVolumeRequestPolicyKey({a}), activeCutVolumeRequestPolicyKey({b}));
    b.active_side = LevelSetActiveSide::Positive;
    EXPECT_NE(activeCutVolumeRequestPolicyKey({a}), activeCutVolumeRequestPolicyKey({b}));
    EXPECT_FALSE(hasHighOrderGeneratedInterfaceGeometry({a}));
}

TEST(LevelSetGeometry, CommonCutOrderSetsEveryRuleWithoutItsOwnOrder)
{
    // The interface order the generated domain request resolves from the options.
    const auto interfaceOrder = [](const LevelSetGeneratedInterfaceOptions& options) {
        interfaces::CutInterfaceDomainRequest request{};
        request.quadrature_order = options.quadrature_order;
        request.interface_quadrature_order = options.interface_quadrature_order;
        request.volume_quadrature_order = options.volume_quadrature_order;
        return request.resolvedInterfaceQuadratureOrder();
    };
    for (const int dimension : {2, 3}) {
        SCOPED_TRACE(dimension);
        ActiveCutVolumeRequest request;
        const auto defaults = generatedInterfaceOptionsForActiveCut(request, dimension);
        for (const int order : {2, 4, 6}) {
            request.quadrature_order = order;
            const auto options = generatedInterfaceOptionsForActiveCut(request, dimension);
            EXPECT_EQ(options.volume_quadrature_order, order);
            EXPECT_EQ(interfaceOrder(options), order);
        }

        // An order given for one rule overrides the common order for that rule only.
        request.quadrature_order = 4;
        request.volume_quadrature_order = 3;
        auto options = generatedInterfaceOptionsForActiveCut(request, dimension);
        EXPECT_EQ(options.volume_quadrature_order, 3);
        EXPECT_EQ(interfaceOrder(options), 4);
        request.volume_quadrature_order.reset();
        request.interface_quadrature_order = 5;
        options = generatedInterfaceOptionsForActiveCut(request, dimension);
        EXPECT_EQ(options.volume_quadrature_order, 4);
        EXPECT_EQ(interfaceOrder(options), 5);

        // Without a common order the defaults stand.
        request = ActiveCutVolumeRequest{};
        options = generatedInterfaceOptionsForActiveCut(request, dimension);
        EXPECT_EQ(options.volume_quadrature_order, defaults.volume_quadrature_order);
        EXPECT_EQ(interfaceOrder(options), interfaceOrder(defaults));
    }
}

TEST(LevelSetGeometry, InterfaceRuleTakesTheVolumeOrderInEveryDimension)
{
    // The default 3D interface rule was the one-point (degree 1) polygon rule,
    // which under-integrates the degree-2 coupling terms of P1 fields; both
    // dimensions now default the interface to the volume order.
    ActiveCutVolumeRequest request;
    const auto options_2d = generatedInterfaceOptionsForActiveCut(request, 2);
    const auto options_3d = generatedInterfaceOptionsForActiveCut(request, 3);
    EXPECT_GE(options_3d.volume_quadrature_order, 2);
    EXPECT_EQ(options_3d.interface_quadrature_order, options_3d.volume_quadrature_order);
    EXPECT_EQ(options_3d.interface_quadrature_order, options_2d.interface_quadrature_order);

    request.volume_quadrature_order = 4;
    EXPECT_EQ(generatedInterfaceOptionsForActiveCut(request, 3).interface_quadrature_order, 4);
    request.interface_quadrature_order = 1;
    EXPECT_EQ(generatedInterfaceOptionsForActiveCut(request, 3).interface_quadrature_order, 1);
}

TEST(LevelSetGeometry, ScalarLevelSetFieldIsResolvedWithTheOwnersMessages)
{
    GeometrySystem s;
    EXPECT_EQ(resolveScalarLevelSetField(*s.system, "phi", "Owner: unknown field '", "Owner"), s.phi);
    try {
        (void)resolveScalarLevelSetField(*s.system, "psi", "Owner: unknown field '", "Owner");
        FAIL() << "unknown field accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_EQ(std::string(error.what()), "Owner: unknown field 'psi'");
    }
    try {
        (void)resolveScalarLevelSetField(*s.system, "u", "Owner: unknown field '", "Owner");
        FAIL() << "vector field accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_EQ(std::string(error.what()), "Owner: level-set field 'u' must be scalar");
    }
}

TEST(LevelSetGeometry, GeneratedActiveBoundaryMarkerMustAgreeOverItsOwners)
{
    interfaces::GeneratedActiveBoundaryMarkerKey first{};
    first.source = interfaces::LevelSetInterfaceSource::fromField(FieldId{1});
    first.domain_id = "drop";
    first.interface_marker = 5;
    first.boundary_marker = 2;
    auto second = first;
    second.side = geometry::CutIntegrationSide::Positive;
    const std::vector<std::optional<interfaces::GeneratedActiveBoundaryMarkerKey>> agree{
        std::nullopt, first, first};
    std::vector<std::size_t> asked;
    const auto marker = resolveGeneratedActiveBoundaryMarker(
        2, agree.size(), [&](std::size_t i) { asked.push_back(i); return agree[i]; }, "Owner");
    ASSERT_TRUE(marker.has_value());
    EXPECT_EQ(*marker, interfaces::stableGeneratedActiveBoundaryMarker(first));
    EXPECT_EQ(asked, (std::vector<std::size_t>{0, 1, 2}));
    EXPECT_FALSE(resolveGeneratedActiveBoundaryMarker(
                     2, 1, [](std::size_t) { return std::optional<interfaces::GeneratedActiveBoundaryMarkerKey>{}; },
                     "Owner")
                     .has_value());

    const std::vector<std::optional<interfaces::GeneratedActiveBoundaryMarkerKey>> ambiguous{first, second};
    try {
        (void)resolveGeneratedActiveBoundaryMarker(
            2, ambiguous.size(), [&](std::size_t i) { return ambiguous[i]; }, "Owner");
        FAIL() << "ambiguous owners accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_EQ(std::string(error.what()),
                  "Owner: physical boundary marker 2 is covered by multiple ambiguous unfitted active "
                  "domains; select one explicit active-domain owner");
    }
}

TEST(LevelSetGeometry, WettedBoundaryResolverRegistersTheGeneratedMarkers)
{
    GeometrySystem s;
    const auto resolve = generatedActiveBoundaryResolver(
        *s.system, [](int marker) -> std::optional<int> {
            return marker == 1 ? std::optional<int>(3000007) : std::nullopt;
        });
    EXPECT_FALSE(resolve(2).has_value());
    EXPECT_FALSE(s.system->isGeneratedEmbeddedInterfaceMarkerRegistered(3000007));
    const auto generated = resolve(1);
    ASSERT_TRUE(generated.has_value());
    EXPECT_EQ(*generated, 3000007);
    EXPECT_TRUE(s.system->isGeneratedEmbeddedInterfaceMarkerRegistered(3000007));
}

TEST(LevelSetGeometry, ActiveBoundaryResolverOwnsItsInputsUntilExplicitRegistration)
{
    std::function<std::optional<int>(int)> resolve;
    int expected_marker = -1;
    {
        GeometrySystem source;
        const auto geometry = LevelSetGeometry::bind(*source.system,
            {.level_set_field = source.phi, .domain_id = "owned", .interface_marker = 17});
        std::vector<CutSide> owners{geometry.side(CutVolumeSide::Negative)};
        expected_marker = owners.front().boundary(4).generatedActiveBoundaryMarker();
        resolve = generatedActiveBoundaryResolver(std::move(owners), "Owner", "negative marker");
    }
    auto moved = std::move(resolve);
    EXPECT_EQ(moved(4), expected_marker);
    try {
        (void)moved(-1);
        FAIL() << "negative marker was accepted with an owner";
    } catch (const std::invalid_argument& error) {
        EXPECT_EQ(std::string(error.what()), "negative marker");
    }

    GeometrySystem consumer;
    const auto wetted = generatedActiveBoundaryResolver(*consumer.system, std::move(moved));
    EXPECT_FALSE(consumer.system->isGeneratedEmbeddedInterfaceMarkerRegistered(expected_marker));
    EXPECT_EQ(wetted(4), expected_marker);
    EXPECT_TRUE(consumer.system->isGeneratedEmbeddedInterfaceMarkerRegistered(expected_marker));
}

TEST(LevelSetGeometry, ActiveBoundaryResolverAllowsEmptyAndRepeatedOwnersButRejectsAmbiguity)
{
    const auto empty = generatedActiveBoundaryResolver({}, "Owner", "negative marker");
    EXPECT_FALSE(empty(-1));
    EXPECT_FALSE(empty(4));

    GeometrySystem source;
    const auto geometry = LevelSetGeometry::bind(*source.system,
        {.level_set_field = source.phi, .domain_id = "shared", .interface_marker = 17});
    const auto negative = geometry.side(CutVolumeSide::Negative);
    const auto repeated = generatedActiveBoundaryResolver({negative, negative}, "Owner", "negative marker");
    EXPECT_EQ(repeated(4), negative.boundary(4).generatedActiveBoundaryMarker());
    const auto ambiguous = generatedActiveBoundaryResolver(
        {negative, geometry.side(CutVolumeSide::Positive)}, "Owner", "negative marker");
    try {
        (void)ambiguous(4);
        FAIL() << "ambiguous owners were accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_EQ(std::string(error.what()),
            "Owner: physical boundary marker 4 is covered by multiple ambiguous unfitted active "
            "domains; select one explicit active-domain owner");
    }
}

#if SVMP_FE_WITH_MESH && FE_HAS_EIGEN

// ---------------------------------------------------------------------------
// A standalone cut geometry: an unfitted Poisson problem with a Robin
// condition on a circle or sphere, written with cutGeometry, activeOn and the
// typed measures only (design A, section 2.6).
// ---------------------------------------------------------------------------

constexpr Real kPi = 3.14159265358979323846;

/// The unit square (Triangle3, two per square; Quad4) or the unit cube
/// (Tetra4, six per cube around its main diagonal; Hex8), n cells per side.
std::shared_ptr<svmp::Mesh> unitBoxMesh(svmp::CellFamily family, int n)
{
    const int dim = family == svmp::CellFamily::Triangle || family == svmp::CellFamily::Quad ? 2 : 3;
    const int nz = dim == 3 ? n : 0;
    const auto id = [n](int i, int j, int k) {
        return static_cast<svmp::index_t>((k * (n + 1) + j) * (n + 1) + i);
    };
    std::vector<svmp::real_t> x;
    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j <= n; ++j) {
            for (int i = 0; i <= n; ++i) {
                x.push_back(static_cast<svmp::real_t>(i) / n);
                x.push_back(static_cast<svmp::real_t>(j) / n);
                if (dim == 3) {
                    x.push_back(static_cast<svmp::real_t>(k) / n);
                }
            }
        }
    }
    svmp::CellShape shape{};
    shape.family = family;
    shape.num_corners = family == svmp::CellFamily::Triangle ? 3
                        : family == svmp::CellFamily::Hex    ? 8
                                                             : 4;
    shape.order = 1;
    std::vector<svmp::offset_t> offsets{0};
    std::vector<svmp::index_t> connectivity;
    const auto add = [&](std::initializer_list<svmp::index_t> cell) {
        connectivity.insert(connectivity.end(), cell);
        offsets.push_back(static_cast<svmp::offset_t>(connectivity.size()));
    };
    for (int k = 0; k < std::max(nz, 1); ++k) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const auto c = [&](int a, int b, int d) { return id(i + a, j + b, dim == 3 ? k + d : 0); };
                if (family == svmp::CellFamily::Triangle) {
                    add({c(0, 0, 0), c(1, 0, 0), c(1, 1, 0)});
                    add({c(0, 0, 0), c(1, 1, 0), c(0, 1, 0)});
                } else if (family == svmp::CellFamily::Quad) {
                    add({c(0, 0, 0), c(1, 0, 0), c(1, 1, 0), c(0, 1, 0)});
                } else if (family == svmp::CellFamily::Hex) {
                    add({c(0, 0, 0), c(1, 0, 0), c(1, 1, 0), c(0, 1, 0),
                         c(0, 0, 1), c(1, 0, 1), c(1, 1, 1), c(0, 1, 1)});
                } else {
                    // The six axis paths from (0,0,0) to (1,1,1); a path with
                    // a negative volume swaps its first two steps.
                    constexpr std::array<std::array<int, 3>, 6> paths{
                        {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {1, 0, 2}, {0, 2, 1}, {2, 1, 0}}};
                    for (std::size_t p = 0; p < paths.size(); ++p) {
                        std::array<std::array<int, 3>, 4> v{};
                        for (std::size_t s_ = 1; s_ < 4u; ++s_) {
                            v[s_] = v[s_ - 1];
                            v[s_][static_cast<std::size_t>(paths[p][s_ - 1])] = 1;
                        }
                        if (p >= 3u) {
                            std::swap(v[1], v[2]);
                        }
                        add({c(v[0][0], v[0][1], v[0][2]), c(v[1][0], v[1][1], v[1][2]),
                             c(v[2][0], v[2][1], v[2][2]), c(v[3][0], v[3][1], v[3][2])});
                    }
                }
            }
        }
    }
    auto base = std::make_shared<svmp::MeshBase>();
    base->build_from_arrays(dim, x, offsets, connectivity,
                            std::vector<svmp::CellShape>(offsets.size() - 1u, shape));
    base->finalize();
    return svmp::create_mesh(std::move(base));
}

ElementType linearElement(svmp::CellFamily family)
{
    switch (family) {
    case svmp::CellFamily::Triangle:
        return ElementType::Triangle3;
    case svmp::CellFamily::Quad:
        return ElementType::Quad4;
    case svmp::CellFamily::Tetra:
        return ElementType::Tetra4;
    default:
        return ElementType::Hex8;
    }
}

/// The inclusion {phi < 0}: a circle or sphere of radius 0.31 about a point
/// off the grid, or (hexahedra) the half-cube below a tilted plane.  The cut
/// backends linearize a curved interface in a hexahedron, and the linearized
/// facets are off the trilinear zero set, so hexahedra take a planar cut.
constexpr Real kInclusionRadius = 0.31;

Real inclusionLevelSet(bool planar, int dim, const std::array<Real, 3>& x)
{
    if (planar) {
        return 0.2 * x[0] + 0.1 * x[1] + x[2] - 0.55;
    }
    const std::array<Real, 3> c =
        dim == 2 ? std::array<Real, 3>{0.5013, 0.4987, 0.0} : std::array<Real, 3>{0.5031, 0.4969, 0.5017};
    Real r2 = 0.0;
    for (int d = 0; d < dim; ++d) {
        const auto dx = x[static_cast<std::size_t>(d)] - c[static_cast<std::size_t>(d)];
        r2 += dx * dx;
    }
    return std::sqrt(r2) - kInclusionRadius;
}

Real inclusionMeasure(bool planar, int dim)
{
    return planar ? 0.40
                  : (dim == 2 ? kPi * kInclusionRadius * kInclusionRadius
                              : 4.0 / 3.0 * kPi * kInclusionRadius * kInclusionRadius * kInclusionRadius);
}

/// The exact solution cos(pi x) cos(pi y) cos(pi z), whose flux through the
/// faces of the unit box vanishes, and its gradient.
Real exactT(Real x, Real y, Real z) { return std::cos(kPi * x) * std::cos(kPi * y) * std::cos(kPi * z); }
std::array<Real, 3> exactGradT(Real x, Real y, Real z)
{
    return {-kPi * std::sin(kPi * x) * std::cos(kPi * y) * std::cos(kPi * z),
            -kPi * std::cos(kPi * x) * std::sin(kPi * y) * std::cos(kPi * z),
            -kPi * std::cos(kPi * x) * std::cos(kPi * y) * std::sin(kPi * z)};
}

struct CutPoisson {
    std::shared_ptr<svmp::Mesh> mesh;
    std::unique_ptr<systems::FESystem> system;
    std::shared_ptr<spaces::H1Space> space;
    std::optional<CutGeometry> geometry;
    FieldId phi{INVALID_FIELD_ID};
    FieldId T{INVALID_FIELD_ID};
};

FormExpr scalarCoefficient(std::string name, std::function<Real(Real, Real, Real)> f)
{
    return FormExpr::coefficient(std::move(name), forms::ScalarCoefficient(std::move(f)));
}

/// -k Laplace(T) = f inside the inclusion L = {phi < 0}, k dT/dn + alpha (T - T_inf) = g on its
/// interface (and no flux through the faces of the box), with f and g from the exact solution and
/// the normal of the generated interface, so that T is the exact solution on the cut domain.
CutPoisson buildCutPoisson(svmp::CellFamily family, int n, bool aggregated)
{
    const bool planar = family == svmp::CellFamily::Hex;
    CutPoisson out;
    out.mesh = unitBoxMesh(family, n);
    const int dim = out.mesh->dim();
    out.space = std::make_shared<spaces::H1Space>(linearElement(family), 1);
    out.system = std::make_unique<systems::FESystem>(out.mesh);
    auto& system = *out.system;
    out.phi = system.addField(systems::FieldSpec{
        .name = "phi", .space = out.space, .source_kind = systems::FieldSourceKind::PrescribedData});
    out.T = system.addField(systems::FieldSpec{.name = "T", .space = out.space});
    system.addOperator("op");

    // Linear corners cut simplices and quadrilaterals; hexahedra take the
    // implicit backend, whose cut of a trilinear level set is linearized.
    CutGeometryPolicy policy;
    if (family == svmp::CellFamily::Hex) {
        policy.geometry_mode = GeneratedInterfaceGeometryMode::HighOrderImplicit;
        policy.implicit_cut_backend = ImplicitCutQuadratureBackend::SayeHyperrectangle;
        policy.implicit_cut_fallback_policy = ImplicitCutFallbackPolicy::LinearCorner;
    }
    out.geometry.emplace(
        cutGeometry(system, *out.mesh, {.level_set_field_name = "phi", .domain_id = "inclusion"}, policy));
    const auto L = out.geometry->side(CutVolumeSide::Negative);
    const auto n_out = L.outwardNormal();

    const auto T = forms::StateField(out.T, *out.space, "T");
    const auto s_ = forms::TestField(out.T, *out.space, "s");
    const auto k = FormExpr::constant(2.0);
    const auto alpha = FormExpr::constant(3.0);
    const auto T_inf = FormExpr::constant(0.25);
    const auto T_exact = scalarCoefficient("T_exact", exactT);
    std::vector<FormExpr> grad_components;
    for (int d = 0; d < dim; ++d) {
        grad_components.push_back(scalarCoefficient(
            "dT_exact_" + std::to_string(d),
            [d](Real x, Real y, Real z) { return exactGradT(x, y, z)[static_cast<std::size_t>(d)]; }));
    }
    const auto grad_T_exact = FormExpr::asVector(grad_components);
    const auto f = scalarCoefficient("f", [dim](Real x, Real y, Real z) {
        return 2.0 * static_cast<Real>(dim) * kPi * kPi * exactT(x, y, z);
    });
    const auto g = k * forms::inner(grad_T_exact, n_out) + alpha * (T_exact - T_inf);
    const auto residual = (k * forms::inner(forms::grad(T), forms::grad(s_)) - f * s_).dx(L.volume()) +
                          ((alpha * (T - T_inf) - g) * s_).dI(L.interface());
    (void)systems::installFormulation(system, "op", {out.T}, residual);

    constraints::ConstraintPlan plan(system);
    plan.activeOn({out.T}, L, {.aggregate = aggregated});
    plan.commit();
    system.setup();

    std::vector<Real> phi_at_vertices(out.mesh->n_vertices());
    for (std::size_t v = 0; v < phi_at_vertices.size(); ++v) {
        std::array<Real, 3> x{0.0, 0.0, 0.0};
        for (int d = 0; d < dim; ++d) {
            x[static_cast<std::size_t>(d)] = static_cast<Real>(
                out.mesh->X_ref()[v * static_cast<std::size_t>(dim) + static_cast<std::size_t>(d)]);
        }
        phi_at_vertices[v] = inclusionLevelSet(planar, dim, x);
    }
    std::vector<Real> coefficients(static_cast<std::size_t>(system.fieldDofHandler(out.phi).getNumDofs()), 0.0);
    const auto projection =
        system.projectMeshVertexValuesToFieldCoefficients(out.phi, phi_at_vertices, 1u, coefficients);
    EXPECT_EQ(projection.unassigned_dofs, 0u);
    system.setPrescribedFieldCoefficients(out.phi, coefficients);
    (void)out.geometry->refresh();
    return out;
}

/// One Newton step from the constraint values (the problem is linear).
std::vector<Real> solveCutPoisson(systems::FESystem& system)
{
    const auto n = system.dofHandler().getNumDofs();
    std::vector<Real> state(static_cast<std::size_t>(n), 0.0);
    system.constraints().distribute(state);
    assembly::DenseSystemView out(n);
    out.zero();
    systems::SystemStateView view;
    view.u = state;
    systems::AssemblyRequest request;
    request.op = "op";
    request.want_matrix = true;
    request.want_vector = true;
    request.suppress_constraint_inhomogeneity = true;
    EXPECT_TRUE(system.assemble(request, view, &out, &out).success);
    std::vector<Eigen::Triplet<Real>> entries;
    for (GlobalIndex i = 0; i < n; ++i) {
        for (GlobalIndex j = 0; j < n; ++j) {
            const auto v = out.matrixData()[static_cast<std::size_t>(i * n + j)];
            if (v != Real(0.0)) {
                entries.emplace_back(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j), v);
            }
        }
    }
    Eigen::SparseMatrix<Real> A(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    A.setFromTriplets(entries.begin(), entries.end());
    Eigen::SparseLU<Eigen::SparseMatrix<Real>> lu;
    lu.compute(A);
    EXPECT_EQ(lu.info(), Eigen::Success);
    Eigen::Matrix<Real, Eigen::Dynamic, 1> rhs(static_cast<Eigen::Index>(n));
    for (GlobalIndex i = 0; i < n; ++i) {
        rhs[static_cast<Eigen::Index>(i)] = -out.vectorData()[static_cast<std::size_t>(i)];
    }
    const Eigen::Matrix<Real, Eigen::Dynamic, 1> step = lu.solve(rhs);
    for (GlobalIndex i = 0; i < n; ++i) {
        state[static_cast<std::size_t>(i)] += step[static_cast<Eigen::Index>(i)];
    }
    system.constraints().distribute(state);
    return state;
}

/// The L2 error of T on the inclusion, and the inclusion's measure.
std::array<Real, 2> cutPoissonError(const CutPoisson& problem, const std::vector<Real>& state)
{
    const auto L = problem.geometry->side(CutVolumeSide::Negative);
    const auto e = forms::StateField(problem.T, *problem.space, "T") - scalarCoefficient("T_exact", exactT);
    const std::vector<FormExpr> functionals{(e * e).dx(L.volume()), FormExpr::constant(1.0).dx(L.volume())};
    systems::SystemStateView view;
    view.u = state;
    const auto values =
        systems::evaluateFunctionalForms(*problem.system, functionals, view, systems::CollectiveCommunicator{});
    return {std::sqrt(values[0].value), values[1].value};
}

TEST(CutGeometry, CutPoissonWithARobinInclusionConvergesAtSecondOrder)
{
    struct Case {
        svmp::CellFamily family;
        const char* name;
        std::array<int, 2> n;
    };
    const std::vector<Case> cases{{svmp::CellFamily::Triangle, "Triangle3", {16, 32}},
                                  {svmp::CellFamily::Quad, "Quad4", {16, 32}},
                                  {svmp::CellFamily::Tetra, "Tetra4", {8, 16}},
                                  {svmp::CellFamily::Hex, "Hex8", {6, 12}}};
    for (const auto& [family, name, sizes] : cases) {
        SCOPED_TRACE(name);
        std::array<Real, 2> errors{};
        for (std::size_t m = 0; m < sizes.size(); ++m) {
            // Aggregation on the implicit cut of the hexahedra leaves no
            // degree of freedom of T free (every one becomes a Dirichlet
            // line), so the hexahedra run without it.
            auto problem = buildCutPoisson(family, sizes[m], /*aggregated=*/family != svmp::CellFamily::Hex);
            const auto state = solveCutPoisson(*problem.system);
            const auto [error, measure] = cutPoissonError(problem, state);
            const Real exact_measure = inclusionMeasure(family == svmp::CellFamily::Hex, problem.mesh->dim());
            EXPECT_NEAR(measure, exact_measure, 0.15 * exact_measure);
            errors[m] = error;
            std::cout << "[ cut Poisson " << name << " n=" << sizes[m] << " ] e_T=" << error
                      << " |L|=" << measure << std::endl;
        }
        EXPECT_GT(std::log2(errors[0] / errors[1]), 1.6) << errors[0] << " " << errors[1];
    }
}

TEST(CutGeometry, OrdinaryRefreshInstallsCarriedMaterialAndRestoresTheAcceptedGeometry)
{
    auto base = std::make_shared<svmp::MeshBase>();
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    base->build_from_arrays(2, {0, 0, 1, 0, 0, 1}, {0, 3}, {0, 1, 2}, {tri});
    base->finalize();
    const auto mesh = svmp::create_mesh(std::move(base));
    systems::FESystem system(mesh);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    const auto phi = system.addField(systems::FieldSpec{
        .name = "phi", .space = space, .source_kind = systems::FieldSourceKind::PrescribedData});
    (void)system.addField(systems::FieldSpec{.name = "T", .space = space});
    auto G = cutGeometry(system, *mesh, {.level_set_field_name = "phi", .domain_id = "material"});
    const auto wet = G.side(CutVolumeSide::Negative);
    (void)G.side(CutVolumeSide::Positive);
    system.setup();
    const std::array<Real, 3> phi_values{-1, -1, -1};
    system.setPrescribedFieldCoefficients(phi, std::vector<Real>(phi_values.begin(), phi_values.end()));
    (void)G.refresh();
    const auto accepted = system.cutIntegrationContext()->levelSetGeometrySnapshots().at(0);
    const auto seed = G.service()->captureMaterialSource("material");
    ASSERT_TRUE(seed);
    ASSERT_EQ(seed->domain.volumeRegions().size(), 1u);
    EXPECT_TRUE(seed->domain.volumeRegions().front().full_cell_equivalent);
    auto req = accepted->interfaceDomain().request();
    ++req.source.value_revision;
    interfaces::PlanarMaterialTriangle patch;
    patch.source_region = 7;
    patch.source_parent_global_id = system.meshAccess().getCellGlobalId(0);
    patch.source_coordinates = patch.departure = patch.arrival = {{{.2, 0, 0}, {.4, 0, 0}, {.3, .1, 0}}};
    patch.interface_edges = {0, 41, 42};
    const auto carried = std::make_shared<interfaces::PlanarMaterialCut>(
        interfaces::buildPlanarMaterialCut(req, system.meshAccess(), {&patch, 1}));
    auto transaction = G.service()->beginTransaction();
    G.service()->setMaterialSource("material", carried);
    const auto report = G.refresh();
    const auto snapshot = system.cutIntegrationContext()->levelSetGeometrySnapshots().at(0);
    EXPECT_EQ(report.value_revision, req.source.value_revision);
    EXPECT_EQ(snapshot->interfaceDomain().request().implicit_geometry_mode, "PlanarMaterial");
    EXPECT_NEAR(snapshot->ledger().owned_unpruned_negative_physical_volume, .01, 1e-13);
    const std::vector<forms::FormExpr> integral{forms::FormExpr::constant(1.).dx(wet.volume())};
    std::vector<Real> solution(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0);
    systems::SystemStateView view;
    view.u = solution;
    EXPECT_NEAR(systems::evaluateFunctionalForms(system, integral, view, systems::CollectiveCommunicator{})
                    .at(0)
                    .value,
                .01, 1e-13);
    (void)G.refresh();
    EXPECT_EQ(system.cutIntegrationContext()->levelSetGeometrySnapshots().at(0), snapshot);
    patch.arrival[2][1] = .15;
    const auto stale = std::make_shared<interfaces::PlanarMaterialCut>(
        interfaces::buildPlanarMaterialCut(req, system.meshAccess(), {&patch, 1}));
    EXPECT_THROW(G.service()->setMaterialSource("material", stale), std::invalid_argument);
    const auto from = G.service()->captureMaterialSource("material");
    EXPECT_EQ(from, carried);
    for (const Real dx : {.1, -.05}) {
        const auto move = [&](const auto&) {
            const std::array<Real, 3> displacement{dx, 0, 0};
            return interfaces::PlanarTriangleCoordinates{displacement, displacement, displacement};
        };
        const auto images = from->mapP1Displacement(system.meshAccess(), move);
        if (dx < 0) {
            auto foreign = images;
            ++foreign.front().source_region;
            EXPECT_THROW((void)G.service()->stageMaterialImages(*from, foreign), std::invalid_argument);
            EXPECT_THROW((void)G.service()->stageMaterialImages(*from, {}), std::invalid_argument);
        }
        const auto stage = dx > 0 ? G.service()->stageMaterialDisplacement(*from, move)
                                  : G.service()->stageMaterialImages(*from, images);
        (void)G.refresh();
        EXPECT_EQ(G.service()->captureMaterialSource("material"), stage);
        const auto installed = system.cutIntegrationContext()->levelSetGeometrySnapshots().at(0);
        const auto& regions = installed->interfaceDomain().volumeRegions();
        const auto it = std::find_if(regions.begin(), regions.end(), [](const auto& r) {
            return r.side == geometry::CutIntegrationSide::Negative;
        });
        ASSERT_NE(it, regions.end());
        EXPECT_NEAR(it->centroid[0], .3 + dx, 1e-13);
        EXPECT_NEAR(it->measure, .01, 1e-13);
        EXPECT_GT(stage->domain.request().source.value_revision,
                  from->domain.request().source.value_revision);
    }
    transaction->rollback();
    (void)G.refresh();
    EXPECT_EQ(system.cutIntegrationContext()->levelSetGeometrySnapshots().at(0), accepted);
    EXPECT_NEAR(accepted->ledger().owned_unpruned_negative_physical_volume, .5, 1e-13);
    // A retry has the same outer geometry and source revision as the first
    // trial, but arrives from a different departure chart.
    auto retry = G.service()->beginTransaction();
    auto retry_patch = patch;
    retry_patch.arrival = retry_patch.departure;
    for (auto& x : retry_patch.departure)
        x[0] -= .125;
    const auto retry_cut = std::make_shared<interfaces::PlanarMaterialCut>(
        interfaces::buildPlanarMaterialCut(req, system.meshAccess(), {&retry_patch, 1}));
    G.service()->setMaterialSource("material", retry_cut);
    (void)G.refresh();
    const auto* retry_context = system.cutIntegrationContext();
    EXPECT_EQ(retry_context->levelSetGeometrySnapshots().front()->revision().snapshot_revision_key,
              snapshot->revision().snapshot_revision_key);
    const auto bound = retry_context->withPlanarMaterialTrajectory(*retry_cut, .5, .5);
    system.setCutIntegrationContext(bound);
    const auto transport = forms::FormExpr::meshVelocity().component(0).dx(wet.volume());
    EXPECT_NEAR(systems::evaluateFunctionalForms(system, {&transport, 1}, view, systems::CollectiveCommunicator{})
                    .front().value, .0025, 1e-13);
    retry->rollback();
    auto mismatched_trial = G.service()->beginTransaction();
    ++req.quadrature_policy_key;
    const auto mismatched = std::make_shared<interfaces::PlanarMaterialCut>(
        interfaces::buildPlanarMaterialCut(req, system.meshAccess(), {&patch, 1}));
    G.service()->setMaterialSource("material", mismatched);
    EXPECT_ANY_THROW((void)G.refresh());
    mismatched_trial->rollback();
    EXPECT_EQ(system.cutIntegrationContext()->levelSetGeometrySnapshots().at(0), accepted);
}

TEST(CutGeometry, OrdinaryRefreshRetainsSmallCarriedRegionsAndTheirTraces)
{
    auto base = std::make_shared<svmp::MeshBase>();
    const svmp::CellShape tri{svmp::CellFamily::Triangle, 3, 1};
    const svmp::CellShape line{svmp::CellFamily::Line, 2, 1};
    base->build_from_arrays(2, {0, 0, 1, 0, 0, 1, 2, 0, 3, 0, 2, 1, 4, 0, 5, 0, 4, 1},
                            {0, 3, 6, 9}, {0, 1, 2, 3, 4, 5, 6, 7, 8}, {tri, tri, tri});
    constexpr int wall = test_trace_multiplier::kBottom;
    constexpr int exterior = test_trace_multiplier::kWholeBoundary;
    test_trace_multiplier::FaceArrays faces;
    faces.add(line, {0, 1}, 0, wall);
    faces.add(line, {1, 2}, 0, exterior);
    faces.add(line, {2, 0}, 0, exterior);
    faces.add(line, {3, 4}, 1, wall);
    faces.add(line, {4, 5}, 1, exterior);
    faces.add(line, {5, 3}, 1, exterior);
    faces.add(line, {6, 7}, 2, wall);
    faces.add(line, {7, 8}, 2, exterior);
    faces.add(line, {8, 6}, 2, exterior);
    const auto mesh = faces.finish(std::move(base));
    systems::FESystem system(mesh);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    const auto phi = system.addField(systems::FieldSpec{
        .name = "phi", .space = space, .source_kind = systems::FieldSourceKind::PrescribedData});
    const auto temperature = system.addField(systems::FieldSpec{.name = "T", .space = space});
    auto G = cutGeometry(system, *mesh, {.level_set_field_name = "phi", .domain_id = "material"});
    const auto wet = G.side(CutVolumeSide::Negative);
    const auto dry = G.side(CutVolumeSide::Positive);
    const auto wet_wall = wet.boundary(wall);
    const auto dry_wall = dry.boundary(wall);
    const auto contacts = G.geometry().contactLine(wall);
    const int wet_marker = wet_wall.generatedActiveBoundaryMarker();
    const int dry_marker = dry_wall.generatedActiveBoundaryMarker();
    for (const int marker : {wet_marker, dry_marker, contacts.marker()}) {
        system.registerGeneratedEmbeddedInterfaceMarker(marker);
    }
    // Declare the dry volume consumer before refresh so full dry cells keep their points.
    system.addOperator("dry");
    const auto T = forms::StateField(temperature, *space, "T");
    const auto v = forms::TestField(temperature, *space, "v");
    (void)systems::installFormulation(system, "dry", {temperature}, (T * v).dx(dry.volume()));
    system.setup();
    constexpr Real h = 0x1p-20;
    constexpr Real tiny_area = 0x1p-41;
    constexpr Real large_width = .25;
    constexpr Real large_area = .03125;
    using Side = geometry::CutIntegrationSide;
    const std::vector<Real> nodal_values{-1, -1, -1, -h, 1, 1, 1, 1, 1};
    std::vector<Real> coefficients(static_cast<std::size_t>(system.fieldDofHandler(phi).getNumDofs()));
    (void)system.projectMeshVertexValuesToFieldCoefficients(phi, nodal_values, 1u, coefficients);
    system.setPrescribedFieldCoefficients(phi, std::move(coefficients));
    (void)G.refresh();
    const auto nodal = system.cutIntegrationContext();
    EXPECT_EQ(nodal->generatedPrunedVolumeRuleCount(), 1u);
    EXPECT_NEAR(nodal->generatedPrunedVolumeMeasure(), tiny_area / ((1 + h) * (1 + h)), tiny_area * 1e-8);
    const auto marker = G.geometry().interfaceMarker();
    ASSERT_EQ(nodal->generatedVolumeRulesForMarkerAndSide(marker, Side::Negative).size(), 1u);
    const auto seed = G.service()->captureMaterialSource("material");
    ASSERT_TRUE(seed);

    auto request = seed->domain.request();
    ++request.source.value_revision;
    const auto& access = system.meshAccess();
    const auto patch = [&](std::uint64_t id, MeshIndex parent, Real x, Real width) {
        interfaces::PlanarMaterialTriangle triangle;
        triangle.source_region = id;
        triangle.source_parent_global_id = access.getCellGlobalId(parent);
        triangle.departure = triangle.arrival = {{{x, 0, 0}, {x + width, 0, 0}, {x, width, 0}}};
        triangle.source_coordinates = triangle.departure;
        for (auto& point : triangle.source_coordinates) point[0] -= 2 * static_cast<Real>(parent);
        triangle.interface_edges = {0, 2 * id, 2 * id + 1};
        return triangle;
    };
    // Parent 0 has two disconnected regions, parent 1 has only the small
    // region, and parent 2 has exactly zero negative area and wall length.
    const std::array patches{patch(1, 0, .25, large_width), patch(2, 0, .75, h), patch(3, 1, 2.25, h)};
    const auto carried = std::make_shared<interfaces::PlanarMaterialCut>(
        interfaces::buildPlanarMaterialCut(request, access, patches));
    G.service()->setMaterialSource("material", carried);
    const auto report = G.refresh();
    EXPECT_EQ(report.active_volume_regions, 3u);

    const auto context = system.cutIntegrationContext();
    const auto snapshot = context->levelSetGeometrySnapshots().at(0);
    const auto wet_rules = context->generatedVolumeRulesForMarkerAndSide(marker, Side::Negative);
    const auto dry_rules = context->generatedVolumeRulesForMarkerAndSide(marker, Side::Positive);
    const auto& regions = snapshot->interfaceDomain().volumeRegions();
    const auto per_parent = [&](const auto& rules) {
        std::array<Real, 3> measures{};
        for (const auto* rule : rules) {
            measures.at(static_cast<std::size_t>(rule->provenance.parent_entity)) +=
                geometry::physicalCutQuadratureMeasure(access, *rule);
        }
        return measures;
    };
    EXPECT_EQ(snapshot->retainedRules(interfaces::LevelSetGeometryRuleRole::NegativeVolume).size(), 3u);
    EXPECT_NEAR(snapshot->ledger().owned_retained_negative_physical_volume, large_area + 2 * tiny_area, 1e-16);
    EXPECT_EQ(wet_rules.size(), 3u);
    EXPECT_EQ(context->generatedPrunedVolumeRuleCount(), 0u);
    const auto wet_areas = per_parent(wet_rules);
    EXPECT_NEAR(wet_areas[0], large_area + tiny_area, 1e-16);
    EXPECT_NEAR(wet_areas[1], tiny_area, tiny_area * 1e-10);
    EXPECT_EQ(wet_areas[2], 0.0);
    const auto dry_areas = per_parent(dry_rules);
    EXPECT_NEAR(dry_areas[0], .5 - large_area - tiny_area, 1e-15);
    EXPECT_NEAR(dry_areas[1], .5 - tiny_area, 1e-15);
    EXPECT_NEAR(dry_areas[2], .5, 1e-15);

    const auto free_rules = context->interfaceRulesForMarker(marker);
    const auto wet_wall_rules = context->interfaceRulesForMarker(wet_marker);
    const auto free_lengths = per_parent(free_rules);
    const auto wet_lengths = per_parent(wet_wall_rules);
    const auto dry_lengths = per_parent(context->interfaceRulesForMarker(dry_marker));
    const auto contact_rules = context->interfaceRulesForMarker(contacts.marker());
    const auto point_measures = per_parent(contact_rules);
    EXPECT_NEAR(free_lengths[0], (large_width + h) * (1 + std::sqrt(2.)), 1e-14);
    EXPECT_NEAR(free_lengths[1], h * (1 + std::sqrt(2.)), 1e-14);
    EXPECT_EQ(free_lengths[2], 0.0);
    EXPECT_NEAR(wet_lengths[0], large_width + h, 1e-15);
    EXPECT_NEAR(wet_lengths[1], h, 1e-15);
    EXPECT_EQ(wet_lengths[2], 0.0);
    EXPECT_NEAR(dry_lengths[0], 1 - large_width - h, 1e-15);
    EXPECT_NEAR(dry_lengths[1], 1 - h, 1e-15);
    EXPECT_NEAR(dry_lengths[2], 1, 1e-15);
    EXPECT_EQ(point_measures, (std::array<Real, 3>{4, 2, 0}));

    // Each trace binds the local region it actually touches, including the
    // small component beside a much larger region in parent 0.
    const auto expect_wet_incidence = [&](const auto& rule, std::uint64_t region_id) {
        const auto region = std::find_if(regions.begin(), regions.end(), [&](const auto& candidate) {
            return candidate.stable_id == region_id;
        });
        ASSERT_NE(region, regions.end());
        EXPECT_EQ(region->side, Side::Negative);
        EXPECT_EQ(region->parent_cell, rule.provenance.parent_entity);
        EXPECT_TRUE(std::any_of(wet_rules.begin(), wet_rules.end(), [&](const auto* volume_rule) {
            return volume_rule->provenance.source_stable_id == region_id;
        }));
        const auto x = geometry::mapCutQuadratureRuleToPhysical(access, rule).points.front().physical_point[0];
        const bool large = region->parent_cell == 0 && x < .625;
        EXPECT_NEAR(region->measure, large ? large_area : tiny_area, 1e-18);
    };
    for (const auto* rule : free_rules) {
        const auto* binding = context->twoSidedBindingForInterfaceRule(*rule);
        ASSERT_NE(binding, nullptr);
        ASSERT_EQ(binding->negative_volume_region_stable_ids.size(), 1u);
        ASSERT_EQ(binding->positive_volume_region_stable_ids.size(), 1u);
        EXPECT_TRUE(std::any_of(dry_rules.begin(), dry_rules.end(), [&](const auto* volume_rule) {
            return volume_rule->provenance.source_stable_id == binding->positive_volume_region_stable_ids.front();
        }));
        expect_wet_incidence(*rule, binding->negative_volume_region_stable_ids.front());
    }
    for (const auto* rule : wet_wall_rules) {
        expect_wet_incidence(*rule, rule->provenance.source_stable_id);
    }
    for (const auto* rule : contact_rules) {
        const auto source = std::find_if(free_rules.begin(), free_rules.end(), [&](const auto* free_rule) {
            return free_rule->provenance.cut_topology_revision == rule->provenance.source_stable_id;
        });
        ASSERT_NE(source, free_rules.end());
        const auto* binding = context->twoSidedBindingForInterfaceRule(**source);
        expect_wet_incidence(*rule, binding->negative_volume_region_stable_ids.front());
    }

    const auto one = FormExpr::constant(1.0);
    const std::vector<FormExpr> integrals{one.dx(wet.volume()), one.dx(dry.volume()), one.dI(G.interface()),
                                         one.ds(wet_wall), one.ds(dry_wall), one.dL(contacts)};
    const std::vector<Real> zero(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    systems::SystemStateView view;
    view.u = zero;
    const auto totals = systems::evaluateFunctionalForms(system, integrals, view, systems::CollectiveCommunicator{});
    EXPECT_NEAR(totals.at(0).value, large_area + 2 * tiny_area, 1e-16);
    EXPECT_NEAR(totals.at(1).value, 1.5 - large_area - 2 * tiny_area, 1e-14);
    EXPECT_NEAR(totals.at(2).value, (large_width + 2 * h) * (1 + std::sqrt(2.)), 1e-14);
    EXPECT_NEAR(totals.at(3).value, large_width + 2 * h, 1e-14);
    EXPECT_NEAR(totals.at(4).value, 3 - large_width - 2 * h, 1e-14);
    EXPECT_EQ(totals.at(5).value, 6.0);
}

TEST(CutGeometry, OrdinaryRefreshRetainsASingleSmallCarriedRegionWithOneSidedTraces)
{
    const auto mesh = test_trace_multiplier::buildTriangleGrid(1);
    systems::FESystem system(mesh);
    auto space = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
    const auto phi = system.addField(systems::FieldSpec{
        .name = "phi", .space = space, .source_kind = systems::FieldSourceKind::PrescribedData});
    (void)system.addField(systems::FieldSpec{.name = "T", .space = space});
    auto G = cutGeometry(system, *mesh, {.level_set_field_name = "phi", .domain_id = "material"});
    const auto wet = G.side(CutVolumeSide::Negative);
    const auto wet_wall = wet.boundary(test_trace_multiplier::kBottom);
    const auto contacts = wet.contactLine(test_trace_multiplier::kBottom);
    system.registerGeneratedEmbeddedInterfaceMarker(wet_wall.generatedActiveBoundaryMarker());
    system.registerGeneratedEmbeddedInterfaceMarker(contacts.marker());
    system.setup();
    system.setPrescribedFieldCoefficients(phi, std::vector<Real>(4, -1.0));
    (void)G.refresh();
    const auto seed = G.service()->captureMaterialSource("material");
    ASSERT_TRUE(seed);

    // On the lower triangle, the exact parent chart is (x - y, y).
    constexpr Real h = 0x1p-20;
    constexpr Real area = 0x1p-41;
    interfaces::PlanarMaterialTriangle patch;
    patch.source_region = 1;
    patch.source_parent_global_id = system.meshAccess().getCellGlobalId(0);
    patch.departure = patch.arrival = {{{.25, 0, 0}, {.25 + h, 0, 0}, {.25, h, 0}}};
    patch.source_coordinates = {{{.25, 0, 0}, {.25 + h, 0, 0}, {.25 - h, h, 0}}};
    patch.interface_edges = {0, 2, 3};
    auto request = seed->domain.request();
    ++request.source.value_revision;
    G.service()->setMaterialSource("material", std::make_shared<interfaces::PlanarMaterialCut>(
        interfaces::buildPlanarMaterialCut(request, system.meshAccess(), {&patch, 1})));
    ASSERT_NO_THROW((void)G.refresh());
    const auto context = system.cutIntegrationContext();
    const auto snapshot = context->levelSetGeometrySnapshots().at(0);
    EXPECT_EQ(snapshot->policy().interface_retention_side, geometry::CutIntegrationSide::Negative);
    EXPECT_EQ(snapshot->ledger().pruned_rule_count, 0u);

    const auto one = FormExpr::constant(1.0);
    const std::vector<FormExpr> integrals{one.dx(wet.volume()), one.dI(G.interface()), one.ds(wet_wall), one.dL(contacts)};
    const std::vector<Real> zero(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    systems::SystemStateView view;
    view.u = zero;
    const auto totals = systems::evaluateFunctionalForms(system, integrals, view, systems::CollectiveCommunicator{});
    EXPECT_NEAR(totals.at(0).value, area, area * 1e-10);
    EXPECT_NEAR(totals.at(1).value, h * (1 + std::sqrt(2.)), 1e-14);
    EXPECT_NEAR(totals.at(2).value, h, 1e-15);
    EXPECT_EQ(totals.at(3).value, 2.0);
}

// The cut of the trace-multiplier test I3 (a circle of radius 1/2 in the
// 2 x 2 square of Quad4 cells, quadrature order 4) made by cutGeometry
// assembles the matrix of the context the test builds cell by cell with the
// linear cut, to round-off: the generated context integrates the cells away
// from the circle with rules of its own, so their entries differ in the last
// bits as well.
TEST(CutGeometry, CutOfTheI3CircleMatchesTheHandBuiltContext)
{
    constexpr int kMarker = 41;
    const auto phi = [](Real x, Real y) { return std::sqrt((x - 1.0) * (x - 1.0) + (y - 1.0) * (y - 1.0)) - 0.5; };
    const auto assembled = [&](bool by_cut_geometry) {
        auto mesh = test_trace_multiplier::buildQuadGrid(16, 16, 2.0, 2.0, 1, test_trace_multiplier::kWholeBoundary);
        auto space = std::make_shared<spaces::H1Space>(ElementType::Quad4, 1);
        systems::FESystem system(mesh);
        const auto phi_id = system.addField(
            systems::FieldSpec{.name = "phi", .space = space, .source_kind = systems::FieldSourceKind::PrescribedData});
        const auto u_id = system.addField(systems::FieldSpec{.name = "u", .space = space});
        system.addOperator("op");
        std::optional<CutGeometry> G;
        if (by_cut_geometry) {
            G.emplace(cutGeometry(system, *mesh,
                                  {.level_set_field_name = "phi", .domain_id = "i3", .interface_marker = kMarker},
                                  {.quadrature_order = 4, .interface_quadrature_order = 4, .volume_quadrature_order = 4}));
        } else {
            system.setCutIntegrationContext(test_trace_multiplier::generatedInterfaceContext(*mesh, kMarker, phi, 1u, 4));
        }
        const auto inside = forms::VolumeDomain::cut(kMarker, CutVolumeSide::Negative);
        const auto outside = forms::VolumeDomain::cut(kMarker, CutVolumeSide::Positive);
        if (G) {
            EXPECT_EQ(G->side(CutVolumeSide::Negative).volume(), inside);
            EXPECT_EQ(G->side(CutVolumeSide::Positive).volume(), outside);
        }
        const auto u = forms::StateField(u_id, *space, "u");
        const auto v = forms::TestField(u_id, *space, "v");
        (void)systems::installFormulation(
            system, "op", {u_id},
            (u * v).dx(inside) + (FormExpr::constant(2.0) * forms::inner(forms::grad(u), forms::grad(v))).dx(outside) +
                (FormExpr::constant(3.0) * u * v).dI(forms::InterfaceDomain(kMarker)));
        system.setup();
        std::vector<Real> values(mesh->n_vertices());
        for (std::size_t vtx = 0; vtx < values.size(); ++vtx) {
            const auto x = mesh->local_mesh().get_vertex_coords(static_cast<svmp::index_t>(vtx));
            values[vtx] = phi(static_cast<Real>(x[0]), static_cast<Real>(x[1]));
        }
        std::vector<Real> coefficients(static_cast<std::size_t>(system.fieldDofHandler(phi_id).getNumDofs()), 0.0);
        (void)system.projectMeshVertexValuesToFieldCoefficients(phi_id, values, 1u, coefficients);
        system.setPrescribedFieldCoefficients(phi_id, coefficients);
        if (G) {
            (void)G->refresh();
        }
        const auto n = system.dofHandler().getNumDofs();
        assembly::DenseSystemView out(n);
        out.zero();
        const std::vector<Real> zero(static_cast<std::size_t>(n), 0.0);
        systems::SystemStateView view;
        view.u = zero;
        systems::AssemblyRequest request;
        request.op = "op";
        request.want_matrix = true;
        EXPECT_TRUE(system.assemble(request, view, &out, nullptr).success);
        return std::vector<Real>(out.matrixData().begin(), out.matrixData().end());
    };
    const auto by_hand = assembled(false);
    const auto by_cut_geometry = assembled(true);
    ASSERT_EQ(by_hand.size(), by_cut_geometry.size());
    std::size_t nonzero = 0u;
    Real scale = 0.0;
    Real difference = 0.0;
    for (std::size_t i = 0; i < by_hand.size(); ++i) {
        nonzero += by_hand[i] != 0.0 ? 1u : 0u;
        scale = std::max(scale, std::abs(by_hand[i]));
        difference = std::max(difference, std::abs(by_hand[i] - by_cut_geometry[i]));
    }
    EXPECT_GT(nonzero, 0u);
    EXPECT_LT(difference, 1e-13 * scale);
}

// ---------------------------------------------------------------------------
// The cut-structure key of HighOrderImplicit geometry
// ---------------------------------------------------------------------------

struct CutKey {
    std::uint64_t key{0};
    std::size_t interface_fragments{0};
};

/// 8 x 8 Quad9 cells of the unit square without boundary labels.
std::shared_ptr<svmp::Mesh> unlabeledQuad9Mesh()
{
    constexpr int n = 8;
    constexpr int m = 2 * n;
    std::vector<svmp::real_t> x;
    for (int j = 0; j <= m; ++j) {
        for (int i = 0; i <= m; ++i) {
            x.push_back(static_cast<svmp::real_t>(i) / m);
            x.push_back(static_cast<svmp::real_t>(j) / m);
        }
    }
    const auto id = [](int i, int j) { return static_cast<svmp::index_t>(j * (m + 1) + i); };
    svmp::CellShape shape{};
    shape.family = svmp::CellFamily::Quad;
    shape.num_corners = 4;
    shape.order = 2;
    std::vector<svmp::offset_t> offsets{0};
    std::vector<svmp::index_t> connectivity;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const int p = 2 * i, q = 2 * j;
            connectivity.insert(connectivity.end(),
                                {id(p, q), id(p + 2, q), id(p + 2, q + 2), id(p, q + 2), id(p + 1, q),
                                 id(p + 2, q + 1), id(p + 1, q + 2), id(p, q + 1), id(p + 1, q + 1)});
            offsets.push_back(static_cast<svmp::offset_t>(connectivity.size()));
        }
    }
    auto base = std::make_shared<svmp::MeshBase>();
    base->build_from_arrays(2, x, offsets, connectivity, std::vector<svmp::CellShape>(offsets.size() - 1u, shape));
    base->finalize();
    return svmp::create_mesh(std::move(base));
}

/// A HighOrderImplicit cut (SayeHyperrectangle unless given) of a P2 level set: the system,
/// its geometry and the level-set field, before the level set is set.
struct HighOrderCut {
    std::shared_ptr<svmp::Mesh> mesh;
    std::unique_ptr<systems::FESystem> system;
    std::optional<CutGeometry> geometry;
    FieldId phi{INVALID_FIELD_ID};
};

HighOrderCut highOrderCut(std::shared_ptr<svmp::Mesh> mesh,
                          std::shared_ptr<spaces::H1Space> space,
                          int depth,
                          ImplicitCutQuadratureBackend backend = ImplicitCutQuadratureBackend::SayeHyperrectangle)
{
    HighOrderCut out;
    out.mesh = std::move(mesh);
    out.system = std::make_unique<systems::FESystem>(out.mesh);
    out.phi = out.system->addField(
        systems::FieldSpec{.name = "phi", .space = space, .source_kind = systems::FieldSourceKind::PrescribedData});
    (void)out.system->addField(systems::FieldSpec{.name = "T", .space = space});
    out.geometry.emplace(cutGeometry(*out.system, *out.mesh, {.level_set_field_name = "phi", .domain_id = "wave"},
                                     {.quadrature_order = 2,
                                      .geometry_mode = GeneratedInterfaceGeometryMode::HighOrderImplicit,
                                      .implicit_cut_backend = backend,
                                      .implicit_cut_max_subdivision_depth = depth}));
    return out;
}

/// Sets the level set to @p phi at the mesh vertices, changed by @p edit, and cuts.
ActiveCutContextRefreshReport cutAt(HighOrderCut& cut,
                                    const std::function<Real(Real, Real)>& phi,
                                    const std::function<void(const svmp::Mesh&, std::vector<Real>&)>& edit = {})
{
    std::vector<Real> values(cut.mesh->n_vertices());
    for (std::size_t v = 0; v < values.size(); ++v) {
        const auto x = cut.mesh->local_mesh().get_vertex_coords(static_cast<svmp::index_t>(v));
        values[v] = phi(static_cast<Real>(x[0]), static_cast<Real>(x[1]));
    }
    if (edit) {
        edit(*cut.mesh, values);
    }
    auto& system = *cut.system;
    std::vector<Real> coefficients(static_cast<std::size_t>(system.fieldDofHandler(cut.phi).getNumDofs()), 0.0);
    (void)system.projectMeshVertexValuesToFieldCoefficients(cut.phi, values, 1u, coefficients);
    system.setPrescribedFieldCoefficients(cut.phi, coefficients);
    return cut.geometry->refresh();
}

/// The topology key of the HighOrderImplicit cut of the P2 level set @p phi
/// on 8 x 8 Quad9 cells of the unit square.
CutKey highOrderCutKey(const std::function<Real(Real, Real)>& phi,
                       int depth,
                       const std::function<void(const svmp::Mesh&, std::vector<Real>&)>& edit = {})
{
    auto cut = highOrderCut(unlabeledQuad9Mesh(), test_trace_multiplier::quadSpace(2), depth);
    (void)cut.geometry->side(CutVolumeSide::Negative);
    cut.system->setup();
    const auto report = cutAt(cut, phi, edit);
    return {report.topology_key, report.interface_fragments};
}

Real waveLevelSet(Real x, Real y, Real shift)
{
    return y - 0.43 - shift - 0.05 * std::sin(2.0 * kPi * x);
}

// The key reads the discrete cut structure, not the backend's subdivision: a
// motion that changes no node sign, no cut cell and no wetted face keeps the
// key at every subdivision depth, although it changes the backend's leaves.
// (The depth itself is part of the request, so keys of different depths
// differ.)
TEST(CutStructureKey, DoesNotChangeWithMotionWithinAStructureClass)
{
    for (const int depth : {4, 6, 8}) {
        SCOPED_TRACE("depth " + std::to_string(depth));
        const auto base = highOrderCutKey([](Real x, Real y) { return waveLevelSet(x, y, 0.0); }, depth);
        const auto moved = highOrderCutKey([](Real x, Real y) { return waveLevelSet(x, y, 0.003); }, depth);
        EXPECT_NE(base.key, 0u);
        EXPECT_EQ(moved.key, base.key);
        std::cout << "[ cut-structure key ] depth " << depth << ": interface fragments " << base.interface_fragments
                  << " -> " << moved.interface_fragments << std::endl;
    }
}

// Each change of the discrete structure changes the key: a level-set DOF
// changes sign (here a mid-edge node above the interface dips below it while
// the corners of its edge keep their sign), and cells become cut or uncut.
TEST(CutStructureKey, ChangesWithEveryChangeOfTheDiscreteStructure)
{
    const auto wave = [](Real x, Real y) { return waveLevelSet(x, y, 0.0); };
    const auto base = highOrderCutKey(wave, 6);

    // The mid-edge node at (0.5 + 1/16, 0.75) only: its edge's corners stay
    // positive.
    const auto dipped = highOrderCutKey(wave, 6, [](const svmp::Mesh& mesh, std::vector<Real>& values) {
        std::size_t edited = 0u;
        for (std::size_t v = 0; v < values.size(); ++v) {
            const auto x = mesh.local_mesh().get_vertex_coords(static_cast<svmp::index_t>(v));
            if (std::abs(x[0] - 0.5625) < 1e-12 && std::abs(x[1] - 0.75) < 1e-12) {
                values[v] = -0.01;
                ++edited;
            }
        }
        EXPECT_EQ(edited, 1u);
    });
    EXPECT_NE(dipped.key, base.key);

    // A larger shift moves the interface across nodes and cells.
    const auto shifted = highOrderCutKey([](Real x, Real y) { return waveLevelSet(x, y, 0.07); }, 6);
    EXPECT_NE(shifted.key, base.key);
}

// The sharp active boundary of HighOrderImplicit geometry restricts the P2
// level set to each wall edge: on Quad9 and Triangle6 (a P2 field on
// Triangle3 cells) the wetted part of the left wall ends at the contact point
// of the root of the level set on that edge, and the contact point, with the
// level set's gradient as its normal, passes the snapshot's checks.
TEST(CutStructureKey, HighOrderActiveBoundaryRestrictsTheLevelSetToTheWall)
{
    for (const bool triangles : {false, true}) {
        SCOPED_TRACE(triangles ? "Triangle6" : "Quad9");
        // The wave, and a parabola across the wall; both are linear along the
        // left wall, with roots 0.43 and 0.464 there.
        const std::vector<std::pair<std::function<Real(Real, Real)>, Real>> cases{
            {[](Real x, Real y) { return waveLevelSet(x, y, 0.0); }, 0.43},
            {[](Real x, Real y) { return y - 0.41 - 0.6 * (x - 0.3) * (x - 0.3); }, 0.464}};
        for (const auto& [phi, root] : cases) {
            auto cut = highOrderCut(triangles ? test_trace_multiplier::buildTriangleGrid(8)
                                              : test_trace_multiplier::buildQuadGrid(8, 8, 1.0, 1.0, 2),
                                    triangles ? test_trace_multiplier::triangleSpace(2)
                                              : test_trace_multiplier::quadSpace(2),
                                    6,
                                    triangles ? ImplicitCutQuadratureBackend::HighOrderSubcell
                                              : ImplicitCutQuadratureBackend::SayeHyperrectangle);
            const auto L = cut.geometry->side(CutVolumeSide::Negative);
            const auto wetted = L.boundary(test_trace_multiplier::kLeft);
            const auto contact = L.contactLine(test_trace_multiplier::kLeft);
            cut.system->registerGeneratedEmbeddedInterfaceMarker(wetted.generatedActiveBoundaryMarker());
            cut.system->registerGeneratedEmbeddedInterfaceMarker(contact.marker());
            cut.system->setup();
            (void)cutAt(cut, phi);
            const std::vector<FormExpr> functionals{FormExpr::constant(1.0).ds(wetted),
                                                    FormExpr::constant(1.0).dL(contact)};
            const std::vector<Real> zero(static_cast<std::size_t>(cut.system->dofHandler().getNumDofs()), 0.0);
            systems::SystemStateView view;
            view.u = zero;
            const auto measures =
                systems::evaluateFunctionalForms(*cut.system, functionals, view, systems::CollectiveCommunicator{});
            EXPECT_NEAR(measures[0].value, root, 1e-10);
            EXPECT_NEAR(measures[1].value, 1.0, 1e-12);
        }
    }
}

// ---------------------------------------------------------------------------
// Generated cut-volume rules at the quadrature degree of the forms over them
// ---------------------------------------------------------------------------

/// The integral of x^a y^b over {x0 < x < x1, 0 < y < 1 - x}, a strip of the
/// reference triangle: the sum over k of C(b+1, k) (-1)^k x^(a+k+1) / (a+k+1),
/// divided by b + 1.
Real referenceTriangleStripMoment(int a, int b, Real x0, Real x1)
{
    const int n = b + 1;
    Real sum = 0.0;
    Real binomial = 1.0;
    for (int k = 0; k <= n; ++k) {
        const int e = a + k + 1;
        sum += (k % 2 == 0 ? 1.0 : -1.0) * binomial * (std::pow(x1, e) - std::pow(x0, e)) / e;
        binomial = binomial * (n - k) / (k + 1);
    }
    return sum / n;
}

/// The triangle (0,0), (1,0), (0,1), whose reference coordinates are its
/// coordinates, cut by the level set x - 1/2, and the triangle (-1/2,0),
/// (0,0), (0,1) on its negative side; a P2 velocity u whose kernels over
/// both cut volumes integrate (u . grad u) . v with a degree-5 rule, which
/// the convection of a quadratic velocity on a simplex needs.
struct QuadraticConvectionCut {
    static constexpr int kDegree = 5;
    std::shared_ptr<svmp::Mesh> mesh;
    std::shared_ptr<spaces::ProductSpace> velocity;
    std::unique_ptr<systems::FESystem> system;
    std::optional<CutGeometry> geometry;
    FieldId phi{INVALID_FIELD_ID};
    FieldId u{INVALID_FIELD_ID};

    QuadraticConvectionCut()
    {
        auto base = std::make_shared<svmp::MeshBase>();
        const svmp::CellShape triangle{svmp::CellFamily::Triangle, 3, 1};
        base->build_from_arrays(2, {0.0, 0.0, 1.0, 0.0, 0.0, 1.0, -0.5, 0.0}, {0, 3, 6}, {0, 1, 2, 3, 0, 2},
                                {triangle, triangle});
        base->finalize();
        mesh = svmp::create_mesh(std::move(base));
        const auto p1 = std::make_shared<spaces::H1Space>(ElementType::Triangle3, 1);
        velocity = std::make_shared<spaces::ProductSpace>(std::make_shared<spaces::H1Space>(ElementType::Triangle3, 2), 2);
        system = std::make_unique<systems::FESystem>(mesh);
        phi = system->addField(
            systems::FieldSpec{.name = "phi", .space = p1, .source_kind = systems::FieldSourceKind::PrescribedData});
        u = system->addField(systems::FieldSpec{.name = "u", .space = velocity, .components = 2});
        geometry.emplace(cutGeometry(*system, *mesh, {.level_set_field_name = "phi", .domain_id = "strip"}));
        const auto U = forms::StateField(u, *velocity, "u");
        const auto V = forms::TestField(u, *velocity, "v");
        systems::FormInstallOptions options;
        options.minimum_cell_quadrature_order = kDegree;
        for (const auto side : {CutVolumeSide::Negative, CutVolumeSide::Positive}) {
            const auto op = side == CutVolumeSide::Negative ? "negative" : "positive";
            system->addOperator(op);
            (void)systems::installFormulation(*system, op, {u},
                                              forms::inner(forms::advect(U, U), V).dx(geometry->side(side).volume()),
                                              options);
        }
        system->setup();
        std::vector<Real> values(mesh->n_vertices());
        for (std::size_t v = 0; v < values.size(); ++v) {
            values[v] = static_cast<Real>(mesh->local_mesh().get_vertex_coords(static_cast<svmp::index_t>(v))[0]) - 0.5;
        }
        std::vector<Real> coefficients(static_cast<std::size_t>(system->fieldDofHandler(phi).getNumDofs()), 0.0);
        (void)system->projectMeshVertexValuesToFieldCoefficients(phi, values, 1u, coefficients);
        system->setPrescribedFieldCoefficients(phi, coefficients);
        (void)geometry->refresh();
    }
};

// A rule of either side of the cut cell and the full-cell rule of the uncut
// cell are exact for every monomial of degree 5 (in reference coordinates).
// The configured volume order is 2, which the rules kept before.
TEST(CutGeometry, CutVolumeRulesReachTheQuadratureDegreeOfTheirForms)
{
    QuadraticConvectionCut cut;
    const auto* context = cut.system->cutIntegrationContext();
    ASSERT_NE(context, nullptr);
    std::size_t clipped = 0u;
    std::size_t whole = 0u;
    for (std::size_t index = 0; index < context->volumeRules().size(); ++index) {
        const auto rule = context->materializedVolumeRule(index);
        if (rule.kind != geometry::CutQuadratureKind::Volume || rule.points.empty()) {
            continue;
        }
        const auto cell = static_cast<GlobalIndex>(rule.provenance.parent_entity);
        const bool negative = rule.side == geometry::CutIntegrationSide::Negative;
        SCOPED_TRACE(::testing::Message() << "cell=" << cell << " negative=" << negative);
        EXPECT_GE(rule.exact_polynomial_order, QuadraticConvectionCut::kDegree);
        if (cell == 0) {
            ++clipped;
            EXPECT_FALSE(rule.full_cell_equivalent);
        } else {
            ++whole;
            EXPECT_TRUE(negative);
            EXPECT_TRUE(rule.full_cell_equivalent);
        }
        for (int a = 0; a <= QuadraticConvectionCut::kDegree; ++a) {
            for (int b = 0; a + b <= QuadraticConvectionCut::kDegree; ++b) {
                Real integral = 0.0;
                for (const auto& point : rule.points) {
                    integral += point.weight * std::pow(point.point[0], a) * std::pow(point.point[1], b);
                }
                const Real exact = cell != 0 ? referenceTriangleStripMoment(a, b, 0.0, 1.0)
                                   : negative ? referenceTriangleStripMoment(a, b, 0.0, 0.5)
                                              : referenceTriangleStripMoment(a, b, 0.5, 1.0);
                EXPECT_NEAR(integral, exact, 1e-14) << "x^" << a << " y^" << b;
            }
        }
    }
    EXPECT_EQ(clipped, 2u);
    EXPECT_EQ(whole, 1u);
}

// The assembled convective work of u = (x^2, -2xy) on v = (x^2, 0) is the
// integral of 2x^5: 1/336 - 1/1344 = 1/448 on the negative side (a clipped
// and a full cell) and 5/112 on the positive side.
TEST(CutGeometry, CutVolumeAssemblyIntegratesQuadraticConvectionExactly)
{
    QuadraticConvectionCut cut;
    auto& system = *cut.system;
    const auto n = system.dofHandler().getNumDofs();
    std::vector<Real> state(static_cast<std::size_t>(n), 0.0);
    std::vector<Real> test(static_cast<std::size_t>(n), 0.0);
    const auto offset = system.fieldDofOffset(cut.u);
    for (GlobalIndex cell = 0; cell < 2; ++cell) {
        const auto& vertices = cut.mesh->local_mesh().cell_vertices(static_cast<svmp::index_t>(cell));
        std::array<std::array<Real, 2>, 3> x{};
        for (std::size_t i = 0; i < 3; ++i) {
            const auto c = cut.mesh->local_mesh().get_vertex_coords(vertices[i]);
            x[i] = {static_cast<Real>(c[0]), static_cast<Real>(c[1])};
        }
        std::vector<Real> local;
        using Value = spaces::FunctionSpace::Value;
        cut.velocity->interpolate([&](const Value& xi) {
            const Real px = x[0][0] + xi[0] * (x[1][0] - x[0][0]) + xi[1] * (x[2][0] - x[0][0]);
            const Real py = x[0][1] + xi[0] * (x[1][1] - x[0][1]) + xi[1] * (x[2][1] - x[0][1]);
            return Value{px * px, -2.0 * px * py, 0.0};
        }, local);
        const auto dofs = system.fieldDofHandler(cut.u).getCellDofs(cell);
        ASSERT_EQ(local.size(), dofs.size());
        for (std::size_t i = 0; i < local.size(); ++i) {
            const auto row = static_cast<std::size_t>(offset + dofs[i]);
            state[row] = local[i];
            test[row] = i < local.size() / 2 ? local[i] : 0.0;
        }
    }
    for (const auto& [op, exact] : {std::pair{"negative", 1.0 / 448.0}, std::pair{"positive", 5.0 / 112.0}}) {
        SCOPED_TRACE(op);
        systems::SystemStateView view;
        view.u = state;
        systems::AssemblyRequest request;
        request.op = op;
        request.want_vector = true;
        assembly::DenseVectorView residual(n);
        residual.zero();
        const auto result = system.assemble(request, view, nullptr, &residual);
        ASSERT_TRUE(result.success) << result.error_message;
        Real work = 0.0;
        for (GlobalIndex i = 0; i < n; ++i) {
            work += test[static_cast<std::size_t>(i)] * residual.data()[static_cast<std::size_t>(i)];
        }
        EXPECT_NEAR(work, exact, 1e-14);
    }
}

// ---------------------------------------------------------------------------
// The constant-mode work certificate (analysis::certifyConstantModeWork) on
// cut regions of every linear element family.
// ---------------------------------------------------------------------------

constexpr int kConstantModeMarker = 77;
/// The boundary faces on x = 0 and on y = 0, weak boundaries in some cases
/// (not labelled on hexahedra, whose implicit cut backend clips no labelled
/// boundary).
constexpr int kConstantModeLeft = 8;
constexpr int kConstantModeBottom = 9;

constexpr analysis::ConstantModeWorkTexts kConstantModeTexts{
    .kernel_name = "ConstantModeWork",
    .manifest_type_name = "unit::ConstantModeWork",
    .component = "component ",
    .unbound_stage = "unbound stage",
    .missing_trajectory = "missing trajectory",
    .invalid_rule = "invalid rule",
    .basis_rows = "basis rows",
    .preparation_phase = "preparation",
    .support_gather = "supports",
    .no_component = "no component",
    .primary_line = "primary line",
    .nonfinite_action = "nonfinite action",
    .constraint_line = "constraint line",
    .action_phase = "actions",
    .datum_union = "data",
    .action_gather = "action terms",
    .nonfinite_reduced = "nonfinite reduced",
    .zero_action = "zero action"};

/// The text of a refusal of the component named by @p root.
std::string constantModeRefusal(GlobalIndex root, std::string_view reason)
{
    return "component " + std::to_string(root) + " (interface marker " + std::to_string(kConstantModeMarker) +
           "): " + std::string(reason);
}

/// A scalar constraint field q and a componentwise primary field v of degree 1
/// on unitBoxMesh(family, n), active on the negative side of a level set
/// (ConstraintPlan::activeOn, no aggregation).  Its DOFs are listed by mesh
/// vertex: the q DOF and the global v rows of each vertex, by coordinates.
struct ConstantModeSystem {
    std::shared_ptr<svmp::Mesh> mesh;
    std::unique_ptr<systems::FESystem> system;
    std::optional<CutGeometry> cut;
    FieldId phi{INVALID_FIELD_ID};
    FieldId q{INVALID_FIELD_ID};
    FieldId v{INVALID_FIELD_ID};
    int dim{0};

    struct Node {
        std::array<Real, 3> x{};
        GlobalIndex q_dof{INVALID_GLOBAL_INDEX};   ///< field-local
        std::vector<GlobalIndex> v_rows{};         ///< monolithic, by component
    };
    std::vector<Node> nodes;

    /// The declaration, with the weak normal traces of the boundary markers @p weak.
    [[nodiscard]] analysis::ConstantModeWorkDeclaration declaration(std::vector<int> weak = {}) const
    {
        analysis::ConstantModeWorkDeclaration out{.constraint_field = q, .primary_field = v,
                                                  .interface_marker = kConstantModeMarker,
                                                  .side = geometry::CutIntegrationSide::Negative};
        for (const int marker : weak)
            out.weak_boundaries.push_back(forms::ExteriorBoundaryMeasure::fullPhysical(marker));
        return out;
    }

    /// The text of the certificate's refusal, empty when it certifies.
    [[nodiscard]] std::string certify(std::vector<int> weak = {}) const
    {
        try {
            analysis::certifyConstantModeWork(*system, *system->cutIntegrationContext(), declaration(std::move(weak)),
                                              kConstantModeTexts);
        } catch (const std::exception& error) {
            return error.what();
        }
        return {};
    }

    /// The vertex at @p x.
    [[nodiscard]] const Node& at(std::array<Real, 3> x) const
    {
        for (const auto& node : nodes) {
            bool same = true;
            for (std::size_t d = 0; d < 3; ++d) same = same && std::abs(node.x[d] - x[d]) < 1e-12;
            if (same) return node;
        }
        throw std::logic_error("no vertex at the point");
    }
};

/// @p constrain adds constraints, in the numbering of the first setup, once
/// the level set is set and the cut refreshed; the system is then set up and
/// the cut refreshed again (so that the active-side constraints see the cut).
ConstantModeSystem buildConstantModeSystem(svmp::CellFamily family, int n,
                                           const std::function<Real(const std::array<Real, 3>&)>& level_set,
                                           const std::function<void(ConstantModeSystem&)>& constrain = {})
{
    ConstantModeSystem s;
    s.mesh = unitBoxMesh(family, n);
    s.dim = s.mesh->dim();
    for (svmp::index_t face = 0; family != svmp::CellFamily::Hex &&
                                 face < static_cast<svmp::index_t>(s.mesh->n_faces()); ++face) {
        const auto [vertices, count] = s.mesh->face_vertices_span(face);
        bool left = count > 0, bottom = count > 0;
        for (std::size_t k = 0; k < count; ++k) {
            const auto x = s.mesh->get_vertex_coords(vertices[k]);
            left = left && std::abs(x[0]) < 1e-14;
            bottom = bottom && std::abs(x[1]) < 1e-14;
        }
        if (left) s.mesh->set_boundary_label(face, kConstantModeLeft);
        if (bottom) s.mesh->set_boundary_label(face, kConstantModeBottom);
    }
    const auto scalar_space = std::make_shared<spaces::H1Space>(linearElement(family), 1);
    const auto vector_space = std::make_shared<spaces::ProductSpace>(scalar_space, s.dim);
    s.system = std::make_unique<systems::FESystem>(s.mesh);
    auto& system = *s.system;
    s.phi = system.addField(systems::FieldSpec{
        .name = "phi", .space = scalar_space, .source_kind = systems::FieldSourceKind::PrescribedData});
    s.q = system.addField(systems::FieldSpec{.name = "q", .space = scalar_space});
    s.v = system.addField(systems::FieldSpec{.name = "v", .space = vector_space, .components = s.dim});
    system.addOperator("op");
    CutGeometryPolicy policy;
    if (family == svmp::CellFamily::Hex) {
        policy.geometry_mode = GeneratedInterfaceGeometryMode::HighOrderImplicit;
        policy.implicit_cut_backend = ImplicitCutQuadratureBackend::SayeHyperrectangle;
        policy.implicit_cut_fallback_policy = ImplicitCutFallbackPolicy::LinearCorner;
    }
    s.cut.emplace(cutGeometry(system, *s.mesh,
                              {.level_set_field_name = "phi", .domain_id = "region",
                               .interface_marker = kConstantModeMarker},
                              policy));
    constraints::ConstraintPlan plan(system);
    plan.activeOn({s.q, s.v}, s.cut->side(CutVolumeSide::Negative), {.aggregate = false});
    plan.commit();
    system.setup();

    std::vector<Real> values(s.mesh->n_vertices());
    for (std::size_t vertex = 0; vertex < values.size(); ++vertex) {
        std::array<Real, 3> x{0.0, 0.0, 0.0};
        for (int d = 0; d < s.dim; ++d)
            x[static_cast<std::size_t>(d)] = static_cast<Real>(
                s.mesh->X_ref()[vertex * static_cast<std::size_t>(s.dim) + static_cast<std::size_t>(d)]);
        values[vertex] = level_set(x);
    }
    std::vector<Real> coefficients(static_cast<std::size_t>(system.fieldDofHandler(s.phi).getNumDofs()), 0.0);
    (void)system.projectMeshVertexValuesToFieldCoefficients(s.phi, values, 1u, coefficients);
    system.setPrescribedFieldCoefficients(s.phi, coefficients);
    (void)s.cut->refresh();

    std::vector<std::array<Real, 3>> coordinates;
    const auto v_offset = system.fieldDofOffset(s.v);
    std::map<GlobalIndex, std::size_t> node_of_q_dof;
    for (GlobalIndex cell = 0; cell < system.meshAccess().numCells(); ++cell) {
        system.meshAccess().getCellCoordinates(cell, coordinates);
        const auto q_dofs = system.fieldDofHandler(s.q).getCellDofs(cell);
        const auto v_dofs = system.fieldDofHandler(s.v).getCellDofs(cell);
        for (std::size_t k = 0; k < q_dofs.size(); ++k) {
            const auto [it, added] = node_of_q_dof.try_emplace(q_dofs[k], s.nodes.size());
            if (!added) continue;
            auto& node = s.nodes.emplace_back();
            node.x = coordinates[k];
            node.q_dof = q_dofs[k];
            for (int c = 0; c < s.dim; ++c)
                node.v_rows.push_back(v_offset + v_dofs[static_cast<std::size_t>(c) * q_dofs.size() + k]);
        }
    }
    if (constrain) {
        constrain(s);
        system.setup();
        (void)s.cut->refresh();
    }
    return s;
}

/// Clamps every v row of the nodes @p keep rejects.
void clampPrimaryRows(ConstantModeSystem& s, const std::function<bool(const ConstantModeSystem::Node&)>& keep = {})
{
    std::vector<GlobalIndex> rows;
    for (const auto& node : s.nodes)
        if (!keep || !keep(node)) rows.insert(rows.end(), node.v_rows.begin(), node.v_rows.end());
    s.system->addConstraint(std::make_unique<constraints::DirichletBC>(std::move(rows), 0.0));
}

TEST(ConstantModeWork, EveryLinearFamilyCertifiesAFreeRegionAndRefusesAClampedOneWithoutADatum)
{
    const auto vertical = [](const std::array<Real, 3>& x) { return x[0] - 0.6; };
    for (const auto family : {svmp::CellFamily::Triangle, svmp::CellFamily::Quad, svmp::CellFamily::Tetra,
                              svmp::CellFamily::Hex}) {
        SCOPED_TRACE(static_cast<int>(family));
        // One cut cell (or the cut cells of one box): every q DOF is in one
        // component, named 0.
        EXPECT_EQ(buildConstantModeSystem(family, 1, vertical).certify(), "");
        const auto clamped = buildConstantModeSystem(family, 1, vertical, [](auto& s) { clampPrimaryRows(s); });
        EXPECT_EQ(clamped.certify(), constantModeRefusal(0, "zero action"));
        // A datum of q on the component excludes its constant directly.
        const auto datum = buildConstantModeSystem(family, 1, vertical, [](auto& s) {
            clampPrimaryRows(s);
            s.system->addConstraint(std::make_unique<constraints::DirichletBC>(
                s.system->fieldDofOffset(s.q) + s.nodes.front().q_dof, 1.0));
        });
        EXPECT_EQ(datum.certify(), "");
    }
}

// The region x < 0.6 of the unit quad.  The bilinear basis functions of the
// vertices (0,0) and (0,1) are (1-x)(1-y) and (1-x)y, so the constant's
// actions on their y components are -(1, d_y psi) = 0.42 and -0.42: a test
// direction that moves both together has none, one that moves the second by
// half of the first has 0.21.  The action reaches the free row through the
// line of the tied one.  A weak normal trace on y = 0 adds the moment
// (psi, n_y) = -1/2 of the first, which certifies the joint direction.
TEST(ConstantModeWork, TheActionIsTheDivergencePairingProlongedThroughTheConstraintLines)
{
    for (const Real weight : {1.0, 0.5}) {
        SCOPED_TRACE(weight);
        const auto tied_case = buildConstantModeSystem(svmp::CellFamily::Quad, 1,
            [](const std::array<Real, 3>& x) { return x[0] - 0.6; }, [weight](auto& s) {
                const auto moving = s.at({0.0, 0.0, 0.0}).v_rows[1];
                const auto tied = s.at({0.0, 1.0, 0.0}).v_rows[1];
                clampPrimaryRows(s, [&](const auto& node) {
                    return node.v_rows[1] == moving || node.v_rows[1] == tied;
                });
                std::vector<GlobalIndex> x_rows{s.at({0.0, 0.0, 0.0}).v_rows[0], s.at({0.0, 1.0, 0.0}).v_rows[0]};
                s.system->addConstraint(std::make_unique<constraints::DirichletBC>(std::move(x_rows), 0.0));
                auto tie = std::make_unique<constraints::MultiPointConstraint>();
                tie->addConstraint(tied, moving, weight);
                s.system->addConstraint(std::move(tie));
            });
        EXPECT_EQ(tied_case.certify(), weight == 1.0 ? constantModeRefusal(0, "zero action") : "");
        EXPECT_EQ(tied_case.certify({kConstantModeBottom}), "");
    }
}

// The affine field v = (x - 0.6) e_x vanishes on the interface x = 0.6, so its
// action is its normal flux through x = 0: -(1, div v)_R = -0.6 and
// (v.n, 1)_{x=0} = 0.6.  Every x row follows the row of the vertex at the
// origin as v does (the other components are clamped): the free direction has
// a volume action and, with x = 0 a weak boundary, none.  Every family's
// basis gradients and mapping enter, with sheared Jacobians on the simplices.
TEST(ConstantModeWork, TheActionOfAnAffineFieldIsItsWeakBoundaryFluxOnEveryLinearFamily)
{
    for (const auto family : {svmp::CellFamily::Triangle, svmp::CellFamily::Quad, svmp::CellFamily::Tetra,
                              svmp::CellFamily::Hex}) {
        SCOPED_TRACE(static_cast<int>(family));
        const auto affine = buildConstantModeSystem(family, 1, [](const std::array<Real, 3>& x) { return x[0] - 0.6; },
            [](auto& s) {
                const auto master = s.at({0.0, 0.0, 0.0}).v_rows[0];
                std::vector<GlobalIndex> clamped;
                auto lines = std::make_unique<constraints::MultiPointConstraint>();
                for (const auto& node : s.nodes) {
                    clamped.insert(clamped.end(), node.v_rows.begin() + 1, node.v_rows.end());
                    if (node.v_rows[0] != master)
                        lines->addConstraint(node.v_rows[0], master, (node.x[0] - 0.6) / -0.6);
                }
                s.system->addConstraint(std::make_unique<constraints::DirichletBC>(std::move(clamped), 0.0));
                s.system->addConstraint(std::move(lines));
            });
        EXPECT_EQ(affine.certify(), "");
        if (family == svmp::CellFamily::Hex) continue;   // no labelled boundary
        EXPECT_EQ(affine.certify({kConstantModeLeft}), constantModeRefusal(0, "zero action"));
        EXPECT_EQ(affine.certify({kConstantModeBottom}), "");
    }
}

// The two strips x < 0.217 and x > 0.783 of a 5 x 5 quad mesh share no
// vertex: two components, named by their least q DOF.
TEST(ConstantModeWork, EachComponentNeedsItsOwnActionOrDatumAndLinesMustNotCoupleTwo)
{
    const auto strips = [](const std::array<Real, 3>& x) { return 0.08 - (x[0] - 0.5) * (x[0] - 0.5); };
    const auto in_right = [](const ConstantModeSystem::Node& node) { return node.x[0] > 0.5; };
    const auto root_of = [&](const ConstantModeSystem& s, bool right) {
        GlobalIndex root = std::numeric_limits<GlobalIndex>::max();
        for (const auto& node : s.nodes)
            if (in_right(node) == right) root = std::min(root, node.q_dof);
        return root;
    };
    EXPECT_EQ(buildConstantModeSystem(svmp::CellFamily::Quad, 5, strips).certify(), "");

    const auto right_clamped = buildConstantModeSystem(svmp::CellFamily::Quad, 5, strips, [&](auto& s) {
        clampPrimaryRows(s, [&](const auto& node) { return !in_right(node); });
    });
    EXPECT_EQ(right_clamped.certify(), constantModeRefusal(root_of(right_clamped, true), "zero action"));

    const auto right_datum = buildConstantModeSystem(svmp::CellFamily::Quad, 5, strips, [&](auto& s) {
        clampPrimaryRows(s, [&](const auto& node) { return !in_right(node); });
        s.system->addConstraint(std::make_unique<constraints::DirichletBC>(
            s.system->fieldDofOffset(s.q) + s.at({1.0, 1.0, 0.0}).q_dof, 2.0));
    });
    EXPECT_EQ(right_datum.certify(), "");

    // A v line of the left strip whose master is a row of the right one.
    const auto primary_coupled = buildConstantModeSystem(svmp::CellFamily::Quad, 5, strips, [&](auto& s) {
        auto line = std::make_unique<constraints::MultiPointConstraint>();
        line->addConstraint(s.at({0.0, 0.0, 0.0}).v_rows[0], s.at({1.0, 0.0, 0.0}).v_rows[0]);
        s.system->addConstraint(std::move(line));
    });
    EXPECT_EQ(primary_coupled.certify(), constantModeRefusal(root_of(primary_coupled, false), "primary line"));

    // A q line of the left strip whose master is a DOF of the right one.
    const auto constraint_coupled = buildConstantModeSystem(svmp::CellFamily::Quad, 5, strips, [&](auto& s) {
        const auto q_offset = s.system->fieldDofOffset(s.q);
        auto line = std::make_unique<constraints::MultiPointConstraint>();
        line->addConstraint(q_offset + s.at({0.0, 0.0, 0.0}).q_dof, q_offset + s.at({1.0, 0.0, 0.0}).q_dof);
        s.system->addConstraint(std::move(line));
    });
    EXPECT_EQ(constraint_coupled.certify(),
              constantModeRefusal(root_of(constraint_coupled, false), "constraint line"));
}

TEST(ConstantModeWork, FieldsOutsideTheCertificatesSpacesAreRefused)
{
    auto s = buildConstantModeSystem(svmp::CellFamily::Quad, 1, [](const std::array<Real, 3>& x) { return x[0] - 0.6; });
    // A scalar primary field on a 2D mesh has no divergence pairing.
    auto scalar_primary = s.declaration();
    scalar_primary.primary_field = s.q;
    try {
        analysis::certifyConstantModeWork(*s.system, *s.system->cutIntegrationContext(), scalar_primary,
                                          kConstantModeTexts);
        ADD_FAILURE() << "a scalar primary field was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_EQ(std::string(error.what()),
                  "constant-mode work requires a componentwise Lagrange primary field with one component per "
                  "mesh dimension");
    }
}

TEST(ConstantModeWork, TheKernelCertifiesBoundStagesOnlyAndCarriesTheOwnersNames)
{
    auto s = buildConstantModeSystem(svmp::CellFamily::Quad, 1, [](const std::array<Real, 3>& x) { return x[0] - 0.6; });
    auto& system = *s.system;
    analysis::addConstantModeWorkCertificate(system, "op", s.declaration(), kConstantModeTexts);
    // Setup without a material trajectory bound to the marker passes.
    system.setup();
    (void)s.cut->refresh();
    const auto manifest = systems::kernelManifestLines(system);
    EXPECT_EQ(std::count_if(manifest.begin(), manifest.end(), [](const std::string& line) {
        return line.find(" type=unit::ConstantModeWork name=ConstantModeWork:77") != std::string::npos;
    }), 1);
    // An assembly is refused without a bound stage.
    systems::SystemStateView view;
    const std::vector<Real> state(static_cast<std::size_t>(system.dofHandler().getNumDofs()), 0.0);
    view.u = state;
    systems::AssemblyRequest request;
    request.op = "op";
    request.want_vector = true;
    assembly::DenseVectorView residual(system.dofHandler().getNumDofs());
    try {
        (void)system.assemble(request, view, nullptr, &residual);
        ADD_FAILURE() << "an unbound stage was assembled";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()), "unbound stage");
    }
}

#endif // SVMP_FE_WITH_MESH && FE_HAS_EIGEN

// The agreed snapshot of an interface on one rank: the marker's snapshot, or
// the caller's texts with the marker, in order, the currency of every snapshot
// last.  On a simplex and on a quadrilateral parent.
TEST(InterfaceSnapshotAgreement, ReturnsTheMarkersSnapshotOrThrowsTheCallersTexts)
{
  namespace quad_cut = svmp::FE::testing::quad_cut;
  const InterfaceSnapshotAgreementTexts texts{
      .missing = "marker {} has no snapshot",
      .revision_differs = "marker {} differs",
      .revision_detail = true,
      .storage_incomplete = "marker {} is not stored",
      .stale = "marker {} is stale",
  };
  const systems::CollectiveCommunicator serial;
  const auto check = [&](quad_cut::SingleQuadBoundaryMesh& mesh,
                         const std::shared_ptr<const interfaces::LevelSetGeometrySnapshot>& snapshot,
                         int interface_marker) {
    ASSERT_TRUE(snapshot);
    assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    EXPECT_EQ(&agreedInterfaceSnapshot(context, mesh, interface_marker, serial, texts), snapshot.get());
    try {
      (void)agreedInterfaceSnapshot(context, mesh, interface_marker + 1000, serial, texts);
      ADD_FAILURE() << "a marker without a snapshot is agreed";
    } catch (const std::runtime_error& error) {
      EXPECT_EQ(std::string(error.what()), "marker " + std::to_string(interface_marker + 1000) + " has no snapshot");
    }
    // A mesh whose revisions moved after the snapshot: stale.
    mesh.enableRevisionTracking(99u, 98u, 97u, 96u);
    try {
      (void)agreedInterfaceSnapshot(context, mesh, interface_marker, serial, texts);
      ADD_FAILURE() << "a stale snapshot is agreed";
    } catch (const std::runtime_error& error) {
      EXPECT_EQ(std::string(error.what()), "marker " + std::to_string(interface_marker) + " is stale");
    }
  };
  {
    SCOPED_TRACE("Quad4");
    quad_cut::SingleQuadBoundaryMesh mesh(/*marker=*/13);
    mesh.enableRevisionTracking();
    check(mesh, quad_cut::verticalCutSnapshot(mesh, /*interface_marker=*/107, /*boundary_marker=*/13), 107);
  }
  {
    SCOPED_TRACE("Triangle3");
    quad_cut::SingleQuadBoundaryMesh mesh(
        /*marker=*/17, 0, 1, 0, true, ElementType::Triangle3,
        std::vector<std::array<Real, 3>>{{{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}},
        /*expose_opposite_face=*/true);
    mesh.enableRevisionTracking();
    check(mesh, quad_cut::triangleCutSnapshot(mesh, /*interface_marker=*/151, /*boundary_marker=*/17, {{-0.5, -0.5, 0.5}}),
          151);
  }
}

// The agreed snapshot of an interface by its identity on one rank: the
// snapshot of its four words (marker, domain id, level-set source and
// isovalue), or the caller's texts with the marker, the currency of every
// snapshot last.  On a simplex and on a quadrilateral parent.
TEST(InterfaceSnapshotAgreement, ByIdentityReturnsTheDeclaredSnapshotOrThrowsTheCallersTexts)
{
  namespace quad_cut = svmp::FE::testing::quad_cut;
  const InterfaceSnapshotAgreementTexts texts{
      .missing = "interface {} has no snapshot",
      .revision_differs = "interface {} differs",
      .stale = "interface {} is stale",
  };
  const systems::CollectiveCommunicator serial;
  const auto check = [&](quad_cut::SingleQuadBoundaryMesh& mesh,
                         const std::shared_ptr<const interfaces::LevelSetGeometrySnapshot>& snapshot,
                         int interface_marker) {
    ASSERT_TRUE(snapshot);
    assembly::CutIntegrationContext context;
    context.addLevelSetGeometrySnapshot(snapshot);
    const auto refusal = [&](const LevelSetGeometryDeclaration& interface) -> std::string {
      try {
        (void)agreedInterfaceSnapshot(context, mesh, interface, serial, texts);
      } catch (const std::runtime_error& error) {
        return error.what();
      }
      return "agreed";
    };
    // The fixture's identity: level-set field 4 of the domain
    // "sharp_boundary_test" at the isovalue 0.
    const LevelSetGeometryDeclaration declared{
        .level_set_field = 4, .domain_id = "sharp_boundary_test", .isovalue = 0.0, .interface_marker = interface_marker};
    EXPECT_EQ(&agreedInterfaceSnapshot(context, mesh, declared, serial, texts), snapshot.get());
    // Each word selects: another field, domain, isovalue or marker finds none.
    const auto marker = std::to_string(interface_marker);
    for (const auto& other : std::vector<std::function<void(LevelSetGeometryDeclaration&)>>{
             [](LevelSetGeometryDeclaration& d) { d.level_set_field = 3; },
             [](LevelSetGeometryDeclaration& d) { d.domain_id = "another_domain"; },
             [](LevelSetGeometryDeclaration& d) { d.isovalue = 0.5; }}) {
      auto declaration = declared;
      other(declaration);
      EXPECT_EQ(refusal(declaration), "interface " + marker + " has no snapshot");
    }
    auto elsewhere = declared;
    elsewhere.interface_marker = interface_marker + 1000;
    EXPECT_EQ(refusal(elsewhere), "interface " + std::to_string(interface_marker + 1000) + " has no snapshot");
    // A mesh whose revisions moved after the snapshot: stale.
    mesh.enableRevisionTracking(99u, 98u, 97u, 96u);
    EXPECT_EQ(refusal(declared), "interface " + marker + " is stale");
  };
  {
    SCOPED_TRACE("Quad4");
    quad_cut::SingleQuadBoundaryMesh mesh(/*marker=*/13);
    mesh.enableRevisionTracking();
    check(mesh, quad_cut::verticalCutSnapshot(mesh, /*interface_marker=*/107, /*boundary_marker=*/13), 107);
  }
  {
    SCOPED_TRACE("Triangle3");
    quad_cut::SingleQuadBoundaryMesh mesh(
        /*marker=*/17, 0, 1, 0, true, ElementType::Triangle3,
        std::vector<std::array<Real, 3>>{{{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}},
        /*expose_opposite_face=*/true);
    mesh.enableRevisionTracking();
    check(mesh, quad_cut::triangleCutSnapshot(mesh, /*interface_marker=*/151, /*boundary_marker=*/17, {{-0.5, -0.5, 0.5}}),
          151);
  }
}

} // namespace
} // namespace svmp::FE::level_set::test
