/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

// Known answers of the gradient-visibility certificate c_G,K: which cell-local
// spaces see the gradients of a continuous Q1/P1 space, on reference, affine
// and multilinear cells.

#include <gtest/gtest.h>

#include "Analysis/GradientVisibilityCertificate.h"
#include "Basis/LagrangeBasis.h"
#include "Geometry/MappingFactory.h"
#include "Quadrature/QuadratureFactory.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <numbers>
#include <vector>

namespace svmp::FE::analysis::test {

namespace {

using Point = math::Vector<Real, 3>;

struct Cell {
    ElementType type;
    std::shared_ptr<basis::LagrangeBasis> continuous;
    std::shared_ptr<geometry::GeometryMapping> mapping;
};

/// A cell of @p type whose nodes are the images of the reference nodes under @p map.
[[nodiscard]] Cell makeCell(ElementType type, const std::function<Point(const Point&)>& map)
{
    Cell cell;
    cell.type = type;
    cell.continuous = std::make_shared<basis::LagrangeBasis>(type, 1);
    std::vector<Point> nodes;
    for (const auto& reference : cell.continuous->nodes()) {
        nodes.push_back(map(reference));
    }
    cell.mapping = geometry::MappingFactory::create(
        geometry::MappingRequest{.element_type = type, .geometry_order = 1, .use_affine = false, .basis = nullptr},
        nodes);
    return cell;
}

[[nodiscard]] GradientVisibilityCell certify(const Cell& cell, const CellLocalScalarSet& local, int order = 8)
{
    const auto rule = quadrature::QuadratureFactory::create(cell.type, order);
    return certifyGradientVisibility(*cell.mapping, *cell.continuous, local, *rule);
}

[[nodiscard]] CellLocalScalarSet lagrange(ElementType type, int order)
{
    return CellLocalScalarSet::fromBasis(std::make_shared<basis::LagrangeBasis>(type, order));
}

/// |cos| of the angle between a and b.
[[nodiscard]] Real alignment(const std::vector<Real>& a, const std::vector<Real>& b)
{
    Real ab = 0.0, aa = 0.0, bb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ab += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    return std::abs(ab) / std::sqrt(aa * bb);
}

/// The values of the reference product of the coordinates at the basis nodes
/// (the checkerboard xi*eta on Quad4, xi*eta*zeta on Hex8).
[[nodiscard]] std::vector<Real> checkerboard(const basis::LagrangeBasis& basis)
{
    std::vector<Real> out;
    for (const auto& node : basis.nodes()) {
        out.push_back(basis.dimension() == 2 ? node[0] * node[1] : node[0] * node[1] * node[2]);
    }
    return out;
}

void print(const char* label, const GradientVisibilityCell& c)
{
    std::printf("[visibility] %s c=%.15e c^2=%.3e rank=%zu (%zux%zu) gradient-dim=%zu detJ[%.4f,%.4f] sigma[%.4f,%.4f] "
                "bound=%.6e\n",
                label, c.visibility, c.squared_visibility, c.moment_rank, c.moment_rows, c.moment_cols, c.gradient_dimension,
                c.min_jacobian_determinant, c.max_jacobian_determinant, c.min_singular_value, c.max_singular_value,
                c.geometric_bound);
}

const auto kIdentity = [](const Point& p) { return p; };

/// A non-affine (bilinear) quadrilateral.
const auto kSkewQuad = [](const Point& p) {
    const Real x = p[0], y = p[1];
    return Point{x + 0.15 * x * y + 0.1 * y, y - 0.2 * x * y + 0.05 * x, 0.0};
};

/// The warped Hex8 map of the report: F = (xi + eta zeta / 5, eta + xi zeta / 7, zeta + xi eta / 11).
const auto kWarpedHex = [](const Point& p) {
    return Point{p[0] + p[1] * p[2] / 5.0, p[1] + p[0] * p[2] / 7.0, p[2] + p[0] * p[1] / 11.0};
};

} // namespace

TEST(GradientVisibilityCertificate, Quad4CheckerboardIsInvisibleToVectorP0OnAnyQuadrilateral)
{
    for (const bool skewed : {false, true}) {
        const auto cell = makeCell(ElementType::Quad4, skewed ? std::function<Point(const Point&)>(kSkewQuad)
                                                              : std::function<Point(const Point&)>(kIdentity));
        const auto p0 = certify(cell, lagrange(ElementType::Quad4, 0));
        print(skewed ? "Quad4 skewed P0" : "Quad4 reference P0", p0);
        EXPECT_LE(p0.squared_visibility, 1e-14);
        EXPECT_EQ(p0.gradient_dimension, 3u);
        EXPECT_EQ(p0.moment_rank, 2u);   // grad(xi), grad(eta) seen; the checkerboard missed
        EXPECT_GE(alignment(p0.weakest_mode, checkerboard(*cell.continuous)), 1.0 - 1e-10);

        const auto q1 = certify(cell, lagrange(ElementType::Quad4, 1));
        print(skewed ? "Quad4 skewed vector Q1" : "Quad4 reference vector Q1", q1);
        EXPECT_EQ(q1.moment_rank, 3u);
        EXPECT_GE(q1.visibility, skewed ? 1e-3 : 1.0 - 1e-12);
        EXPECT_GE(q1.visibility, q1.geometric_bound - 1e-12);

        const auto p1 = certify(cell, CellLocalScalarSet::referenceMonomials(2, 1));
        print(skewed ? "Quad4 skewed total-degree P1" : "Quad4 reference total-degree P1", p1);
        EXPECT_EQ(p1.moment_rank, 3u);
        EXPECT_GE(p1.visibility, skewed ? 1e-3 : 1.0 - 1e-12);
    }
}

TEST(GradientVisibilityCertificate, Hex8TensorCheckerboardNeedsVectorQ1)
{
    const auto cell = makeCell(ElementType::Hex8, kIdentity);
    const auto p0 = certify(cell, lagrange(ElementType::Hex8, 0));
    print("Hex8 reference P0", p0);
    EXPECT_LE(p0.squared_visibility, 1e-14);
    EXPECT_EQ(p0.moment_rank, 3u);   // xi eta, eta zeta, xi zeta, xi eta zeta missed

    const auto p1 = certify(cell, CellLocalScalarSet::referenceMonomials(3, 1));
    print("Hex8 reference total-degree P1", p1);
    EXPECT_LE(p1.squared_visibility, 1e-14);
    EXPECT_EQ(p1.moment_rank, 6u);   // only xi eta zeta missed
    EXPECT_GE(alignment(p1.weakest_mode, checkerboard(*cell.continuous)), 1.0 - 1e-10);

    const auto q1 = certify(cell, lagrange(ElementType::Hex8, 1));
    print("Hex8 reference vector Q1", q1);
    EXPECT_EQ(q1.moment_rank, 7u);
    EXPECT_GE(q1.visibility, 1.0 - 1e-12);
}

TEST(GradientVisibilityCertificate, WarpedHex8WithVectorQ1HasRankSevenAndMeetsTheMultilinearBound)
{
    const auto cell = makeCell(ElementType::Hex8, kWarpedHex);
    const auto q1 = certify(cell, lagrange(ElementType::Hex8, 1), 12);
    const auto q1_coarse = certify(cell, lagrange(ElementType::Hex8, 1), 8);
    print("warped Hex8 vector Q1 (order 12)", q1);
    print("warped Hex8 vector Q1 (order 8)", q1_coarse);
    EXPECT_EQ(q1.moment_rows, 24u);
    EXPECT_EQ(q1.moment_cols, 8u);
    EXPECT_EQ(q1.moment_rank, 7u);
    EXPECT_GE(q1.visibility, q1.geometric_bound);
    EXPECT_GT(q1.geometric_bound, 0.1);
    EXPECT_NEAR(q1.visibility, q1_coarse.visibility, 1e-6);
    // On the reference cube total-degree P1 misses the tensor checkerboard;
    // the warp turns part of it into a seen gradient (reported, not gated).
    const auto p1 = certify(cell, CellLocalScalarSet::referenceMonomials(3, 1), 12);
    print("warped Hex8 total-degree P1", p1);
}

TEST(GradientVisibilityCertificate, SimplicesSeeEveryGradientWithVectorP0OrP1)
{
    const auto shear2 = [](const Point& p) { return Point{2.0 * p[0] + 0.4 * p[1] + 0.3, 0.3 * p[0] + 1.7 * p[1], 0.0}; };
    const auto shear3 = [](const Point& p) {
        return Point{1.5 * p[0] + 0.2 * p[1] - 0.3 * p[2], 0.1 * p[0] + 0.9 * p[1] + 0.4 * p[2],
                     -0.2 * p[0] + 0.3 * p[1] + 1.2 * p[2]};
    };
    const auto tri = makeCell(ElementType::Triangle3, shear2);
    const auto tet = makeCell(ElementType::Tetra4, shear3);
    for (const auto* cell : {&tri, &tet}) {
        const int d = cell->continuous->dimension();
        for (const int order : {0, 1}) {
            const auto c = certify(*cell, lagrange(cell->type, order));
            print(d == 2 ? (order == 0 ? "Tri3 P0" : "Tri3 vector P1") : (order == 0 ? "Tet4 P0" : "Tet4 vector P1"), c);
            EXPECT_GE(c.visibility, 1.0 - 1e-12);
            EXPECT_EQ(c.moment_rank, static_cast<std::size_t>(d));
        }
    }
}

TEST(GradientVisibilityCertificate, PhysicalGradientsGoThroughTheInverseJacobian)
{
    // A rectangle of sides a x b and the local set span{1, xi}: the minimizer
    // is the checkerboard, grad q = (2 eta / a, 2 xi / b), whose projection
    // keeps only (0, 2 xi / b): c = a / sqrt(a^2 + b^2).  Reference gradients
    // would give 1/sqrt(2).
    const Real a = 1.0, b = 3.0;
    const auto rect = makeCell(ElementType::Quad4, [&](const Point& p) {
        return Point{0.5 * a * (p[0] + 1.0), 0.5 * b * (p[1] + 1.0), 0.0};
    });
    const CellLocalScalarSet one_and_xi(
        2, [](const Point& xi, std::span<Real> v) { v[0] = 1.0; v[1] = xi[0]; }, "span{1, xi}");
    const auto c = certify(rect, one_and_xi);
    print("rectangle 1x3 span{1,xi}", c);
    EXPECT_NEAR(c.visibility, a / std::sqrt(a * a + b * b), 1e-12);

    // Similarity invariance on a non-affine cell: rotate, scale and translate.
    const Real angle = std::numbers::pi / 6.0, scale = 2.5;
    const auto moved = makeCell(ElementType::Quad4, [&](const Point& p) {
        const auto q = kSkewQuad(p);
        return Point{scale * (std::cos(angle) * q[0] - std::sin(angle) * q[1]) + 4.0,
                     scale * (std::sin(angle) * q[0] + std::cos(angle) * q[1]) - 1.0, 0.0};
    });
    const auto base = certify(makeCell(ElementType::Quad4, kSkewQuad), lagrange(ElementType::Quad4, 1));
    const auto image = certify(moved, lagrange(ElementType::Quad4, 1));
    EXPECT_NEAR(image.visibility, base.visibility, 1e-12);
}

} // namespace svmp::FE::analysis::test
