#include "Interfaces/GeneratedActiveBoundaryDomain.h"

#include "Basis/NodeOrderingConventions.h"
#include "Core/DeterministicParallel.h"
#include "Interfaces/detail/ProducerArithmeticAssessment.h"
#include "Quadrature/SymmetricTriangleQuadrature.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <span>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace svmp::FE::interfaces {
namespace {

using Point = std::array<Real, 3>;

// Parent-local identities never escape this face construction.
struct PointOrigin {
    enum class Kind { Unknown, Corner, EdgeRoot };
    Kind kind{Kind::Unknown};
    std::size_t first{0u}, second{0u};
    static PointOrigin corner(std::size_t i) { return {Kind::Corner, i, i}; }
    static PointOrigin root(std::size_t i, std::size_t j) {
        return {Kind::EdgeRoot, std::min(i, j), std::max(i, j)};
    }
    bool known() const { return kind != Kind::Unknown; }
    bool operator==(const PointOrigin&) const = default;
};

struct OriginalCornerData {
    Point point{};
    Real phi{0.0};
    Real isovalue{0.0};
    Real signed_band{0.0};
    Real actual_signed{0.0};
    bool canonicalization_changed{false};
    bool available{false};
};

struct StrictConstructionObservation {
    LinearCornerStrictBranch state{LinearCornerStrictBranch::Unchecked};
    void unresolved() { state = LinearCornerStrictBranch::ModifiedOrUnresolved; }
    void combine(LinearCornerStrictBranch source) {
        if (source == LinearCornerStrictBranch::ModifiedOrUnresolved) unresolved();
    }
};

bool structuralRepeat(const Point& a, PointOrigin ao, const Point& b, PointOrigin bo)
{
    return ao.known() && ao == bo && a == b &&
        std::all_of(a.begin(), a.end(), [](Real x) { return std::isfinite(x); });
}

[[nodiscard]] detail::OriginRelation originRelation(const PointOrigin& a,
                                                    const PointOrigin& b) noexcept
{
    if (!a.known() || !b.known()) {
        return detail::OriginRelation::Unknown;
    }
    return a == b ? detail::OriginRelation::SameOriginal
                  : detail::OriginRelation::DistinctOriginal;
}

void observeAssessedRepeat(StrictConstructionObservation& observation,
                           const Point& a,
                           PointOrigin ao,
                           const detail::PointAssessment& aa,
                           const Point& b,
                           PointOrigin bo,
                           const detail::PointAssessment& ba,
                           Real tolerance,
                           detail::DistanceObservation distance)
{
    const auto assessment = detail::assessDistance(
        aa, a, ba, b, tolerance, 3u, originRelation(ao, bo), distance);
    if (!assessment.available()) {
        observation.unresolved();
    }
}

struct SignedPoint {
    Point point{{0.0, 0.0, 0.0}};
    Real value{0.0};
    PointOrigin origin{};
    OriginalCornerData original{};
    detail::PointAssessment assessment{};
};

[[nodiscard]] detail::PointAssessment assessCrossing(
    const SignedPoint& a,
    const SignedPoint& b,
    const Point& emitted,
    Real denominator,
    Real quotient,
    Real clamped,
    bool division_taken) noexcept
{
    if (a.value == Real{0.0} && b.value != Real{0.0}) {
        return a.assessment;
    }
    if (b.value == Real{0.0} && a.value != Real{0.0}) {
        return b.assessment;
    }
    if (!a.original.available || !b.original.available ||
        a.origin.kind != PointOrigin::Kind::Corner ||
        b.origin.kind != PointOrigin::Kind::Corner) {
        return {};
    }
    detail::OriginalEdgeObservation input;
    input.a = a.original.point;
    input.b = b.original.point;
    input.emitted = emitted;
    input.phi_a = a.original.phi;
    input.phi_b = b.original.phi;
    input.isovalue = a.original.isovalue;
    input.signed_band = a.original.signed_band;
    input.actual_signed_a = a.original.actual_signed;
    input.actual_signed_b = b.original.actual_signed;
    input.actual_denominator = denominator;
    input.actual_quotient = quotient;
    input.actual_clamped = clamped;
    input.canonicalization_changed =
        a.original.canonicalization_changed ||
        b.original.canonicalization_changed ||
        a.original.isovalue != b.original.isovalue ||
        a.original.signed_band != b.original.signed_band;
    input.division_taken = division_taken;
    return detail::assessOriginalEdge(input);
}

[[nodiscard]] Point add(const Point& a, const Point& b) noexcept
{
    return {{a[0] + b[0], a[1] + b[1], a[2] + b[2]}};
}

[[nodiscard]] Point sub(const Point& a, const Point& b) noexcept
{
    return {{a[0] - b[0], a[1] - b[1], a[2] - b[2]}};
}

[[nodiscard]] Point scale(const Point& a, Real value) noexcept
{
    return {{value * a[0], value * a[1], value * a[2]}};
}

[[nodiscard]] Real dot(const Point& a, const Point& b) noexcept
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

[[nodiscard]] Point cross(const Point& a, const Point& b) noexcept
{
    return {{a[1] * b[2] - a[2] * b[1],
             a[2] * b[0] - a[0] * b[2],
             a[0] * b[1] - a[1] * b[0]}};
}

[[nodiscard]] Real norm(const Point& point) noexcept
{
    return std::sqrt(dot(point, point));
}

[[nodiscard]] Point unit(const Point& point, const Point& fallback) noexcept
{
    const Real length = norm(point);
    return length > Real{1.0e-30}
               ? scale(point, Real{1.0} / length)
               : fallback;
}

[[nodiscard]] Point interpolate(const Point& a, const Point& b, Real t) noexcept
{
    return add(scale(a, Real{1.0} - t), scale(b, t));
}

[[nodiscard]] bool finitePoint(const Point& point) noexcept
{
    return std::isfinite(point[0]) && std::isfinite(point[1]) &&
           std::isfinite(point[2]);
}

[[nodiscard]] bool samePoint(const Point& a,
                             const Point& b,
                             Real tolerance) noexcept
{
    return norm(sub(a, b)) <= tolerance;
}

[[nodiscard]] std::vector<std::size_t> localFaceCorners(ElementType type,
                                                         LocalIndex face)
{
    const int f = static_cast<int>(face);
    switch (type) {
    case ElementType::Triangle3:
    case ElementType::Triangle6:
        if (f == 0) return {0u, 1u};
        if (f == 1) return {1u, 2u};
        if (f == 2) return {2u, 0u};
        return {};
    case ElementType::Quad4:
    case ElementType::Quad8:
    case ElementType::Quad9:
        if (f == 0) return {0u, 1u};
        if (f == 1) return {1u, 2u};
        if (f == 2) return {2u, 3u};
        if (f == 3) return {3u, 0u};
        return {};
    case ElementType::Tetra4:
    case ElementType::Tetra10:
        if (f == 0) return {0u, 2u, 1u};
        if (f == 1) return {0u, 1u, 3u};
        if (f == 2) return {1u, 2u, 3u};
        if (f == 3) return {2u, 0u, 3u};
        return {};
    case ElementType::Hex8:
    case ElementType::Hex20:
    case ElementType::Hex27:
        if (f == 0) return {0u, 3u, 2u, 1u};
        if (f == 1) return {4u, 5u, 6u, 7u};
        if (f == 2) return {0u, 1u, 5u, 4u};
        if (f == 3) return {1u, 2u, 6u, 5u};
        if (f == 4) return {2u, 3u, 7u, 6u};
        if (f == 5) return {3u, 0u, 4u, 7u};
        return {};
    case ElementType::Wedge6:
    case ElementType::Wedge15:
    case ElementType::Wedge18:
        if (f == 0) return {0u, 1u, 2u};
        if (f == 1) return {3u, 4u, 5u};
        if (f == 2) return {0u, 1u, 4u, 3u};
        if (f == 3) return {1u, 2u, 5u, 4u};
        if (f == 4) return {2u, 0u, 3u, 5u};
        return {};
    case ElementType::Pyramid5:
    case ElementType::Pyramid13:
    case ElementType::Pyramid14:
        if (f == 0) return {0u, 1u, 2u, 3u};
        if (f == 1) return {0u, 1u, 4u};
        if (f == 2) return {1u, 2u, 4u};
        if (f == 3) return {2u, 3u, 4u};
        if (f == 4) return {3u, 0u, 4u};
        return {};
    default:
        return {};
    }
}

[[nodiscard]] std::vector<Point> referenceCellNodes(ElementType type,
                                                     std::size_t count)
{
    std::vector<Point> points;
    points.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto xi = basis::ReferenceNodeLayout::get_node_coords(type, i);
        points.push_back({{xi[0], xi[1], xi[2]}});
    }
    return points;
}

[[nodiscard]] Point centroid(const std::vector<Point>& points) noexcept
{
    Point value{{0.0, 0.0, 0.0}};
    for (const auto& point : points) {
        value = add(value, point);
    }
    return points.empty()
               ? value
               : scale(value, Real{1.0} / static_cast<Real>(points.size()));
}

[[nodiscard]] Point outwardReferenceNormal(const std::vector<Point>& cell,
                                           const std::vector<Point>& face,
                                           int dimension)
{
    if (dimension == 2) {
        if (face.size() != 2u) {
            throw std::invalid_argument(
                "generated active boundary requires a two-node reference edge");
        }
        const auto edge = sub(face[1], face[0]);
        Point normal{{edge[1], -edge[0], 0.0}};
        const auto outward = sub(centroid(face), centroid(cell));
        if (dot(normal, outward) < Real{0.0}) {
            normal = scale(normal, Real{-1.0});
        }
        return unit(normal, {{1.0, 0.0, 0.0}});
    }
    if (dimension == 3 && face.size() >= 3u) {
        Point normal = cross(sub(face[1], face[0]), sub(face[2], face[0]));
        const auto outward = sub(centroid(face), centroid(cell));
        if (dot(normal, outward) < Real{0.0}) {
            normal = scale(normal, Real{-1.0});
        }
        return unit(normal, {{1.0, 0.0, 0.0}});
    }
    throw std::invalid_argument(
        "generated active boundary requires a 2D or 3D parent cell");
}

[[nodiscard]] Real polygonMeasure(const std::vector<Point>& polygon,
                                  int dimension) noexcept
{
    if (dimension == 2) {
        return polygon.size() == 2u ? norm(sub(polygon[1], polygon[0]))
                                    : Real{0.0};
    }
    if (polygon.size() < 3u) {
        return Real{0.0};
    }
    const auto& origin = polygon.front();
    Real measure{0.0};
    for (std::size_t i = 1u; i + 1u < polygon.size(); ++i) {
        measure += Real{0.5} *
                   norm(cross(sub(polygon[i], origin),
                              sub(polygon[i + 1u], origin)));
    }
    return measure;
}

[[nodiscard]] bool isActive(Real value,
                            geometry::CutIntegrationSide side) noexcept
{
    return side == geometry::CutIntegrationSide::Negative
               ? value <= Real{0.0}
               : value >= Real{0.0};
}

[[nodiscard]] SignedPoint crossing(const SignedPoint& a,
                                   const SignedPoint& b,
                                   StrictConstructionObservation& observation) noexcept
{
    const Real denominator = a.value - b.value;
    const bool division_taken = denominator != Real{0.0};
    const Real quotient =
        division_taken ? levelSetEdgeFraction(a.value, b.value) : Real{0.0};
    const Real t = division_taken
                       ? std::clamp(quotient, Real{0.0}, Real{1.0})
                       : Real{0.5};
    PointOrigin origin;
    if (a.value == 0 && b.value != 0) origin = a.origin;
    else if (b.value == 0 && a.value != 0) origin = b.origin;
    else if (a.origin.kind == PointOrigin::Kind::Corner &&
             b.origin.kind == PointOrigin::Kind::Corner &&
             ((a.value < 0 && b.value > 0) || (a.value > 0 && b.value < 0))) {
        origin = PointOrigin::root(a.origin.first, b.origin.first);
    }
    if (!division_taken || !std::isfinite(denominator)) {
        observation.unresolved();
        origin = {};
    } else {
        if (!std::isfinite(quotient) || quotient < 0 || quotient > 1 ||
            (a.value != 0 && b.value != 0 &&
             !(quotient > 0 && quotient < 1))) {
            observation.unresolved();
        }
    }
    if (!origin.known()) observation.unresolved();
    const auto point = interpolate(a.point, b.point, t);
    return {point, Real{0.0}, origin, {},
            assessCrossing(a, b, point, denominator, quotient, t,
                           division_taken)};
}

[[nodiscard]] std::vector<SignedPoint> clipPolygon(
    const std::vector<SignedPoint>& polygon,
    geometry::CutIntegrationSide side,
    StrictConstructionObservation& observation)
{
    std::vector<SignedPoint> clipped;
    if (polygon.empty()) {
        return clipped;
    }
    SignedPoint previous = polygon.back();
    bool previous_inside = isActive(previous.value, side);
    for (const auto& current : polygon) {
        const bool current_inside = isActive(current.value, side);
        if (previous_inside && current_inside) {
            clipped.push_back(current);
        } else if (previous_inside && !current_inside) {
            clipped.push_back(crossing(previous, current, observation));
        } else if (!previous_inside && current_inside) {
            clipped.push_back(crossing(previous, current, observation));
            clipped.push_back(current);
        }
        previous = current;
        previous_inside = current_inside;
    }
    return clipped;
}

void removeDuplicatePolygonVertices(std::vector<Point>& points,
                                    std::vector<PointOrigin>& origins,
                                    std::vector<detail::PointAssessment>& assessments,
                                    Real tolerance,
                                    StrictConstructionObservation& observation)
{
    std::vector<Point> unique;
    std::vector<PointOrigin> unique_origins;
    std::vector<detail::PointAssessment> unique_assessments;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& point = points[i];
        if (unique.empty()) {
            unique.push_back(point);
            unique_origins.push_back(origins[i]);
            unique_assessments.push_back(assessments[i]);
            continue;
        }
        const Real distance = norm(sub(unique.back(), point));
        const bool same = distance <= tolerance;
        observeAssessedRepeat(
            observation, unique.back(), unique_origins.back(),
            unique_assessments.back(), point, origins[i], assessments[i],
            tolerance,
            detail::DistanceObservation{true, distance, same, same});
        if (!same) {
            unique.push_back(point);
            unique_origins.push_back(origins[i]);
            unique_assessments.push_back(assessments[i]);
        }
    }
    if (unique.size() > 1u) {
        const Real distance = norm(sub(unique.front(), unique.back()));
        const bool same = distance <= tolerance;
        observeAssessedRepeat(
            observation, unique.front(), unique_origins.front(),
            unique_assessments.front(), unique.back(), unique_origins.back(),
            unique_assessments.back(), tolerance,
            detail::DistanceObservation{true, distance, same, same});
        if (same) {
            unique.pop_back();
            unique_origins.pop_back();
            unique_assessments.pop_back();
        }
    }
    for (std::size_t i = 0; i < unique.size(); ++i) {
        for (std::size_t j = i + 1u; j < unique.size(); ++j) {
            observeAssessedRepeat(
                observation, unique[i], unique_origins[i],
                unique_assessments[i], unique[j], unique_origins[j],
                unique_assessments[j], tolerance,
                detail::DistanceObservation{});
        }
    }
    points = std::move(unique);
    origins = std::move(unique_origins);
    assessments = std::move(unique_assessments);
}

/// A level set of order at most 4 is a polynomial of degree at most 4 along
/// a straight reference edge, which the edge roots interpolate exactly.
constexpr int kEdgeLevelSetDegree = 4;

/// True for the 2D Lagrange cells whose reference edges are straight.
[[nodiscard]] bool hasStraightReferenceEdges(ElementType type) noexcept
{
    switch (type) {
    case ElementType::Triangle3:
    case ElementType::Triangle6:
    case ElementType::Quad4:
    case ElementType::Quad8:
    case ElementType::Quad9:
        return true;
    default:
        return false;
    }
}

/// The roots in (0, 1) of the polynomial q of degree @p degree that @p f is
/// along the edge.  q is interpolated at degree + 1 equispaced
/// points; an interval whose Bernstein coefficients share a strict sign
/// beyond @p band holds no root, one with exactly one sign change holds one,
/// which bisection on f polishes to @p tolerance, and other intervals are
/// halved.  Roots within @p tolerance of 0 or 1 are left to the corners.
[[nodiscard]] std::vector<Real> certifiedEdgeRoots(const std::function<Real(Real)>& f,
                                                   int degree,
                                                   Real band,
                                                   Real tolerance)
{
    // Monomial coefficients of q from its values at i / degree.
    const auto n = static_cast<std::size_t>(degree + 1);
    std::vector<std::vector<Real>> system(n, std::vector<Real>(n + 1u, Real{0.0}));
    for (std::size_t i = 0; i < n; ++i) {
        const Real t = static_cast<Real>(i) / static_cast<Real>(degree);
        Real power = Real{1.0};
        for (std::size_t k = 0; k < n; ++k) {
            system[i][k] = power;
            power *= t;
        }
        system[i][n] = f(t);
    }
    for (std::size_t c = 0; c < n; ++c) {
        std::size_t pivot = c;
        for (std::size_t r = c + 1u; r < n; ++r) {
            if (std::abs(system[r][c]) > std::abs(system[pivot][c])) {
                pivot = r;
            }
        }
        std::swap(system[c], system[pivot]);
        for (std::size_t r = 0; r < n; ++r) {
            if (r == c) {
                continue;
            }
            const Real factor = system[r][c] / system[c][c];
            for (std::size_t k = c; k <= n; ++k) {
                system[r][k] -= factor * system[c][k];
            }
        }
    }
    std::vector<Real> monomial(n);
    for (std::size_t k = 0; k < n; ++k) {
        monomial[k] = system[k][n] / system[k][k];
    }
    const auto binomial = [](std::size_t a, std::size_t b) {
        Real value = Real{1.0};
        for (std::size_t i = 1; i <= b; ++i) {
            value = value * static_cast<Real>(a - b + i) / static_cast<Real>(i);
        }
        return value;
    };
    // Bernstein coefficients of q(alpha + h s), s in [0, 1].
    const auto bernstein = [&](Real alpha, Real h) {
        std::vector<Real> shifted(n, Real{0.0});
        for (std::size_t k = 0; k < n; ++k) {
            for (std::size_t j = 0; j <= k; ++j) {
                shifted[j] += monomial[k] * binomial(k, j) * std::pow(alpha, static_cast<Real>(k - j)) *
                              std::pow(h, static_cast<Real>(j));
            }
        }
        std::vector<Real> coefficients(n, Real{0.0});
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t k = 0; k <= i; ++k) {
                coefficients[i] += binomial(i, k) / binomial(n - 1u, k) * shifted[k];
            }
        }
        return coefficients;
    };
    std::vector<Real> roots;
    const auto bisect = [&](Real low, Real high) {
        Real f_low = f(low);
        while (high - low > tolerance) {
            const Real mid = Real{0.5} * (low + high);
            const Real f_mid = f(mid);
            if ((f_mid < Real{0.0}) == (f_low < Real{0.0})) {
                low = mid;
                f_low = f_mid;
            } else {
                high = mid;
            }
        }
        return Real{0.5} * (low + high);
    };
    const auto isolate = [&](const auto& self, Real low, Real high) -> void {
        const auto b = bernstein(low, high - low);
        const bool positive = std::all_of(b.begin(), b.end(), [band](Real v) { return v > band; });
        const bool negative = std::all_of(b.begin(), b.end(), [band](Real v) { return v < -band; });
        if (positive || negative) {
            return;
        }
        int sign_changes = 0;
        for (std::size_t i = 1; i < b.size(); ++i) {
            sign_changes += (b[i] < Real{0.0}) != (b[i - 1u] < Real{0.0}) ? 1 : 0;
        }
        const Real f_low = f(low);
        const Real f_high = f(high);
        if (sign_changes == 1 && std::abs(f_low) > band && std::abs(f_high) > band &&
            (f_low < Real{0.0}) != (f_high < Real{0.0})) {
            roots.push_back(bisect(low, high));
            return;
        }
        if (high - low <= tolerance) {
            roots.push_back(Real{0.5} * (low + high));
            return;
        }
        const Real mid = Real{0.5} * (low + high);
        self(self, low, mid);
        self(self, mid, high);
    };
    isolate(isolate, Real{0.0}, Real{1.0});
    std::sort(roots.begin(), roots.end());
    std::vector<Real> unique;
    for (const Real root : roots) {
        if (root <= tolerance || root >= Real{1.0} - tolerance) {
            continue;
        }
        if (unique.empty() || root - unique.back() > Real{8.0} * tolerance) {
            unique.push_back(root);
        }
    }
    return unique;
}

[[nodiscard]] std::vector<geometry::CutQuadraturePoint> segmentQuadrature(
    const Point& a,
    const Point& b,
    const Point& normal,
    int order,
    bool planar_material_diagonal)
{
    const Real measure = norm(sub(b, a));
    std::vector<geometry::CutQuadraturePoint> points;
    const auto append = [&](Real t, Real fraction) {
        auto point = interpolate(a, b, t);
        if (planar_material_diagonal) {
            // The material tests membership in the closed reference triangle
            // exactly. On this edge xi + eta = 1, and subtracting its larger
            // coordinate (at least 1/2) from one represents the other exactly.
            const std::size_t larger = point[0] >= point[1] ? 0 : 1;
            point[larger] = std::max(Real{0.5}, point[larger]);
            point[1 - larger] = Real{1} - point[larger];
        }
        points.push_back(geometry::CutQuadraturePoint{
            .point = point,
            .normal = normal,
            .weight = measure * fraction,
            .parent_coordinate = point,
            .reference_measure_factor = measure});
    };
    if (order <= 1) {
        append(Real{0.5}, Real{1.0});
    } else if (order <= 3) {
        constexpr Real offset = Real{0.28867513459481288225};
        append(Real{0.5} - offset, Real{0.5});
        append(Real{0.5} + offset, Real{0.5});
    } else {
        constexpr Real offset = Real{0.38729833462074168852};
        append(Real{0.5} - offset, Real{5.0} / Real{18.0});
        append(Real{0.5}, Real{4.0} / Real{9.0});
        append(Real{0.5} + offset, Real{5.0} / Real{18.0});
    }
    return points;
}

[[nodiscard]] std::vector<geometry::CutQuadraturePoint> polygonQuadrature(
    const std::vector<Point>& polygon,
    const Point& normal,
    int order,
    const std::vector<PointOrigin>& origins,
    StrictConstructionObservation& observation)
{
    std::vector<geometry::CutQuadraturePoint> points;
    if (polygon.size() < 3u) {
        return points;
    }
    const auto& origin = polygon.front();
    for (std::size_t i = 1u; i + 1u < polygon.size(); ++i) {
        const auto& b = polygon[i];
        const auto& c = polygon[i + 1u];
        const Real area = Real{0.5} *
                          norm(cross(sub(b, origin), sub(c, origin)));
        if (!(area > Real{0.0})) {
            const bool structural_zero =
                structuralRepeat(origin, origins.front(), b, origins[i]) ||
                structuralRepeat(origin, origins.front(), c, origins[i + 1u]) ||
                structuralRepeat(b, origins[i], c, origins[i + 1u]);
            if (!(area == 0 && structural_zero)) observation.unresolved();
            continue;
        }
        const auto append = [&](Real l0, Real l1, Real l2, Real fraction) {
            const auto point = add(add(scale(origin, l0), scale(b, l1)),
                                   scale(c, l2));
            points.push_back(geometry::CutQuadraturePoint{
                .point = point,
                .normal = normal,
                .weight = area * fraction,
                .parent_coordinate = point,
                .reference_measure_factor = area});
        };
        if (order <= 1) {
            constexpr Real third = Real{1.0} / Real{3.0};
            append(third, third, third, Real{1.0});
        } else if (order == 2) {
            constexpr Real high = Real{2.0} / Real{3.0};
            constexpr Real low = Real{1.0} / Real{6.0};
            constexpr Real weight = Real{1.0} / Real{3.0};
            append(high, low, low, weight);
            append(low, high, low, weight);
            append(low, low, high, weight);
        } else {
            // A symmetric rule with positive weights (degree 3 takes the
            // degree-4 rule); its weights sum to the reference area 1/2.
            const quadrature::SymmetricTriangleQuadrature rule(order == 3 ? 4 : order);
            for (std::size_t q = 0; q < rule.num_points(); ++q) {
                const auto xi = rule.point(q);
                append(Real{1.0} - xi[0] - xi[1], xi[0], xi[1], Real{2.0} * rule.weight(q));
            }
        }
    }
    return points;
}

[[nodiscard]] std::uint64_t stableFragmentId(
    const GeneratedActiveBoundaryRequest& request,
    GlobalIndex parent_cell_identity,
    GlobalIndex parent_face_identity,
    std::optional<std::size_t> interval = std::nullopt) noexcept
{
    std::uint64_t hash = 1469598103934665603ull;
    const auto mix = [&hash](std::uint64_t value) noexcept {
        hash ^= value;
        hash *= 1099511628211ull;
    };
    mix(static_cast<std::uint64_t>(request.resolvedActiveBoundaryMarker()));
    mix(static_cast<std::uint64_t>(parent_cell_identity));
    mix(static_cast<std::uint64_t>(parent_face_identity));
    mix(static_cast<std::uint64_t>(request.side));
    mix(request.source_value_revision);
    mix(request.mesh_geometry_revision);
    mix(request.mesh_topology_revision);
    mix(request.ownership_revision);
    if (interval) {
        mix(*interval);
        if (hash == 0u) return 1u; // Zero requests an automatically assigned ID.
    }
    return hash;
}

// Interface fragments and volume regions grouped by parent cell, and active
// contact fragments grouped by parent cell and face, each group in source
// order.  Built once per active-boundary construction so that the per-face
// lookups visit only the records of the face's parent cell, in the same order
// as a scan of the full source lists.
// Source indices grouped by parent cell, each group in increasing source
// order: a compressed row per local cell (counting sort), so building the
// index costs two passes over the sources and no per-cell allocation.
class CellIndexLists {
public:
    template <typename Sources>
    explicit CellIndexLists(const Sources& sources)
    {
        MeshIndex max_cell = static_cast<MeshIndex>(-1);
        for (const auto& source : sources) {
            max_cell = std::max(max_cell, source.parent_cell);
        }
        if (max_cell < static_cast<MeshIndex>(0)) {
            return;
        }
        offsets_.assign(static_cast<std::size_t>(max_cell) + 2u, 0u);
        for (const auto& source : sources) {
            if (source.parent_cell >= static_cast<MeshIndex>(0)) {
                ++offsets_[static_cast<std::size_t>(source.parent_cell) + 1u];
            }
        }
        for (std::size_t cell = 1; cell < offsets_.size(); ++cell) {
            offsets_[cell] += offsets_[cell - 1u];
        }
        entries_.resize(offsets_.back());
        auto cursor = offsets_;
        for (std::size_t i = 0; i < sources.size(); ++i) {
            const auto cell = sources[i].parent_cell;
            if (cell >= static_cast<MeshIndex>(0)) {
                entries_[cursor[static_cast<std::size_t>(cell)]++] = i;
            }
        }
    }

    [[nodiscard]] std::span<const std::size_t> of(MeshIndex cell) const noexcept
    {
        if (cell < static_cast<MeshIndex>(0) ||
            static_cast<std::size_t>(cell) + 1u >= offsets_.size()) {
            return {};
        }
        const auto begin = offsets_[static_cast<std::size_t>(cell)];
        const auto end = offsets_[static_cast<std::size_t>(cell) + 1u];
        return std::span<const std::size_t>(entries_.data() + begin,
                                            end - begin);
    }

private:
    std::vector<std::size_t> offsets_{};
    std::vector<std::size_t> entries_{};
};

struct CellSourceIndex {
    using ContactList =
        std::vector<const GeneratedInterfaceBoundaryIntersectionFragment*>;

    CellIndexLists fragments;
    CellIndexLists regions;
    std::map<std::pair<MeshIndex, MeshIndex>, ContactList> contacts;
    std::unordered_map<std::uint64_t, const CutInterfaceFragment*> material_surfaces;

    CellSourceIndex(
        const LevelSetInterfaceDomain& domain,
        const GeneratedInterfaceBoundaryIntersectionDomain& contact_domain)
        : fragments(domain.fragments()), regions(domain.volumeRegions())
    {
        if (domain.request().implicit_quadrature_backend == "PlanarMaterial") {
            for (const auto& surface : domain.fragments()) {
                if (surface.active()) material_surfaces.emplace(surface.stable_id, &surface);
            }
        }
        for (const auto& fragment : contact_domain.fragments()) {
            if (fragment.active()) {
                contacts[{fragment.parent_cell, fragment.parent_face}]
                    .push_back(&fragment);
            }
        }
    }

    [[nodiscard]] static std::span<const std::size_t> of(
        const CellIndexLists& lists,
        MeshIndex cell) noexcept
    {
        return lists.of(cell);
    }
};

[[nodiscard]] std::vector<const GeneratedInterfaceBoundaryIntersectionFragment*>
contactFragmentsForFace(
    const CellSourceIndex& index,
    MeshIndex cell,
    MeshIndex face)
{
    const auto found = index.contacts.find({cell, face});
    if (found == index.contacts.end()) {
        return {};
    }
    return found->second;
}

struct MaterialWallInterval {
    Point start{}, end{};
    std::uint64_t region{0};
};

[[nodiscard]] std::vector<MaterialWallInterval> planarMaterialWallIntervals(
    const LevelSetInterfaceDomain& domain, const CellSourceIndex& index, MeshIndex cell,
    LocalIndex local_face, const Point& a, const Point& b, geometry::CutIntegrationSide side)
{
    const auto facet = 1u << local_face;
    const Point direction = sub(b, a);
    const auto precedes = [&](const Point& p, const Point& q) { return dot(sub(p, q), direction) < 0; };
    std::vector<MaterialWallInterval> edges;
    for (const auto i : CellSourceIndex::of(index.regions, cell)) {
        const auto& region = domain.volumeRegions()[i];
        if (!region.active() || region.side != side) continue;
        if (region.full_cell_equivalent) return {{a, b, region.stable_id}};
        if (region.reference_subcells.empty()) {
            throw std::invalid_argument("a cut planar material region requires its reference triangles");
        }
        for (const auto& triangle : region.reference_subcells) {
            if (triangle.vertex_count != 3) {
                throw std::invalid_argument("planar material wall clipping requires reference triangles");
            }
            for (std::size_t j = 0; j < 3; ++j) {
                const auto k = (j + 1) % 3;
                if (!(triangle.parent_facet_masks[j] & triangle.parent_facet_masks[k] & facet)) continue;
                auto p = triangle.vertices[j], q = triangle.vertices[k];
                if (p == q) continue;
                if (precedes(q, p)) std::swap(p, q);
                edges.push_back({p, q, region.stable_id});
            }
        }
    }
    // Triangulation seams within one region share its coefficients. Distinct
    // regions can meet at a point and still require independent wall rules.
    std::sort(edges.begin(), edges.end(), [&](const auto& l, const auto& r) { return precedes(l.start, r.start); });
    std::vector<MaterialWallInterval> intervals;
    for (const auto& edge : edges) {
        if (intervals.empty() || intervals.back().region != edge.region || precedes(intervals.back().end, edge.start)) {
            intervals.push_back(edge);
        } else if (precedes(intervals.back().end, edge.end)) {
            intervals.back().end = edge.end;
        }
    }
    return intervals;
}

[[nodiscard]] bool matchesAuthoritativeContactVertex(
    const Point& point,
    const std::vector<const GeneratedInterfaceBoundaryIntersectionFragment*>&
        contacts,
    Real tolerance) noexcept
{
    for (const auto* contact : contacts) {
        for (const auto& vertex : contact->vertices) {
            if (samePoint(point, vertex, tolerance)) {
                return true;
            }
        }
    }
    return false;
}

[[nodiscard]] bool allZero(const std::vector<SignedPoint>& points) noexcept
{
    return std::all_of(points.begin(), points.end(), [](const auto& point) {
        return point.value == Real{0.0};
    });
}

[[nodiscard]] bool hasAuthoritativeInterfaceFragment(
    const LevelSetInterfaceDomain& domain,
    const CellSourceIndex& index,
    MeshIndex cell) noexcept
{
    const auto candidates = CellSourceIndex::of(index.fragments, cell);
    return std::any_of(
        candidates.begin(),
        candidates.end(),
        [&domain, cell](std::size_t i) {
            const auto& fragment = domain.fragments()[i];
            return fragment.active() && fragment.parent_cell == cell;
        });
}

[[nodiscard]] std::optional<geometry::CutIntegrationSide>
authoritativeFullCellSide(const LevelSetInterfaceDomain& domain,
                          const CellSourceIndex& index,
                          MeshIndex cell)
{
    std::optional<geometry::CutIntegrationSide> side;
    for (const auto i : CellSourceIndex::of(index.regions, cell)) {
        const auto& region = domain.volumeRegions()[i];
        if (!region.active() || region.parent_cell != cell ||
            !region.full_cell_equivalent) {
            continue;
        }
        if (side.has_value() && *side != region.side) {
            throw std::invalid_argument(
                "sharp active-boundary construction found conflicting authoritative full-cell phases");
        }
        side = region.side;
    }
    return side;
}

[[nodiscard]] bool sameRevisionKey(
    const GeneratedActiveBoundaryRequest& active,
    const CutInterfaceDomainRequest& interface,
    const GeneratedInterfaceBoundaryIntersectionRequest& contact) noexcept
{
    return active.source.identifier() == interface.source.identifier() &&
           active.source.identifier() == contact.source.identifier() &&
           active.source.layout_revision == interface.source.layout_revision &&
           active.source.layout_revision == contact.source.layout_revision &&
           active.source_value_revision == interface.source.value_revision &&
           active.source_value_revision == contact.source_value_revision &&
           active.mesh_geometry_revision == interface.mesh_geometry_revision &&
           active.mesh_geometry_revision == contact.mesh_geometry_revision &&
           active.mesh_topology_revision == interface.mesh_topology_revision &&
           active.mesh_topology_revision == contact.mesh_topology_revision &&
           active.ownership_revision == interface.ownership_revision &&
           active.ownership_revision == contact.ownership_revision &&
           active.quadrature_policy_key == interface.quadrature_policy_key &&
           active.quadrature_policy_key == contact.quadrature_policy_key &&
           active.coefficient_classification_policy ==
               interface.coefficient_classification_policy &&
           active.coefficient_classification_policy ==
               contact.coefficient_classification_policy &&
           active.resolvedCoefficientClassificationBand() ==
               interface.resolvedCoefficientClassificationBand() &&
           active.resolvedCoefficientClassificationBand() ==
               contact.resolvedCoefficientClassificationBand();
}

struct RepresentedImplicitProvenance {
    std::string geometry_mode{};
    std::string backend{};
    std::string fallback_status{};
};

[[nodiscard]] RepresentedImplicitProvenance representedImplicitForCell(
    const LevelSetInterfaceDomain& domain,
    const CellSourceIndex& index,
    MeshIndex cell)
{
    RepresentedImplicitProvenance represented;
    represented.geometry_mode = domain.request().implicit_geometry_mode;
    const auto merge = [&](const std::string& backend,
                           const std::string& fallback_status) {
        const std::string selected_backend =
            backend.empty() ? domain.request().implicit_quadrature_backend
                            : backend;
        const std::string selected_fallback =
            fallback_status.empty()
                ? domain.request().implicit_fallback_status
                : fallback_status;
        if (!represented.backend.empty() &&
            represented.backend != selected_backend) {
            throw std::invalid_argument(
                "sharp active-boundary construction found multiple represented implicit backends on one parent cell");
        }
        if (!represented.fallback_status.empty() &&
            represented.fallback_status != selected_fallback) {
            throw std::invalid_argument(
                "sharp active-boundary construction found multiple implicit fallback states on one parent cell");
        }
        represented.backend = selected_backend;
        represented.fallback_status = selected_fallback;
    };
    for (const auto i : CellSourceIndex::of(index.fragments, cell)) {
        const auto& fragment = domain.fragments()[i];
        if (fragment.active() && fragment.parent_cell == cell) {
            merge(fragment.implicit_quadrature_backend,
                  fragment.implicit_fallback_status);
        }
    }
    for (const auto i : CellSourceIndex::of(index.regions, cell)) {
        const auto& region = domain.volumeRegions()[i];
        if (region.active() && region.parent_cell == cell) {
            merge(region.implicit_quadrature_backend,
                  region.implicit_fallback_status);
        }
    }
    if (represented.backend.empty()) {
        represented.backend = domain.request().implicit_quadrature_backend;
        represented.fallback_status =
            domain.request().implicit_fallback_status;
    }
    if (represented.geometry_mode.empty() || represented.backend.empty() ||
        represented.backend == "Auto" || represented.backend == "Unknown") {
        throw std::invalid_argument(
            "sharp active-boundary construction requires an explicit represented implicit backend");
    }
    return represented;
}

} // namespace

std::string GeneratedActiveBoundaryMarkerKey::stableKey() const
{
    const Real canonical_isovalue =
        isovalue == Real{0.0}
            ? Real{0.0}
            : isovalue;
    std::ostringstream encoded_isovalue;
    encoded_isovalue.imbue(
        std::locale::classic());
    encoded_isovalue
        << std::scientific
        << std::setprecision(
               std::numeric_limits<
                   Real>::max_digits10)
        << canonical_isovalue;

    std::string key;
    const auto append_component =
        [&](std::string_view value) {
            key += std::to_string(
                value.size());
            key.push_back(':');
            key.append(value);
        };
    append_component(
        std::to_string(
            static_cast<int>(
                source.kind)));
    if (source.kind ==
        CutInterfaceSourceKind::Field) {
        append_component(
            std::to_string(
                source.field_id));
    } else {
        append_component(
            source.evaluator_id);
    }
    append_component(domain_id);
    append_component(
        encoded_isovalue.str());
    append_component(
        std::to_string(interface_marker));
    append_component(
        std::to_string(boundary_marker));
    append_component(
        std::to_string(
            static_cast<int>(side)));
    return key;
}

std::uint64_t stableGeneratedActiveBoundaryMarkerHash(
    const GeneratedActiveBoundaryMarkerKey& key)
{
    std::uint64_t hash = 1469598103934665603ull;
    for (const char value : key.stableKey()) {
        hash ^= static_cast<unsigned char>(value);
        hash *= 1099511628211ull;
    }
    return hash;
}

int stableGeneratedActiveBoundaryMarker(
    const GeneratedActiveBoundaryMarkerKey& key,
    int marker_base,
    int marker_range)
{
    if (key.requested_marker >= 0) {
        return key.requested_marker;
    }
    if (marker_base < 0 || marker_range <= 0 ||
        key.boundary_marker < 0 || key.interface_marker < 0 ||
        key.side == geometry::CutIntegrationSide::Interface ||
        !key.source.valid()) {
        throw std::invalid_argument(
            "generated active-boundary marker key is invalid");
    }
    return marker_base + static_cast<int>(
                             stableGeneratedActiveBoundaryMarkerHash(key) %
                             static_cast<std::uint64_t>(marker_range));
}

bool GeneratedActiveBoundaryRequest::valid() const noexcept
{
    return source.valid() && !generated_domain_id.empty() &&
           interface_marker >= 0 && boundary_marker >= 0 &&
           side != geometry::CutIntegrationSide::Interface &&
           std::isfinite(isovalue) &&
           std::isfinite(tolerance) &&
           tolerance > Real{0.0} && quadrature_order >= 0 &&
           validLevelSetCoefficientClassificationPolicy(
               coefficient_classification_policy) &&
           frame == geometry::CutGeometryFrame::Reference &&
           (source.value_revision == 0u ||
            source_value_revision == 0u ||
            source.value_revision == source_value_revision);
}

int GeneratedActiveBoundaryRequest::resolvedActiveBoundaryMarker() const
{
    GeneratedActiveBoundaryMarkerKey key;
    key.source = source;
    key.domain_id = generated_domain_id;
    key.isovalue = isovalue;
    key.interface_marker = interface_marker;
    key.boundary_marker = boundary_marker;
    key.side = side;
    key.requested_marker = active_boundary_marker;
    return stableGeneratedActiveBoundaryMarker(key);
}

bool GeneratedActiveBoundaryFragment::active() const noexcept
{
    return interface_marker >= 0 && boundary_marker >= 0 &&
           active_boundary_marker >= 0 && parent_cell >= 0 &&
           parent_face >= 0 && side != geometry::CutIntegrationSide::Interface &&
           !represented_implicit_geometry_mode.empty() &&
           !represented_implicit_quadrature_backend.empty() &&
           std::isfinite(measure) && measure > Real{0.0} &&
           !quadrature_points.empty();
}

geometry::CutQuadratureRule
GeneratedActiveBoundaryFragment::toCutQuadratureRule(
    const GeneratedActiveBoundaryRequest& request) const
{
    if (!active()) {
        throw std::invalid_argument(
            "cannot convert an inactive generated active-boundary fragment");
    }
    geometry::CutQuadratureRule rule;
    rule.kind = geometry::CutQuadratureKind::Interface;
    rule.side = side;
    rule.geometric_dimension = -1;
    rule.points = quadrature_points;
    rule.linear_corner_surface = linear_corner_surface;
    rule.measure = measure;
    rule.parent_measure = parent_measure;
    rule.volume_fraction = parent_measure > Real{0.0}
                               ? measure / parent_measure
                               : Real{0.0};
    rule.exact_for_constants = true;
    rule.exact_polynomial_order = achieved_quadrature_order;
    rule.policy.kind = geometry::CutQuadratureConstructionKind::TopologySubdivision;
    rule.policy.polynomial_order = achieved_quadrature_order;
    rule.policy.moment_fitted = false;
    rule.policy.name = full_face_equivalent
                           ? "full-active-exterior-boundary"
                           : "sharp-clipped-active-exterior-boundary";
    rule.provenance.embedded_geometry_id = request.source.identifier();
    rule.provenance.cut_topology_id = topology_id;
    rule.provenance.parent_entity = parent_cell;
    rule.provenance.parent_boundary_entity = parent_face;
    rule.provenance.parent_entity_global_id = parent_cell_global_id;
    rule.provenance.parent_boundary_entity_global_id =
        parent_face_global_id;
    rule.provenance.owner_rank = owner_rank;
    rule.provenance.marker = active_boundary_marker;
    rule.provenance.cut_topology_revision = stable_id;
    rule.provenance.predicate_policy_key = request.quadrature_policy_key;
    rule.provenance.coefficient_classification_policy =
        request.coefficient_classification_policy;
    rule.provenance.coefficient_classification_band =
        request.resolvedCoefficientClassificationBand();
    rule.provenance.source_value_revision = request.source_value_revision;
    if (source_volume_region_stable_id) {
        rule.provenance.source_stable_id = source_volume_region_stable_id;
    } else if (source_interface_stable_ids.size() == 1u) {
        rule.provenance.source_stable_id = source_interface_stable_ids.front();
    }
    rule.provenance.construction = rule.policy.kind;
    rule.provenance.frame = request.frame;
    rule.provenance.implicit_geometry_mode =
        represented_implicit_geometry_mode;
    rule.provenance.implicit_quadrature_backend =
        represented_implicit_quadrature_backend;
    rule.provenance.selected_implicit_quadrature_backend =
        represented_implicit_quadrature_backend;
    rule.provenance.implicit_fallback_status =
        represented_implicit_fallback_status;
    rule.provenance.requested_quadrature_order = request.quadrature_order;
    rule.provenance.achieved_quadrature_order = achieved_quadrature_order;
    rule.provenance_id = request.source.identifier();
    rule.frame = request.frame;
    rule.full_cell_equivalent = full_face_equivalent;
    return rule;
}

GeneratedActiveBoundaryDomain::GeneratedActiveBoundaryDomain(
    GeneratedActiveBoundaryRequest request)
    : request_(std::move(request))
{
    if (!request_.valid()) {
        throw std::invalid_argument(
            "generated active-boundary request is invalid");
    }
    request_.active_boundary_marker = request_.resolvedActiveBoundaryMarker();
}

const GeneratedActiveBoundaryRequest&
GeneratedActiveBoundaryDomain::request() const noexcept
{
    return request_;
}

int GeneratedActiveBoundaryDomain::marker() const noexcept
{
    return request_.active_boundary_marker;
}

bool GeneratedActiveBoundaryDomain::empty() const noexcept
{
    return fragments_.empty();
}

const std::vector<GeneratedActiveBoundaryFragment>&
GeneratedActiveBoundaryDomain::fragments() const noexcept
{
    return fragments_;
}

void GeneratedActiveBoundaryDomain::addFragment(
    GeneratedActiveBoundaryFragment fragment)
{
    if (fragment.interface_marker < 0) {
        fragment.interface_marker = request_.interface_marker;
    }
    if (fragment.boundary_marker < 0) {
        fragment.boundary_marker = request_.boundary_marker;
    }
    if (fragment.active_boundary_marker < 0) {
        fragment.active_boundary_marker = request_.active_boundary_marker;
    }
    if (fragment.side == geometry::CutIntegrationSide::Interface) {
        fragment.side = request_.side;
    }
    if (fragment.local_fragment_index == INVALID_LOCAL_INDEX) {
        fragment.local_fragment_index =
            static_cast<LocalIndex>(fragments_.size());
    }
    if (fragment.stable_id == 0u) {
        const auto cell_identity =
            fragment.parent_cell_global_id != INVALID_GLOBAL_INDEX
                ? fragment.parent_cell_global_id
                : static_cast<GlobalIndex>(fragment.parent_cell);
        const auto face_identity =
            fragment.parent_face_global_id != INVALID_GLOBAL_INDEX
                ? fragment.parent_face_global_id
                : static_cast<GlobalIndex>(fragment.parent_face);
        fragment.stable_id = stableFragmentId(
            request_, cell_identity, face_identity);
    }
    std::sort(fragment.source_contact_stable_ids.begin(),
              fragment.source_contact_stable_ids.end());
    fragment.source_contact_stable_ids.erase(
        std::unique(fragment.source_contact_stable_ids.begin(),
                    fragment.source_contact_stable_ids.end()),
        fragment.source_contact_stable_ids.end());
    std::sort(fragment.source_interface_stable_ids.begin(),
              fragment.source_interface_stable_ids.end());
    fragment.source_interface_stable_ids.erase(
        std::unique(fragment.source_interface_stable_ids.begin(),
                    fragment.source_interface_stable_ids.end()),
        fragment.source_interface_stable_ids.end());
    if (!fragment.active()) {
        throw std::invalid_argument(
            "generated active-boundary fragment is invalid");
    }
    fragments_.push_back(std::move(fragment));
}

GeneratedActiveBoundarySummary
GeneratedActiveBoundaryDomain::summary() const
{
    GeneratedActiveBoundarySummary summary;
    std::unordered_set<MeshIndex> faces;
    for (const auto& fragment : fragments_) {
        if (!fragment.active()) {
            continue;
        }
        ++summary.fragment_count;
        summary.quadrature_point_count += fragment.quadrature_points.size();
        summary.measure += fragment.measure;
        if (!faces.insert(fragment.parent_face).second) {
            continue;
        }
        summary.parent_measure += fragment.parent_measure;
        if (fragment.full_face_equivalent) {
            ++summary.full_face_count;
        } else {
            ++summary.cut_face_count;
        }
    }
    return summary;
}

std::vector<geometry::CutQuadratureRule>
GeneratedActiveBoundaryDomain::boundaryQuadratureRules() const
{
    std::vector<geometry::CutQuadratureRule> rules;
    rules.reserve(fragments_.size());
    for (const auto& fragment : fragments_) {
        if (fragment.active()) {
            rules.push_back(fragment.toCutQuadratureRule(request_));
        }
    }
    std::sort(rules.begin(), rules.end(), cutQuadratureRuleDeterministicLess);
    return rules;
}

GeneratedActiveBoundaryDomain buildGeneratedActiveBoundaryDomain(
    GeneratedActiveBoundaryRequest request,
    const LevelSetInterfaceDomain& interface_domain,
    const GeneratedInterfaceBoundaryIntersectionDomain& contact_domain,
    const assembly::IMeshAccess& mesh,
    const GeneratedActiveBoundaryScalarField& scalar_field)
{
    return buildGeneratedActiveBoundaryDomain(
        std::move(request), interface_domain, contact_domain, mesh,
        scalar_field, 1);
}

GeneratedActiveBoundaryDomain buildGeneratedActiveBoundaryDomain(
    GeneratedActiveBoundaryRequest request,
    const LevelSetInterfaceDomain& interface_domain,
    const GeneratedInterfaceBoundaryIntersectionDomain& contact_domain,
    const assembly::IMeshAccess& mesh,
    const GeneratedActiveBoundaryScalarField& scalar_field,
    int threads)
{
    if (!request.valid() || !scalar_field.valid()) {
        throw std::invalid_argument(
            "generated active-boundary construction requires a valid request and scalar field");
    }
    if (mesh.parallelSize() > 1 && !mesh.globalEntityIdsAvailable()) {
        throw std::invalid_argument(
            "distributed active-boundary geometry requires globally unique cell and face ids");
    }
    if (request.interface_marker != interface_domain.marker() ||
        request.boundary_marker != contact_domain.boundaryMarker() ||
        !sameRevisionKey(request,
                         interface_domain.request(),
                         contact_domain.request())) {
        throw std::invalid_argument(
            "generated active-boundary inputs do not share one geometry revision key");
    }
    GeneratedActiveBoundaryDomain domain(std::move(request));
    const auto& req = domain.request();
    const Real coefficient_band =
        req.resolvedCoefficientClassificationBand();
    const CellSourceIndex source_index(interface_domain, contact_domain);
    const bool global_ids = mesh.globalEntityIdsAvailable();

    // The owned boundary faces in visit order.  Their local face index is
    // looked up here, on one thread (a mesh may build a cell-to-face table on
    // first use); a lookup failure is kept and raised where the per-face
    // construction needs the index, as before.
    struct OwnedBoundaryFace {
        GlobalIndex face{0};
        GlobalIndex cell{0};
        LocalIndex local_face{0};
        std::exception_ptr local_face_error{};
    };
    std::vector<OwnedBoundaryFace> owned_faces;
    mesh.forEachBoundaryFace(
        req.boundary_marker,
        [&](GlobalIndex face, GlobalIndex cell) {
            if (!mesh.isOwnedCell(cell)) {
                return;
            }
            OwnedBoundaryFace item;
            item.face = face;
            item.cell = cell;
            try {
                item.local_face = mesh.getLocalFaceIndex(face, cell);
            } catch (...) {
                item.local_face_error = std::current_exception();
            }
            owned_faces.push_back(std::move(item));
        });

    // Each face's fragments depend only on that face; faces run on the
    // geometry threads (FE/Core/DeterministicParallel.h) into their own slot
    // and are added in visit order, so the domain does not depend on the
    // thread count.
    std::vector<std::vector<GeneratedActiveBoundaryFragment>> face_fragments(
        owned_faces.size());
    const auto build_face = [&](std::size_t item_index) {
        const auto& item = owned_faces[item_index];
        const GlobalIndex face = item.face;
        const GlobalIndex cell = item.cell;
        auto& result = face_fragments[item_index];
        [&] {
            const auto type = mesh.getCellType(cell);
            const auto represented = representedImplicitForCell(
                interface_domain, source_index, static_cast<MeshIndex>(cell));
            const bool planar_material = represented.backend == "PlanarMaterial";
            if (item.local_face_error) {
                std::rethrow_exception(item.local_face_error);
            }
            const auto local_face = item.local_face;
            const auto corners = localFaceCorners(type, local_face);
            if (corners.size() < 2u) {
                throw std::invalid_argument(
                    "sharp active-boundary clipping encountered an unsupported parent face");
            }
            std::vector<GlobalIndex> cell_nodes;
            mesh.getCellNodes(cell, cell_nodes);
            if (cell_nodes.empty()) {
                throw std::invalid_argument(
                    "sharp active-boundary clipping found an empty cell-node list");
            }
            const auto reference_nodes = referenceCellNodes(type, cell_nodes.size());
            std::vector<Point> face_points;
            StrictConstructionObservation observation;
            for (const auto i : CellSourceIndex::of(
                     source_index.fragments, static_cast<MeshIndex>(cell))) {
                const auto& source = interface_domain.fragments()[i];
                if (source.parent_cell == static_cast<MeshIndex>(cell))
                    observation.combine(source.construction_observation);
            }
            for (const auto i : CellSourceIndex::of(
                     source_index.regions, static_cast<MeshIndex>(cell))) {
                const auto& source = interface_domain.volumeRegions()[i];
                if (source.parent_cell == static_cast<MeshIndex>(cell))
                    observation.combine(source.construction_observation);
            }
            // The fragment of the active part @p clipped of the face.
            const auto emit_fragment =
                [&](const std::vector<Point>& clipped,
                    const std::vector<PointOrigin>& origins,
                    const std::vector<const GeneratedInterfaceBoundaryIntersectionFragment*>& contacts,
                    const Point& normal,
                    Real measure,
                    Real parent_measure,
                    StrictConstructionObservation& observation,
                    std::uint64_t source_region = 0) {
                GeneratedActiveBoundaryFragment fragment;
                fragment.source_volume_region_stable_id = source_region;
                fragment.parent_cell = cell;
                fragment.parent_face = face;
                fragment.parent_cell_global_id = global_ids
                                                     ? mesh.getCellGlobalId(cell)
                                                     : cell;
                fragment.parent_face_global_id = global_ids
                                                     ? mesh.getBoundaryFaceGlobalId(face)
                                                     : face;
                fragment.owner_rank =
                    mesh.getBoundaryFaceOwnerRank(face, cell);
                fragment.side = req.side;
                fragment.represented_implicit_geometry_mode =
                    represented.geometry_mode;
                fragment.represented_implicit_quadrature_backend =
                    represented.backend;
                fragment.represented_implicit_fallback_status =
                    represented.fallback_status;
                fragment.boundary_normal = normal;
                fragment.measure = measure;
                fragment.parent_measure = parent_measure;
                fragment.full_face_equivalent =
                    std::abs(measure - parent_measure) <=
                    Real{128.0} * std::numeric_limits<Real>::epsilon() *
                        std::max(Real{1.0}, parent_measure);
                fragment.achieved_quadrature_order =
                    std::min(req.quadrature_order, 5);
                fragment.topology_id =
                    "active-boundary:" +
                    std::to_string(fragment.parent_face_global_id) + ":" +
                    std::to_string(static_cast<int>(req.side));
                fragment.vertices = clipped;
                geometry::LinearCornerSurfaceSource source;
                if (represented.backend == "LinearCorner" && origins.size() <= source.edges.size() &&
                    std::all_of(origins.begin(), origins.end(), [](const PointOrigin& p) { return p.known(); })) {
                    source.isovalue = req.isovalue;
                    source.count = static_cast<std::uint8_t>(origins.size());
                    for (std::size_t i = 0; i < origins.size(); ++i) {
                        source.edges[i] = {static_cast<std::uint8_t>(origins[i].first),
                                           static_cast<std::uint8_t>(origins[i].second)};
                    }
                    fragment.linear_corner_surface = source;
                }
                for (const auto* contact : contacts) {
                    if ((contact->parent_cell_global_id != INVALID_GLOBAL_INDEX &&
                         contact->parent_cell_global_id !=
                             fragment.parent_cell_global_id) ||
                        (contact->parent_face_global_id != INVALID_GLOBAL_INDEX &&
                         contact->parent_face_global_id !=
                             fragment.parent_face_global_id) ||
                        (contact->owner_rank >= 0 &&
                         contact->owner_rank != fragment.owner_rank)) {
                        throw std::invalid_argument(
                            "sharp active-boundary fragment and contact trace have inconsistent global ownership metadata");
                    }
                    if (contact->represented_implicit_geometry_mode !=
                            fragment.represented_implicit_geometry_mode ||
                        contact->represented_implicit_quadrature_backend !=
                            fragment.represented_implicit_quadrature_backend ||
                        contact->represented_implicit_fallback_status !=
                            fragment.represented_implicit_fallback_status) {
                        throw std::invalid_argument(
                            "sharp active-boundary fragment and authoritative contact trace use different represented implicit backends");
                    }
                    if (represented.backend != "LinearCorner") {
                        // These contact points are already on this reference edge.
                        // Link the ones on the closed interval, including tangencies.
                        const auto direction = sub(clipped[1], clipped[0]);
                        const auto in_interval = [&](const Point& vertex) {
                            return dot(sub(vertex, clipped[0]), direction) >= 0 &&
                                   dot(sub(vertex, clipped[1]), direction) <= 0;
                        };
                        if (std::none_of(contact->vertices.begin(), contact->vertices.end(), in_interval)) {
                            continue;
                        }
                    }
                    fragment.source_contact_stable_ids.push_back(contact->stable_id);
                    fragment.source_interface_stable_ids.push_back(
                        contact->source_interface_stable_id);
                }
                if (mesh.dimension() == 2) {
                    fragment.quadrature_points = segmentQuadrature(
                        clipped[0],
                        clipped[1],
                        normal,
                        fragment.achieved_quadrature_order,
                        planar_material && local_face == 1);
                } else {
                    fragment.quadrature_points = polygonQuadrature(
                        clipped,
                        normal,
                        fragment.achieved_quadrature_order,
                        origins,
                        observation);
                }
                fragment.construction_observation = observation.state;
                result.push_back(std::move(fragment));
            };
            if (represented.backend != "LinearCorner") {
                if (mesh.dimension() != 2 || (!planar_material && !scalar_field.value_in_cell)) {
                    throw std::invalid_argument(
                        "sharp active-boundary clipping of " + represented.backend +
                        " geometry restricts the level set to 2D boundary edges and needs it in the cell");
                }
                if (!hasStraightReferenceEdges(type) || corners.size() != 2u) {
                    throw std::invalid_argument(
                        "sharp active-boundary clipping of " + represented.backend +
                        " geometry found an unsupported parent cell or face");
                }
                const auto& a = reference_nodes[corners[0]];
                const auto& b = reference_nodes[corners[1]];
                const std::vector<Point> face_ends{a, b};
                const auto normal = outwardReferenceNormal(reference_nodes, face_ends, mesh.dimension());
                const Real parent_measure = polygonMeasure(face_ends, mesh.dimension());
                if (!(parent_measure > Real{0.0}) || !std::isfinite(parent_measure)) {
                    throw std::invalid_argument(
                        "sharp active-boundary clipping found a degenerate parent face");
                }
                const auto contacts = contactFragmentsForFace(source_index, static_cast<MeshIndex>(cell),
                                                              static_cast<MeshIndex>(face));
                if (planar_material) {
                    if (type != ElementType::Triangle3) {
                        throw std::invalid_argument("planar material wall clipping requires a Triangle3 parent");
                    }
                    std::map<std::uint64_t, CellSourceIndex::ContactList> region_contacts;
                    for (const auto* contact : contacts) {
                        const auto source = source_index.material_surfaces.find(contact->source_interface_stable_id);
                        if (source == source_index.material_surfaces.end() ||
                            source->second->parent_cell != cell || !source->second->volume_incidence) {
                            throw std::invalid_argument("planar material contact lacks its incident surface regions");
                        }
                        const auto& surface = *source->second;
                        if (contact->vertices.size() != 1 ||
                            std::none_of(surface.vertices.begin(), surface.vertices.end(), [&](const auto& v) {
                                return (v.parent_facet_mask & (1u << local_face)) &&
                                       v.parent_coordinate == contact->vertices.front();
                            })) {
                            throw std::invalid_argument("planar material contact is not a source vertex on the marked facet");
                        }
                        const auto& incidence = *surface.volume_incidence;
                        const auto region = req.side == geometry::CutIntegrationSide::Negative
                                                ? incidence.negative : incidence.positive;
                        if (region) region_contacts[region].push_back(contact);
                    }
                    const auto intervals = planarMaterialWallIntervals(
                        interface_domain, source_index, static_cast<MeshIndex>(cell), local_face, a, b, req.side);
                    result.reserve(intervals.size());
                    for (const auto& interval : intervals) {
                        const auto& sources = region_contacts[interval.region];
                        const auto has_end = [&](const Point& end) {
                            if (end == a || end == b) return true;
                            return std::any_of(sources.begin(), sources.end(), [&](const auto* contact) {
                                return std::find(contact->vertices.begin(), contact->vertices.end(), end) !=
                                       contact->vertices.end();
                            });
                        };
                        if (!has_end(interval.start) || !has_end(interval.end)) {
                            throw std::invalid_argument("planar material wall interval lacks an incident contact vertex");
                        }
                        const std::vector<Point> clipped{interval.start, interval.end};
                        emit_fragment(clipped, {}, sources, normal, norm(sub(interval.end, interval.start)),
                                      parent_measure, observation, interval.region);
                    }
                    return;
                }
                // A polynomial restriction supplies the edge roots for the implicit FE backends.
                const auto value_at = [&](Real t) {
                    const Real value =
                        scalar_field.value_in_cell(static_cast<MeshIndex>(cell), interpolate(a, b, t)) -
                        req.isovalue;
                    if (!std::isfinite(value)) {
                        throw std::invalid_argument(
                            "sharp active-boundary clipping found a non-finite level-set value");
                    }
                    return value;
                };
                // A cell without an interface fragment is one represented phase.
                std::vector<Real> breaks{Real{0.0}};
                std::optional<Real> full_value;
                if (!hasAuthoritativeInterfaceFragment(interface_domain, source_index,
                                                       static_cast<MeshIndex>(cell))) {
                    const auto full_side = authoritativeFullCellSide(interface_domain, source_index,
                                                                     static_cast<MeshIndex>(cell));
                    if (!full_side.has_value()) {
                        throw std::invalid_argument(
                            "sharp active-boundary construction found neither an authoritative interface fragment nor a full-cell phase");
                    }
                    full_value = *full_side == geometry::CutIntegrationSide::Negative ? Real{-1.0} : Real{1.0};
                } else {
                    for (const Real root :
                         certifiedEdgeRoots(value_at, kEdgeLevelSetDegree, coefficient_band, req.tolerance)) {
                        breaks.push_back(root);
                    }
                }
                breaks.push_back(Real{1.0});
                // The active sub-segments, merged where a tangency separates none.
                std::vector<std::pair<Real, Real>> active;
                for (std::size_t k = 0; k + 1u < breaks.size(); ++k) {
                    const Real mid = Real{0.5} * (breaks[k] + breaks[k + 1u]);
                    const Real value = full_value ? *full_value : value_at(mid);
                    if (std::abs(value) <= coefficient_band) {
                        throw std::invalid_argument(
                            "sharp active-boundary clipping encountered an unresolved face-aligned zero set");
                    }
                    if (!isActive(value, req.side)) {
                        continue;
                    }
                    if (!active.empty() && active.back().second == breaks[k]) {
                        active.back().second = breaks[k + 1u];
                    } else {
                        active.emplace_back(breaks[k], breaks[k + 1u]);
                    }
                }
                if (active.empty()) {
                    return;
                }
                // A root end of each interval is the authoritative contact
                // vertex of that root: on the edge, nearer to it than halfway
                // to the next break, and on the represented zero set as the
                // snapshot requires it (|phi| <= 128 tolerance).  The backend
                // places it to its own root tolerance, so the segment ends
                // there, not at the root of the restriction.
                const Real zero_set_tolerance = Real{128.0} * req.tolerance;
                const Point edge = sub(b, a);
                const auto contact_end = [&](Real t) -> Point {
                    const auto at = std::find(breaks.begin(), breaks.end(), t);
                    const Real lower = at == breaks.begin() ? Real{0.0} : *(at - 1);
                    const Real upper = at + 1 == breaks.end() ? Real{1.0} : *(at + 1);
                    const Point* nearest = nullptr;
                    Real nearest_distance = std::numeric_limits<Real>::infinity();
                    for (const auto* contact : contacts) {
                        for (const auto& vertex : contact->vertices) {
                            const Real s = dot(sub(vertex, a), edge) / dot(edge, edge);
                            if (!samePoint(vertex, interpolate(a, b, s), zero_set_tolerance) ||
                                !(s > Real{0.5} * (lower + t) && s < Real{0.5} * (t + upper)) ||
                                std::abs(value_at(s)) > zero_set_tolerance) {
                                continue;
                            }
                            const Real distance = std::abs(s - t);
                            if (distance < nearest_distance ||
                                (distance == nearest_distance && nearest && vertex < *nearest)) {
                                nearest_distance = distance;
                                nearest = &vertex;
                            }
                        }
                    }
                    if (nearest == nullptr) {
                        throw std::invalid_argument(
                            "sharp active-boundary clipping produced a root without an authoritative contact-trace vertex");
                    }
                    return *nearest;
                };
                result.reserve(active.size());
                for (const auto& [t0, t1] : active) {
                    const Real root_measure =
                        polygonMeasure({interpolate(a, b, t0), interpolate(a, b, t1)}, mesh.dimension());
                    if (!(root_measure > req.tolerance * req.tolerance) || !std::isfinite(root_measure)) {
                        observation.unresolved();
                        continue;
                    }
                    const std::vector<Point> clipped{
                        t0 == Real{0.0} ? a : contact_end(t0),
                        t1 == Real{1.0} ? b : contact_end(t1)};
                    const Real measure = polygonMeasure(clipped, mesh.dimension());
                    emit_fragment(clipped, {}, contacts, normal, measure, parent_measure, observation);
                }
                return;
            }
            std::vector<SignedPoint> signed_face;
            face_points.reserve(corners.size());
            signed_face.reserve(corners.size());
            for (const auto corner : corners) {
                if (corner >= cell_nodes.size() || corner >= reference_nodes.size()) {
                    throw std::invalid_argument(
                        "sharp active-boundary clipping found incomplete face connectivity");
                }
                const Real original_value =
                    scalar_field.value_at_node(cell_nodes[corner]);
                const Real actual_signed = original_value - req.isovalue;
                Real value = actual_signed;
                if (!std::isfinite(value)) {
                    throw std::invalid_argument(
                        "sharp active-boundary clipping found a non-finite level-set value");
                }
                if (std::abs(value) <= coefficient_band) {
                    observation.unresolved();
                    value = Real{0.0};
                }
                face_points.push_back(reference_nodes[corner]);
                signed_face.push_back({
                    reference_nodes[corner], value, PointOrigin::corner(corner),
                    OriginalCornerData{
                        reference_nodes[corner], original_value, req.isovalue,
                        coefficient_band, actual_signed,
                        actual_signed != value,
                        true},
                    detail::assessOriginalCorner(reference_nodes[corner],
                                                 reference_nodes[corner])});
            }
            if (!hasAuthoritativeInterfaceFragment(
                    interface_domain,
                    source_index,
                    static_cast<MeshIndex>(cell))) {
                const auto full_side = authoritativeFullCellSide(
                    interface_domain,
                    source_index,
                    static_cast<MeshIndex>(cell));
                if (!full_side.has_value()) {
                    throw std::invalid_argument(
                        "sharp active-boundary construction found neither an authoritative interface fragment nor a full-cell phase");
                }
                // A LinearCorner cell whose surface fragment falls below the
                // source geometry's measure tolerance is represented as one
                // full dominant-phase volume.  Its exterior trace must inherit
                // that same represented phase instead of reconstructing a
                // smaller scalar-field cut that has no authoritative contact.
                const Real represented_value =
                    *full_side == geometry::CutIntegrationSide::Negative
                        ? Real{-1.0}
                        : Real{1.0};
                const bool original_negative = std::any_of(signed_face.begin(), signed_face.end(),
                    [](const auto& point) { return point.value < 0; });
                const bool original_positive = std::any_of(signed_face.begin(), signed_face.end(),
                    [](const auto& point) { return point.value > 0; });
                if (original_negative && original_positive) observation.unresolved();
                for (auto& point : signed_face) {
                    point.value = represented_value;
                }
            }
            if (allZero(signed_face)) {
                throw std::invalid_argument(
                    "sharp active-boundary clipping encountered an unresolved face-aligned zero set");
            }
            const auto normal = outwardReferenceNormal(
                reference_nodes, face_points, mesh.dimension());
            const Real parent_measure =
                polygonMeasure(face_points, mesh.dimension());
            if (!(parent_measure > Real{0.0}) || !std::isfinite(parent_measure)) {
                throw std::invalid_argument(
                    "sharp active-boundary clipping found a degenerate parent face");
            }

            const auto clipped_signed = clipPolygon(signed_face, req.side, observation);
            std::vector<Point> clipped;
            std::vector<PointOrigin> origins;
            std::vector<detail::PointAssessment> assessments;
            clipped.reserve(clipped_signed.size());
            origins.reserve(clipped_signed.size());
            assessments.reserve(clipped_signed.size());
            for (const auto& point : clipped_signed) {
                clipped.push_back(point.point);
                origins.push_back(point.origin);
                assessments.push_back(point.assessment);
            }
            removeDuplicatePolygonVertices(clipped, origins, assessments,
                                           req.tolerance, observation);
            const std::size_t minimum_points = mesh.dimension() == 2 ? 2u : 3u;
            if (clipped.size() < minimum_points) {
                observation.unresolved();
                return;
            }
            const Real measure = polygonMeasure(clipped, mesh.dimension());
            if (!(measure > req.tolerance * req.tolerance) ||
                !std::isfinite(measure)) {
                observation.unresolved();
                return;
            }

            const auto contacts = contactFragmentsForFace(
                source_index,
                static_cast<MeshIndex>(cell),
                static_cast<MeshIndex>(face));
            bool cut_face = false;
            for (const auto& point : clipped_signed) {
                if (point.value != Real{0.0}) {
                    continue;
                }
                const bool is_original_zero = std::any_of(
                    signed_face.begin(), signed_face.end(), [&](const auto& original) {
                        return original.value == Real{0.0} &&
                               samePoint(original.point, point.point, req.tolerance);
                    });
                const bool separates_signs = std::any_of(
                    signed_face.begin(), signed_face.end(), [](const auto& original) {
                        return original.value < Real{0.0};
                    }) &&
                    std::any_of(signed_face.begin(), signed_face.end(), [](const auto& original) {
                        return original.value > Real{0.0};
                    });
                if (!is_original_zero || separates_signs) {
                    cut_face = true;
                    if (!matchesAuthoritativeContactVertex(
                            point.point,
                            contacts,
                            Real{128.0} * req.tolerance)) {
                        throw std::invalid_argument(
                            "sharp active-boundary clipping produced a root that is not an authoritative contact-trace vertex");
                    }
                }
            }
            if (cut_face && contacts.empty()) {
                throw std::invalid_argument(
                    "sharp active-boundary clipping found a cut face without an authoritative contact fragment");
            }

            emit_fragment(clipped, origins, contacts, normal, measure, parent_measure, observation);
        }();
    };
    deterministicParallelFor(
        owned_faces.size(), threads,
        [&](std::size_t item_index, int) { build_face(item_index); });
    for (auto& fragments : face_fragments) {
        for (std::size_t i = 0; i < fragments.size(); ++i) {
            auto& fragment = fragments[i];
            if (fragments.size() > 1u) {
                // The ordinal follows the reference edge and is independent of
                // other faces, local numbering and the number of geometry threads.
                fragment.full_face_equivalent = false;
                fragment.topology_id += ":interval:" + std::to_string(i);
                fragment.stable_id = stableFragmentId(req, fragment.parent_cell_global_id,
                                                      fragment.parent_face_global_id, i);
            }
            domain.addFragment(std::move(fragment));
        }
    }
    return domain;
}

namespace {

[[nodiscard]] bool sameRealBitsValue(Real a, Real b) noexcept
{
    return std::memcmp(&a, &b, sizeof(Real)) == 0;
}

template <std::size_t N>
[[nodiscard]] bool sameRealBitsValue(const std::array<Real, N>& a,
                                     const std::array<Real, N>& b) noexcept
{
    return std::memcmp(a.data(), b.data(), N * sizeof(Real)) == 0;
}

// Every field, values bit for bit.  The size guard fails when a field is
// added without extending the comparison.
static_assert(sizeof(GeneratedActiveBoundaryFragment) == 376u,
              "compare every GeneratedActiveBoundaryFragment field");
static_assert(sizeof(geometry::CutQuadraturePoint) == 152u,
              "compare every CutQuadraturePoint field");

[[nodiscard]] bool sameQuadraturePoint(const geometry::CutQuadraturePoint& a,
                                       const geometry::CutQuadraturePoint& b) noexcept
{
    return sameRealBitsValue(a.point, b.point) &&
           sameRealBitsValue(a.normal, b.normal) &&
           sameRealBitsValue(a.boundary_normal, b.boundary_normal) &&
           sameRealBitsValue(a.tangent, b.tangent) &&
           sameRealBitsValue(a.weight, b.weight) &&
           sameRealBitsValue(a.parent_coordinate, b.parent_coordinate) &&
           sameRealBitsValue(a.reference_measure_factor,
                             b.reference_measure_factor) &&
           sameRealBitsValue(a.level_set_residual, b.level_set_residual) &&
           sameRealBitsValue(a.gradient_norm, b.gradient_norm);
}

[[nodiscard]] std::string firstFragmentDifference(
    const GeneratedActiveBoundaryFragment& a,
    const GeneratedActiveBoundaryFragment& b)
{
    if (a.construction_observation != b.construction_observation) return "construction_observation";
    if (a.interface_marker != b.interface_marker) return "interface_marker";
    if (a.boundary_marker != b.boundary_marker) return "boundary_marker";
    if (a.active_boundary_marker != b.active_boundary_marker) return "active_boundary_marker";
    if (a.parent_cell != b.parent_cell) return "parent_cell";
    if (a.parent_face != b.parent_face) return "parent_face";
    if (a.parent_cell_global_id != b.parent_cell_global_id) return "parent_cell_global_id";
    if (a.parent_face_global_id != b.parent_face_global_id) return "parent_face_global_id";
    if (a.owner_rank != b.owner_rank) return "owner_rank";
    if (a.local_fragment_index != b.local_fragment_index) return "local_fragment_index";
    if (a.stable_id != b.stable_id) return "stable_id";
    if (a.side != b.side) return "side";
    if (a.source_volume_region_stable_id != b.source_volume_region_stable_id) return "source_volume_region_stable_id";
    if (a.source_contact_stable_ids != b.source_contact_stable_ids) return "source_contact_stable_ids";
    if (a.source_interface_stable_ids != b.source_interface_stable_ids) return "source_interface_stable_ids";
    if (a.represented_implicit_geometry_mode != b.represented_implicit_geometry_mode) return "represented_implicit_geometry_mode";
    if (a.represented_implicit_quadrature_backend != b.represented_implicit_quadrature_backend) return "represented_implicit_quadrature_backend";
    if (a.represented_implicit_fallback_status != b.represented_implicit_fallback_status) return "represented_implicit_fallback_status";
    if (!sameRealBitsValue(a.boundary_normal, b.boundary_normal)) return "boundary_normal";
    if (!sameRealBitsValue(a.measure, b.measure)) return "measure";
    if (!sameRealBitsValue(a.parent_measure, b.parent_measure)) return "parent_measure";
    if (a.full_face_equivalent != b.full_face_equivalent) return "full_face_equivalent";
    if (a.achieved_quadrature_order != b.achieved_quadrature_order) return "achieved_quadrature_order";
    if (a.topology_id != b.topology_id) return "topology_id";
    if (a.linear_corner_surface != b.linear_corner_surface) return "linear_corner_surface";
    if (a.vertices.size() != b.vertices.size()) return "vertex count";
    for (std::size_t i = 0; i < a.vertices.size(); ++i) {
        if (!sameRealBitsValue(a.vertices[i], b.vertices[i])) return "vertex " + std::to_string(i);
    }
    if (a.quadrature_points.size() != b.quadrature_points.size()) return "quadrature point count";
    for (std::size_t q = 0; q < a.quadrature_points.size(); ++q) {
        if (!sameQuadraturePoint(a.quadrature_points[q], b.quadrature_points[q])) {
            return "quadrature point " + std::to_string(q);
        }
    }
    return {};
}

} // namespace

std::string compareGeneratedActiveBoundaryDomains(
    const GeneratedActiveBoundaryDomain& a,
    const GeneratedActiveBoundaryDomain& b)
{
    if (a.marker() != b.marker()) {
        return "marker";
    }
    const auto& fa = a.fragments();
    const auto& fb = b.fragments();
    if (fa.size() != fb.size()) {
        return "fragment count " + std::to_string(fa.size()) + " vs " +
               std::to_string(fb.size());
    }
    for (std::size_t i = 0; i < fa.size(); ++i) {
        const auto difference = firstFragmentDifference(fa[i], fb[i]);
        if (!difference.empty()) {
            return "fragment " + std::to_string(i) + ": " + difference;
        }
    }
    return {};
}

GeneratedActiveBoundaryPartitionSummary
validateGeneratedActiveBoundaryPartition(
    const GeneratedActiveBoundaryDomain& negative_domain,
    const GeneratedActiveBoundaryDomain& positive_domain,
    const LevelSetInterfaceDomain& interface_domain,
    const GeneratedInterfaceBoundaryIntersectionDomain& contact_domain,
    const assembly::IMeshAccess& mesh)
{
    GeneratedActiveBoundaryPartitionSummary summary;
    const auto& negative = negative_domain.request();
    const auto& positive = positive_domain.request();
    if (negative.side != geometry::CutIntegrationSide::Negative ||
        positive.side != geometry::CutIntegrationSide::Positive ||
        negative.boundary_marker != positive.boundary_marker ||
        negative.interface_marker != positive.interface_marker ||
        negative.source_value_revision != positive.source_value_revision ||
        !sameRevisionKey(negative,
                         interface_domain.request(),
                         contact_domain.request()) ||
        !sameRevisionKey(positive,
                         interface_domain.request(),
                         contact_domain.request())) {
        ++summary.stale_revision_count;
        throw std::invalid_argument(
            "generated active-boundary phase domains do not share one revision key");
    }

    std::unordered_set<std::uint64_t> contact_ids;
    std::unordered_map<
        std::uint64_t,
        const GeneratedInterfaceBoundaryIntersectionFragment*>
        contact_by_id;
    for (const auto& contact : contact_domain.fragments()) {
        if (contact.active()) {
            contact_ids.insert(contact.stable_id);
            contact_by_id.emplace(contact.stable_id, &contact);
        }
    }
    summary.source_contact_fragment_count = contact_ids.size();
    std::unordered_set<std::uint64_t> referenced_contacts;
    std::map<GlobalIndex, std::array<Real, 3>> face_measures;
    const auto collect = [&](const GeneratedActiveBoundaryDomain& domain,
                             std::size_t side_index) {
        for (const auto& fragment : domain.fragments()) {
            if (!fragment.active()) {
                throw std::invalid_argument(
                    "generated active-boundary validator found an inactive retained fragment");
            }
            const auto local_cell =
                static_cast<GlobalIndex>(fragment.parent_cell);
            const auto local_face =
                static_cast<GlobalIndex>(fragment.parent_face);
            const auto expected_cell_id = mesh.globalEntityIdsAvailable()
                                              ? mesh.getCellGlobalId(local_cell)
                                              : local_cell;
            const auto expected_face_id = mesh.globalEntityIdsAvailable()
                                              ? mesh.getBoundaryFaceGlobalId(local_face)
                                              : local_face;
            const auto expected_owner =
                mesh.getBoundaryFaceOwnerRank(local_face, local_cell);
            if (fragment.parent_cell_global_id != expected_cell_id ||
                fragment.parent_face_global_id != expected_face_id ||
                fragment.owner_rank != expected_owner) {
                throw std::invalid_argument(
                    "generated active-boundary validator rejected stale global identity or ownership metadata");
            }
            const auto face_identity =
                fragment.parent_face_global_id != INVALID_GLOBAL_INDEX
                    ? fragment.parent_face_global_id
                    : static_cast<GlobalIndex>(fragment.parent_face);
            auto& measures = face_measures[face_identity];
            if (measures[side_index] == Real{0.0} && !fragment.full_face_equivalent) {
                ++summary.cut_boundary_face_count;
            }
            measures[side_index] += fragment.measure;
            measures[2] = fragment.parent_measure;
            for (const auto id : fragment.source_contact_stable_ids) {
                const auto contact = contact_by_id.find(id);
                if (contact == contact_by_id.end()) {
                    ++summary.orphan_source_reference_count;
                } else {
                    if (contact->second->parent_cell_global_id !=
                            fragment.parent_cell_global_id ||
                        contact->second->parent_face_global_id !=
                            fragment.parent_face_global_id ||
                        contact->second->owner_rank != fragment.owner_rank) {
                        throw std::invalid_argument(
                            "generated active-boundary source contact has inconsistent global identity or ownership");
                    }
                    referenced_contacts.insert(id);
                }
            }
            Real weight_sum{0.0};
            for (const auto& point : fragment.quadrature_points) {
                if (!finitePoint(point.point) ||
                    !finitePoint(point.parent_coordinate) ||
                    !std::isfinite(point.weight) ||
                    !(point.weight > Real{0.0}) ||
                    std::abs(norm(point.normal) - Real{1.0}) > Real{1.0e-10}) {
                    throw std::invalid_argument(
                        "generated active-boundary validator found an invalid quadrature point");
                }
                weight_sum += point.weight;
            }
            const Real tolerance = Real{256.0} *
                                   std::numeric_limits<Real>::epsilon() *
                                   std::max(Real{1.0}, fragment.measure);
            if (std::abs(weight_sum - fragment.measure) > tolerance) {
                throw std::invalid_argument(
                    "generated active-boundary quadrature does not integrate constants exactly");
            }
        }
    };
    collect(negative_domain, 0u);
    collect(positive_domain, 1u);
    summary.referenced_contact_fragment_count = referenced_contacts.size();
    if (summary.orphan_source_reference_count != 0u) {
        throw std::invalid_argument(
            "generated active-boundary geometry contains an orphan contact reference");
    }

    mesh.forEachBoundaryFace(
        negative.boundary_marker,
        [&](GlobalIndex face, GlobalIndex cell) {
            if (!mesh.isOwnedCell(cell)) {
                return;
            }
            ++summary.boundary_face_count;
            const auto face_identity = mesh.globalEntityIdsAvailable()
                                           ? mesh.getBoundaryFaceGlobalId(face)
                                           : face;
            const auto found = face_measures.find(face_identity);
            if (found == face_measures.end()) {
                throw std::invalid_argument(
                    "generated active-boundary phase partition omitted a physical boundary face");
            }
            const auto& measures = found->second;
            const Real error =
                std::abs(measures[0] + measures[1] - measures[2]);
            summary.max_partition_error =
                std::max(summary.max_partition_error, error);
            summary.total_boundary_measure += measures[2];
            summary.negative_boundary_measure += measures[0];
            summary.positive_boundary_measure += measures[1];
            const Real tolerance = Real{512.0} *
                                   std::numeric_limits<Real>::epsilon() *
                                   std::max(Real{1.0}, measures[2]);
            if (error > tolerance) {
                throw std::invalid_argument(
                    "generated active-boundary side measures do not partition the parent face");
            }
        });
    return summary;
}

} // namespace svmp::FE::interfaces
